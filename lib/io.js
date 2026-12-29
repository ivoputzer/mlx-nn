import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { ERR_CODES, MLXError, isMLXArray } from 'mlx-core'
import { SafetensorsBundle, loadSafetensors, saveSafetensors } from 'mlx-core/io'
import {
  FLOAT_DTYPES,
  assertBoolean,
  assertFloatDType,
  assertLiveTensor,
  defineSafeProperty,
  disposeRemovedArrays,
  ensurePlainOptions,
  isPlainObject,
  shapesEqual,
  splitSafeDotPath
} from './_internal.js'
import { Module, replaceSubmoduleAtPath, resolveSubmoduleSlot } from './module.js'

const HF_REPO_SLUG_RE = /^[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+$/

function expandHomePath (rawPath) {
  if (rawPath === '~') return os.homedir()
  if (rawPath.startsWith('~/') || rawPath.startsWith('~\\')) {
    return path.join(os.homedir(), rawPath.slice(2))
  }
  return rawPath
}

function assertNoNullOrTraversal (value, fnName, label) {
  if (typeof value !== 'string' || value.length === 0 || value.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must be a non-empty string without NUL bytes`
    )
  }
  const segments = value.split(/[\\/]/)
  if (segments.includes('..')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${label} must not contain ".." path traversal segments`
    )
  }
}

function resolveHfHubCacheDir (customCacheDir) {
  if (customCacheDir !== undefined && customCacheDir !== null) {
    if (typeof customCacheDir !== 'string' || customCacheDir.length === 0 || customCacheDir.includes('\0')) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'resolveModelDir() cacheDir must be a non-empty string without NUL bytes'
      )
    }
    return path.resolve(expandHomePath(customCacheDir))
  }
  if (process.env.HF_HUB_CACHE) {
    return path.resolve(expandHomePath(process.env.HF_HUB_CACHE))
  }
  if (process.env.HF_HOME) {
    return path.resolve(expandHomePath(process.env.HF_HOME), 'hub')
  }
  return path.join(os.homedir(), '.cache', 'huggingface', 'hub')
}

export function resolveModelDir (repoOrPath, options = {}) {
  assertNoNullOrTraversal(repoOrPath, 'resolveModelDir', 'repoOrPath')
  const opts = ensurePlainOptions(options, 'resolveModelDir')
  const revision = opts.revision === undefined ? 'main' : opts.revision
  assertNoNullOrTraversal(revision, 'resolveModelDir', 'revision')
  if (revision.includes('/') || revision.includes('\\') || revision === '.') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `resolveModelDir() revision "${revision}" must be a single revision or branch name without path separators`
    )
  }

  const expandedLocal = path.resolve(expandHomePath(repoOrPath))
  if (fs.existsSync(expandedLocal)) {
    return expandedLocal
  }

  if (!HF_REPO_SLUG_RE.test(repoOrPath)) {
    throw new MLXError(
      ERR_CODES.IO,
      `resolveModelDir() path "${repoOrPath}" does not exist locally and is not a valid "<org>/<model>" Hugging Face repo ID`
    )
  }

  const [org, modelName] = repoOrPath.split('/')
  if (org === '.' || modelName === '.') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `resolveModelDir() invalid Hugging Face repo slug "${repoOrPath}"`
    )
  }

  const hubCache = resolveHfHubCacheDir(opts.cacheDir)
  const repoCacheDir = path.join(hubCache, `models--${org}--${modelName}`)
  const snapshotsDir = path.join(repoCacheDir, 'snapshots')

  const directSnapshot = path.resolve(snapshotsDir, revision)
  if (
    directSnapshot.startsWith(`${snapshotsDir}${path.sep}`) &&
    fs.existsSync(directSnapshot) &&
    fs.statSync(directSnapshot).isDirectory()
  ) {
    return directSnapshot
  }

  const refPath = path.join(repoCacheDir, 'refs', revision)
  if (!fs.existsSync(refPath)) {
    throw new MLXError(
      ERR_CODES.IO,
      `Model "${repoOrPath}" (revision "${revision}") was not found in local Hugging Face cache (${repoCacheDir}). Download it first with: hf download ${repoOrPath}`
    )
  }

  const commitSha = fs.readFileSync(refPath, 'utf8').trim()
  assertNoNullOrTraversal(commitSha, 'resolveModelDir', 'snapshot commit ref')
  if (commitSha.includes('/') || commitSha.includes('\\') || commitSha === '.') {
    throw new MLXError(
      ERR_CODES.IO,
      `Corrupted ref file at "${refPath}": invalid snapshot identifier`
    )
  }

  const resolvedSnapshot = path.resolve(snapshotsDir, commitSha)
  if (!fs.existsSync(resolvedSnapshot) || !fs.statSync(resolvedSnapshot).isDirectory()) {
    throw new MLXError(
      ERR_CODES.IO,
      `Snapshot directory "${resolvedSnapshot}" for "${repoOrPath}" is missing. Re-download with: hf download ${repoOrPath}`
    )
  }

  return resolvedSnapshot
}

function readOptionalConfigJson (dirPath) {
  const configPath = path.join(dirPath, 'config.json')
  if (!fs.existsSync(configPath)) return null
  let parsed
  try {
    parsed = JSON.parse(fs.readFileSync(configPath, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `Failed to parse config.json at "${configPath}": ${err.message}`,
      { cause: err }
    )
  }
  return isPlainObject(parsed) ? parsed : null
}

function extractConfigQuantSpec (configObj, modulePath) {
  if (!configObj) return null
  const rawQuant = isPlainObject(configObj.quantization)
    ? configObj.quantization
    : (isPlainObject(configObj.quantization_config) ? configObj.quantization_config : null)
  if (!rawQuant) return null

  const layerOverride = isPlainObject(rawQuant[modulePath]) ? rawQuant[modulePath] : null
  const source = layerOverride || rawQuant
  const out = {}
  if (typeof source.groupSize === 'number') out.groupSize = source.groupSize
  else if (typeof source.group_size === 'number') out.groupSize = source.group_size
  if (typeof source.bits === 'number') out.bits = source.bits
  if (typeof source.mode === 'string') out.mode = source.mode
  return Object.keys(out).length > 0 ? out : null
}

function resolveSubmoduleQuantOptions (target, modulePath, flatWeights, explicitQuant, configObj) {
  const prefix = `${modulePath}.`
  const wTensor = flatWeights[`${prefix}weight`]
  const sTensor = flatWeights[`${prefix}scales`]
  const hasBiases = Object.hasOwn(flatWeights, `${prefix}biases`)

  let explicitSpec = null
  if (typeof explicitQuant === 'function') {
    const res = explicitQuant(modulePath, target)
    if (isPlainObject(res)) explicitSpec = res
  } else if (isPlainObject(explicitQuant)) {
    const perPath = isPlainObject(explicitQuant[modulePath]) ? explicitQuant[modulePath] : null
    explicitSpec = perPath || explicitQuant
  }

  const configSpec = extractConfigQuantSpec(configObj, modulePath)

  const unpackedDim = typeof target.inDims === 'number'
    ? target.inDims
    : (typeof target.dims === 'number' ? target.dims : null)

  let inferredBits
  let inferredGroupSize
  if (
    unpackedDim !== null &&
    isMLXArray(wTensor) &&
    wTensor.ndim >= 2 &&
    isMLXArray(sTensor) &&
    sTensor.ndim >= 2
  ) {
    const packedCols = wTensor.shape[wTensor.shape.length - 1]
    const numGroups = sTensor.shape[sTensor.shape.length - 1]
    if (packedCols > 0 && (packedCols * 32) % unpackedDim === 0) {
      inferredBits = (packedCols * 32) / unpackedDim
    }
    if (numGroups > 0 && unpackedDim % numGroups === 0) {
      inferredGroupSize = unpackedDim / numGroups
    }
  }

  const bits = explicitSpec?.bits ?? explicitSpec?.nbits ?? configSpec?.bits ?? inferredBits ?? 4
  const groupSize = explicitSpec?.groupSize ?? explicitSpec?.group_size ?? configSpec?.groupSize ?? inferredGroupSize ?? 64
  let defaultMode = 'affine'
  if (!hasBiases) {
    if (bits === 8 && groupSize === 32) defaultMode = 'mxfp8'
    else if (bits === 4 && groupSize === 16) defaultMode = 'nvfp4'
    else if (bits === 4 && groupSize === 32) defaultMode = 'mxfp4'
  }
  const mode = explicitSpec?.mode ?? configSpec?.mode ?? defaultMode

  return { groupSize, bits, mode }
}

async function loadCheckpointTensors (source, ownedTensors) {
  if (source instanceof SafetensorsBundle) {
    return { rawTensors: source.tensors, configObj: null, ownsInputTensors: false }
  }

  if (isPlainObject(source)) {
    const keys = Object.keys(source)
    for (let i = 0; i < keys.length; i++) {
      assertLiveTensor(source[keys[i]], 'loadWeights', `tensors["${keys[i]}"]`)
    }
    return { rawTensors: source, configObj: null, ownsInputTensors: false }
  }

  if (typeof source !== 'string') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'loadWeights() expects a file/directory path, Hugging Face repo ID, SafetensorsBundle, or tensor map'
    )
  }

  const resolved = resolveModelDir(source)
  const stat = fs.statSync(resolved)

  if (stat.isFile()) {
    const bundle = await loadSafetensors(resolved)
    const keys = Object.keys(bundle.tensors)
    for (let i = 0; i < keys.length; i++) {
      ownedTensors.add(bundle.tensors[keys[i]])
    }
    const configObj = readOptionalConfigJson(path.dirname(resolved))
    return { rawTensors: bundle.tensors, configObj, ownsInputTensors: true }
  }

  const configObj = readOptionalConfigJson(resolved)
  const singleFile = path.join(resolved, 'model.safetensors')
  if (fs.existsSync(singleFile)) {
    const bundle = await loadSafetensors(singleFile)
    const keys = Object.keys(bundle.tensors)
    for (let i = 0; i < keys.length; i++) {
      ownedTensors.add(bundle.tensors[keys[i]])
    }
    return { rawTensors: bundle.tensors, configObj, ownsInputTensors: true }
  }

  const indexFile = path.join(resolved, 'model.safetensors.index.json')
  if (!fs.existsSync(indexFile)) {
    throw new MLXError(
      ERR_CODES.IO,
      `No "model.safetensors" or "model.safetensors.index.json" found in "${resolved}"`
    )
  }

  let parsedIndex
  try {
    parsedIndex = JSON.parse(fs.readFileSync(indexFile, 'utf8'))
  } catch (err) {
    throw new MLXError(
      ERR_CODES.IO,
      `Failed to parse "${indexFile}": ${err.message}`,
      { cause: err }
    )
  }

  if (!isPlainObject(parsedIndex) || !isPlainObject(parsedIndex.weight_map)) {
    throw new MLXError(
      ERR_CODES.IO,
      `Invalid safetensors index "${indexFile}": missing "weight_map" object`
    )
  }

  const weightMap = parsedIndex.weight_map
  const weightKeys = Object.keys(weightMap)
  const keysByShard = new Map()

  for (let i = 0; i < weightKeys.length; i++) {
    const tensorKey = weightKeys[i]
    splitSafeDotPath(tensorKey, 'loadWeights')
    const shardName = weightMap[tensorKey]
    assertNoNullOrTraversal(shardName, 'loadWeights', `weight_map["${tensorKey}"]`)
    const shardPath = path.resolve(resolved, shardName)
    if (!shardPath.startsWith(`${resolved}${path.sep}`)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `loadWeights() shard "${shardName}" escapes model directory "${resolved}"`
      )
    }
    let list = keysByShard.get(shardPath)
    if (!list) {
      list = []
      keysByShard.set(shardPath, list)
    }
    list.push(tensorKey)
  }

  const combined = Object.create(null)
  for (const [shardPath, expectedShardKeys] of keysByShard.entries()) {
    const bundle = await loadSafetensors(shardPath)
    const bundleTensors = bundle.tensors
    const allBundleKeys = Object.keys(bundleTensors)
    for (let i = 0; i < allBundleKeys.length; i++) {
      ownedTensors.add(bundleTensors[allBundleKeys[i]])
    }

    const wantedSet = new Set(expectedShardKeys)
    for (let i = 0; i < expectedShardKeys.length; i++) {
      const tk = expectedShardKeys[i]
      if (!Object.hasOwn(bundleTensors, tk)) {
        throw new MLXError(
          ERR_CODES.IO,
          `Shard "${path.basename(shardPath)}" is missing indexed tensor "${tk}"`
        )
      }
      defineSafeProperty(combined, tk, bundleTensors[tk])
    }

    for (let i = 0; i < allBundleKeys.length; i++) {
      const bk = allBundleKeys[i]
      if (!wantedSet.has(bk)) {
        bundleTensors[bk].dispose()
        ownedTensors.delete(bundleTensors[bk])
      }
    }
  }

  return { rawTensors: combined, configObj, ownsInputTensors: true }
}

function buildValidatedWeightRecord (sourceMap, fnName) {
  if (!isPlainObject(sourceMap)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() weights map must be a plain object mapping dot-paths to MLXArray instances`
    )
  }
  const out = Object.create(null)
  const keys = Object.keys(sourceMap)
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]
    splitSafeDotPath(k, fnName)
    const tensor = assertLiveTensor(sourceMap[k], fnName, `weights["${k}"]`)
    defineSafeProperty(out, k, tensor)
  }
  return out
}

function autoPromoteQuantizedModules (model, flatWeights, explicitQuant, configObj) {
  const keys = Object.keys(flatWeights)
  const candidateModulePaths = new Set()

  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]
    if (k === 'scales') {
      candidateModulePaths.add('')
    } else if (k.endsWith('.scales')) {
      candidateModulePaths.add(k.slice(0, -'.scales'.length))
    }
  }

  if (candidateModulePaths.size === 0) return

  const beforeTensors = new Set(Object.values(model.flattenedParameters({ trainableOnly: false })))
  let promotedAny = false

  for (const modPath of candidateModulePaths) {
    const slot = resolveSubmoduleSlot(model, modPath)
    if (!slot.found || !(slot.target instanceof Module)) continue
    const target = slot.target
    if (target.isQuantized === true || typeof target.toQuantized !== 'function') continue

    if (modPath === '') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'loadWeights() cannot replace a root unquantized Module in-place; instantiate QuantizedLinear/QuantizedEmbedding directly or wrap inside a parent Module'
      )
    }
    const quantOpts = resolveSubmoduleQuantOptions(target, modPath, flatWeights, explicitQuant, configObj)
    const upgraded = target.toQuantized(quantOpts)
    replaceSubmoduleAtPath(model, modPath, upgraded)
    promotedAny = true
  }

  if (promotedAny) {
    const afterTensors = new Set(Object.values(model.flattenedParameters({ trainableOnly: false })))
    disposeRemovedArrays(beforeTensors, afterTensors)
  }
}

export async function loadWeights (model, pathOrRepoOrTensors, options = {}) {
  if (!(model instanceof Module)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'loadWeights() first argument must be a Module instance')
  }
  const opts = ensurePlainOptions(options, 'loadWeights')
  const strict = opts.strict === undefined
    ? true
    : assertBoolean(opts.strict, 'loadWeights', 'strict')
  const sanitize = opts.sanitize === undefined ? null : opts.sanitize
  if (sanitize !== null && typeof sanitize !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'loadWeights() sanitize must be a function or null')
  }
  const dtype = opts.dtype === undefined || opts.dtype === null
    ? null
    : assertFloatDType(opts.dtype, 'loadWeights', 'dtype')
  const quantization = opts.quantization === undefined ? null : opts.quantization
  if (quantization !== null && typeof quantization !== 'function' && !isPlainObject(quantization)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'loadWeights() quantization option must be a plain object, function, or null'
    )
  }

  const ownedTensors = new Set()
  const callerTensors = new Set()

  try {
    const { rawTensors, configObj, ownsInputTensors } = await loadCheckpointTensors(
      pathOrRepoOrTensors,
      ownedTensors
    )

    if (!ownsInputTensors) {
      const inKeys = Object.keys(rawTensors)
      for (let i = 0; i < inKeys.length; i++) {
        callerTensors.add(rawTensors[inKeys[i]])
      }
    }

    let flatWeights = buildValidatedWeightRecord(rawTensors, 'loadWeights')

    if (sanitize !== null) {
      const sanitizedRaw = sanitize(flatWeights)
      if (isPlainObject(sanitizedRaw)) {
        const sKeys = Object.keys(sanitizedRaw)
        for (let i = 0; i < sKeys.length; i++) {
          const cand = sanitizedRaw[sKeys[i]]
          if (isMLXArray(cand) && !callerTensors.has(cand)) {
            ownedTensors.add(cand)
          }
        }
      }
      const nextWeights = buildValidatedWeightRecord(sanitizedRaw, 'loadWeights.sanitize')
      const nextValues = new Set(Object.values(nextWeights))
      for (const arr of Array.from(ownedTensors)) {
        if (!nextValues.has(arr)) {
          if (arr.available) arr.dispose()
          ownedTensors.delete(arr)
        }
      }
      flatWeights = nextWeights
    }

    autoPromoteQuantizedModules(model, flatWeights, quantization, configObj)

    if (dtype !== null) {
      const castedBySource = new Map()
      const keys = Object.keys(flatWeights)
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i]
        const src = flatWeights[k]
        if (FLOAT_DTYPES.has(src.dtype) && src.dtype !== dtype) {
          let casted = castedBySource.get(src)
          if (!casted) {
            casted = src.astype(dtype)
            castedBySource.set(src, casted)
            ownedTensors.add(casted)
          }
          defineSafeProperty(flatWeights, k, casted)
        }
      }
      const activeAfterCast = new Set(Object.values(flatWeights))
      for (const arr of Array.from(ownedTensors)) {
        if (!activeAfterCast.has(arr)) {
          if (arr.available) arr.dispose()
          ownedTensors.delete(arr)
        }
      }
    }

    const expectedFlat = model.flattenedParameters({ trainableOnly: false })
    const expectedKeys = Object.keys(expectedFlat)
    const providedKeys = Object.keys(flatWeights)

    if (strict) {
      const missing = expectedKeys.filter(k => !Object.hasOwn(flatWeights, k))
      if (missing.length > 0) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `loadWeights() missing ${missing.length} parameter key(s): ${missing.slice(0, 8).join(', ')}`
        )
      }
      const unexpected = providedKeys.filter(k => !Object.hasOwn(expectedFlat, k))
      if (unexpected.length > 0) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `loadWeights() unexpected ${unexpected.length} checkpoint key(s): ${unexpected.slice(0, 8).join(', ')}`
        )
      }
    }

    const matchedUpdates = Object.create(null)
    for (let i = 0; i < providedKeys.length; i++) {
      const k = providedKeys[i]
      if (!Object.hasOwn(expectedFlat, k)) continue
      const expectedTensor = expectedFlat[k]
      const incomingTensor = flatWeights[k]
      if (!shapesEqual(expectedTensor.shape, incomingTensor.shape)) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `loadWeights() shape mismatch for "${k}": model expects [${expectedTensor.shape.join(', ')}], checkpoint has [${incomingTensor.shape.join(', ')}]`
        )
      }
      defineSafeProperty(matchedUpdates, k, incomingTensor)
    }

    model.update(matchedUpdates, { strict: true, disposeOld: true })

    const boundSet = new Set(Object.values(matchedUpdates))
    for (const arr of ownedTensors) {
      if (!boundSet.has(arr) && arr.available) {
        arr.dispose()
      }
    }

    return model
  } catch (err) {
    const modelLive = new Set(Object.values(model.flattenedParameters({ trainableOnly: false })))
    for (const arr of ownedTensors) {
      if (!modelLive.has(arr) && arr.available) {
        arr.dispose()
      }
    }
    throw err
  }
}

export async function saveWeights (model, filePath, options = {}) {
  if (!(model instanceof Module)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'saveWeights() first argument must be a Module instance')
  }
  const opts = ensurePlainOptions(options, 'saveWeights')
  const trainableOnly = opts.trainableOnly === undefined
    ? false
    : assertBoolean(opts.trainableOnly, 'saveWeights', 'trainableOnly')
  const metadata = opts.metadata === undefined || opts.metadata === null ? {} : opts.metadata
  const tensors = model.flattenedParameters({ trainableOnly })
  await saveSafetensors(filePath, tensors, metadata)
}
