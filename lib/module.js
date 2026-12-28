import util from 'node:util'
import { ERR_CODES, MLXError, isMLXArray, keep, tidy } from 'mlx-core'
import {
  DANGEROUS_KEYS,
  FLOAT_DTYPES,
  MODULE_CONTAINER_KIND,
  assertBoolean,
  assertFloatDType,
  assertLiveTensor,
  assertSafeKey,
  defineSafeProperty,
  disposeRemovedArrays,
  ensurePlainOptions,
  isPlainObject,
  shapesEqual,
  splitSafeDotPath
} from './_internal.js'
import { loadWeights, saveWeights } from './io.js'

function getModuleOwnEntries (mod) {
  const kind = mod[MODULE_CONTAINER_KIND]
  if (kind === 'list') {
    const items = mod._modules
    const entries = new Array(items.length)
    for (let i = 0; i < items.length; i++) {
      entries[i] = [String(i), items[i]]
    }
    return { isArrayContainer: true, entries }
  }
  if (kind === 'dict') {
    const map = mod._modules
    const keys = Object.keys(map)
    const entries = new Array(keys.length)
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      entries[i] = [k, map[k]]
    }
    return { isArrayContainer: false, entries }
  }

  const keys = Object.keys(mod)
  const entries = []
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]
    if (k.startsWith('_') || DANGEROUS_KEYS.has(k)) continue
    entries.push([k, mod[k]])
  }
  return { isArrayContainer: false, entries }
}

function buildParamSubtree (value, ownerModule, localPath, trainableOnly) {
  if (isMLXArray(value)) {
    if (trainableOnly) {
      if (!FLOAT_DTYPES.has(value.dtype) || ownerModule._isLocalKeyFrozen(localPath)) {
        return { include: false, tree: undefined }
      }
    }
    return { include: true, tree: value }
  }

  if (value instanceof Module) {
    return {
      include: true,
      tree: trainableOnly ? value.trainableParameters() : value.parameters()
    }
  }

  if (Array.isArray(value)) {
    let hasRelevant = false
    const out = []
    for (let i = 0; i < value.length; i++) {
      const elem = value[i]
      const elemPath = `${localPath}.${i}`
      if (elem instanceof Module) {
        hasRelevant = true
        out.push(trainableOnly ? elem.trainableParameters() : elem.parameters())
      } else {
        const sub = buildParamSubtree(elem, ownerModule, elemPath, trainableOnly)
        if (sub.include) {
          hasRelevant = true
          out.push(sub.tree)
        } else if (isMLXArray(elem)) {
          // Preserve array slot structure when some tensor leaves in an array are frozen
          hasRelevant = true
          out.push({})
        }
      }
    }
    return hasRelevant ? { include: true, tree: out } : { include: false, tree: undefined }
  }

  if (isPlainObject(value)) {
    const keys = Object.keys(value)
    let hasRelevant = false
    const out = {}
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      if (DANGEROUS_KEYS.has(k)) continue
      const sub = buildParamSubtree(value[k], ownerModule, `${localPath}.${k}`, trainableOnly)
      if (sub.include) {
        hasRelevant = true
        defineSafeProperty(out, k, sub.tree)
      }
    }
    return hasRelevant ? { include: true, tree: out } : { include: false, tree: undefined }
  }

  return { include: false, tree: undefined }
}

function collectOwnLocalParamKeys (value, prefix, outKeys) {
  if (isMLXArray(value)) {
    outKeys.push(prefix)
    return
  }
  if (value instanceof Module) {
    return
  }
  if (Array.isArray(value)) {
    for (let i = 0; i < value.length; i++) {
      collectOwnLocalParamKeys(value[i], `${prefix}.${i}`, outKeys)
    }
    return
  }
  if (isPlainObject(value)) {
    const keys = Object.keys(value)
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      if (!DANGEROUS_KEYS.has(k)) {
        collectOwnLocalParamKeys(value[k], `${prefix}.${k}`, outKeys)
      }
    }
  }
}

function collectFlatParams (mod, prefix, trainableOnly, outRecord) {
  const { entries } = getModuleOwnEntries(mod)
  for (let i = 0; i < entries.length; i++) {
    const [k, val] = entries[i]
    const fullKey = prefix ? `${prefix}.${k}` : k
    collectFlatFromValue(val, mod, k, fullKey, trainableOnly, outRecord)
  }
}

function collectFlatFromValue (val, ownerMod, localKey, fullKey, trainableOnly, outRecord) {
  if (isMLXArray(val)) {
    if (trainableOnly && (!FLOAT_DTYPES.has(val.dtype) || ownerMod._isLocalKeyFrozen(localKey))) {
      return
    }
    defineSafeProperty(outRecord, fullKey, val)
    return
  }
  if (val instanceof Module) {
    collectFlatParams(val, fullKey, trainableOnly, outRecord)
    return
  }
  if (Array.isArray(val)) {
    for (let i = 0; i < val.length; i++) {
      collectFlatFromValue(val[i], ownerMod, `${localKey}.${i}`, `${fullKey}.${i}`, trainableOnly, outRecord)
    }
    return
  }
  if (isPlainObject(val)) {
    const keys = Object.keys(val)
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      if (!DANGEROUS_KEYS.has(k)) {
        collectFlatFromValue(val[k], ownerMod, `${localKey}.${k}`, `${fullKey}.${k}`, trainableOnly, outRecord)
      }
    }
  }
}

function collectAllModuleTensors (mod, outSet, visitedModules = new Set()) {
  if (visitedModules.has(mod)) return outSet
  visitedModules.add(mod)
  const { entries } = getModuleOwnEntries(mod)
  for (let i = 0; i < entries.length; i++) {
    collectValueTensors(entries[i][1], outSet, visitedModules)
  }
  return outSet
}

function collectValueTensors (val, outSet, visitedModules) {
  if (isMLXArray(val)) {
    outSet.add(val)
    return
  }
  if (val instanceof Module) {
    collectAllModuleTensors(val, outSet, visitedModules)
    return
  }
  if (Array.isArray(val)) {
    for (let i = 0; i < val.length; i++) {
      collectValueTensors(val[i], outSet, visitedModules)
    }
    return
  }
  if (isPlainObject(val)) {
    const keys = Object.keys(val)
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      if (!DANGEROUS_KEYS.has(k)) {
        collectValueTensors(val[k], outSet, visitedModules)
      }
    }
  }
}

function extractChildrenSubtree (val) {
  if (val instanceof Module) {
    return { hasModule: true, tree: val }
  }
  if (Array.isArray(val)) {
    let hasModule = false
    const out = []
    for (let i = 0; i < val.length; i++) {
      const sub = extractChildrenSubtree(val[i])
      if (sub.hasModule) {
        hasModule = true
        out.push(sub.tree)
      }
    }
    return hasModule ? { hasModule: true, tree: out } : { hasModule: false, tree: undefined }
  }
  if (isPlainObject(val)) {
    const keys = Object.keys(val)
    let hasModule = false
    const out = {}
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      if (DANGEROUS_KEYS.has(k)) continue
      const sub = extractChildrenSubtree(val[k])
      if (sub.hasModule) {
        hasModule = true
        defineSafeProperty(out, k, sub.tree)
      }
    }
    return hasModule ? { hasModule: true, tree: out } : { hasModule: false, tree: undefined }
  }
  return { hasModule: false, tree: undefined }
}

function hasAnyDirectChildModule (mod) {
  const { entries } = getModuleOwnEntries(mod)
  for (let i = 0; i < entries.length; i++) {
    if (extractChildrenSubtree(entries[i][1]).hasModule) return true
  }
  return false
}

function extractLeafModulesSubtree (val) {
  if (val instanceof Module) {
    if (!hasAnyDirectChildModule(val)) {
      return { hasLeaf: true, tree: val }
    }
    return { hasLeaf: true, tree: val.leafModules() }
  }
  if (Array.isArray(val)) {
    let hasLeaf = false
    const out = []
    for (let i = 0; i < val.length; i++) {
      const sub = extractLeafModulesSubtree(val[i])
      if (sub.hasLeaf) {
        hasLeaf = true
        out.push(sub.tree)
      }
    }
    return hasLeaf ? { hasLeaf: true, tree: out } : { hasLeaf: false, tree: undefined }
  }
  if (isPlainObject(val)) {
    const keys = Object.keys(val)
    let hasLeaf = false
    const out = {}
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      if (DANGEROUS_KEYS.has(k)) continue
      const sub = extractLeafModulesSubtree(val[k])
      if (sub.hasLeaf) {
        hasLeaf = true
        defineSafeProperty(out, k, sub.tree)
      }
    }
    return hasLeaf ? { hasLeaf: true, tree: out } : { hasLeaf: false, tree: undefined }
  }
  return { hasLeaf: false, tree: undefined }
}

function walkNamedModules (mod, prefix, outList, visited) {
  if (visited.has(mod)) return
  visited.add(mod)
  outList.push([prefix, mod])
  const { entries } = getModuleOwnEntries(mod)
  for (let i = 0; i < entries.length; i++) {
    const [k, val] = entries[i]
    const nextPrefix = prefix ? `${prefix}.${k}` : k
    walkValueModules(val, nextPrefix, outList, visited)
  }
}

function walkValueModules (val, prefix, outList, visited) {
  if (val instanceof Module) {
    walkNamedModules(val, prefix, outList, visited)
    return
  }
  if (Array.isArray(val)) {
    for (let i = 0; i < val.length; i++) {
      walkValueModules(val[i], `${prefix}.${i}`, outList, visited)
    }
    return
  }
  if (isPlainObject(val)) {
    const keys = Object.keys(val)
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      if (!DANGEROUS_KEYS.has(k)) {
        walkValueModules(val[k], `${prefix}.${k}`, outList, visited)
      }
    }
  }
}

function getContainerChild (container, segment) {
  if (container instanceof Module) {
    const kind = container[MODULE_CONTAINER_KIND]
    if (kind === 'list') {
      const idx = Number(segment)
      if (!Number.isInteger(idx) || String(idx) !== segment || idx < 0 || idx >= container._modules.length) {
        return { found: false, value: undefined }
      }
      return { found: true, value: container._modules[idx] }
    }
    if (kind === 'dict') {
      if (!Object.hasOwn(container._modules, segment)) {
        return { found: false, value: undefined }
      }
      return { found: true, value: container._modules[segment] }
    }
    if (segment.startsWith('_') || !Object.hasOwn(container, segment)) {
      return { found: false, value: undefined }
    }
    return { found: true, value: container[segment] }
  }

  if (Array.isArray(container)) {
    const idx = Number(segment)
    if (!Number.isInteger(idx) || String(idx) !== segment || idx < 0 || idx >= container.length) {
      return { found: false, value: undefined }
    }
    return { found: true, value: container[idx] }
  }

  if (isPlainObject(container)) {
    if (!Object.hasOwn(container, segment)) {
      return { found: false, value: undefined }
    }
    return { found: true, value: container[segment] }
  }

  return { found: false, value: undefined }
}

function setContainerChild (container, segment, nextValue) {
  if (container instanceof Module) {
    const kind = container[MODULE_CONTAINER_KIND]
    if (kind === 'list') {
      const idx = Number(segment)
      container._modules[idx] = nextValue
      return
    }
    if (kind === 'dict') {
      defineSafeProperty(container._modules, segment, nextValue)
      return
    }
    defineSafeProperty(container, segment, nextValue)
    return
  }

  if (Array.isArray(container)) {
    container[Number(segment)] = nextValue
    return
  }

  defineSafeProperty(container, segment, nextValue)
}

export function resolveSubmoduleSlot (rootModule, dotPath) {
  if (dotPath === '') {
    return { found: true, target: rootModule, parent: null, segment: null }
  }
  const parts = splitSafeDotPath(dotPath, 'resolveSubmoduleSlot')
  let curr = rootModule
  let parent = null
  let lastSeg = null
  for (let i = 0; i < parts.length; i++) {
    const seg = parts[i]
    const step = getContainerChild(curr, seg)
    if (!step.found) {
      return { found: false, target: undefined, parent: null, segment: null }
    }
    parent = curr
    lastSeg = seg
    curr = step.value
  }
  return { found: true, target: curr, parent, segment: lastSeg }
}

export function replaceSubmoduleAtPath (rootModule, dotPath, nextModule) {
  const slot = resolveSubmoduleSlot(rootModule, dotPath)
  if (!slot.found || slot.parent === null) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `Cannot replace submodule at path "${dotPath}"`
    )
  }
  setContainerChild(slot.parent, slot.segment, nextModule)
}

function collectUpdateOperations (node, prefixSegments, leafOps, containerChecks) {
  if (isMLXArray(node)) {
    assertLiveTensor(node, 'Module.update', `parameter "${prefixSegments.join('.')}"`)
    leafOps.push({ segments: prefixSegments, tensor: node })
    return
  }

  if (Array.isArray(node)) {
    if (prefixSegments.length > 0) {
      containerChecks.push(prefixSegments)
    }
    for (let i = 0; i < node.length; i++) {
      collectUpdateOperations(node[i], [...prefixSegments, String(i)], leafOps, containerChecks)
    }
    return
  }

  if (isPlainObject(node)) {
    const keys = Object.keys(node)
    if (keys.length === 0 && prefixSegments.length > 0) {
      containerChecks.push(prefixSegments)
      return
    }
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      const extraSegments = k.includes('.')
        ? splitSafeDotPath(k, 'Module.update')
        : (assertSafeKey(k, 'Module.update'), [k])
      collectUpdateOperations(node[k], [...prefixSegments, ...extraSegments], leafOps, containerChecks)
    }
    return
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `Module.update() expected MLXArray, plain object, or array at "${prefixSegments.join('.')}"`
  )
}

function indentBlock (text) {
  return text
    .split('\n')
    .map(line => `  ${line}`)
    .join('\n')
}

function formatChildReprs (mod) {
  const kind = mod[MODULE_CONTAINER_KIND]
  if (kind === 'list') {
    return mod._modules.map((child, idx) => `(${idx}): ${child.toString()}`)
  }
  if (kind === 'dict') {
    return Object.keys(mod._modules).map(k => `(${k}): ${mod._modules[k].toString()}`)
  }

  const lines = []
  const { entries } = getModuleOwnEntries(mod)
  for (let i = 0; i < entries.length; i++) {
    const [k, val] = entries[i]
    if (val instanceof Module) {
      lines.push(`(${k}): ${val.toString()}`)
    } else if (Array.isArray(val) && val.some(item => item instanceof Module)) {
      for (let j = 0; j < val.length; j++) {
        if (val[j] instanceof Module) {
          lines.push(`(${k}.${j}): ${val[j].toString()}`)
        }
      }
    } else if (isPlainObject(val)) {
      const subKeys = Object.keys(val)
      for (let j = 0; j < subKeys.length; j++) {
        const sk = subKeys[j]
        if (val[sk] instanceof Module) {
          lines.push(`(${k}.${sk}): ${val[sk].toString()}`)
        }
      }
    }
  }
  return lines
}

export class Module {
  constructor () {
    const self = (...args) => self.forward(...args)
    delete self.length
    delete self.name
    Object.setPrototypeOf(self, new.target.prototype)
    Object.defineProperties(self, {
      training: {
        value: true,
        writable: true,
        enumerable: false,
        configurable: true
      },
      _frozenKeys: {
        value: new Set(),
        writable: false,
        enumerable: false,
        configurable: true
      },
      _selfFrozen: {
        value: false,
        writable: true,
        enumerable: false,
        configurable: true
      }
    })
    return self
  }

  forward () {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${this.constructor.name}.forward() is not implemented`
    )
  }

  extraRepr () {
    return ''
  }

  toString () {
    const className = this.constructor.name
    const extra = this.extraRepr()
    const childLines = formatChildReprs(this)
    if (childLines.length === 0) {
      return `${className}(${extra})`
    }
    const header = extra ? `${className}(\n  ${extra}` : `${className}(`
    const body = childLines.map(indentBlock).join('\n')
    return `${header}\n${body}\n)`
  }

  [util.inspect.custom] () {
    return this.toString()
  }

  _ownLocalParamKeys () {
    const { entries } = getModuleOwnEntries(this)
    const keys = []
    for (let i = 0; i < entries.length; i++) {
      const [k, val] = entries[i]
      collectOwnLocalParamKeys(val, k, keys)
    }
    return keys
  }

  _isLocalKeyFrozen (localPath) {
    return this._selfFrozen || this._frozenKeys.has(localPath)
  }

  parameters () {
    const { isArrayContainer, entries } = getModuleOwnEntries(this)
    if (isArrayContainer) {
      const out = new Array(entries.length)
      for (let i = 0; i < entries.length; i++) {
        out[i] = entries[i][1].parameters()
      }
      return out
    }

    const out = {}
    for (let i = 0; i < entries.length; i++) {
      const [k, val] = entries[i]
      const sub = buildParamSubtree(val, this, k, false)
      if (sub.include) {
        defineSafeProperty(out, k, sub.tree)
      }
    }
    return out
  }

  trainableParameters () {
    const { isArrayContainer, entries } = getModuleOwnEntries(this)
    if (isArrayContainer) {
      const out = new Array(entries.length)
      for (let i = 0; i < entries.length; i++) {
        out[i] = entries[i][1].trainableParameters()
      }
      return out
    }

    const out = {}
    for (let i = 0; i < entries.length; i++) {
      const [k, val] = entries[i]
      const sub = buildParamSubtree(val, this, k, true)
      if (sub.include) {
        defineSafeProperty(out, k, sub.tree)
      }
    }
    return out
  }

  flattenedParameters (options = {}) {
    const opts = ensurePlainOptions(options, 'Module.flattenedParameters')
    const trainableOnly = opts.trainableOnly === undefined
      ? false
      : assertBoolean(opts.trainableOnly, 'Module.flattenedParameters', 'trainableOnly')
    const out = {}
    collectFlatParams(this, '', trainableOnly, out)
    return out
  }

  update (parameters, options = {}) {
    const opts = ensurePlainOptions(options, 'Module.update')
    const strict = opts.strict === undefined
      ? true
      : assertBoolean(opts.strict, 'Module.update', 'strict')
    const disposeOld = opts.disposeOld === undefined
      ? true
      : assertBoolean(opts.disposeOld, 'Module.update', 'disposeOld')

    if (!isPlainObject(parameters) && !Array.isArray(parameters)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'Module.update() parameters must be a plain object or array parameter tree'
      )
    }

    const leafOps = []
    const containerChecks = []
    collectUpdateOperations(parameters, [], leafOps, containerChecks)

    if (strict) {
      for (let i = 0; i < containerChecks.length; i++) {
        const segs = containerChecks[i]
        const slot = resolveSubmoduleSlot(this, segs.join('.'))
        if (!slot.found) {
          throw new MLXError(
            ERR_CODES.INVALID_ARG,
            `Module.update() unexpected parameter container path "${segs.join('.')}"`
          )
        }
      }
    }

    const resolvedAssignments = []
    for (let i = 0; i < leafOps.length; i++) {
      const { segments, tensor } = leafOps[i]
      const fullPath = segments.join('.')
      const slot = resolveSubmoduleSlot(this, fullPath)
      if (!slot.found) {
        if (strict) {
          throw new MLXError(
            ERR_CODES.INVALID_ARG,
            `Module.update() unexpected parameter path "${fullPath}"`
          )
        }
        continue
      }

      if (!isMLXArray(slot.target) && slot.target !== null) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `Module.update() target at "${fullPath}" is not a parameter tensor slot`
        )
      }

      if (strict && isMLXArray(slot.target) && !shapesEqual(slot.target.shape, tensor.shape)) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `Module.update() shape mismatch for "${fullPath}": expected [${slot.target.shape.join(', ')}], received [${tensor.shape.join(', ')}]`
        )
      }

      resolvedAssignments.push({ parent: slot.parent, segment: slot.segment, tensor })
    }

    const previousSet = disposeOld ? collectAllModuleTensors(this, new Set()) : null

    for (let i = 0; i < resolvedAssignments.length; i++) {
      const { parent, segment, tensor } = resolvedAssignments[i]
      setContainerChild(parent, segment, tensor)
    }

    if (disposeOld) {
      const liveSet = collectAllModuleTensors(this, new Set())
      disposeRemovedArrays(previousSet, liveSet)
    }

    return this
  }

  setDtype (dtype, options = {}) {
    assertFloatDType(dtype, 'Module.setDtype')
    const opts = ensurePlainOptions(options, 'Module.setDtype')
    const predicate = opts.predicate === undefined ? null : opts.predicate
    if (predicate !== null && typeof predicate !== 'function') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'Module.setDtype() predicate must be a function or null'
      )
    }

    const flat = this.flattenedParameters({ trainableOnly: false })
    const paths = Object.keys(flat)
    const castedByHandle = new Map()
    const updates = {}
    let hasUpdates = false

    tidy(() => {
      for (let i = 0; i < paths.length; i++) {
        const path = paths[i]
        const arr = flat[path]
        if (!FLOAT_DTYPES.has(arr.dtype)) continue
        const shouldCast = predicate === null ? true : Boolean(predicate(path, arr))
        if (!shouldCast || arr.dtype === dtype) continue

        let casted = castedByHandle.get(arr)
        if (!casted) {
          casted = keep(arr.astype(dtype))
          castedByHandle.set(arr, casted)
        }
        defineSafeProperty(updates, path, casted)
        hasUpdates = true
      }
    })

    if (hasUpdates) {
      this.update(updates, { strict: true, disposeOld: true })
    }

    return this
  }

  _resolveKeyOwner (dotKey, fnName) {
    const parts = splitSafeDotPath(dotKey, fnName)
    let currMod = this
    let idx = 0

    while (idx < parts.length - 1) {
      const step = getContainerChild(currMod, parts[idx])
      if (!step.found) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `${fnName}() unknown key "${dotKey}" on ${this.constructor.name}`
        )
      }
      if (step.value instanceof Module) {
        currMod = step.value
        idx++
      } else {
        break
      }
    }

    const localKey = parts.slice(idx).join('.')
    const slot = resolveSubmoduleSlot(currMod, localKey)
    if (!slot.found) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${fnName}() unknown key "${dotKey}" on ${this.constructor.name}`
      )
    }
    return { owner: currMod, localKey, target: slot.target }
  }

  freeze (options = {}) {
    const opts = ensurePlainOptions(options, 'Module.freeze')
    const recurse = opts.recurse === undefined
      ? true
      : assertBoolean(opts.recurse, 'Module.freeze', 'recurse')
    const keys = opts.keys === undefined ? null : opts.keys

    if (keys !== null) {
      const keyList = typeof keys === 'string' ? [keys] : keys
      if (!Array.isArray(keyList)) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          'Module.freeze() keys must be a string, array of strings, or null'
        )
      }
      for (let i = 0; i < keyList.length; i++) {
        const { owner, localKey, target } = this._resolveKeyOwner(keyList[i], 'Module.freeze')
        if (target instanceof Module) {
          target.freeze({ recurse })
        } else {
          const matched = owner._ownLocalParamKeys().filter(k => k === localKey || k.startsWith(`${localKey}.`))
          if (matched.length === 0) {
            throw new MLXError(
              ERR_CODES.INVALID_ARG,
              `Module.freeze() key "${keyList[i]}" does not reference a parameter or submodule`
            )
          }
          for (let j = 0; j < matched.length; j++) {
            owner._frozenKeys.add(matched[j])
          }
        }
      }
      return this
    }

    const ownKeys = this._ownLocalParamKeys()
    for (let i = 0; i < ownKeys.length; i++) {
      this._frozenKeys.add(ownKeys[i])
    }
    this._selfFrozen = true

    if (recurse) {
      const allMods = this.modules()
      for (let i = 1; i < allMods.length; i++) {
        allMods[i].freeze({ recurse: false })
      }
    }
    return this
  }

  unfreeze (options = {}) {
    const opts = ensurePlainOptions(options, 'Module.unfreeze')
    const recurse = opts.recurse === undefined
      ? true
      : assertBoolean(opts.recurse, 'Module.unfreeze', 'recurse')
    const keys = opts.keys === undefined ? null : opts.keys

    if (keys !== null) {
      const keyList = typeof keys === 'string' ? [keys] : keys
      if (!Array.isArray(keyList)) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          'Module.unfreeze() keys must be a string, array of strings, or null'
        )
      }
      for (let i = 0; i < keyList.length; i++) {
        const { owner, localKey, target } = this._resolveKeyOwner(keyList[i], 'Module.unfreeze')
        if (target instanceof Module) {
          target.unfreeze({ recurse })
        } else {
          const allOwn = owner._ownLocalParamKeys()
          const matched = allOwn.filter(k => k === localKey || k.startsWith(`${localKey}.`))
          if (matched.length === 0) {
            throw new MLXError(
              ERR_CODES.INVALID_ARG,
              `Module.unfreeze() key "${keyList[i]}" does not reference a parameter or submodule`
            )
          }
          if (owner._selfFrozen) {
            for (let j = 0; j < allOwn.length; j++) {
              owner._frozenKeys.add(allOwn[j])
            }
            owner._selfFrozen = false
          }
          for (let j = 0; j < matched.length; j++) {
            owner._frozenKeys.delete(matched[j])
          }
        }
      }
      return this
    }

    this._frozenKeys.clear()
    this._selfFrozen = false

    if (recurse) {
      const allMods = this.modules()
      for (let i = 1; i < allMods.length; i++) {
        allMods[i].unfreeze({ recurse: false })
      }
    }
    return this
  }

  isFrozen (key) {
    if (key === undefined) {
      const allMods = this.modules()
      for (let i = 0; i < allMods.length; i++) {
        const mod = allMods[i]
        const ownKeys = mod._ownLocalParamKeys()
        if (ownKeys.length === 0) {
          if (!mod._selfFrozen && allMods.length === 1) return false
        } else {
          for (let j = 0; j < ownKeys.length; j++) {
            if (!mod._isLocalKeyFrozen(ownKeys[j])) return false
          }
        }
      }
      return true
    }

    const { owner, localKey, target } = this._resolveKeyOwner(key, 'Module.isFrozen')
    if (target instanceof Module) {
      return target.isFrozen()
    }
    const matched = owner._ownLocalParamKeys().filter(k => k === localKey || k.startsWith(`${localKey}.`))
    if (matched.length === 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Module.isFrozen() key "${key}" does not reference a parameter or submodule`
      )
    }
    return matched.every(k => owner._isLocalKeyFrozen(k))
  }

  train (mode = true) {
    assertBoolean(mode, 'Module.train', 'mode')
    const allMods = this.modules()
    for (let i = 0; i < allMods.length; i++) {
      allMods[i].training = mode
    }
    return this
  }

  eval () {
    return this.train(false)
  }

  children () {
    const { isArrayContainer, entries } = getModuleOwnEntries(this)
    if (isArrayContainer) {
      const out = new Array(entries.length)
      for (let i = 0; i < entries.length; i++) {
        out[i] = entries[i][1]
      }
      return out
    }
    const out = {}
    for (let i = 0; i < entries.length; i++) {
      const [k, val] = entries[i]
      const sub = extractChildrenSubtree(val)
      if (sub.hasModule) {
        defineSafeProperty(out, k, sub.tree)
      }
    }
    return out
  }

  namedModules () {
    const out = []
    walkNamedModules(this, '', out, new Set())
    return out
  }

  modules () {
    return this.namedModules().map(pair => pair[1])
  }

  leafModules () {
    const { isArrayContainer, entries } = getModuleOwnEntries(this)
    if (isArrayContainer) {
      const out = []
      for (let i = 0; i < entries.length; i++) {
        const sub = extractLeafModulesSubtree(entries[i][1])
        if (sub.hasLeaf) out.push(sub.tree)
      }
      return out
    }
    const out = {}
    for (let i = 0; i < entries.length; i++) {
      const [k, val] = entries[i]
      const sub = extractLeafModulesSubtree(val)
      if (sub.hasLeaf) {
        defineSafeProperty(out, k, sub.tree)
      }
    }
    return out
  }

  apply (fn) {
    if (typeof fn !== 'function') {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'Module.apply(fn) expects a function')
    }
    const flat = this.flattenedParameters({ trainableOnly: false })
    const paths = Object.keys(flat)
    const mappedByHandle = new Map()
    const updates = {}
    let hasUpdates = false

    tidy(() => {
      for (let i = 0; i < paths.length; i++) {
        const path = paths[i]
        const arr = flat[path]
        let next = mappedByHandle.get(arr)
        if (!next) {
          const res = fn(arr, path)
          assertLiveTensor(res, 'Module.apply', `return value for "${path}"`)
          next = keep(res)
          mappedByHandle.set(arr, next)
        }
        defineSafeProperty(updates, path, next)
        hasUpdates = true
      }
    })

    if (hasUpdates) {
      this.update(updates, { strict: false, disposeOld: true })
    }
    return this
  }

  applyToModules (fn) {
    if (typeof fn !== 'function') {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'Module.applyToModules(fn) expects a function')
    }
    const named = this.namedModules()
    for (let i = 0; i < named.length; i++) {
      fn(named[i][0], named[i][1])
    }
    return this
  }

  numParameters (options = {}) {
    const flat = this.flattenedParameters(options)
    const seen = new Set(Object.values(flat))
    let total = 0
    for (const arr of seen) {
      total += arr.size
    }
    return total
  }

  nbytes (options = {}) {
    const flat = this.flattenedParameters(options)
    const seen = new Set(Object.values(flat))
    let total = 0
    for (const arr of seen) {
      total += arr.nbytes
    }
    return total
  }

  loadWeights (pathOrRepoOrTensors, options) {
    return loadWeights(this, pathOrRepoOrTensors, options)
  }

  loadSafetensors (pathOrRepoOrTensors, options) {
    return loadWeights(this, pathOrRepoOrTensors, options)
  }

  saveWeights (filePath, options) {
    return saveWeights(this, filePath, options)
  }

  saveSafetensors (filePath, options) {
    return saveWeights(this, filePath, options)
  }

  dispose () {
    const tensors = collectAllModuleTensors(this, new Set())
    const allMods = this.modules()
    for (let i = 0; i < allMods.length; i++) {
      const mod = allMods[i]
      const ownNames = Object.keys(mod)
      for (let j = 0; j < ownNames.length; j++) {
        const k = ownNames[j]
        if (k.startsWith('_')) {
          collectValueTensors(mod[k], tensors, new Set(allMods))
        }
      }
    }
    let freed = 0
    for (const arr of tensors) {
      if (arr.available && arr.dispose()) {
        freed++
      }
    }
    return freed > 0
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}
