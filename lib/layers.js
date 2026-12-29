import {
  ERR_CODES,
  MLXError,
  abs,
  add,
  array,
  concat,
  contiguous,
  cos,
  exp,
  expandDims,
  expm1,
  greater,
  isMLXArray,
  keep,
  log1p,
  logSoftmax,
  matmul,
  max,
  maximum,
  mean,
  minimum,
  mul,
  neg,
  ones,
  pad,
  repeat,
  reshape,
  sin,
  slice,
  softmax,
  split,
  squeeze,
  stack,
  take,
  tidy,
  transpose,
  where,
  zeros
} from 'mlx-core'
import {
  conv1d,
  conv2d,
  convTranspose1d,
  convTranspose2d,
  upsampleNearest2d
} from 'mlx-core/conv'
import {
  fastLayerNorm,
  fastRmsNorm,
  fastRope,
  fastScaledDotProductAttention,
  gelu,
  groupNorm,
  relu,
  sigmoid,
  silu,
  tanh
} from 'mlx-core/fast'
import {
  dequantize as coreDequantize,
  quantize as coreQuantize,
  quantizedMatmul
} from 'mlx-core/quant'
import { randomBernoulli, randomNormal, randomUniform } from 'mlx-core/random'
import {
  FLOAT_DTYPES,
  MODULE_CONTAINER_KIND,
  assertBoolean,
  assertFiniteNumber,
  assertFloatDType,
  assertLiveTensor,
  assertNonNegativeInt,
  assertPositiveFinite,
  assertPositiveInt,
  assertSafeKey,
  defineSafeProperty,
  disposeRemovedArrays,
  ensurePlainOptions,
  isPlainObject
} from './_internal.js'
import { Module, replaceSubmoduleAtPath } from './module.js'

export { relu, silu, gelu, sigmoid, tanh, softmax, logSoftmax }

// ============================================================================
// 1. CONTAINERS (Identity, Sequential, ModuleList, ModuleDict)
// ============================================================================

export class Identity extends Module {
  forward (x) {
    return x
  }
}

export class ModuleList extends Module {
  constructor (modules = []) {
    super()
    if (!Array.isArray(modules)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'ModuleList() expects an array of Module instances')
    }
    Object.defineProperties(this, {
      [MODULE_CONTAINER_KIND]: { value: 'list', enumerable: false },
      _modules: { value: [], writable: false, enumerable: false }
    })
    if (modules.length > 0) {
      this.push(...modules)
    }
  }

  _defineIndexAccessor (index) {
    Object.defineProperty(this, index, {
      get: () => this._modules[index],
      set: nextMod => {
        if (!(nextMod instanceof Module)) {
          throw new MLXError(
            ERR_CODES.INVALID_ARG,
            `ModuleList[${index}] assignment must be a Module instance`
          )
        }
        this._modules[index] = nextMod
      },
      enumerable: false,
      configurable: true
    })
  }

  get length () {
    return this._modules.length
  }

  push (...items) {
    for (let i = 0; i < items.length; i++) {
      if (!(items[i] instanceof Module)) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `ModuleList.push() item at index ${i} must be a Module instance`
        )
      }
    }
    const startIdx = this._modules.length
    this._modules.push(...items)
    for (let idx = startIdx; idx < this._modules.length; idx++) {
      this._defineIndexAccessor(idx)
    }
    return this._modules.length
  }

  at (index) {
    if (typeof index !== 'number' || !Number.isInteger(index)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'ModuleList.at() index must be an integer')
    }
    return this._modules.at(index)
  }

  [Symbol.iterator] () {
    return this._modules[Symbol.iterator]()
  }
}

export class ModuleDict extends Module {
  constructor (entries = {}) {
    super()
    if (!isPlainObject(entries)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'ModuleDict() expects a plain object mapping string keys to Module instances'
      )
    }
    Object.defineProperties(this, {
      [MODULE_CONTAINER_KIND]: { value: 'dict', enumerable: false },
      _modules: { value: Object.create(null), writable: false, enumerable: false }
    })
    const keys = Object.keys(entries)
    for (let i = 0; i < keys.length; i++) {
      this.set(keys[i], entries[keys[i]])
    }
  }

  get size () {
    return Object.keys(this._modules).length
  }

  has (key) {
    return typeof key === 'string' && Object.hasOwn(this._modules, key)
  }

  get (key) {
    return this.has(key) ? this._modules[key] : undefined
  }

  set (key, mod) {
    assertSafeKey(key, 'ModuleDict.set')
    if (key.includes('.')) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `ModuleDict.set() key "${key}" must not contain "."`
      )
    }
    if (!(mod instanceof Module)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `ModuleDict.set("${key}", module) expects a Module instance`
      )
    }
    defineSafeProperty(this._modules, key, mod)
    return this
  }

  delete (key) {
    if (!this.has(key)) return false
    delete this._modules[key]
    return true
  }

  keys () {
    return Object.keys(this._modules)
  }

  values () {
    return Object.values(this._modules)
  }

  entries () {
    return Object.entries(this._modules)
  }

  [Symbol.iterator] () {
    return Object.entries(this._modules)[Symbol.iterator]()
  }
}

export class Sequential extends Module {
  constructor (...layers) {
    super()
    const resolved = layers.length === 1 && Array.isArray(layers[0]) ? layers[0] : layers
    this.layers = new ModuleList(resolved)
  }

  forward (x) {
    if (this.layers.length === 0) return x
    return tidy(() => {
      for (const layer of this.layers) {
        x = layer(x)
      }
      return x
    })
  }
}

// ============================================================================
// 2. DENSE, EMBEDDING & QUANTIZATION SURGERY
// ============================================================================

function defineMetaProps (target, props) {
  const descriptors = {}
  const keys = Object.keys(props)
  for (let i = 0; i < keys.length; i++) {
    const k = keys[i]
    descriptors[k] = {
      value: props[k],
      writable: false,
      enumerable: false,
      configurable: true
    }
  }
  Object.defineProperties(target, descriptors)
}

export class Linear extends Module {
  constructor (inDims, outDims, options = {}) {
    super()
    assertPositiveInt(inDims, 'Linear', 'inDims')
    assertPositiveInt(outDims, 'Linear', 'outDims')
    const opts = ensurePlainOptions(options, 'Linear')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'Linear', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'Linear')

    const scale = 1 / Math.sqrt(inDims)
    this.weight = randomUniform([outDims, inDims], { low: -scale, high: scale, dtype })
    if (hasBias) {
      this.bias = randomUniform([outDims], { low: -scale, high: scale, dtype })
    }

    defineMetaProps(this, { inDims, outDims, hasBias })
  }

  extraRepr () {
    return `inDims=${this.inDims}, outDims=${this.outDims}, bias=${this.bias !== undefined}`
  }

  forward (x) {
    assertLiveTensor(x, 'Linear.forward', 'input')
    return tidy(() => {
      const y = matmul(x, this.weight.T)
      return this.bias !== undefined ? add(y, this.bias) : y
    })
  }

  toQuantized (options = {}) {
    return QuantizedLinear.fromLinear(this, options)
  }
}

function resolveQuantLayerOptions (opts) {
  const mode = opts.mode === undefined ? 'affine' : opts.mode
  const defaultGroupSize = mode === 'mxfp4' || mode === 'mxfp8' ? 32 : (mode === 'nvfp4' ? 16 : 64)
  const defaultBits = mode === 'mxfp8' ? 8 : 4
  const groupSize = opts.groupSize === undefined ? defaultGroupSize : opts.groupSize
  const bits = opts.bits === undefined ? defaultBits : opts.bits
  return { mode, groupSize, bits }
}

export class QuantizedLinear extends Module {
  constructor (inDims, outDims, options = {}) {
    super()
    assertPositiveInt(inDims, 'QuantizedLinear', 'inDims')
    assertPositiveInt(outDims, 'QuantizedLinear', 'outDims')
    const opts = ensurePlainOptions(options, 'QuantizedLinear')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'QuantizedLinear', 'bias')
    const { mode, groupSize, bits } = resolveQuantLayerOptions(opts)

    const initPlaceholders = opts._skipInit === true
      ? null
      : tidy(() => {
        const tmp = zeros([outDims, inDims], { dtype: 'float16' })
        const q = coreQuantize(tmp, { groupSize, bits, mode })
        keep(q.weights)
        keep(q.scales)
        if (q.biases !== null) keep(q.biases)
        return q
      })

    if (initPlaceholders !== null) {
      this.weight = initPlaceholders.weights
      this.scales = initPlaceholders.scales
      if (initPlaceholders.biases !== null) {
        this.biases = initPlaceholders.biases
      }
      if (hasBias) {
        this.bias = zeros([outDims], { dtype: 'float32' })
      }
    }

    defineMetaProps(this, {
      inDims,
      outDims,
      groupSize,
      bits,
      mode,
      isQuantized: true
    })

    if (initPlaceholders !== null) {
      this.freeze()
    }
  }

  extraRepr () {
    return `inDims=${this.inDims}, outDims=${this.outDims}, bias=${this.bias !== undefined}, groupSize=${this.groupSize}, bits=${this.bits}, mode=${this.mode}`
  }

  forward (x) {
    assertLiveTensor(x, 'QuantizedLinear.forward', 'input')
    return tidy(() => {
      const y = quantizedMatmul(
        x,
        this.weight,
        this.scales,
        this.biases ?? null,
        {
          transpose: true,
          groupSize: this.groupSize,
          bits: this.bits,
          mode: this.mode
        }
      )
      return this.bias !== undefined ? add(y, this.bias) : y
    })
  }

  static fromLinear (linear, options = {}) {
    if (!(linear instanceof Linear)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'QuantizedLinear.fromLinear() expects a Linear instance'
      )
    }
    const opts = ensurePlainOptions(options, 'QuantizedLinear.fromLinear')
    const { mode, groupSize, bits } = resolveQuantLayerOptions(opts)

    const q = coreQuantize(linear.weight, { groupSize, bits, mode })
    const ql = new QuantizedLinear(linear.inDims, linear.outDims, {
      bias: linear.bias !== undefined,
      groupSize,
      bits,
      mode,
      _skipInit: true
    })
    ql.weight = q.weights
    ql.scales = q.scales
    if (q.biases !== null) {
      ql.biases = q.biases
    }
    if (linear.bias !== undefined) {
      ql.bias = contiguous(linear.bias)
    }
    ql.freeze()
    return ql
  }

  toLinear (options = {}) {
    const opts = ensurePlainOptions(options, 'QuantizedLinear.toLinear')
    const fallbackDtype = this.bias !== undefined
      ? this.bias.dtype
      : (FLOAT_DTYPES.has(this.scales.dtype) ? this.scales.dtype : 'float16')
    const dtype = opts.dtype === undefined || opts.dtype === null
      ? fallbackDtype
      : assertFloatDType(opts.dtype, 'QuantizedLinear.toLinear')

    const deqWeight = coreDequantize(this.weight, this.scales, this.biases ?? null, {
      groupSize: this.groupSize,
      bits: this.bits,
      mode: this.mode,
      dtype
    })
    const lin = new Linear(this.inDims, this.outDims, {
      bias: this.bias !== undefined,
      dtype
    })
    const updateMap = { weight: deqWeight }
    if (this.bias !== undefined) {
      updateMap.bias = this.bias.dtype === dtype ? contiguous(this.bias) : this.bias.astype(dtype)
    }
    lin.update(updateMap, { strict: true, disposeOld: true })
    return lin
  }
}

export class Embedding extends Module {
  constructor (numEmbeddings, dims, options = {}) {
    super()
    assertPositiveInt(numEmbeddings, 'Embedding', 'numEmbeddings')
    assertPositiveInt(dims, 'Embedding', 'dims')
    const opts = ensurePlainOptions(options, 'Embedding')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'Embedding')

    const scale = Math.sqrt(1 / dims)
    this.weight = randomNormal([numEmbeddings, dims], { loc: 0, scale, dtype })
    defineMetaProps(this, { numEmbeddings, dims })
  }

  extraRepr () {
    return `numEmbeddings=${this.numEmbeddings}, dims=${this.dims}`
  }

  forward (x) {
    assertLiveTensor(x, 'Embedding.forward', 'indices')
    return take(this.weight, x, { axis: 0 })
  }

  asLinear (x) {
    assertLiveTensor(x, 'Embedding.asLinear', 'input')
    return tidy(() => matmul(x, this.weight.T))
  }

  toQuantized (options = {}) {
    return QuantizedEmbedding.fromEmbedding(this, options)
  }
}

export class QuantizedEmbedding extends Module {
  constructor (numEmbeddings, dims, options = {}) {
    super()
    assertPositiveInt(numEmbeddings, 'QuantizedEmbedding', 'numEmbeddings')
    assertPositiveInt(dims, 'QuantizedEmbedding', 'dims')
    const opts = ensurePlainOptions(options, 'QuantizedEmbedding')
    const { mode, groupSize, bits } = resolveQuantLayerOptions(opts)

    const initPlaceholders = opts._skipInit === true
      ? null
      : tidy(() => {
        const tmp = zeros([numEmbeddings, dims], { dtype: 'float16' })
        const q = coreQuantize(tmp, { groupSize, bits, mode })
        keep(q.weights)
        keep(q.scales)
        if (q.biases !== null) keep(q.biases)
        return q
      })

    if (initPlaceholders !== null) {
      this.weight = initPlaceholders.weights
      this.scales = initPlaceholders.scales
      if (initPlaceholders.biases !== null) {
        this.biases = initPlaceholders.biases
      }
    }

    defineMetaProps(this, {
      numEmbeddings,
      dims,
      groupSize,
      bits,
      mode,
      isQuantized: true
    })

    if (initPlaceholders !== null) {
      this.freeze()
    }
  }

  extraRepr () {
    return `numEmbeddings=${this.numEmbeddings}, dims=${this.dims}, groupSize=${this.groupSize}, bits=${this.bits}, mode=${this.mode}`
  }

  forward (x) {
    assertLiveTensor(x, 'QuantizedEmbedding.forward', 'indices')
    return tidy(() => {
      const isScalar = x.ndim === 0
      const idx = isScalar ? reshape(x, [1]) : x
      const wRows = take(this.weight, idx, { axis: 0 })
      const sRows = take(this.scales, idx, { axis: 0 })
      const bRows = this.biases !== undefined ? take(this.biases, idx, { axis: 0 }) : null
      const out = coreDequantize(wRows, sRows, bRows, {
        groupSize: this.groupSize,
        bits: this.bits,
        mode: this.mode
      })
      return isScalar ? squeeze(out, 0) : out
    })
  }

  asLinear (x) {
    assertLiveTensor(x, 'QuantizedEmbedding.asLinear', 'input')
    return quantizedMatmul(
      x,
      this.weight,
      this.scales,
      this.biases ?? null,
      {
        transpose: true,
        groupSize: this.groupSize,
        bits: this.bits,
        mode: this.mode
      }
    )
  }

  static fromEmbedding (embedding, options = {}) {
    if (!(embedding instanceof Embedding)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'QuantizedEmbedding.fromEmbedding() expects an Embedding instance'
      )
    }
    const opts = ensurePlainOptions(options, 'QuantizedEmbedding.fromEmbedding')
    const { mode, groupSize, bits } = resolveQuantLayerOptions(opts)

    const q = coreQuantize(embedding.weight, { groupSize, bits, mode })
    const qe = new QuantizedEmbedding(embedding.numEmbeddings, embedding.dims, {
      groupSize,
      bits,
      mode,
      _skipInit: true
    })
    qe.weight = q.weights
    qe.scales = q.scales
    if (q.biases !== null) {
      qe.biases = q.biases
    }
    qe.freeze()
    return qe
  }

  toEmbedding (options = {}) {
    const opts = ensurePlainOptions(options, 'QuantizedEmbedding.toEmbedding')
    const fallbackDtype = FLOAT_DTYPES.has(this.scales.dtype) ? this.scales.dtype : 'float16'
    const dtype = opts.dtype === undefined || opts.dtype === null
      ? fallbackDtype
      : assertFloatDType(opts.dtype, 'QuantizedEmbedding.toEmbedding')

    const deqWeight = coreDequantize(this.weight, this.scales, this.biases ?? null, {
      groupSize: this.groupSize,
      bits: this.bits,
      mode: this.mode,
      dtype
    })
    const emb = new Embedding(this.numEmbeddings, this.dims, { dtype })
    emb.update({ weight: deqWeight }, { strict: true, disposeOld: true })
    return emb
  }
}

export function quantize (model, options = {}) {
  if (!(model instanceof Module)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'quantize() expects a Module instance as first argument')
  }
  const opts = ensurePlainOptions(options, 'quantize')
  const { mode, groupSize, bits } = resolveQuantLayerOptions(opts)
  const predicate = opts.predicate === undefined ? null : opts.predicate

  if (predicate !== null && typeof predicate !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'quantize() predicate must be a function or null')
  }

  const baseQuantOpts = { groupSize, bits, mode }
  const beforeTensors = new Set(Object.values(model.flattenedParameters({ trainableOnly: false })))
  const named = model.namedModules()
  let replacedAny = false

  for (let i = 0; i < named.length; i++) {
    const [path, sub] = named[i]
    if (path === '' || sub.isQuantized === true || typeof sub.toQuantized !== 'function') {
      continue
    }

    let layerQuantOpts = baseQuantOpts
    if (predicate !== null) {
      const decision = predicate(path, sub)
      if (!decision) continue
      if (isPlainObject(decision)) {
        layerQuantOpts = { ...baseQuantOpts, ...decision }
      }
    }

    const quantizedSub = sub.toQuantized(layerQuantOpts)
    replaceSubmoduleAtPath(model, path, quantizedSub)
    replacedAny = true
  }

  if (replacedAny) {
    const afterTensors = new Set(Object.values(model.flattenedParameters({ trainableOnly: false })))
    disposeRemovedArrays(beforeTensors, afterTensors)
  }

  return model
}

export function dequantizeModel (model, options = {}) {
  if (!(model instanceof Module)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'dequantizeModel() expects a Module instance as first argument')
  }
  const opts = ensurePlainOptions(options, 'dequantizeModel')
  const dtype = opts.dtype === undefined || opts.dtype === null
    ? null
    : assertFloatDType(opts.dtype, 'dequantizeModel')
  const predicate = opts.predicate === undefined ? null : opts.predicate
  if (predicate !== null && typeof predicate !== 'function') {
    throw new MLXError(ERR_CODES.INVALID_ARG, 'dequantizeModel() predicate must be a function or null')
  }

  const beforeTensors = new Set(Object.values(model.flattenedParameters({ trainableOnly: false })))
  const named = model.namedModules()
  let replacedAny = false

  for (let i = 0; i < named.length; i++) {
    const [path, sub] = named[i]
    if (path === '' || sub.isQuantized !== true) continue
    if (predicate !== null && !predicate(path, sub)) continue

    let restored = null
    if (typeof sub.toLinear === 'function') {
      restored = sub.toLinear({ dtype })
    } else if (typeof sub.toEmbedding === 'function') {
      restored = sub.toEmbedding({ dtype })
    }
    if (restored !== null) {
      replaceSubmoduleAtPath(model, path, restored)
      replacedAny = true
    }
  }

  if (replacedAny) {
    const afterTensors = new Set(Object.values(model.flattenedParameters({ trainableOnly: false })))
    disposeRemovedArrays(beforeTensors, afterTensors)
  }

  return model
}

// ============================================================================
// 3. NORMALIZATIONS (RMSNorm, LayerNorm, GroupNorm, InstanceNorm)
// ============================================================================

export class RMSNorm extends Module {
  constructor (dims, options = {}) {
    super()
    assertPositiveInt(dims, 'RMSNorm', 'dims')
    const opts = typeof options === 'number'
      ? { eps: options }
      : ensurePlainOptions(options, 'RMSNorm')
    const eps = opts.eps === undefined ? 1e-5 : assertPositiveFinite(opts.eps, 'RMSNorm', 'eps')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'RMSNorm')

    this.weight = ones([dims], { dtype })
    defineMetaProps(this, { dims, eps })
  }

  extraRepr () {
    return `dims=${this.dims}, eps=${this.eps}`
  }

  forward (x) {
    return fastRmsNorm(x, this.weight, this.eps)
  }
}

export class LayerNorm extends Module {
  constructor (dims, options = {}) {
    super()
    assertPositiveInt(dims, 'LayerNorm', 'dims')
    const opts = ensurePlainOptions(options, 'LayerNorm')
    const eps = opts.eps === undefined ? 1e-5 : assertPositiveFinite(opts.eps, 'LayerNorm', 'eps')
    const affine = opts.affine === undefined ? true : assertBoolean(opts.affine, 'LayerNorm', 'affine')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'LayerNorm', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'LayerNorm')

    if (affine) {
      this.weight = ones([dims], { dtype })
      if (hasBias) {
        this.bias = zeros([dims], { dtype })
      }
    }
    defineMetaProps(this, { dims, eps, affine, hasBias: affine && hasBias })
  }

  extraRepr () {
    return `dims=${this.dims}, eps=${this.eps}, affine=${this.affine}, bias=${this.hasBias}`
  }

  forward (x) {
    return fastLayerNorm(x, this.weight ?? null, this.bias ?? null, this.eps)
  }
}

export class GroupNorm extends Module {
  constructor (numGroups, dims, options = {}) {
    super()
    assertPositiveInt(numGroups, 'GroupNorm', 'numGroups')
    assertPositiveInt(dims, 'GroupNorm', 'dims')
    if (dims % numGroups !== 0) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `GroupNorm() dims (${dims}) must be divisible by numGroups (${numGroups})`
      )
    }
    const opts = ensurePlainOptions(options, 'GroupNorm')
    const eps = opts.eps === undefined ? 1e-5 : assertPositiveFinite(opts.eps, 'GroupNorm', 'eps')
    const affine = opts.affine === undefined ? true : assertBoolean(opts.affine, 'GroupNorm', 'affine')
    const pytorchCompatible = opts.pytorchCompatible === undefined
      ? true
      : assertBoolean(opts.pytorchCompatible, 'GroupNorm', 'pytorchCompatible')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'GroupNorm')

    if (affine) {
      this.weight = ones([dims], { dtype })
      this.bias = zeros([dims], { dtype })
    }
    defineMetaProps(this, { numGroups, dims, eps, affine, pytorchCompatible })
  }

  extraRepr () {
    return `numGroups=${this.numGroups}, dims=${this.dims}, eps=${this.eps}, affine=${this.affine}, pytorchCompatible=${this.pytorchCompatible}`
  }

  forward (x) {
    if (this.pytorchCompatible) {
      return groupNorm(x, this.weight ?? null, this.bias ?? null, {
        numGroups: this.numGroups,
        eps: this.eps
      })
    }

    assertLiveTensor(x, 'GroupNorm.forward', 'input')
    if (x.ndim < 2 || x.ndim > 4 || x.shape[x.ndim - 1] !== this.dims) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `GroupNorm() expects 2D..4D input with last dim ${this.dims}, got [${x.shape.join(', ')}]`
      )
    }

    return tidy(() => {
      const batch = x.shape[0]
      const grouped = contiguous(transpose(reshape(x, [batch, -1, this.numGroups]), [0, 2, 1]))
      const normed = fastLayerNorm(grouped, null, null, this.eps)
      let out = reshape(contiguous(transpose(normed, [0, 2, 1])), x.shape)
      if (this.affine) {
        out = add(mul(out, this.weight), this.bias)
      }
      return out
    })
  }
}

export class InstanceNorm extends Module {
  constructor (dims, options = {}) {
    super()
    assertPositiveInt(dims, 'InstanceNorm', 'dims')
    const opts = ensurePlainOptions(options, 'InstanceNorm')
    const eps = opts.eps === undefined ? 1e-5 : assertPositiveFinite(opts.eps, 'InstanceNorm', 'eps')
    const affine = opts.affine === undefined ? false : assertBoolean(opts.affine, 'InstanceNorm', 'affine')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'InstanceNorm')

    if (affine) {
      this.weight = ones([dims], { dtype })
      this.bias = zeros([dims], { dtype })
    }
    defineMetaProps(this, { dims, eps, affine })
  }

  extraRepr () {
    return `dims=${this.dims}, eps=${this.eps}, affine=${this.affine}`
  }

  forward (x) {
    return groupNorm(x, this.weight ?? null, this.bias ?? null, {
      numGroups: this.dims,
      eps: this.eps
    })
  }
}

// ============================================================================
// 4. CONVOLUTIONS, UPSAMPLING & POOLING
// ============================================================================

function normalizePair (val, fnName, paramName, minVal) {
  const check = minVal === 0 ? assertNonNegativeInt : assertPositiveInt
  if (typeof val === 'number') {
    const v = check(val, fnName, paramName)
    return [v, v]
  }
  if ((Array.isArray(val) || val instanceof Int32Array) && val.length === 2) {
    return [
      check(val[0], fnName, `${paramName}[0]`),
      check(val[1], fnName, `${paramName}[1]`)
    ]
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${fnName}() ${paramName} must be an integer or [h, w] 2-tuple`
  )
}

export class Conv1d extends Module {
  constructor (inChannels, outChannels, kernelSize, options = {}) {
    super()
    assertPositiveInt(inChannels, 'Conv1d', 'inChannels')
    assertPositiveInt(outChannels, 'Conv1d', 'outChannels')
    assertPositiveInt(kernelSize, 'Conv1d', 'kernelSize')
    const opts = ensurePlainOptions(options, 'Conv1d')
    const stride = opts.stride === undefined ? 1 : assertPositiveInt(opts.stride, 'Conv1d', 'stride')
    const padding = opts.padding === undefined ? 0 : assertNonNegativeInt(opts.padding, 'Conv1d', 'padding')
    const dilation = opts.dilation === undefined ? 1 : assertPositiveInt(opts.dilation, 'Conv1d', 'dilation')
    const groups = opts.groups === undefined ? 1 : assertPositiveInt(opts.groups, 'Conv1d', 'groups')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'Conv1d', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'Conv1d')

    if (inChannels % groups !== 0 || outChannels % groups !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Conv1d() inChannels (${inChannels}) and outChannels (${outChannels}) must be divisible by groups (${groups})`
      )
    }

    const inPerGroup = inChannels / groups
    const scale = Math.sqrt(1 / (inPerGroup * kernelSize))
    this.weight = randomUniform([outChannels, kernelSize, inPerGroup], { low: -scale, high: scale, dtype })
    if (hasBias) {
      this.bias = zeros([outChannels], { dtype })
    }

    defineMetaProps(this, {
      inChannels,
      outChannels,
      kernelSize,
      stride,
      padding,
      dilation,
      groups
    })
  }

  extraRepr () {
    return `inChannels=${this.inChannels}, outChannels=${this.outChannels}, kernelSize=${this.kernelSize}, stride=${this.stride}, padding=${this.padding}, dilation=${this.dilation}, groups=${this.groups}, bias=${this.bias !== undefined}`
  }

  forward (x) {
    return conv1d(x, this.weight, {
      stride: this.stride,
      padding: this.padding,
      dilation: this.dilation,
      groups: this.groups,
      bias: this.bias ?? null
    })
  }
}

export class Conv2d extends Module {
  constructor (inChannels, outChannels, kernelSize, options = {}) {
    super()
    assertPositiveInt(inChannels, 'Conv2d', 'inChannels')
    assertPositiveInt(outChannels, 'Conv2d', 'outChannels')
    const [kH, kW] = normalizePair(kernelSize, 'Conv2d', 'kernelSize', 1)
    const opts = ensurePlainOptions(options, 'Conv2d')
    const stride = opts.stride === undefined ? [1, 1] : normalizePair(opts.stride, 'Conv2d', 'stride', 1)
    const padding = opts.padding === undefined ? [0, 0] : normalizePair(opts.padding, 'Conv2d', 'padding', 0)
    const dilation = opts.dilation === undefined ? [1, 1] : normalizePair(opts.dilation, 'Conv2d', 'dilation', 1)
    const groups = opts.groups === undefined ? 1 : assertPositiveInt(opts.groups, 'Conv2d', 'groups')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'Conv2d', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'Conv2d')

    if (inChannels % groups !== 0 || outChannels % groups !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Conv2d() inChannels (${inChannels}) and outChannels (${outChannels}) must be divisible by groups (${groups})`
      )
    }

    const inPerGroup = inChannels / groups
    const scale = Math.sqrt(1 / (inPerGroup * kH * kW))
    this.weight = randomUniform([outChannels, kH, kW, inPerGroup], { low: -scale, high: scale, dtype })
    if (hasBias) {
      this.bias = zeros([outChannels], { dtype })
    }

    defineMetaProps(this, {
      inChannels,
      outChannels,
      kernelSize: [kH, kW],
      stride,
      padding,
      dilation,
      groups
    })
  }

  extraRepr () {
    return `inChannels=${this.inChannels}, outChannels=${this.outChannels}, kernelSize=[${this.kernelSize.join(', ')}], stride=[${this.stride.join(', ')}], padding=[${this.padding.join(', ')}], groups=${this.groups}, bias=${this.bias !== undefined}`
  }

  forward (x) {
    return conv2d(x, this.weight, {
      stride: this.stride,
      padding: this.padding,
      dilation: this.dilation,
      groups: this.groups,
      bias: this.bias ?? null
    })
  }
}

export class ConvTranspose1d extends Module {
  constructor (inChannels, outChannels, kernelSize, options = {}) {
    super()
    assertPositiveInt(inChannels, 'ConvTranspose1d', 'inChannels')
    assertPositiveInt(outChannels, 'ConvTranspose1d', 'outChannels')
    assertPositiveInt(kernelSize, 'ConvTranspose1d', 'kernelSize')
    const opts = ensurePlainOptions(options, 'ConvTranspose1d')
    const stride = opts.stride === undefined ? 1 : assertPositiveInt(opts.stride, 'ConvTranspose1d', 'stride')
    const padding = opts.padding === undefined ? 0 : assertNonNegativeInt(opts.padding, 'ConvTranspose1d', 'padding')
    const dilation = opts.dilation === undefined ? 1 : assertPositiveInt(opts.dilation, 'ConvTranspose1d', 'dilation')
    const outputPadding = opts.outputPadding === undefined ? 0 : assertNonNegativeInt(opts.outputPadding, 'ConvTranspose1d', 'outputPadding')
    const groups = opts.groups === undefined ? 1 : assertPositiveInt(opts.groups, 'ConvTranspose1d', 'groups')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'ConvTranspose1d', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'ConvTranspose1d')

    if (inChannels % groups !== 0 || outChannels % groups !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `ConvTranspose1d() inChannels (${inChannels}) and outChannels (${outChannels}) must be divisible by groups (${groups})`
      )
    }

    const inPerGroup = inChannels / groups
    const scale = Math.sqrt(1 / (inPerGroup * kernelSize))
    this.weight = randomUniform([outChannels, kernelSize, inPerGroup], { low: -scale, high: scale, dtype })
    if (hasBias) {
      this.bias = zeros([outChannels], { dtype })
    }

    defineMetaProps(this, {
      inChannels,
      outChannels,
      kernelSize,
      stride,
      padding,
      dilation,
      outputPadding,
      groups
    })
  }

  extraRepr () {
    return `inChannels=${this.inChannels}, outChannels=${this.outChannels}, kernelSize=${this.kernelSize}, stride=${this.stride}, padding=${this.padding}, outputPadding=${this.outputPadding}, groups=${this.groups}, bias=${this.bias !== undefined}`
  }

  forward (x) {
    return convTranspose1d(x, this.weight, {
      stride: this.stride,
      padding: this.padding,
      dilation: this.dilation,
      outputPadding: this.outputPadding,
      groups: this.groups,
      bias: this.bias ?? null
    })
  }
}

export class ConvTranspose2d extends Module {
  constructor (inChannels, outChannels, kernelSize, options = {}) {
    super()
    assertPositiveInt(inChannels, 'ConvTranspose2d', 'inChannels')
    assertPositiveInt(outChannels, 'ConvTranspose2d', 'outChannels')
    const [kH, kW] = normalizePair(kernelSize, 'ConvTranspose2d', 'kernelSize', 1)
    const opts = ensurePlainOptions(options, 'ConvTranspose2d')
    const stride = opts.stride === undefined ? [1, 1] : normalizePair(opts.stride, 'ConvTranspose2d', 'stride', 1)
    const padding = opts.padding === undefined ? [0, 0] : normalizePair(opts.padding, 'ConvTranspose2d', 'padding', 0)
    const dilation = opts.dilation === undefined ? [1, 1] : normalizePair(opts.dilation, 'ConvTranspose2d', 'dilation', 1)
    const outputPadding = opts.outputPadding === undefined ? [0, 0] : normalizePair(opts.outputPadding, 'ConvTranspose2d', 'outputPadding', 0)
    const groups = opts.groups === undefined ? 1 : assertPositiveInt(opts.groups, 'ConvTranspose2d', 'groups')
    const hasBias = opts.bias === undefined ? true : assertBoolean(opts.bias, 'ConvTranspose2d', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'ConvTranspose2d')

    if (inChannels % groups !== 0 || outChannels % groups !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `ConvTranspose2d() inChannels (${inChannels}) and outChannels (${outChannels}) must be divisible by groups (${groups})`
      )
    }

    const inPerGroup = inChannels / groups
    const scale = Math.sqrt(1 / (inPerGroup * kH * kW))
    this.weight = randomUniform([outChannels, kH, kW, inPerGroup], { low: -scale, high: scale, dtype })
    if (hasBias) {
      this.bias = zeros([outChannels], { dtype })
    }

    defineMetaProps(this, {
      inChannels,
      outChannels,
      kernelSize: [kH, kW],
      stride,
      padding,
      dilation,
      outputPadding,
      groups
    })
  }

  extraRepr () {
    return `inChannels=${this.inChannels}, outChannels=${this.outChannels}, kernelSize=[${this.kernelSize.join(', ')}], stride=[${this.stride.join(', ')}], padding=[${this.padding.join(', ')}], outputPadding=[${this.outputPadding.join(', ')}], groups=${this.groups}, bias=${this.bias !== undefined}`
  }

  forward (x) {
    return convTranspose2d(x, this.weight, {
      stride: this.stride,
      padding: this.padding,
      dilation: this.dilation,
      outputPadding: this.outputPadding,
      groups: this.groups,
      bias: this.bias ?? null
    })
  }
}

export class Upsample extends Module {
  constructor (options = {}) {
    super()
    const opts = ensurePlainOptions(options, 'Upsample')
    const mode = opts.mode === undefined ? 'nearest' : opts.mode
    if (mode !== 'nearest') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Upsample() only supports mode="nearest" in v0.1.0, received "${String(mode)}"`
      )
    }
    const rawScale = opts.scaleFactor === undefined ? 2 : opts.scaleFactor
    if (typeof rawScale === 'number') {
      assertPositiveInt(rawScale, 'Upsample', 'scaleFactor')
    } else if (Array.isArray(rawScale) || rawScale instanceof Int32Array) {
      if (rawScale.length !== 1 && rawScale.length !== 2) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          'Upsample() scaleFactor tuple must have length 1 or 2'
        )
      }
      for (let i = 0; i < rawScale.length; i++) {
        assertPositiveInt(rawScale[i], 'Upsample', `scaleFactor[${i}]`)
      }
    } else {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'Upsample() scaleFactor must be a positive integer or [scaleH, scaleW] tuple'
      )
    }
    defineMetaProps(this, { scaleFactor: rawScale, mode })
  }

  extraRepr () {
    const sf = Array.isArray(this.scaleFactor) || this.scaleFactor instanceof Int32Array
      ? `[${Array.from(this.scaleFactor).join(', ')}]`
      : String(this.scaleFactor)
    return `scaleFactor=${sf}, mode=${this.mode}`
  }

  forward (x) {
    assertLiveTensor(x, 'Upsample.forward', 'input')
    if (x.ndim === 3) {
      if (typeof this.scaleFactor !== 'number' && this.scaleFactor.length !== 1) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          'Upsample() 3D [N, L, C] input requires an integer or 1-tuple scaleFactor'
        )
      }
      const scale = typeof this.scaleFactor === 'number' ? this.scaleFactor : this.scaleFactor[0]
      return repeat(x, scale, { axis: 1 })
    }
    if (x.ndim === 4) {
      const sf2d = typeof this.scaleFactor === 'number'
        ? this.scaleFactor
        : (this.scaleFactor.length === 1 ? [this.scaleFactor[0], this.scaleFactor[0]] : this.scaleFactor)
      return upsampleNearest2d(x, { scaleFactor: sf2d })
    }
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `Upsample() expects a 3D [N, L, C] or 4D [N, H, W, C] tensor, got [${x.shape.join(', ')}]`
    )
  }
}

function parsePool1dArgs (kernelSize, strideOrOptions, paddingArg, className) {
  const k = assertPositiveInt(kernelSize, className, 'kernelSize')
  let s = k
  let p = 0
  if (isPlainObject(strideOrOptions)) {
    if (strideOrOptions.stride !== undefined) {
      s = assertPositiveInt(strideOrOptions.stride, className, 'stride')
    }
    if (strideOrOptions.padding !== undefined) {
      p = assertNonNegativeInt(strideOrOptions.padding, className, 'padding')
    }
  } else {
    if (strideOrOptions !== undefined) {
      s = assertPositiveInt(strideOrOptions, className, 'stride')
    }
    if (paddingArg !== undefined) {
      p = assertNonNegativeInt(paddingArg, className, 'padding')
    }
  }
  return { kernelSize: k, stride: s, padding: p }
}

function parsePool2dArgs (kernelSize, strideOrOptions, paddingArg, className) {
  const k = normalizePair(kernelSize, className, 'kernelSize', 1)
  let s = k
  let p = [0, 0]
  if (isPlainObject(strideOrOptions)) {
    if (strideOrOptions.stride !== undefined) {
      s = normalizePair(strideOrOptions.stride, className, 'stride', 1)
    }
    if (strideOrOptions.padding !== undefined) {
      p = normalizePair(strideOrOptions.padding, className, 'padding', 0)
    }
  } else {
    if (strideOrOptions !== undefined) {
      s = normalizePair(strideOrOptions, className, 'stride', 1)
    }
    if (paddingArg !== undefined) {
      p = normalizePair(paddingArg, className, 'padding', 0)
    }
  }
  return { kernelSize: k, stride: s, padding: p }
}

function runPool1d (x, kernelSize, stride, padding, isMax, fnName) {
  assertLiveTensor(x, fnName, 'input')
  if (x.ndim !== 3 || !FLOAT_DTYPES.has(x.dtype)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() expects a 3D floating-point [N, L, C] tensor, got [${x.shape.join(', ')}] (${x.dtype})`
    )
  }
  const [n, l, c] = x.shape
  const lPad = l + 2 * padding
  if (lPad < kernelSize || n < 1 || c < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() padded length (${lPad}) must be >= kernelSize (${kernelSize})`
    )
  }
  const lOut = Math.floor((lPad - kernelSize) / stride) + 1
  const padVal = isMax ? -Infinity : 0

  return tidy(() => {
    const xPadded = padding > 0
      ? pad(x, [[0, 0], [padding, padding], [0, 0]], { mode: 'constant', value: padVal })
      : x

    if (stride === kernelSize && lPad === lOut * kernelSize) {
      const reshaped = reshape(xPadded, [n, lOut, kernelSize, c])
      return isMax ? max(reshaped, { axis: 2 }) : mean(reshaped, { axis: 2 })
    }

    const views = new Array(kernelSize)
    const span = (lOut - 1) * stride + 1
    for (let d = 0; d < kernelSize; d++) {
      views[d] = slice(xPadded, [0, d, 0], [n, d + span, c], [1, stride, 1])
    }
    const stacked = stack(views, { axis: 2 })
    return isMax ? max(stacked, { axis: 2 }) : mean(stacked, { axis: 2 })
  })
}

function runPool2d (x, kernelSize, stride, padding, isMax, fnName) {
  assertLiveTensor(x, fnName, 'input')
  if (x.ndim !== 4 || !FLOAT_DTYPES.has(x.dtype)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() expects a 4D floating-point [N, H, W, C] tensor, got [${x.shape.join(', ')}] (${x.dtype})`
    )
  }
  const [n, h, w, c] = x.shape
  const [kH, kW] = kernelSize
  const [sH, sW] = stride
  const [pH, pW] = padding
  const hPad = h + 2 * pH
  const wPad = w + 2 * pW

  if (hPad < kH || wPad < kW || n < 1 || c < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() padded spatial size [${hPad}, ${wPad}] must be >= kernelSize [${kH}, ${kW}]`
    )
  }

  const hOut = Math.floor((hPad - kH) / sH) + 1
  const wOut = Math.floor((wPad - kW) / sW) + 1
  const padVal = isMax ? -Infinity : 0

  return tidy(() => {
    const xPadded = (pH > 0 || pW > 0)
      ? pad(x, [[0, 0], [pH, pH], [pW, pW], [0, 0]], { mode: 'constant', value: padVal })
      : x

    if (sH === kH && sW === kW && hPad === hOut * kH && wPad === wOut * kW) {
      const reshaped = reshape(xPadded, [n, hOut, kH, wOut, kW, c])
      return isMax ? max(reshaped, { axis: [2, 4] }) : mean(reshaped, { axis: [2, 4] })
    }

    const views = new Array(kH * kW)
    const spanH = (hOut - 1) * sH + 1
    const spanW = (wOut - 1) * sW + 1
    let idx = 0
    for (let dh = 0; dh < kH; dh++) {
      for (let dw = 0; dw < kW; dw++) {
        views[idx++] = slice(
          xPadded,
          [0, dh, dw, 0],
          [n, dh + spanH, dw + spanW, c],
          [1, sH, sW, 1]
        )
      }
    }
    const stacked = stack(views, { axis: 3 })
    return isMax ? max(stacked, { axis: 3 }) : mean(stacked, { axis: 3 })
  })
}

export class MaxPool1d extends Module {
  constructor (kernelSize, stride, padding) {
    super()
    defineMetaProps(this, parsePool1dArgs(kernelSize, stride, padding, 'MaxPool1d'))
  }

  extraRepr () {
    return `kernelSize=${this.kernelSize}, stride=${this.stride}, padding=${this.padding}`
  }

  forward (x) {
    return runPool1d(x, this.kernelSize, this.stride, this.padding, true, 'MaxPool1d')
  }
}

export class AvgPool1d extends Module {
  constructor (kernelSize, stride, padding) {
    super()
    defineMetaProps(this, parsePool1dArgs(kernelSize, stride, padding, 'AvgPool1d'))
  }

  extraRepr () {
    return `kernelSize=${this.kernelSize}, stride=${this.stride}, padding=${this.padding}`
  }

  forward (x) {
    return runPool1d(x, this.kernelSize, this.stride, this.padding, false, 'AvgPool1d')
  }
}

export class MaxPool2d extends Module {
  constructor (kernelSize, stride, padding) {
    super()
    defineMetaProps(this, parsePool2dArgs(kernelSize, stride, padding, 'MaxPool2d'))
  }

  extraRepr () {
    return `kernelSize=[${this.kernelSize.join(', ')}], stride=[${this.stride.join(', ')}], padding=[${this.padding.join(', ')}]`
  }

  forward (x) {
    return runPool2d(x, this.kernelSize, this.stride, this.padding, true, 'MaxPool2d')
  }
}

export class AvgPool2d extends Module {
  constructor (kernelSize, stride, padding) {
    super()
    defineMetaProps(this, parsePool2dArgs(kernelSize, stride, padding, 'AvgPool2d'))
  }

  extraRepr () {
    return `kernelSize=[${this.kernelSize.join(', ')}], stride=[${this.stride.join(', ')}], padding=[${this.padding.join(', ')}]`
  }

  forward (x) {
    return runPool2d(x, this.kernelSize, this.stride, this.padding, false, 'AvgPool2d')
  }
}

// ============================================================================
// 5. POSITIONAL ENCODINGS, KV CACHES & MULTI-HEAD ATTENTION
// ============================================================================

export class RoPE extends Module {
  constructor (dims, options = {}) {
    super()
    if (typeof dims !== 'number' || !Number.isInteger(dims) || dims <= 0 || dims % 2 !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `RoPE() dims must be a positive even integer, received ${String(dims)}`
      )
    }
    const opts = ensurePlainOptions(options, 'RoPE')
    const traditional = opts.traditional === undefined
      ? false
      : assertBoolean(opts.traditional, 'RoPE', 'traditional')
    const base = opts.base === undefined ? 10000 : assertPositiveFinite(opts.base, 'RoPE', 'base')
    const scale = opts.scale === undefined ? 1.0 : assertPositiveFinite(opts.scale, 'RoPE', 'scale')

    defineMetaProps(this, { dims, traditional, base, scale })
  }

  extraRepr () {
    return `dims=${this.dims}, traditional=${this.traditional}, base=${this.base}, scale=${this.scale}`
  }

  forward (x, offsetOrOptions = 0) {
    const offset = isPlainObject(offsetOrOptions)
      ? (offsetOrOptions.offset ?? 0)
      : offsetOrOptions
    return fastRope(x, this.dims, {
      traditional: this.traditional,
      base: this.base,
      scale: this.scale,
      offset
    })
  }
}

export class SinusoidalPositionalEncoding extends Module {
  constructor (dims, options = {}) {
    super()
    if (typeof dims !== 'number' || !Number.isInteger(dims) || dims <= 0 || dims % 2 !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `SinusoidalPositionalEncoding() dims must be a positive even integer, received ${String(dims)}`
      )
    }
    const opts = ensurePlainOptions(options, 'SinusoidalPositionalEncoding')
    const minFreq = opts.minFreq === undefined
      ? 0.0001
      : assertPositiveFinite(opts.minFreq, 'SinusoidalPositionalEncoding', 'minFreq')
    const maxFreq = opts.maxFreq === undefined
      ? 1.0
      : assertPositiveFinite(opts.maxFreq, 'SinusoidalPositionalEncoding', 'maxFreq')
    const scale = opts.scale === undefined || opts.scale === null
      ? Math.sqrt(2 / dims)
      : assertFiniteNumber(opts.scale, 'SinusoidalPositionalEncoding', 'scale')
    const cosFirst = opts.cosFirst === undefined
      ? false
      : assertBoolean(opts.cosFirst, 'SinusoidalPositionalEncoding', 'cosFirst')
    const fullTurns = opts.fullTurns === undefined
      ? false
      : assertBoolean(opts.fullTurns, 'SinusoidalPositionalEncoding', 'fullTurns')

    const halfDims = dims / 2
    const sigmasData = new Float32Array(halfDims)
    const minLog = Math.log(minFreq)
    const maxLog = Math.log(maxFreq)
    const turnMul = fullTurns ? 2 * Math.PI : 1.0
    for (let i = 0; i < halfDims; i++) {
      const oneZero = halfDims === 1 ? 1.0 : 1.0 - i / (halfDims - 1)
      sigmasData[i] = Math.exp(oneZero * (maxLog - minLog) + minLog) * turnMul
    }

    defineMetaProps(this, {
      dims,
      minFreq,
      maxFreq,
      scale,
      cosFirst,
      fullTurns,
      _sigmasData: sigmasData
    })
  }

  extraRepr () {
    return `dims=${this.dims}, minFreq=${this.minFreq}, maxFreq=${this.maxFreq}, cosFirst=${this.cosFirst}, fullTurns=${this.fullTurns}`
  }

  forward (x) {
    assertLiveTensor(x, 'SinusoidalPositionalEncoding.forward', 'positions')
    return tidy(() => {
      const sigmas = array(this._sigmasData)
      const pos = FLOAT_DTYPES.has(x.dtype) ? x : x.astype('float32')
      const angles = mul(expandDims(pos, -1), sigmas)
      const cosY = cos(angles)
      const sinY = sin(angles)
      const emb = this.cosFirst
        ? concat([cosY, sinY], { axis: -1 })
        : concat([sinY, cosY], { axis: -1 })
      return this.scale === 1 ? emb : mul(emb, this.scale)
    })
  }
}

function validateKvPair (keys, values, existingKeys, existingValues, fnName) {
  assertLiveTensor(keys, fnName, 'keys')
  assertLiveTensor(values, fnName, 'values')
  if (keys.ndim !== 4 || values.ndim !== 4) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() expects 4D [B, H_kv, L, D] keys and values tensors, got [${keys.shape.join(', ')}] and [${values.shape.join(', ')}]`
    )
  }
  if (
    keys.shape[0] !== values.shape[0] ||
    keys.shape[1] !== values.shape[1] ||
    keys.shape[2] !== values.shape[2]
  ) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() keys [${keys.shape.join(', ')}] and values [${values.shape.join(', ')}] must match on [B, H_kv, L]`
    )
  }
  if (existingKeys !== null) {
    if (
      keys.shape[0] !== existingKeys.shape[0] ||
      keys.shape[1] !== existingKeys.shape[1] ||
      keys.shape[3] !== existingKeys.shape[3] ||
      values.shape[3] !== existingValues.shape[3]
    ) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `${fnName}() incoming KV dimensions do not match cached KV dimensions`
      )
    }
  }
}

export class KVCache {
  constructor (options = {}) {
    const opts = ensurePlainOptions(options, 'KVCache')
    this.step = opts.step === undefined ? 256 : assertPositiveInt(opts.step, 'KVCache', 'step')
    this.keys = null
    this.values = null
    this.offset = 0
  }

  updateAndFetch (keys, values) {
    validateKvPair(keys, values, this.keys, this.values, 'KVCache.updateAndFetch')
    const prevKeys = this.keys
    const prevValues = this.values
    const numSteps = keys.shape[2]

    const [nextKeys, nextValues] = tidy(() => {
      const nk = prevKeys === null
        ? add(keys, 0)
        : concat([prevKeys, keys], { axis: 2 })
      const nv = prevValues === null
        ? add(values, 0)
        : concat([prevValues, values], { axis: 2 })
      return [keep(nk), keep(nv)]
    })

    if (prevKeys !== null && prevKeys.available) prevKeys.dispose()
    if (prevValues !== null && prevValues.available) prevValues.dispose()

    this.keys = nextKeys
    this.values = nextValues
    this.offset += numSteps
    return [this.keys, this.values]
  }

  reset () {
    this.dispose()
    this.offset = 0
    return this
  }

  dispose () {
    const seen = new Set()
    if (this.keys !== null) seen.add(this.keys)
    if (this.values !== null) seen.add(this.values)
    this.keys = null
    this.values = null
    let freed = 0
    for (const arr of seen) {
      if (arr.available && arr.dispose()) freed++
    }
    return freed > 0
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}

export class RotatingKVCache {
  constructor (options = {}) {
    const opts = ensurePlainOptions(options, 'RotatingKVCache')
    this.maxSize = assertPositiveInt(opts.maxSize, 'RotatingKVCache', 'maxSize')
    this.keep = opts.keep === undefined
      ? 0
      : assertNonNegativeInt(opts.keep, 'RotatingKVCache', 'keep')
    if (this.keep > this.maxSize) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `RotatingKVCache() keep (${this.keep}) must not exceed maxSize (${this.maxSize})`
      )
    }
    this.keys = null
    this.values = null
    this.offset = 0
  }

  get size () {
    return this.keys === null ? 0 : this.keys.shape[2]
  }

  _trimBuffer (fullBuf) {
    const [b, h, totalLen, d] = fullBuf.shape
    if (totalLen <= this.maxSize) {
      return add(fullBuf, 0)
    }
    if (this.keep === 0) {
      return slice(fullBuf, [0, 0, totalLen - this.maxSize, 0], [b, h, totalLen, d])
    }
    if (this.keep === this.maxSize) {
      return slice(fullBuf, [0, 0, 0, 0], [b, h, this.maxSize, d])
    }
    const tailLen = this.maxSize - this.keep
    const sinkPart = slice(fullBuf, [0, 0, 0, 0], [b, h, this.keep, d])
    const tailPart = slice(fullBuf, [0, 0, totalLen - tailLen, 0], [b, h, totalLen, d])
    return concat([sinkPart, tailPart], { axis: 2 })
  }

  updateAndFetch (keys, values) {
    validateKvPair(keys, values, this.keys, this.values, 'RotatingKVCache.updateAndFetch')
    const prevKeys = this.keys
    const prevValues = this.values
    const numSteps = keys.shape[2]

    const [nextKeys, nextValues] = tidy(() => {
      const fullK = prevKeys === null ? keys : concat([prevKeys, keys], { axis: 2 })
      const fullV = prevValues === null ? values : concat([prevValues, values], { axis: 2 })
      const nk = this._trimBuffer(fullK)
      const nv = this._trimBuffer(fullV)
      return [keep(nk), keep(nv)]
    })

    if (prevKeys !== null && prevKeys.available) prevKeys.dispose()
    if (prevValues !== null && prevValues.available) prevValues.dispose()

    this.keys = nextKeys
    this.values = nextValues
    this.offset += numSteps
    return [this.keys, this.values]
  }

  reset () {
    this.dispose()
    this.offset = 0
    return this
  }

  dispose () {
    const seen = new Set()
    if (this.keys !== null) seen.add(this.keys)
    if (this.values !== null) seen.add(this.values)
    this.keys = null
    this.values = null
    let freed = 0
    for (const arr of seen) {
      if (arr.available && arr.dispose()) freed++
    }
    return freed > 0
  }

  [Symbol.dispose] () {
    this.dispose()
  }
}

export class MultiHeadAttention extends Module {
  constructor (dims, numHeads, options = {}) {
    super()
    assertPositiveInt(dims, 'MultiHeadAttention', 'dims')
    assertPositiveInt(numHeads, 'MultiHeadAttention', 'numHeads')
    const opts = ensurePlainOptions(options, 'MultiHeadAttention')
    const numKvHeads = opts.numKvHeads === undefined
      ? numHeads
      : assertPositiveInt(opts.numKvHeads, 'MultiHeadAttention', 'numKvHeads')
    if (numHeads % numKvHeads !== 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `MultiHeadAttention() numHeads (${numHeads}) must be a multiple of numKvHeads (${numKvHeads})`
      )
    }

    let headDim
    if (opts.headDim === undefined) {
      if (dims % numHeads !== 0) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `MultiHeadAttention() dims (${dims}) must be divisible by numHeads (${numHeads}) when headDim is omitted`
        )
      }
      headDim = dims / numHeads
    } else {
      headDim = assertPositiveInt(opts.headDim, 'MultiHeadAttention', 'headDim')
    }

    const bias = opts.bias === undefined
      ? false
      : assertBoolean(opts.bias, 'MultiHeadAttention', 'bias')
    const dtype = opts.dtype === undefined
      ? 'float32'
      : assertFloatDType(opts.dtype, 'MultiHeadAttention')
    const scale = opts.scale === undefined
      ? 1 / Math.sqrt(headDim)
      : assertFiniteNumber(opts.scale, 'MultiHeadAttention', 'scale')

    const rawQkNorm = opts.qkNorm === undefined ? false : opts.qkNorm
    if (rawQkNorm !== true && rawQkNorm !== false && !isPlainObject(rawQkNorm)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'MultiHeadAttention() qkNorm must be a boolean or { eps } options object'
      )
    }

    const rawRope = opts.rope === undefined ? null : opts.rope
    let ropeModule = null
    if (rawRope instanceof RoPE) {
      ropeModule = rawRope
    } else if (rawRope === true) {
      ropeModule = new RoPE(headDim)
    } else if (isPlainObject(rawRope)) {
      ropeModule = new RoPE(rawRope.dims ?? headDim, rawRope)
    } else if (rawRope !== null && rawRope !== false) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'MultiHeadAttention() rope must be a RoPE instance, boolean, options object, or null'
      )
    }

    this.qProj = new Linear(dims, numHeads * headDim, { bias, dtype })
    this.kProj = new Linear(dims, numKvHeads * headDim, { bias, dtype })
    this.vProj = new Linear(dims, numKvHeads * headDim, { bias, dtype })
    this.outProj = new Linear(numHeads * headDim, dims, { bias, dtype })

    if (rawQkNorm === true) {
      this.qNorm = new RMSNorm(headDim, { dtype })
      this.kNorm = new RMSNorm(headDim, { dtype })
    } else if (isPlainObject(rawQkNorm)) {
      this.qNorm = new RMSNorm(headDim, { ...rawQkNorm, dtype })
      this.kNorm = new RMSNorm(headDim, { ...rawQkNorm, dtype })
    }
    if (ropeModule !== null) {
      this.rope = ropeModule
    }

    defineMetaProps(this, {
      dims,
      numHeads,
      numKvHeads,
      headDim,
      scale,
      hasBias: bias,
      hasQkNorm: Boolean(rawQkNorm)
    })
  }

  extraRepr () {
    return `dims=${this.dims}, numHeads=${this.numHeads}, numKvHeads=${this.numKvHeads}, headDim=${this.headDim}, bias=${this.hasBias}, qkNorm=${this.hasQkNorm}`
  }

  forward (queries, keysOrOptions, valuesOrOptions, maybeOptions) {
    assertLiveTensor(queries, 'MultiHeadAttention.forward', 'queries')

    const qIn = queries
    let kIn = queries
    let vIn = queries
    let rawOpts = keysOrOptions

    if (isMLXArray(keysOrOptions) && arguments.length >= 3) {
      kIn = keysOrOptions
      if (isMLXArray(valuesOrOptions)) {
        vIn = valuesOrOptions
        rawOpts = maybeOptions
      } else {
        vIn = keysOrOptions
        rawOpts = valuesOrOptions
      }
    }

    let mask = null
    let cache = null
    let explicitOffset
    if (rawOpts === 'causal' || isMLXArray(rawOpts)) {
      mask = rawOpts
    } else if (rawOpts !== undefined && rawOpts !== null) {
      const opts = ensurePlainOptions(rawOpts, 'MultiHeadAttention.forward')
      mask = opts.mask === undefined ? null : opts.mask
      cache = opts.cache === undefined ? null : opts.cache
      explicitOffset = opts.offset
    }

    if (qIn.ndim !== 3 || kIn.ndim !== 3 || vIn.ndim !== 3) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `MultiHeadAttention() requires 3D [Batch, SeqLen, Dims] inputs, got [${qIn.shape.join(', ')}]`
      )
    }

    const batch = qIn.shape[0]
    const qLen = qIn.shape[1]
    const kvLen = kIn.shape[1]

    return tidy(() => {
      let q = transpose(reshape(this.qProj(qIn), [batch, qLen, this.numHeads, this.headDim]), [0, 2, 1, 3])
      let k = transpose(reshape(this.kProj(kIn), [batch, kvLen, this.numKvHeads, this.headDim]), [0, 2, 1, 3])
      let v = transpose(reshape(this.vProj(vIn), [batch, kvLen, this.numKvHeads, this.headDim]), [0, 2, 1, 3])

      if (this.qNorm !== undefined) {
        q = this.qNorm(q)
        k = this.kNorm(k)
      }

      if (this.rope !== undefined) {
        const ropeOffset = explicitOffset !== undefined ? explicitOffset : (cache !== null ? cache.offset : 0)
        q = this.rope(q, ropeOffset)
        k = this.rope(k, ropeOffset)
      }

      if (cache !== null) {
        const updated = cache.updateAndFetch(k, v)
        k = updated[0]
        v = updated[1]
      }

      const sdpaOptions = { scale: this.scale }
      if (mask === 'causal') {
        sdpaOptions.maskMode = 'causal'
      } else if (mask !== null) {
        sdpaOptions.mask = mask
      }

      const attn = fastScaledDotProductAttention(q, k, v, sdpaOptions)
      const merged = reshape(
        contiguous(transpose(attn, [0, 2, 1, 3])),
        [batch, qLen, this.numHeads * this.headDim]
      )
      return this.outProj(merged)
    })
  }
}

// ============================================================================
// 6. ACTIVATIONS, FFN BLOCKS & DROPOUT
// ============================================================================

export function leakyRelu (x, negativeSlopeOrOptions = 0.01) {
  assertLiveTensor(x, 'leakyRelu', 'input')
  const negativeSlope = isPlainObject(negativeSlopeOrOptions)
    ? (negativeSlopeOrOptions.negativeSlope ?? 0.01)
    : negativeSlopeOrOptions
  assertFiniteNumber(negativeSlope, 'leakyRelu', 'negativeSlope')
  return tidy(() => where(greater(x, 0), x, mul(x, negativeSlope)))
}

export function elu (x, alphaOrOptions = 1.0) {
  assertLiveTensor(x, 'elu', 'input')
  const alpha = isPlainObject(alphaOrOptions)
    ? (alphaOrOptions.alpha ?? 1.0)
    : alphaOrOptions
  assertFiniteNumber(alpha, 'elu', 'alpha')
  return tidy(() => where(greater(x, 0), x, mul(alpha, expm1(minimum(x, 0)))))
}

export function mish (x) {
  assertLiveTensor(x, 'mish', 'input')
  return tidy(() => {
    const softplus = add(maximum(x, 0), log1p(exp(neg(abs(x)))))
    return mul(x, tanh(softplus))
  })
}

export function glu (x, axisOrOptions = -1) {
  assertLiveTensor(x, 'glu', 'input')
  const axis = isPlainObject(axisOrOptions)
    ? (axisOrOptions.axis ?? -1)
    : axisOrOptions
  if (typeof axis !== 'number' || !Number.isInteger(axis)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `glu() axis must be an integer, received ${String(axis)}`)
  }
  return tidy(() => {
    const [a, b] = split(x, 2, { axis })
    return mul(a, sigmoid(b))
  })
}

export function swiglu (xOrGate, upOrAxis = -1) {
  assertLiveTensor(xOrGate, 'swiglu', 'input')
  if (isMLXArray(upOrAxis)) {
    upOrAxis.assertAvailable()
    return tidy(() => mul(silu(xOrGate), upOrAxis))
  }
  const axis = isPlainObject(upOrAxis)
    ? (upOrAxis.axis ?? -1)
    : upOrAxis
  if (typeof axis !== 'number' || !Number.isInteger(axis)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `swiglu() axis must be an integer, received ${String(axis)}`)
  }
  return tidy(() => {
    const [gate, up] = split(xOrGate, 2, { axis })
    return mul(silu(gate), up)
  })
}

export class ReLU extends Module {
  forward (x) {
    return relu(x)
  }
}

export class SiLU extends Module {
  forward (x) {
    return silu(x)
  }
}

export class GELU extends Module {
  constructor (options = {}) {
    super()
    let approximate = 'none'
    if (typeof options === 'string' || typeof options === 'boolean') {
      approximate = options === true ? 'tanh' : (options === false ? 'none' : options)
    } else {
      const opts = ensurePlainOptions(options, 'GELU')
      if (opts.approximate !== undefined) {
        approximate = opts.approximate === true ? 'tanh' : (opts.approximate === false ? 'none' : opts.approximate)
      }
    }
    if (approximate !== 'none' && approximate !== 'tanh') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `GELU() approximate must be "none" or "tanh", received "${String(approximate)}"`
      )
    }
    defineMetaProps(this, { approximate })
  }

  extraRepr () {
    return `approximate=${this.approximate}`
  }

  forward (x) {
    return gelu(x, { approximate: this.approximate })
  }
}

export class LeakyReLU extends Module {
  constructor (negativeSlopeOrOptions = 0.01) {
    super()
    const raw = isPlainObject(negativeSlopeOrOptions)
      ? (negativeSlopeOrOptions.negativeSlope ?? 0.01)
      : negativeSlopeOrOptions
    const negativeSlope = assertFiniteNumber(raw, 'LeakyReLU', 'negativeSlope')
    defineMetaProps(this, { negativeSlope })
  }

  extraRepr () {
    return `negativeSlope=${this.negativeSlope}`
  }

  forward (x) {
    return leakyRelu(x, this.negativeSlope)
  }
}

export class ELU extends Module {
  constructor (alphaOrOptions = 1.0) {
    super()
    const raw = isPlainObject(alphaOrOptions)
      ? (alphaOrOptions.alpha ?? 1.0)
      : alphaOrOptions
    const alpha = assertFiniteNumber(raw, 'ELU', 'alpha')
    defineMetaProps(this, { alpha })
  }

  extraRepr () {
    return `alpha=${this.alpha}`
  }

  forward (x) {
    return elu(x, this.alpha)
  }
}

export class Mish extends Module {
  forward (x) {
    return mish(x)
  }
}

export class Sigmoid extends Module {
  forward (x) {
    return sigmoid(x)
  }
}

export class Tanh extends Module {
  forward (x) {
    return tanh(x)
  }
}

export class GLU extends Module {
  constructor (axisOrOptions = -1) {
    super()
    const axis = isPlainObject(axisOrOptions)
      ? (axisOrOptions.axis ?? -1)
      : axisOrOptions
    if (typeof axis !== 'number' || !Number.isInteger(axis)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `GLU() axis must be an integer, received ${String(axis)}`)
    }
    defineMetaProps(this, { axis })
  }

  extraRepr () {
    return `axis=${this.axis}`
  }

  forward (x) {
    return glu(x, this.axis)
  }
}

export class SwiGLU extends Module {
  constructor (dims, hiddenDims, options = {}) {
    super()
    assertPositiveInt(dims, 'SwiGLU', 'dims')
    assertPositiveInt(hiddenDims, 'SwiGLU', 'hiddenDims')
    const opts = ensurePlainOptions(options, 'SwiGLU')
    const bias = opts.bias === undefined ? false : assertBoolean(opts.bias, 'SwiGLU', 'bias')
    const dtype = opts.dtype === undefined ? 'float32' : assertFloatDType(opts.dtype, 'SwiGLU')

    this.gateProj = new Linear(dims, hiddenDims, { bias, dtype })
    this.upProj = new Linear(dims, hiddenDims, { bias, dtype })
    this.downProj = new Linear(hiddenDims, dims, { bias, dtype })

    defineMetaProps(this, { dims, hiddenDims, hasBias: bias })
  }

  extraRepr () {
    return `dims=${this.dims}, hiddenDims=${this.hiddenDims}, bias=${this.hasBias}`
  }

  forward (x) {
    assertLiveTensor(x, 'SwiGLU.forward', 'input')
    return tidy(() => this.downProj(mul(silu(this.gateProj(x)), this.upProj(x))))
  }
}

export class Dropout extends Module {
  constructor (pOrOptions = 0.5) {
    super()
    const raw = isPlainObject(pOrOptions)
      ? (pOrOptions.p ?? 0.5)
      : pOrOptions
    if (typeof raw !== 'number' || !Number.isFinite(raw) || raw < 0 || raw >= 1) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `Dropout() probability p must satisfy 0 <= p < 1, received ${String(raw)}`
      )
    }
    defineMetaProps(this, { p: raw })
  }

  extraRepr () {
    return `p=${this.p}`
  }

  forward (x, options = {}) {
    assertLiveTensor(x, 'Dropout.forward', 'input')
    const opts = ensurePlainOptions(options, 'Dropout.forward')
    if (!this.training || this.p === 0) {
      return x
    }
    const keepProb = 1 - this.p
    const invKeep = 1 / keepProb
    return tidy(() => {
      const mask = randomBernoulli(keepProb, { shape: x.shape, key: opts.key ?? null })
      return mul(where(mask, x, 0), invKeep)
    })
  }
}

// Re-export initializers from layers subpath as well for ergonomic imports
export * from './init.js'
