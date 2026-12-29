import {
  ERR_CODES,
  MLXError,
  equal,
  eye,
  full,
  isMLXArray,
  mul,
  ones as coreOnes,
  reshape,
  sign,
  sum,
  tidy,
  transpose,
  where,
  zeros as coreZeros
} from 'mlx-core'
import { linalgQr } from 'mlx-core/linalg'
import { randomKey, randomNormal, randomUniform } from 'mlx-core/random'
import {
  FLOAT_DTYPES,
  assertFiniteNumber,
  assertFloatDType,
  assertPositiveFinite,
  ensurePlainOptions
} from './_internal.js'

function isShapeInput (arg) {
  return isMLXArray(arg) || Array.isArray(arg) || arg instanceof Int32Array
}

function resolveTargetShapeAndDtype (shapeOrTemplate, optionsDtype) {
  if (isMLXArray(shapeOrTemplate)) {
    shapeOrTemplate.assertAvailable()
    const dt = optionsDtype === undefined
      ? (FLOAT_DTYPES.has(shapeOrTemplate.dtype) ? shapeOrTemplate.dtype : 'float32')
      : assertFloatDType(optionsDtype, 'init')
    return { shape: shapeOrTemplate.shape, dtype: dt }
  }

  if (Array.isArray(shapeOrTemplate) || shapeOrTemplate instanceof Int32Array) {
    const shape = Array.from(shapeOrTemplate)
    for (let i = 0; i < shape.length; i++) {
      if (typeof shape[i] !== 'number' || !Number.isInteger(shape[i]) || shape[i] < 0) {
        throw new MLXError(
          ERR_CODES.INVALID_ARG,
          `init() shape[${i}] must be a non-negative integer, received ${String(shape[i])}`
        )
      }
    }
    const dt = optionsDtype === undefined ? 'float32' : assertFloatDType(optionsDtype, 'init')
    return { shape, dtype: dt }
  }

  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    'Initializer target must be a shape array (number[] | Int32Array) or template MLXArray'
  )
}

function withResolvedKey (opts, fn) {
  if (opts.key !== undefined && opts.key !== null && opts.seed !== undefined && opts.seed !== null) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'Initializer accepts either key or seed, not both'
    )
  }
  if (opts.seed !== undefined && opts.seed !== null) {
    const k = randomKey(opts.seed)
    try {
      return fn(k)
    } finally {
      k.dispose()
    }
  }
  return fn(opts.key ?? null)
}

function computeFanInAndFanOut (shape, fnName) {
  if (shape.length < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() requires at least a 2D shape to compute fanIn and fanOut, got [${shape.join(', ')}]`
    )
  }
  let receptive = 1
  for (let i = 1; i < shape.length - 1; i++) {
    receptive *= shape[i]
  }
  const fanOut = shape[0] * receptive
  const fanIn = shape[shape.length - 1] * receptive
  if (fanIn <= 0 || fanOut <= 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() requires positive fanIn and fanOut dimensions, got [${shape.join(', ')}]`
    )
  }
  return { fanIn, fanOut }
}

export function constant (shapeOrValue, valueOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrValue)) {
    assertFiniteNumber(valueOrOptions, 'init.constant', 'value')
    const opts = ensurePlainOptions(maybeOptions, 'init.constant')
    const { shape, dtype } = resolveTargetShapeAndDtype(shapeOrValue, opts.dtype)
    return full(shape, valueOrOptions, { dtype })
  }

  assertFiniteNumber(shapeOrValue, 'init.constant', 'value')
  const opts = typeof valueOrOptions === 'string'
    ? { dtype: valueOrOptions }
    : ensurePlainOptions(valueOrOptions, 'init.constant')
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.constant')

  return target => {
    const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
    return full(shape, shapeOrValue, { dtype })
  }
}

export function zeros (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    const opts = ensurePlainOptions(maybeOptions, 'init.zeros')
    const { shape, dtype } = resolveTargetShapeAndDtype(shapeOrOptions, opts.dtype)
    return coreZeros(shape, { dtype })
  }

  const opts = typeof shapeOrOptions === 'string'
    ? { dtype: shapeOrOptions }
    : ensurePlainOptions(shapeOrOptions, 'init.zeros')
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.zeros')

  return target => {
    const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
    return coreZeros(shape, { dtype })
  }
}

export function ones (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    const opts = ensurePlainOptions(maybeOptions, 'init.ones')
    const { shape, dtype } = resolveTargetShapeAndDtype(shapeOrOptions, opts.dtype)
    return coreOnes(shape, { dtype })
  }

  const opts = typeof shapeOrOptions === 'string'
    ? { dtype: shapeOrOptions }
    : ensurePlainOptions(shapeOrOptions, 'init.ones')
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.ones')

  return target => {
    const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
    return coreOnes(shape, { dtype })
  }
}

export function uniform (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    const opts = ensurePlainOptions(maybeOptions, 'init.uniform')
    const low = opts.low === undefined ? 0.0 : assertFiniteNumber(opts.low, 'init.uniform', 'low')
    const high = opts.high === undefined ? 1.0 : assertFiniteNumber(opts.high, 'init.uniform', 'high')
    const { shape, dtype } = resolveTargetShapeAndDtype(shapeOrOptions, opts.dtype)
    return withResolvedKey(opts, key => randomUniform(shape, { low, high, dtype, key }))
  }

  const opts = ensurePlainOptions(shapeOrOptions, 'init.uniform')
  const low = opts.low === undefined ? 0.0 : assertFiniteNumber(opts.low, 'init.uniform', 'low')
  const high = opts.high === undefined ? 1.0 : assertFiniteNumber(opts.high, 'init.uniform', 'high')
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.uniform')

  return (target, callOptions) => {
    const callOpts = ensurePlainOptions(callOptions, 'init.uniform')
    const { shape, dtype } = resolveTargetShapeAndDtype(target, callOpts.dtype ?? opts.dtype)
    const merged = { key: callOpts.key ?? opts.key, seed: callOpts.seed ?? opts.seed }
    return withResolvedKey(merged, key => randomUniform(shape, { low, high, dtype, key }))
  }
}

export function normal (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    const opts = ensurePlainOptions(maybeOptions, 'init.normal')
    const meanVal = opts.mean !== undefined
      ? assertFiniteNumber(opts.mean, 'init.normal', 'mean')
      : (opts.loc === undefined ? 0.0 : assertFiniteNumber(opts.loc, 'init.normal', 'loc'))
    const stdVal = opts.std !== undefined
      ? assertPositiveFinite(opts.std, 'init.normal', 'std')
      : (opts.scale === undefined ? 1.0 : assertPositiveFinite(opts.scale, 'init.normal', 'scale'))
    const { shape, dtype } = resolveTargetShapeAndDtype(shapeOrOptions, opts.dtype)
    return withResolvedKey(opts, key => randomNormal(shape, { loc: meanVal, scale: stdVal, dtype, key }))
  }

  const opts = ensurePlainOptions(shapeOrOptions, 'init.normal')
  const meanVal = opts.mean !== undefined
    ? assertFiniteNumber(opts.mean, 'init.normal', 'mean')
    : (opts.loc === undefined ? 0.0 : assertFiniteNumber(opts.loc, 'init.normal', 'loc'))
  const stdVal = opts.std !== undefined
    ? assertPositiveFinite(opts.std, 'init.normal', 'std')
    : (opts.scale === undefined ? 1.0 : assertPositiveFinite(opts.scale, 'init.normal', 'scale'))
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.normal')

  return (target, callOptions) => {
    const callOpts = ensurePlainOptions(callOptions, 'init.normal')
    const { shape, dtype } = resolveTargetShapeAndDtype(target, callOpts.dtype ?? opts.dtype)
    const merged = { key: callOpts.key ?? opts.key, seed: callOpts.seed ?? opts.seed }
    return withResolvedKey(merged, key => randomNormal(shape, { loc: meanVal, scale: stdVal, dtype, key }))
  }
}

function sampleGlorotUniform (target, opts) {
  const gain = opts.gain === undefined ? 1.0 : assertPositiveFinite(opts.gain, 'init.glorotUniform', 'gain')
  const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
  const { fanIn, fanOut } = computeFanInAndFanOut(shape, 'init.glorotUniform')
  const limit = gain * Math.sqrt(6.0 / (fanIn + fanOut))
  return withResolvedKey(opts, key => randomUniform(shape, { low: -limit, high: limit, dtype, key }))
}

export function glorotUniform (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    return sampleGlorotUniform(shapeOrOptions, ensurePlainOptions(maybeOptions, 'init.glorotUniform'))
  }
  const opts = ensurePlainOptions(shapeOrOptions, 'init.glorotUniform')
  if (opts.gain !== undefined) assertPositiveFinite(opts.gain, 'init.glorotUniform', 'gain')
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.glorotUniform')
  return (target, callOptions) => {
    const callOpts = ensurePlainOptions(callOptions, 'init.glorotUniform')
    return sampleGlorotUniform(target, { ...opts, ...callOpts })
  }
}

export const xavierUniform = glorotUniform

function sampleGlorotNormal (target, opts) {
  const gain = opts.gain === undefined ? 1.0 : assertPositiveFinite(opts.gain, 'init.glorotNormal', 'gain')
  const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
  const { fanIn, fanOut } = computeFanInAndFanOut(shape, 'init.glorotNormal')
  const std = gain * Math.sqrt(2.0 / (fanIn + fanOut))
  return withResolvedKey(opts, key => randomNormal(shape, { loc: 0.0, scale: std, dtype, key }))
}

export function glorotNormal (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    return sampleGlorotNormal(shapeOrOptions, ensurePlainOptions(maybeOptions, 'init.glorotNormal'))
  }
  const opts = ensurePlainOptions(shapeOrOptions, 'init.glorotNormal')
  if (opts.gain !== undefined) assertPositiveFinite(opts.gain, 'init.glorotNormal', 'gain')
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.glorotNormal')
  return (target, callOptions) => {
    const callOpts = ensurePlainOptions(callOptions, 'init.glorotNormal')
    return sampleGlorotNormal(target, { ...opts, ...callOpts })
  }
}

export const xavierNormal = glorotNormal

function resolveHeFan (shape, mode, fnName) {
  if (mode !== 'fan_in' && mode !== 'fan_out') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() mode must be "fan_in" or "fan_out", received "${String(mode)}"`
    )
  }
  const { fanIn, fanOut } = computeFanInAndFanOut(shape, fnName)
  return mode === 'fan_out' ? fanOut : fanIn
}

function sampleHeUniform (target, opts) {
  const gain = opts.gain === undefined ? 1.0 : assertPositiveFinite(opts.gain, 'init.heUniform', 'gain')
  const mode = opts.mode === undefined ? 'fan_in' : opts.mode
  const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
  const fan = resolveHeFan(shape, mode, 'init.heUniform')
  const limit = gain * Math.sqrt(3.0 / fan)
  return withResolvedKey(opts, key => randomUniform(shape, { low: -limit, high: limit, dtype, key }))
}

export function heUniform (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    return sampleHeUniform(shapeOrOptions, ensurePlainOptions(maybeOptions, 'init.heUniform'))
  }
  const opts = ensurePlainOptions(shapeOrOptions, 'init.heUniform')
  if (opts.gain !== undefined) assertPositiveFinite(opts.gain, 'init.heUniform', 'gain')
  if (opts.mode !== undefined && opts.mode !== 'fan_in' && opts.mode !== 'fan_out') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `init.heUniform() mode must be "fan_in" or "fan_out", received "${String(opts.mode)}"`
    )
  }
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.heUniform')
  return (target, callOptions) => {
    const callOpts = ensurePlainOptions(callOptions, 'init.heUniform')
    return sampleHeUniform(target, { ...opts, ...callOpts })
  }
}

function sampleHeNormal (target, opts) {
  const gain = opts.gain === undefined ? 1.0 : assertPositiveFinite(opts.gain, 'init.heNormal', 'gain')
  const mode = opts.mode === undefined ? 'fan_in' : opts.mode
  const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
  const fan = resolveHeFan(shape, mode, 'init.heNormal')
  const std = gain / Math.sqrt(fan)
  return withResolvedKey(opts, key => randomNormal(shape, { loc: 0.0, scale: std, dtype, key }))
}

export function heNormal (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    return sampleHeNormal(shapeOrOptions, ensurePlainOptions(maybeOptions, 'init.heNormal'))
  }
  const opts = ensurePlainOptions(shapeOrOptions, 'init.heNormal')
  if (opts.gain !== undefined) assertPositiveFinite(opts.gain, 'init.heNormal', 'gain')
  if (opts.mode !== undefined && opts.mode !== 'fan_in' && opts.mode !== 'fan_out') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `init.heNormal() mode must be "fan_in" or "fan_out", received "${String(opts.mode)}"`
    )
  }
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.heNormal')
  return (target, callOptions) => {
    const callOpts = ensurePlainOptions(callOptions, 'init.heNormal')
    return sampleHeNormal(target, { ...opts, ...callOpts })
  }
}

function sampleOrthogonal (target, opts) {
  const gain = opts.gain === undefined ? 1.0 : assertFiniteNumber(opts.gain, 'init.orthogonal', 'gain')
  const { shape, dtype } = resolveTargetShapeAndDtype(target, opts.dtype)
  if (shape.length < 2) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `init.orthogonal() requires at least a 2D shape, got [${shape.join(', ')}]`
    )
  }
  const rows = shape[0]
  let cols = 1
  for (let i = 1; i < shape.length; i++) {
    cols *= shape[i]
  }
  if (rows <= 0 || cols <= 0) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `init.orthogonal() dimensions must be positive, got [${shape.join(', ')}]`
    )
  }

  return withResolvedKey(opts, key =>
    tidy(() => {
      const qrShape = rows < cols ? [cols, rows] : [rows, cols]
      const raw = randomNormal(qrShape, { loc: 0.0, scale: 1.0, dtype: 'float32', key })
      const { q, r } = linalgQr(raw)
      const kDim = r.shape[0]
      const diagMask = eye(kDim, r.shape[1], 0, { dtype: 'float32' })
      const diag = sum(mul(r, diagMask), { axis: 0 })
      const rawSign = sign(diag)
      const ph = where(equal(rawSign, 0), 1.0, rawSign)
      let orth = mul(q, ph)
      if (rows < cols) {
        orth = transpose(orth)
      }
      if (gain !== 1.0) {
        orth = mul(orth, gain)
      }
      if (shape.length > 2) {
        orth = reshape(orth, shape)
      }
      return dtype === 'float32' ? orth : orth.astype(dtype)
    })
  )
}

export function orthogonal (shapeOrOptions, maybeOptions) {
  if (isShapeInput(shapeOrOptions)) {
    return sampleOrthogonal(shapeOrOptions, ensurePlainOptions(maybeOptions, 'init.orthogonal'))
  }
  const opts = ensurePlainOptions(shapeOrOptions, 'init.orthogonal')
  if (opts.gain !== undefined) assertFiniteNumber(opts.gain, 'init.orthogonal', 'gain')
  if (opts.dtype !== undefined) assertFloatDType(opts.dtype, 'init.orthogonal')
  return (target, callOptions) => {
    const callOpts = ensurePlainOptions(callOptions, 'init.orthogonal')
    return sampleOrthogonal(target, { ...opts, ...callOpts })
  }
}

export const initConstant = constant
export const initZeros = zeros
export const initOnes = ones
export const initUniform = uniform
export const initNormal = normal
export const initGlorotUniform = glorotUniform
export const initXavierUniform = xavierUniform
export const initGlorotNormal = glorotNormal
export const initXavierNormal = xavierNormal
export const initHeUniform = heUniform
export const initHeNormal = heNormal
export const initOrthogonal = orthogonal

export const init = Object.freeze({
  constant,
  zeros,
  ones,
  uniform,
  normal,
  glorotUniform,
  xavierUniform,
  glorotNormal,
  xavierNormal,
  heUniform,
  heNormal,
  orthogonal
})
