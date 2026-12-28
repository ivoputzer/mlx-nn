import { ERR_CODES, MLXError, isMLXArray } from 'mlx-core'

export const DANGEROUS_KEYS = new Set(['__proto__', 'constructor', 'prototype'])
export const FLOAT_DTYPES = new Set(['float16', 'bfloat16', 'float32'])
export const INTEGER_DTYPES = new Set(['int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32'])
export const MODULE_CONTAINER_KIND = Symbol.for('mlx-nn.containerKind')

export function isPlainObject (value) {
  if (value === null || typeof value !== 'object') return false
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

export function ensurePlainOptions (options, fnName) {
  if (options === undefined || options === null) return {}
  if (!isPlainObject(options)) {
    throw new MLXError(ERR_CODES.INVALID_ARG, `${fnName}() options must be a plain object`)
  }
  return options
}

export function assertSafeKey (key, contextName) {
  if (typeof key !== 'string' || key.length === 0 || key.includes('\0')) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${contextName}: key must be a non-empty string without NUL bytes`
    )
  }
  if (DANGEROUS_KEYS.has(key)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${contextName}: unsafe prototype key "${key}" is not allowed`
    )
  }
}

export function splitSafeDotPath (dotPath, contextName) {
  assertSafeKey(dotPath, contextName)
  const parts = dotPath.split('.')
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i]
    if (part.length === 0) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${contextName}: invalid empty segment in dot path "${dotPath}"`
      )
    }
    if (DANGEROUS_KEYS.has(part)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `${contextName}: unsafe prototype key "${part}" is not allowed in path "${dotPath}"`
      )
    }
  }
  return parts
}

export function defineSafeProperty (target, key, value) {
  assertSafeKey(key, 'defineSafeProperty')
  Object.defineProperty(target, key, {
    value,
    writable: true,
    enumerable: true,
    configurable: true
  })
  return target
}

export function shapesEqual (a, b) {
  if (a.length !== b.length) return false
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false
  }
  return true
}

export function assertPositiveInt (value, fnName, paramName) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${paramName} must be a positive integer >= 1, received ${String(value)}`
    )
  }
  return value
}

export function assertNonNegativeInt (value, fnName, paramName) {
  if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${paramName} must be a non-negative integer >= 0, received ${String(value)}`
    )
  }
  return value
}

export function assertFiniteNumber (value, fnName, paramName) {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${paramName} must be a finite number, received ${String(value)}`
    )
  }
  return value
}

export function assertPositiveFinite (value, fnName, paramName) {
  if (typeof value !== 'number' || !Number.isFinite(value) || value <= 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${paramName} must be a positive finite number > 0, received ${String(value)}`
    )
  }
  return value
}

export function assertBoolean (value, fnName, paramName) {
  if (typeof value !== 'boolean') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() ${paramName} must be a boolean, received ${String(value)}`
    )
  }
  return value
}

export function assertFloatDType (dtype, fnName, paramName = 'dtype') {
  if (typeof dtype !== 'string' || !FLOAT_DTYPES.has(dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() ${paramName} must be "float16", "bfloat16", or "float32", received "${String(dtype)}"`
    )
  }
  return dtype
}

export function assertLiveTensor (value, fnName, label = 'tensor') {
  if (!isMLXArray(value)) {
    throw new MLXError(
      ERR_CODES.INVALID_RESOURCE,
      `${fnName}() expected ${label} to be an MLXArray instance`
    )
  }
  value.assertAvailable()
  return value
}

export function collectArraysFromTree (node, outSet = new Set()) {
  if (isMLXArray(node)) {
    outSet.add(node)
    return outSet
  }
  if (Array.isArray(node)) {
    for (let i = 0; i < node.length; i++) {
      collectArraysFromTree(node[i], outSet)
    }
    return outSet
  }
  if (isPlainObject(node)) {
    const keys = Object.keys(node)
    for (let i = 0; i < keys.length; i++) {
      collectArraysFromTree(node[keys[i]], outSet)
    }
  }
  return outSet
}

export function disposeRemovedArrays (previousSet, liveSet) {
  let freed = 0
  for (const arr of previousSet) {
    if (!liveSet.has(arr) && arr.available) {
      arr.dispose()
      freed++
    }
  }
  return freed
}
