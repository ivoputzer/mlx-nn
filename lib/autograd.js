import { ERR_CODES, MLXError, isMLXArray } from 'mlx-core'
import { treeFlatten, valueAndGrad as coreValueAndGrad } from 'mlx-core/transforms'
import { assertBoolean, ensurePlainOptions } from './_internal.js'
import { Module } from './module.js'

export function valueAndGrad (model, lossFn, options = {}) {
  if (!(model instanceof Module)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'valueAndGrad(model, lossFn) expects a Module instance as first argument'
    )
  }
  if (typeof lossFn !== 'function') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'valueAndGrad(model, lossFn) expects a loss function as second argument'
    )
  }

  const opts = ensurePlainOptions(options, 'valueAndGrad')
  const explicitHasAux = opts.hasAux === undefined
    ? null
    : assertBoolean(opts.hasAux, 'valueAndGrad', 'hasAux')

  const callState = {
    hasAux: false,
    savedParams: null
  }

  const coreRunner = coreValueAndGrad(
    (tracedTrainable, ...callArgs) => {
      const saved = callState.savedParams
      model.update(tracedTrainable, { strict: false, disposeOld: false })
      let rawRet
      try {
        rawRet = lossFn(...callArgs)
      } finally {
        model.update(saved, { strict: false, disposeOld: false })
      }

      if (explicitHasAux === true) {
        if (!Array.isArray(rawRet) || rawRet.length !== 2) {
          throw new MLXError(
            ERR_CODES.INVALID_ARG,
            'valueAndGrad() with { hasAux: true } requires lossFn to return a [loss, aux] 2-tuple'
          )
        }
        callState.hasAux = true
        return rawRet
      }

      if (explicitHasAux === false) {
        if (!isMLXArray(rawRet)) {
          throw new MLXError(
            ERR_CODES.INVALID_ARG,
            'valueAndGrad() with { hasAux: false } requires lossFn to return a scalar MLXArray loss'
          )
        }
        callState.hasAux = false
        return [rawRet, null]
      }

      if (Array.isArray(rawRet) && rawRet.length === 2) {
        callState.hasAux = true
        return rawRet
      }

      callState.hasAux = false
      return [rawRet, null]
    },
    { argnums: 0, hasAux: true }
  )

  const runner = (...callArgs) => {
    if (coreRunner.disposed) {
      throw new MLXError(
        ERR_CODES.DISPOSED,
        'Cannot invoke a disposed valueAndGrad() runner'
      )
    }
    const currentTrainable = model.trainableParameters()
    const { leaves } = treeFlatten(currentTrainable)
    if (leaves.length === 0) {
      throw new MLXError(
        ERR_CODES.INVALID_RESOURCE,
        'valueAndGrad() model has no trainable floating-point parameters'
      )
    }

    const prevSaved = callState.savedParams
    callState.savedParams = currentTrainable
    try {
      const [[loss, aux], grads] = coreRunner(currentTrainable, ...callArgs)
      return callState.hasAux ? [[loss, aux], grads] : [loss, grads]
    } finally {
      callState.savedParams = prevSaved
    }
  }

  Object.defineProperties(runner, {
    disposed: {
      get () {
        return coreRunner.disposed
      },
      enumerable: false,
      configurable: true
    },
    available: {
      get () {
        return coreRunner.available
      },
      enumerable: false,
      configurable: true
    },
    dispose: {
      value () {
        return coreRunner.dispose()
      },
      writable: true,
      configurable: true,
      enumerable: false
    },
    [Symbol.dispose]: {
      value () {
        coreRunner.dispose()
      },
      writable: true,
      configurable: true,
      enumerable: false
    }
  })

  return runner
}
