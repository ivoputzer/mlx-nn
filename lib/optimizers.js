import {
  ERR_CODES,
  MLXError,
  add,
  clip,
  cos,
  div,
  floor,
  isMLXArray,
  keep,
  less,
  maximum,
  minimum,
  mul,
  pow,
  scalar,
  sign,
  sqrt,
  square,
  sub,
  sum,
  tidy,
  where,
  zeros
} from 'mlx-core'
import { compile, treeFlatten, treeMap, treeUnflatten } from 'mlx-core/transforms'
import {
  assertBoolean,
  assertFiniteNumber,
  assertPositiveFinite,
  assertPositiveInt,
  collectArraysFromTree,
  disposeRemovedArrays,
  ensurePlainOptions,
  isPlainObject
} from './_internal.js'
import { valueAndGrad } from './autograd.js'
import { Module } from './module.js'

// ============================================================================
// 1. LEARNING RATE SCHEDULES
// ============================================================================

function coerceStepTensor (step, fnName) {
  if (isMLXArray(step)) {
    step.assertAvailable()
    return step.dtype === 'float32' ? step : step.astype('float32')
  }
  assertFiniteNumber(step, fnName, 'step')
  return scalar(step, 'float32')
}

export function constantSchedule (value) {
  assertFiniteNumber(value, 'constantSchedule', 'value')
  return step =>
    tidy(() => {
      if (step !== undefined) coerceStepTensor(step, 'constantSchedule')
      return scalar(value, 'float32')
    })
}

export function exponentialDecay (init, decayRate, transitionSteps = 1, options = {}) {
  assertFiniteNumber(init, 'exponentialDecay', 'init')
  assertPositiveFinite(decayRate, 'exponentialDecay', 'decayRate')
  assertPositiveFinite(transitionSteps, 'exponentialDecay', 'transitionSteps')
  const opts = ensurePlainOptions(options, 'exponentialDecay')
  const staircase = opts.staircase === undefined
    ? false
    : assertBoolean(opts.staircase, 'exponentialDecay', 'staircase')
  const end = opts.end === undefined || opts.end === null
    ? null
    : assertFiniteNumber(opts.end, 'exponentialDecay', 'end')

  return step =>
    tidy(() => {
      const s = coerceStepTensor(step, 'exponentialDecay')
      let exponent = div(s, transitionSteps)
      if (staircase) {
        exponent = floor(exponent)
      }
      let lr = mul(init, pow(decayRate, exponent))
      if (end !== null) {
        lr = decayRate < 1 ? maximum(lr, end) : minimum(lr, end)
      }
      return lr
    })
}

export function stepDecay (init, decayRate, stepSize) {
  assertFiniteNumber(init, 'stepDecay', 'init')
  assertPositiveFinite(decayRate, 'stepDecay', 'decayRate')
  assertPositiveInt(stepSize, 'stepDecay', 'stepSize')

  return step =>
    tidy(() => {
      const s = coerceStepTensor(step, 'stepDecay')
      const numDrops = floor(div(s, stepSize))
      return mul(init, pow(decayRate, numDrops))
    })
}

export function cosineDecay (init, decaySteps, endOrOptions = 0.0) {
  assertFiniteNumber(init, 'cosineDecay', 'init')
  assertPositiveFinite(decaySteps, 'cosineDecay', 'decaySteps')
  const end = isPlainObject(endOrOptions)
    ? assertFiniteNumber(endOrOptions.end ?? 0.0, 'cosineDecay', 'end')
    : assertFiniteNumber(endOrOptions, 'cosineDecay', 'end')

  return step =>
    tidy(() => {
      const s = coerceStepTensor(step, 'cosineDecay')
      const clamped = clip(s, 0, decaySteps)
      const cosine = cos(mul(Math.PI, div(clamped, decaySteps)))
      return add(end, mul(0.5 * (init - end), add(1.0, cosine)))
    })
}

export function linearSchedule (init, end, steps) {
  assertFiniteNumber(init, 'linearSchedule', 'init')
  assertFiniteNumber(end, 'linearSchedule', 'end')
  assertPositiveFinite(steps, 'linearSchedule', 'steps')

  return step =>
    tidy(() => {
      const s = coerceStepTensor(step, 'linearSchedule')
      const clamped = clip(s, 0, steps)
      const progress = div(clamped, steps)
      return add(init, mul(end - init, progress))
    })
}

export function joinSchedules (schedules, boundaries) {
  if (!Array.isArray(schedules) || schedules.length === 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'joinSchedules() schedules must be a non-empty array of schedule functions'
    )
  }
  for (let i = 0; i < schedules.length; i++) {
    if (typeof schedules[i] !== 'function') {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        `joinSchedules() schedules[${i}] must be a function`
      )
    }
  }
  if (!Array.isArray(boundaries) || boundaries.length !== schedules.length - 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `joinSchedules() boundaries must be an array of length ${schedules.length - 1}`
    )
  }
  for (let i = 0; i < boundaries.length; i++) {
    assertFiniteNumber(boundaries[i], 'joinSchedules', `boundaries[${i}]`)
    if (boundaries[i] < 0 || (i > 0 && boundaries[i] < boundaries[i - 1])) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'joinSchedules() boundaries must be non-negative and non-decreasing'
      )
    }
  }

  return step =>
    tidy(() => {
      const s = coerceStepTensor(step, 'joinSchedules')
      let out = schedules[0](s)
      for (let i = 0; i < boundaries.length; i++) {
        const b = boundaries[i]
        const shifted = maximum(sub(s, b), 0)
        const candidate = schedules[i + 1](shifted)
        out = where(less(s, b), out, candidate)
      }
      return out
    })
}

// ============================================================================
// 2. GRADIENT NORM CLIPPING
// ============================================================================

export function clipGradNorm (grads, maxNorm, options = {}) {
  assertPositiveFinite(maxNorm, 'clipGradNorm', 'maxNorm')
  const opts = ensurePlainOptions(options, 'clipGradNorm')
  const eps = opts.eps === undefined
    ? 1e-6
    : assertPositiveFinite(opts.eps, 'clipGradNorm', 'eps')

  const { leaves, treedef } = treeFlatten(grads)
  if (leaves.length === 0) {
    return [grads, scalar(0, 'float32')]
  }

  return tidy(() => {
    let normSq = scalar(0, 'float32')
    for (let i = 0; i < leaves.length; i++) {
      const g32 = leaves[i].dtype === 'float32' ? leaves[i] : leaves[i].astype('float32')
      normSq = add(normSq, sum(square(g32)))
    }
    const totalNorm = sqrt(normSq)
    const scale = minimum(1.0, div(maxNorm, add(totalNorm, eps)))
    const clippedLeaves = new Array(leaves.length)
    for (let i = 0; i < leaves.length; i++) {
      const g = leaves[i]
      const s = g.dtype === 'float32' ? scale : scale.astype(g.dtype)
      clippedLeaves[i] = mul(g, s)
    }
    return [treeUnflatten(treedef, clippedLeaves), totalNorm]
  })
}

// ============================================================================
// 3. FUNCTIONAL-STATE OPTIMIZERS (Optimizer, SGD, Adam, AdamW, Lion)
// ============================================================================

function parseOptimizerArgs (lrOrOptions, maybeOptions, defaultLr, className) {
  if (typeof lrOrOptions === 'number' || typeof lrOrOptions === 'function') {
    const opts = ensurePlainOptions(maybeOptions, className)
    return { learningRate: lrOrOptions, opts }
  }
  const opts = ensurePlainOptions(lrOrOptions, className)
  const learningRate = opts.learningRate === undefined ? defaultLr : opts.learningRate
  return { learningRate, opts }
}

function resolveLrSchedule (learningRate, className) {
  if (typeof learningRate === 'function') {
    return learningRate
  }
  if (typeof learningRate === 'number' && Number.isFinite(learningRate) && learningRate >= 0) {
    return constantSchedule(learningRate)
  }
  throw new MLXError(
    ERR_CODES.INVALID_ARG,
    `${className}() learningRate must be a non-negative finite number or schedule function`
  )
}

function buildInitialParamStateTree (node, initSingleFn) {
  if (isMLXArray(node)) {
    return initSingleFn(node)
  }
  if (Array.isArray(node)) {
    return node.map(item => buildInitialParamStateTree(item, initSingleFn))
  }
  if (isPlainObject(node)) {
    const out = {}
    const keys = Object.keys(node)
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i]
      Object.defineProperty(out, k, {
        value: buildInitialParamStateTree(node[k], initSingleFn),
        writable: true,
        enumerable: true,
        configurable: true
      })
    }
    return out
  }
  return {}
}

function mapParamAndStateTree (gradNode, paramNode, stateNode, applySingleFn) {
  if (isMLXArray(paramNode)) {
    if (!isMLXArray(gradNode)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'Optimizer.applyGradients() gradient tree leaf does not match parameter tree leaf'
      )
    }
    return applySingleFn(gradNode, paramNode, stateNode)
  }

  if (Array.isArray(paramNode)) {
    if (!Array.isArray(gradNode) || gradNode.length !== paramNode.length || !Array.isArray(stateNode)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'Optimizer.applyGradients() array structure mismatch between gradients, parameters, and state'
      )
    }
    const nextParams = new Array(paramNode.length)
    const nextStates = new Array(paramNode.length)
    for (let i = 0; i < paramNode.length; i++) {
      const [np, ns] = mapParamAndStateTree(gradNode[i], paramNode[i], stateNode[i], applySingleFn)
      nextParams[i] = np
      nextStates[i] = ns
    }
    return [nextParams, nextStates]
  }

  if (isPlainObject(paramNode)) {
    if (!isPlainObject(gradNode) || !isPlainObject(stateNode)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        'Optimizer.applyGradients() object structure mismatch between gradients, parameters, and state'
      )
    }
    const pKeys = Object.keys(paramNode)
    const nextParams = {}
    const nextStates = {}
    for (let i = 0; i < pKeys.length; i++) {
      const k = pKeys[i]
      if (!Object.hasOwn(gradNode, k) || !Object.hasOwn(stateNode, k)) {
        throw new MLXError(
          ERR_CODES.SHAPE_MISMATCH,
          `Optimizer.applyGradients() missing gradient or state entry for key "${k}"`
        )
      }
      const [np, ns] = mapParamAndStateTree(gradNode[k], paramNode[k], stateNode[k], applySingleFn)
      Object.defineProperty(nextParams, k, {
        value: np,
        writable: true,
        enumerable: true,
        configurable: true
      })
      Object.defineProperty(nextStates, k, {
        value: ns,
        writable: true,
        enumerable: true,
        configurable: true
      })
    }
    return [nextParams, nextStates]
  }

  return [paramNode, stateNode]
}

export class Optimizer {
  constructor (learningRate, className = 'Optimizer') {
    this._schedule = resolveLrSchedule(learningRate, className)
    this.state = {}
    this._paramTreeKey = null
  }

  get step () {
    return this.state.step ?? null
  }

  get learningRate () {
    return this.state.learningRate ?? null
  }

  initSingle () {
    return {}
  }

  applySingle () {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${this.constructor.name}.applySingle() is not implemented`
    )
  }

  init (parameters) {
    const oldTensors = collectArraysFromTree(this.state, new Set())
    const { treedef } = treeFlatten(parameters)

    const nextState = tidy(() => {
      const stepTensor = keep(scalar(0, 'float32'))
      const lrTensor = keep(this._schedule(stepTensor))
      const paramState = buildInitialParamStateTree(parameters, param => {
        const s = this.initSingle(param)
        treeMap(t => keep(t), s)
        return s
      })
      return {
        step: stepTensor,
        learningRate: lrTensor,
        paramState
      }
    })

    const liveTensors = collectArraysFromTree(nextState, new Set())
    this.state = nextState
    this._paramTreeKey = treedef.key
    disposeRemovedArrays(oldTensors, liveTensors)
    return this
  }

  applyFunctional (grads, parameters, state) {
    return tidy(() => {
      const lr = this._schedule(state.step)
      const nextStep = add(state.step, 1)
      const [nextParams, nextParamState] = mapParamAndStateTree(
        grads,
        parameters,
        state.paramState,
        (g, p, ps) => this.applySingle(g, p, ps, lr, nextStep)
      )
      return [
        nextParams,
        {
          step: nextStep,
          learningRate: lr,
          paramState: nextParamState
        }
      ]
    })
  }

  applyGradients (grads, parameters) {
    const { treedef } = treeFlatten(parameters)
    if (!this.state.step || this._paramTreeKey !== treedef.key) {
      this.init(parameters)
    }

    const oldStateTensors = collectArraysFromTree(this.state, new Set())
    const [nextParams, nextState] = tidy(() => {
      const [np, ns] = this.applyFunctional(grads, parameters, this.state)
      treeMap(t => keep(t), np)
      treeMap(t => keep(t), ns)
      return [np, ns]
    })

    const newStateTensors = collectArraysFromTree(nextState, new Set())
    this.state = nextState
    disposeRemovedArrays(oldStateTensors, newStateTensors)
    return nextParams
  }

  update (model, grads) {
    if (!(model instanceof Module)) {
      throw new MLXError(ERR_CODES.INVALID_ARG, 'Optimizer.update() first argument must be a Module')
    }
    const trainable = model.trainableParameters()
    const nextParams = this.applyGradients(grads, trainable)
    model.update(nextParams, { strict: true, disposeOld: true })
    return model
  }

  dispose () {
    const tensors = collectArraysFromTree(this.state, new Set())
    this.state = {}
    this._paramTreeKey = null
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

export class SGD extends Optimizer {
  constructor (lrOrOptions, maybeOptions) {
    const { learningRate, opts } = parseOptimizerArgs(lrOrOptions, maybeOptions, 1e-2, 'SGD')
    super(learningRate, 'SGD')

    const momentum = opts.momentum === undefined ? 0.0 : assertFiniteNumber(opts.momentum, 'SGD', 'momentum')
    const weightDecay = opts.weightDecay === undefined ? 0.0 : assertFiniteNumber(opts.weightDecay, 'SGD', 'weightDecay')
    const dampening = opts.dampening === undefined ? 0.0 : assertFiniteNumber(opts.dampening, 'SGD', 'dampening')
    const nesterov = opts.nesterov === undefined ? false : assertBoolean(opts.nesterov, 'SGD', 'nesterov')

    if (momentum < 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `SGD() momentum must be >= 0, received ${momentum}`)
    }
    if (weightDecay < 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `SGD() weightDecay must be >= 0, received ${weightDecay}`)
    }
    if (nesterov && (momentum <= 0 || dampening !== 0)) {
      throw new MLXError(
        ERR_CODES.INVALID_ARG,
        'SGD() Nesterov momentum requires momentum > 0 and dampening === 0'
      )
    }

    this.momentum = momentum
    this.weightDecay = weightDecay
    this.dampening = dampening
    this.nesterov = nesterov
  }

  initSingle (param) {
    if (this.momentum <= 0) return {}
    return { v: zeros(param.shape, { dtype: param.dtype }) }
  }

  applySingle (grad, param, paramState, lr) {
    const lrCast = param.dtype === 'float32' ? lr : lr.astype(param.dtype)
    const g = this.weightDecay !== 0 ? add(grad, mul(this.weightDecay, param)) : grad

    if (this.momentum <= 0) {
      return [sub(param, mul(lrCast, g)), {}]
    }

    let v = mul(this.momentum, paramState.v)
    if (this.dampening !== 0) {
      v = add(v, mul(1 - this.dampening, g))
    } else {
      v = add(v, g)
    }

    const update = this.nesterov ? add(g, mul(this.momentum, v)) : v
    const nextParam = sub(param, mul(lrCast, update))
    return [nextParam, { v }]
  }
}

function validateBetas (betas, className) {
  if (!Array.isArray(betas) || betas.length !== 2) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${className}() betas must be a [beta1, beta2] 2-tuple`
    )
  }
  const [b1, b2] = betas
  assertFiniteNumber(b1, className, 'betas[0]')
  assertFiniteNumber(b2, className, 'betas[1]')
  if (b1 < 0 || b1 >= 1 || b2 < 0 || b2 >= 1) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${className}() betas must be in [0, 1), received [${b1}, ${b2}]`
    )
  }
  return [b1, b2]
}

export class Adam extends Optimizer {
  constructor (lrOrOptions = {}, maybeOptions, className = 'Adam') {
    const { learningRate, opts } = parseOptimizerArgs(lrOrOptions, maybeOptions, 1e-3, className)
    super(learningRate, className)

    this.betas = validateBetas(opts.betas === undefined ? [0.9, 0.999] : opts.betas, className)
    this.eps = opts.eps === undefined ? 1e-8 : assertPositiveFinite(opts.eps, className, 'eps')
    this.biasCorrection = opts.biasCorrection === undefined
      ? true
      : assertBoolean(opts.biasCorrection, className, 'biasCorrection')
  }

  initSingle (param) {
    return {
      m: zeros(param.shape, { dtype: param.dtype }),
      v: zeros(param.shape, { dtype: param.dtype })
    }
  }

  applySingle (grad, param, paramState, lr, step) {
    const [b1, b2] = this.betas
    const lrCast = param.dtype === 'float32' ? lr : lr.astype(param.dtype)
    const m = add(mul(b1, paramState.m), mul(1 - b1, grad))
    const v = add(mul(b2, paramState.v), mul(1 - b2, square(grad)))

    let mHat = m
    let vHat = v
    if (this.biasCorrection) {
      const bc1 = sub(1.0, pow(b1, step))
      const bc2 = sub(1.0, pow(b2, step))
      mHat = div(m, param.dtype === 'float32' ? bc1 : bc1.astype(param.dtype))
      vHat = div(v, param.dtype === 'float32' ? bc2 : bc2.astype(param.dtype))
    }

    const nextParam = sub(param, div(mul(lrCast, mHat), add(sqrt(vHat), this.eps)))
    return [nextParam, { m, v }]
  }
}

export class AdamW extends Adam {
  constructor (lrOrOptions = {}, maybeOptions) {
    const { learningRate, opts } = parseOptimizerArgs(lrOrOptions, maybeOptions, 1e-3, 'AdamW')
    super(learningRate, opts, 'AdamW')
    const weightDecay = opts.weightDecay === undefined
      ? 0.01
      : assertFiniteNumber(opts.weightDecay, 'AdamW', 'weightDecay')
    if (weightDecay < 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `AdamW() weightDecay must be >= 0, received ${weightDecay}`)
    }
    this.weightDecay = weightDecay
  }

  applySingle (grad, param, paramState, lr, step) {
    const lrCast = param.dtype === 'float32' ? lr : lr.astype(param.dtype)
    const decayedParam = this.weightDecay !== 0
      ? mul(param, sub(1.0, mul(lrCast, this.weightDecay)))
      : param
    return super.applySingle(grad, decayedParam, paramState, lr, step)
  }
}

export class Lion extends Optimizer {
  constructor (lrOrOptions = {}, maybeOptions) {
    const { learningRate, opts } = parseOptimizerArgs(lrOrOptions, maybeOptions, 1e-4, 'Lion')
    super(learningRate, 'Lion')

    this.betas = validateBetas(opts.betas === undefined ? [0.9, 0.99] : opts.betas, 'Lion')
    const weightDecay = opts.weightDecay === undefined
      ? 0.0
      : assertFiniteNumber(opts.weightDecay, 'Lion', 'weightDecay')
    if (weightDecay < 0) {
      throw new MLXError(ERR_CODES.INVALID_ARG, `Lion() weightDecay must be >= 0, received ${weightDecay}`)
    }
    this.weightDecay = weightDecay
  }

  initSingle (param) {
    return { m: zeros(param.shape, { dtype: param.dtype }) }
  }

  applySingle (grad, param, paramState, lr) {
    const [b1, b2] = this.betas
    const lrCast = param.dtype === 'float32' ? lr : lr.astype(param.dtype)
    const c = add(mul(b1, paramState.m), mul(1 - b1, grad))
    const m = add(mul(b2, paramState.m), mul(1 - b2, grad))
    const decayed = this.weightDecay !== 0
      ? mul(param, sub(1.0, mul(lrCast, this.weightDecay)))
      : param
    const nextParam = sub(decayed, mul(lrCast, sign(c)))
    return [nextParam, { m }]
  }
}

// ============================================================================
// 4. COMPILED FUSED TRAINING STEP (compileTrainStep)
// ============================================================================

export function compileTrainStep (model, optimizer, lossFn, options = {}) {
  if (!(model instanceof Module)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'compileTrainStep() first argument must be a Module instance'
    )
  }
  if (!(optimizer instanceof Optimizer)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'compileTrainStep() second argument must be an Optimizer instance'
    )
  }
  if (typeof lossFn !== 'function') {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      'compileTrainStep() third argument must be a loss function'
    )
  }

  const opts = ensurePlainOptions(options, 'compileTrainStep')
  const clipNorm = opts.clipNorm === undefined || opts.clipNorm === null
    ? null
    : assertPositiveFinite(opts.clipNorm, 'compileTrainStep', 'clipNorm')
  const clipEps = opts.clipEps === undefined
    ? 1e-6
    : assertPositiveFinite(opts.clipEps, 'compileTrainStep', 'clipEps')
  const shapeless = opts.shapeless === undefined
    ? false
    : assertBoolean(opts.shapeless, 'compileTrainStep', 'shapeless')

  const initTrainable = model.trainableParameters()
  const { leaves, treedef } = treeFlatten(initTrainable)
  if (leaves.length === 0) {
    throw new MLXError(
      ERR_CODES.INVALID_RESOURCE,
      'compileTrainStep() model has no trainable floating-point parameters'
    )
  }
  if (!optimizer.state.step || optimizer._paramTreeKey !== treedef.key) {
    optimizer.init(initTrainable)
  }

  const vag = valueAndGrad(model, lossFn, opts.hasAux === undefined ? {} : { hasAux: opts.hasAux })
  let traceCount = 0

  const compiledFn = compile(
    (trainableParams, optState, ...batchArgs) => {
      traceCount++
      const saved = model.trainableParameters()
      model.update(trainableParams, { strict: false, disposeOld: false })
      let vagOut
      try {
        vagOut = vag(...batchArgs)
      } finally {
        model.update(saved, { strict: false, disposeOld: false })
      }

      const lossOrTuple = vagOut[0]
      let grads = vagOut[1]
      if (clipNorm !== null) {
        grads = clipGradNorm(grads, clipNorm, { eps: clipEps })[0]
      }
      const [nextParams, nextState] = optimizer.applyFunctional(grads, trainableParams, optState)
      return [lossOrTuple, nextParams, nextState]
    },
    { shapeless }
  )

  let isDisposed = false
  const dispose = () => {
    if (isDisposed) return false
    isDisposed = true
    compiledFn.dispose()
    vag.dispose()
    return true
  }

  const stepRunner = (...batchArgs) => {
    if (isDisposed) {
      throw new MLXError(ERR_CODES.DISPOSED, 'Cannot invoke a disposed compileTrainStep() runner')
    }
    const prevParams = model.trainableParameters()
    const prevState = optimizer.state
    const oldStateTensors = collectArraysFromTree(prevState, new Set())

    const [lossOrTuple, nextParams, nextState] = compiledFn(prevParams, prevState, ...batchArgs)

    model.update(nextParams, { strict: true, disposeOld: true })
    const newStateTensors = collectArraysFromTree(nextState, new Set())
    optimizer.state = nextState
    disposeRemovedArrays(oldStateTensors, newStateTensors)

    return lossOrTuple
  }

  Object.defineProperties(stepRunner, {
    traceCount: {
      get () {
        return traceCount
      },
      enumerable: false,
      configurable: true
    },
    disposed: {
      get () {
        return isDisposed
      },
      enumerable: false,
      configurable: true
    },
    available: {
      get () {
        return !isDisposed
      },
      enumerable: false,
      configurable: true
    },
    dispose: {
      value: dispose,
      writable: true,
      configurable: true,
      enumerable: false
    },
    [Symbol.dispose]: {
      value () {
        dispose()
      },
      writable: true,
      configurable: true,
      enumerable: false
    }
  })

  return stepRunner
}

export { valueAndGrad }
