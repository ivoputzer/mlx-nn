import {
  ERR_CODES,
  MLXError,
  abs,
  add,
  clip,
  div,
  exp,
  expandDims,
  greater,
  less,
  log,
  log1p,
  logsumexp,
  maximum,
  mean,
  mul,
  neg,
  sqrt,
  square,
  squeeze,
  sub,
  sum,
  take,
  takeAlongAxis,
  tidy,
  where
} from 'mlx-core'
import {
  FLOAT_DTYPES,
  INTEGER_DTYPES,
  assertBoolean,
  assertFiniteNumber,
  assertLiveTensor,
  assertPositiveFinite,
  ensurePlainOptions,
  shapesEqual
} from './_internal.js'

const VALID_REDUCTIONS = new Set(['none', 'mean', 'sum'])

function validateReduction (reduction, fnName) {
  const r = reduction === undefined ? 'mean' : reduction
  if (typeof r !== 'string' || !VALID_REDUCTIONS.has(r)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() reduction must be "mean", "sum", or "none", received "${String(r)}"`
    )
  }
  return r
}

function applyReduction (loss, reduction) {
  if (reduction === 'none') return loss
  if (reduction === 'sum') return sum(loss)
  return mean(loss)
}

function normalizeAxis (axis, ndim, fnName) {
  if (typeof axis !== 'number' || !Number.isInteger(axis)) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `${fnName}() axis must be an integer, received ${String(axis)}`
    )
  }
  const norm = axis < 0 ? axis + ndim : axis
  if (norm < 0 || norm >= ndim) {
    throw new MLXError(
      ERR_CODES.OUT_OF_BOUNDS,
      `${fnName}() axis ${axis} is out of bounds for rank-${ndim} tensor`
    )
  }
  return norm
}

function assertMatchingFloatPair (a, b, fnName, labelA = 'predictions', labelB = 'targets') {
  assertLiveTensor(a, fnName, labelA)
  assertLiveTensor(b, fnName, labelB)
  if (!FLOAT_DTYPES.has(a.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() ${labelA} must have a floating-point dtype, received "${a.dtype}"`
    )
  }
  if (!FLOAT_DTYPES.has(b.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `${fnName}() ${labelB} must have a floating-point dtype, received "${b.dtype}"`
    )
  }
  if (!shapesEqual(a.shape, b.shape)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `${fnName}() shape mismatch: ${labelA} [${a.shape.join(', ')}] !== ${labelB} [${b.shape.join(', ')}]`
    )
  }
}

export function crossEntropy (logits, targets, options = {}) {
  assertLiveTensor(logits, 'crossEntropy', 'logits')
  assertLiveTensor(targets, 'crossEntropy', 'targets')
  if (!FLOAT_DTYPES.has(logits.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `crossEntropy() logits must have a floating-point dtype, received "${logits.dtype}"`
    )
  }
  if (logits.ndim < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'crossEntropy() logits must be at least 1D'
    )
  }

  const opts = ensurePlainOptions(options, 'crossEntropy')
  const normAxis = normalizeAxis(opts.axis === undefined ? -1 : opts.axis, logits.ndim, 'crossEntropy')
  const reduction = validateReduction(opts.reduction, 'crossEntropy')
  const labelSmoothing = opts.labelSmoothing === undefined
    ? 0.0
    : assertFiniteNumber(opts.labelSmoothing, 'crossEntropy', 'labelSmoothing')
  if (labelSmoothing < 0.0 || labelSmoothing >= 1.0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `crossEntropy() labelSmoothing must be in [0.0, 1.0), received ${labelSmoothing}`
    )
  }

  const weights = opts.weights === undefined ? null : opts.weights
  if (weights !== null) {
    assertLiveTensor(weights, 'crossEntropy', 'weights')
  }

  const numClasses = logits.shape[normAxis]
  if (numClasses < 1) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      'crossEntropy() class dimension size must be >= 1'
    )
  }

  const expectedIndexShape = logits.shape.filter((_, idx) => idx !== normAxis)
  const isProbTargets = targets.ndim === logits.ndim && shapesEqual(targets.shape, logits.shape)

  if (isProbTargets) {
    if (!FLOAT_DTYPES.has(targets.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `crossEntropy() probability targets matching logits shape must be floating-point, received "${targets.dtype}"`
      )
    }
  } else {
    if (!INTEGER_DTYPES.has(targets.dtype)) {
      throw new MLXError(
        ERR_CODES.INVALID_DTYPE,
        `crossEntropy() class-index targets must have an integer dtype, received "${targets.dtype}"`
      )
    }
    if (!shapesEqual(targets.shape, expectedIndexShape)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `crossEntropy() targets shape [${targets.shape.join(', ')}] does not match expected [${expectedIndexShape.join(', ')}]`
      )
    }
  }

  if (weights !== null) {
    const matchesSampleShape = shapesEqual(weights.shape, expectedIndexShape)
    const matchesClassShape = !isProbTargets && weights.ndim === 1 && weights.shape[0] === numClasses
    if (!matchesSampleShape && !matchesClassShape) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `crossEntropy() weights shape [${weights.shape.join(', ')}] must match sample shape [${expectedIndexShape.join(', ')}] or class count [${numClasses}]`
      )
    }
  }

  return tidy(() => {
    const lse = logsumexp(logits, { axis: normAxis })
    let score

    if (isProbTargets) {
      const effTargets = labelSmoothing > 0
        ? add(mul(targets, 1 - labelSmoothing), labelSmoothing / numClasses)
        : targets
      score = sum(mul(logits, effTargets), { axis: normAxis })
    } else {
      const expandedIdx = expandDims(targets, normAxis)
      const gathered = squeeze(takeAlongAxis(logits, expandedIdx, { axis: normAxis }), normAxis)
      if (labelSmoothing > 0) {
        const sumLogits = sum(logits, { axis: normAxis })
        score = add(
          mul(gathered, 1 - labelSmoothing),
          mul(sumLogits, labelSmoothing / numClasses)
        )
      } else {
        score = gathered
      }
    }

    let loss = sub(lse, score)

    if (weights !== null) {
      if (shapesEqual(weights.shape, expectedIndexShape)) {
        loss = mul(loss, weights)
      } else {
        const perSampleClassWeight = take(weights, targets, { axis: 0 })
        loss = mul(loss, perSampleClassWeight)
      }
    }

    return applyReduction(loss, reduction)
  })
}

export function binaryCrossEntropy (inputs, targets, options = {}) {
  assertLiveTensor(inputs, 'binaryCrossEntropy', 'inputs')
  assertLiveTensor(targets, 'binaryCrossEntropy', 'targets')
  if (!FLOAT_DTYPES.has(inputs.dtype)) {
    throw new MLXError(
      ERR_CODES.INVALID_DTYPE,
      `binaryCrossEntropy() inputs must have a floating-point dtype, received "${inputs.dtype}"`
    )
  }
  if (!shapesEqual(inputs.shape, targets.shape)) {
    throw new MLXError(
      ERR_CODES.SHAPE_MISMATCH,
      `binaryCrossEntropy() inputs shape [${inputs.shape.join(', ')}] must match targets shape [${targets.shape.join(', ')}]`
    )
  }

  const opts = ensurePlainOptions(options, 'binaryCrossEntropy')
  const withLogits = opts.withLogits === undefined
    ? true
    : assertBoolean(opts.withLogits, 'binaryCrossEntropy', 'withLogits')
  const reduction = validateReduction(opts.reduction, 'binaryCrossEntropy')
  const weights = opts.weights === undefined ? null : opts.weights

  if (weights !== null) {
    assertLiveTensor(weights, 'binaryCrossEntropy', 'weights')
    if (!shapesEqual(weights.shape, inputs.shape)) {
      throw new MLXError(
        ERR_CODES.SHAPE_MISMATCH,
        `binaryCrossEntropy() weights shape [${weights.shape.join(', ')}] must match inputs shape [${inputs.shape.join(', ')}]`
      )
    }
  }

  return tidy(() => {
    const t = FLOAT_DTYPES.has(targets.dtype) ? targets : targets.astype(inputs.dtype)
    let loss
    if (withLogits) {
      loss = add(
        sub(maximum(inputs, 0), mul(inputs, t)),
        log1p(exp(neg(abs(inputs))))
      )
    } else {
      const logPos = clip(log(inputs), -100, null)
      const logNeg = clip(log(sub(1, inputs)), -100, null)
      loss = neg(add(mul(t, logPos), mul(sub(1, t), logNeg)))
    }

    if (weights !== null) {
      loss = mul(loss, weights)
    }
    return applyReduction(loss, reduction)
  })
}

export function mseLoss (predictions, targets, options = {}) {
  assertMatchingFloatPair(predictions, targets, 'mseLoss')
  const opts = ensurePlainOptions(options, 'mseLoss')
  const reduction = validateReduction(opts.reduction, 'mseLoss')
  return tidy(() => applyReduction(square(sub(predictions, targets)), reduction))
}

export function l1Loss (predictions, targets, options = {}) {
  assertMatchingFloatPair(predictions, targets, 'l1Loss')
  const opts = ensurePlainOptions(options, 'l1Loss')
  const reduction = validateReduction(opts.reduction, 'l1Loss')
  return tidy(() => applyReduction(abs(sub(predictions, targets)), reduction))
}

export function smoothL1Loss (predictions, targets, options = {}) {
  assertMatchingFloatPair(predictions, targets, 'smoothL1Loss')
  const opts = ensurePlainOptions(options, 'smoothL1Loss')
  const rawBeta = opts.beta !== undefined ? opts.beta : (opts.delta === undefined ? 1.0 : opts.delta)
  const beta = assertFiniteNumber(rawBeta, 'smoothL1Loss', 'beta')
  if (beta < 0) {
    throw new MLXError(
      ERR_CODES.INVALID_ARG,
      `smoothL1Loss() beta must be >= 0, received ${beta}`
    )
  }
  const reduction = validateReduction(opts.reduction, 'smoothL1Loss')

  return tidy(() => {
    const diff = abs(sub(predictions, targets))
    if (beta === 0) {
      return applyReduction(diff, reduction)
    }
    const quad = div(mul(0.5, square(diff)), beta)
    const lin = sub(diff, 0.5 * beta)
    const loss = where(less(diff, beta), quad, lin)
    return applyReduction(loss, reduction)
  })
}

export const huberLoss = smoothL1Loss

export function klDivLoss (inputs, targets, options = {}) {
  assertMatchingFloatPair(inputs, targets, 'klDivLoss', 'inputs', 'targets')
  if (inputs.ndim < 1) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'klDivLoss() inputs must be at least 1D')
  }
  const opts = ensurePlainOptions(options, 'klDivLoss')
  const normAxis = normalizeAxis(opts.axis === undefined ? -1 : opts.axis, inputs.ndim, 'klDivLoss')
  const logTarget = opts.logTarget === undefined
    ? true
    : assertBoolean(opts.logTarget, 'klDivLoss', 'logTarget')
  const reduction = validateReduction(opts.reduction, 'klDivLoss')

  return tidy(() => {
    let pointwise
    if (logTarget) {
      pointwise = mul(exp(targets), sub(targets, inputs))
    } else {
      const safeLogTarget = log(maximum(targets, 1e-12))
      pointwise = where(greater(targets, 0), mul(targets, sub(safeLogTarget, inputs)), 0)
    }
    const loss = sum(pointwise, { axis: normAxis })
    return applyReduction(loss, reduction)
  })
}

export function cosineSimilarityLoss (x1, x2, options = {}) {
  assertMatchingFloatPair(x1, x2, 'cosineSimilarityLoss', 'x1', 'x2')
  if (x1.ndim < 1) {
    throw new MLXError(ERR_CODES.SHAPE_MISMATCH, 'cosineSimilarityLoss() inputs must be at least 1D')
  }
  const opts = ensurePlainOptions(options, 'cosineSimilarityLoss')
  const normAxis = normalizeAxis(opts.axis === undefined ? -1 : opts.axis, x1.ndim, 'cosineSimilarityLoss')
  const eps = opts.eps === undefined
    ? 1e-8
    : assertPositiveFinite(opts.eps, 'cosineSimilarityLoss', 'eps')
  const reduction = validateReduction(opts.reduction, 'cosineSimilarityLoss')

  return tidy(() => {
    const dotProd = sum(mul(x1, x2), { axis: normAxis })
    const norm1 = sqrt(sum(square(x1), { axis: normAxis }))
    const norm2 = sqrt(sum(square(x2), { axis: normAxis }))
    const denom = maximum(mul(norm1, norm2), eps)
    const cosSim = div(dotProd, denom)
    const loss = sub(1.0, cosSim)
    return applyReduction(loss, reduction)
  })
}
