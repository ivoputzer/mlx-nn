import assert from 'node:assert/strict'
import { describe, it, before, beforeEach, afterEach } from 'node:test'
import {
  MLXError,
  array,
  clearCache,
  evalSync,
  logSoftmax,
  memorySnapshot,
  ones,
  scalar,
  softmax,
  tidy,
  zeros
} from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  Adam,
  AdamW,
  Linear,
  Lion,
  Optimizer,
  ReLU,
  SGD,
  Sequential,
  binaryCrossEntropy,
  clipGradNorm,
  compileTrainStep,
  constantSchedule,
  cosineDecay,
  cosineSimilarityLoss,
  crossEntropy,
  exponentialDecay,
  huberLoss,
  joinSchedules,
  klDivLoss,
  l1Loss,
  linearSchedule,
  mseLoss,
  smoothL1Loss,
  stepDecay,
  valueAndGrad
} from '../../index.js'

function disposeGradTree (node) {
  if (!node || typeof node !== 'object') return
  if (typeof node.dispose === 'function') {
    node.dispose()
    return
  }
  if (Array.isArray(node)) {
    for (const v of node) disposeGradTree(v)
    return
  }
  for (const k of Object.keys(node)) {
    disposeGradTree(node[k])
  }
}

describe('Losses, Autograd Bridge, Schedules, Optimizers & compileTrainStep', () => {
  let baseline

  before(() => {
    randomSeed(1)
    tidy(() => evalSync(randomNormal([1])))
  })

  beforeEach(() => {
    clearCache()
    baseline = memorySnapshot().active
  })

  afterEach(() => {
    clearCache()
    assert.equal(memorySnapshot().active - baseline, 0)
  })

  it('covers all 7 loss functions, options, reductions, and validation errors', () => {
    using logits = array([[2.0, 0.5, -1.0], [-0.5, 1.5, 0.0]])
    using idxTargets = array([0, 1], { dtype: 'int32' })
    using boolTargets = array([true, false], { dtype: 'bool' })
    using logits2 = array([[1.0, 2.0], [2.0, 1.0]])
    using probTargets = softmax(logits)
    using sampleWeights = array([1.0, 2.0])
    using classWeights = array([0.5, 1.5, 1.0])

    // crossEntropy modes & reductions
    using ceMean = crossEntropy(logits, idxTargets, { reduction: 'mean' })
    using ceSum = crossEntropy(logits, idxTargets, { reduction: 'sum', weights: sampleWeights })
    using ceNone = crossEntropy(logits, idxTargets, { reduction: 'none', weights: classWeights, labelSmoothing: 0.1 })
    using ceProbPlain = crossEntropy(logits, probTargets)
    using ceProbSmooth = crossEntropy(logits, probTargets, { labelSmoothing: 0.1, axis: 1 })
    assert.deepEqual(ceNone.shape, [2])
    assert.ok(ceMean && ceSum && ceProbPlain && ceProbSmooth)

    // crossEntropy errors
    using intLogits = array([[1, 2]], { dtype: 'int32' })
    using s0 = scalar(1.0)
    using zeroClassLogits = zeros([2, 0])
    using badProbInt = array([[1, 0, 0], [0, 1, 0]], { dtype: 'int32' })
    using badShapeIdx = array([0, 1, 2], { dtype: 'int32' })
    using badWeights = array([1.0, 2.0, 3.0, 4.0])
    assert.throws(() => crossEntropy(intLogits, idxTargets), MLXError)
    assert.throws(() => crossEntropy(logits2, boolTargets), MLXError)
    assert.throws(() => crossEntropy(s0, s0), MLXError)
    assert.throws(() => crossEntropy(logits, idxTargets, { axis: 1.5 }), MLXError)
    assert.throws(() => crossEntropy(logits, idxTargets, { axis: 5 }), MLXError)
    assert.throws(() => crossEntropy(logits, idxTargets, { reduction: 'bad' }), MLXError)
    assert.throws(() => crossEntropy(logits, idxTargets, { labelSmoothing: -0.1 }), MLXError)
    assert.throws(() => crossEntropy(logits, idxTargets, { labelSmoothing: 1.0 }), MLXError)
    assert.throws(() => crossEntropy(zeroClassLogits, idxTargets), MLXError)
    assert.throws(() => crossEntropy(logits, badProbInt), MLXError)
    assert.throws(() => crossEntropy(logits, badShapeIdx), MLXError)
    assert.throws(() => crossEntropy(logits, idxTargets, { weights: badWeights }), MLXError)
    assert.throws(() => crossEntropy(logits, probTargets, { weights: classWeights }), MLXError)

    // binaryCrossEntropy (withLogits: true & false, int targets, weights)
    using bceIn = array([0.8, -1.2])
    using bceProb = array([0.7, 0.2])
    using bceTFloat = array([1.0, 0.0])
    using bceTInt = array([1, 0], { dtype: 'int32' })
    using bce1 = binaryCrossEntropy(bceIn, bceTFloat, { withLogits: true, weights: sampleWeights })
    using bce2 = binaryCrossEntropy(bceProb, bceTInt, { withLogits: false, reduction: 'sum' })
    assert.ok(Number(bce1.item()) > 0)
    assert.ok(Number(bce2.item()) > 0)
    assert.throws(() => binaryCrossEntropy(bceTInt, bceTFloat), MLXError)
    assert.throws(() => binaryCrossEntropy(bceIn, badWeights), MLXError)
    assert.throws(() => binaryCrossEntropy(bceIn, bceTFloat, { weights: badWeights }), MLXError)

    // mseLoss, l1Loss, smoothL1Loss / huberLoss
    using p = array([0.0, 2.0, -3.0])
    using t = array([0.2, 0.5, -1.0])
    using m1 = mseLoss(p, t)
    using l1 = l1Loss(p, t, { reduction: 'sum' })
    using sl1 = smoothL1Loss(p, t, { beta: 0.5 })
    using slDef = smoothL1Loss(p, t)
    using slZero = smoothL1Loss(p, t, { beta: 0 })
    using hub = huberLoss(p, t, { delta: 1.0 })
    using l1MeanRef = l1Loss(p, t)
    assert.equal(Number(slZero.item()).toFixed(5), Number(l1MeanRef.item()).toFixed(5))
    assert.ok(m1 && l1 && sl1 && slDef && hub)

    assert.throws(() => mseLoss(bceTInt, bceTFloat), MLXError)
    assert.throws(() => mseLoss(bceTFloat, bceTInt), MLXError)
    assert.throws(() => mseLoss(p, bceTFloat), MLXError)
    assert.throws(() => smoothL1Loss(p, t, { beta: -1 }), MLXError)

    // klDivLoss (logTarget: true & false) & cosineSimilarityLoss
    using logQ = logSoftmax(logits)
    using rawLogitsP = array([[1.0, 1.0, 1.0], [0.0, 2.0, 0.0]])
    using logP = logSoftmax(rawLogitsP)
    using rawP = array([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
    using kl1 = klDivLoss(logQ, logP, { axis: 1 })
    using kl2 = klDivLoss(logQ, rawP, { logTarget: false })
    assert.ok(Number(kl1.item()) >= 0)
    assert.ok(Number(kl2.item()) >= 0)
    assert.throws(() => klDivLoss(s0, s0), MLXError)

    using cosSame = cosineSimilarityLoss(logits, logits)
    using cosCustom = cosineSimilarityLoss(logits, logits, { axis: 1, eps: 1e-6 })
    assert.ok(Math.abs(Number(cosSame.item())) < 1e-6 && cosCustom)
    assert.throws(() => cosineSimilarityLoss(s0, s0), MLXError)
  })

  it('covers valueAndGrad auto/explicit hasAux, frozen layers, exception parameter rollback & disposal', () => {
    using model = new Sequential(new Linear(4, 3), new Linear(3, 2))
    using x = ones([2, 4])
    using y = array([0, 1], { dtype: 'int32' })

    assert.throws(() => valueAndGrad('bad', () => {}), MLXError)
    assert.throws(() => valueAndGrad(model, 'bad'), MLXError)

    // Freeze first layer -> gradients only contain layers.1!
    model.freeze({ keys: ['layers.0'] })
    const origW0 = model.layers[0].weight
    const origW1 = model.layers[1].weight

    // 1. Scalar loss (auto hasAux = false)
    using vagScalar = valueAndGrad(model, (bx, by) => crossEntropy(model(bx), by))
    assert.equal(vagScalar.available, true)
    assert.equal(vagScalar.disposed, false)
    const [loss1, grads1] = vagScalar(x, y)
    assert.deepEqual(grads1.layers[0], {})
    assert.deepEqual(grads1.layers[1].weight.shape, [2, 3])
    assert.equal(model.layers[0].weight, origW0)
    assert.equal(model.layers[1].weight, origW1)
    loss1.dispose()
    disposeGradTree(grads1)

    // 2. [loss, aux] tuple (auto hasAux = true)
    using vagAutoAux = valueAndGrad(model, (bx, by) => {
      const logits = model(bx)
      return [crossEntropy(logits, by), logits]
    })
    const [[loss2, aux2], grads2] = vagAutoAux(x, y)
    assert.deepEqual(aux2.shape, [2, 2])
    loss2.dispose()
    aux2.dispose()
    disposeGradTree(grads2)

    // 3. Explicit { hasAux: true } and { hasAux: false } validation
    using vagExplicitTrue = valueAndGrad(model, bx => [model(bx).sum(), scalar(7)], { hasAux: true })
    const [[l3, a3], g3] = vagExplicitTrue(x)
    assert.equal(Number(a3.item()), 7)
    l3.dispose()
    a3.dispose()
    disposeGradTree(g3)

    using vagBadTrue = valueAndGrad(model, bx => model(bx).sum(), { hasAux: true })
    assert.throws(() => vagBadTrue(x), MLXError)

    using vagExplicitFalse = valueAndGrad(model, bx => model(bx).sum(), { hasAux: false })
    const [l4, g4] = vagExplicitFalse(x)
    l4.dispose()
    disposeGradTree(g4)

    using vagBadFalse = valueAndGrad(model, bx => [model(bx).sum(), bx], { hasAux: false })
    assert.throws(() => vagBadFalse(x), MLXError)

    // 4. Exception inside lossFn MUST restore original parameters cleanly in finally!
    using vagThrows = valueAndGrad(model, () => {
      throw new Error('user boom')
    })
    assert.throws(() => vagThrows(x), /user boom/)
    assert.equal(model.layers[1].weight, origW1)

    // 5. Fully frozen model throws INVALID_RESOURCE
    model.freeze()
    assert.throws(() => vagScalar(x, y), MLXError)
    model.unfreeze()

    // 6. Disposed runner throws DISPOSED
    assert.equal(vagScalar.dispose(), true)
    assert.equal(vagScalar.dispose(), false)
    assert.equal(vagScalar.disposed, true)
    assert.throws(() => vagScalar(x, y), MLXError)
  })

  it('covers all 6 LR schedules, clipGradNorm, SGD, Adam, AdamW, Lion, and compileTrainStep', () => {
    // Schedules
    const cSched = constantSchedule(0.05)
    using cVal0 = cSched()
    using sTen = scalar(10, 'int32')
    using cVal1 = cSched(sTen)
    assert.ok(Math.abs(Number(cVal0.item()) - 0.05) < 1e-6)
    assert.ok(Math.abs(Number(cVal1.item()) - 0.05) < 1e-6)

    const expDown = exponentialDecay(0.1, 0.5, 10, { staircase: true, end: 0.04 })
    const expUp = exponentialDecay(0.01, 2.0, 5, { staircase: false, end: 0.03 })
    const expDef = exponentialDecay(0.1, 0.5)
    using e1 = expDown(25)
    using e2 = expUp(20)
    using e3 = expDef(2)
    assert.ok(Math.abs(Number(e1.item()) - 0.04) < 1e-6 && e3)
    assert.ok(Math.abs(Number(e2.item()) - 0.03) < 1e-6)

    const sDecay = stepDecay(0.1, 0.1, 5)
    using sdVal = sDecay(12)
    assert.ok(Math.abs(Number(sdVal.item()) - 0.001) < 1e-6)

    const cos1 = cosineDecay(0.1, 10, { end: 0.01 })
    const cos2 = cosineDecay(0.1, 10, {})
    const cos3 = cosineDecay(0.1, 10, 0.02)
    using csVal1 = cos1(10)
    using csVal2 = cos2(0)
    using csVal3 = cos3(10)
    assert.ok(Math.abs(Number(csVal3.item()) - 0.02) < 1e-6)
    assert.ok(Math.abs(Number(csVal1.item()) - 0.01) < 1e-6)
    assert.ok(Math.abs(Number(csVal2.item()) - 0.1) < 1e-6)

    const linSched = linearSchedule(0.0, 0.1, 10)
    using lsVal = linSched(5)
    assert.ok(Math.abs(Number(lsVal.item()) - 0.05) < 1e-6)

    const joined = joinSchedules([linSched, cos1], [10])
    using jEarly = joined(5)
    using jLate = joined(20)
    assert.ok(Math.abs(Number(jEarly.item()) - 0.05) < 1e-6)
    assert.ok(Math.abs(Number(jLate.item()) - 0.01) < 1e-6)

    assert.throws(() => joinSchedules([], []), MLXError)
    assert.throws(() => joinSchedules(['not-fn'], []), MLXError)
    assert.throws(() => joinSchedules([linSched, cos1], []), MLXError)
    assert.throws(() => joinSchedules([linSched, cos1, sDecay], [10, 5]), MLXError)

    // clipGradNorm (empty, float32, float16)
    const [emptyClipped, zeroNorm] = clipGradNorm({}, 1.0)
    assert.deepEqual(emptyClipped, {})
    assert.equal(Number(zeroNorm.item()), 0)
    zeroNorm.dispose()

    using g32 = array([3.0, 4.0])
    using g16 = array([0.0, 0.0], { dtype: 'float16' })
    const [clippedTree, totalNorm] = clipGradNorm({ a: g32, b: g16 }, 2.5)
    assert.ok(Math.abs(Number(totalNorm.item()) - 5.0) < 1e-5)
    assert.equal(clippedTree.b.dtype, 'float16')
    totalNorm.dispose()
    disposeGradTree(clippedTree)

    // Base Optimizer abstract & error paths
    assert.throws(() => new Optimizer(-1), MLXError)
    using baseOpt = new Optimizer(0.01)
    assert.equal(baseOpt.step, null)
    assert.equal(baseOpt.learningRate, null)
    assert.deepEqual(baseOpt.initSingle(), {})
    assert.throws(() => baseOpt.applySingle(), MLXError)
    assert.throws(() => baseOpt.update('not-mod', {}), MLXError)

    // SGD validation & variants (plain, momentum, dampening, nesterov, float16)
    assert.throws(() => new SGD({ momentum: -1 }), MLXError)
    assert.throws(() => new SGD({ weightDecay: -1 }), MLXError)
    assert.throws(() => new SGD({ nesterov: true, momentum: 0 }), MLXError)
    assert.throws(() => new SGD({ nesterov: true, momentum: 0.9, dampening: 0.1 }), MLXError)

    using lin16 = new Linear(4, 2, { dtype: 'float16' })
    using gLin16W = ones([2, 4], { dtype: 'float16' })
    using gLin16B = ones([2], { dtype: 'float16' })
    const gLin16 = {
      weight: gLin16W,
      bias: gLin16B
    }
    using sgdPlain = new SGD(0.01)
    using sgdDamp = new SGD({ learningRate: 0.01, momentum: 0.9, dampening: 0.2, weightDecay: 1e-3 })
    using sgdNest = new SGD(0.01, { momentum: 0.9, nesterov: true })
    sgdPlain.update(lin16, gLin16)
    sgdDamp.update(lin16, gLin16)
    sgdNest.update(lin16, gLin16)
    assert.equal(Number(sgdPlain.step.item()), 1)
    assert.ok(Number(sgdPlain.learningRate.item()) > 0)

    // Structure mismatch errors in Optimizer.applyGradients
    using pLeaf = ones([2])
    using zeroStep = scalar(0)
    sgdDamp.init({ arr: [pLeaf], obj: { w: pLeaf }, stat: 'ok' })
    assert.throws(() => sgdPlain.applyFunctional({ arr: 'not-arr' }, { arr: [pLeaf] }, { step: zeroStep, paramState: { arr: [{}] } }), MLXError)
    assert.throws(() => sgdPlain.applyFunctional({ w: 'not-tensor' }, { w: pLeaf }, { step: zeroStep, paramState: { w: {} } }), MLXError)
    assert.throws(() => sgdPlain.applyFunctional('not-obj', { w: pLeaf }, { step: zeroStep, paramState: { w: {} } }), MLXError)
    assert.throws(() => sgdPlain.applyFunctional({}, { w: pLeaf }, { step: zeroStep, paramState: {} }), MLXError)
    const [statP, statS] = sgdPlain.applyFunctional('ok', 'ok', { step: zeroStep, paramState: 'ok' })
    assert.equal(statP, 'ok')
    disposeGradTree(statS)

    // Adam, AdamW & Lion validation + float16 + schedule + weightDecay=0/nonzero
    assert.throws(() => new Adam({ betas: [0.9] }), MLXError)
    assert.throws(() => new Adam({ betas: [1.2, 0.99] }), MLXError)
    assert.throws(() => new AdamW({ weightDecay: -0.1 }), MLXError)
    assert.throws(() => new Lion({ weightDecay: -0.1 }), MLXError)

    using adam16 = new Adam({ learningRate: cos1, eps: 1e-7, biasCorrection: true })
    using adamNoBc = new Adam({ learningRate: 1e-3, biasCorrection: false })
    using adamwNoWd = new AdamW({ learningRate: 1e-3, weightDecay: 0 })
    using lionWd = new Lion({ learningRate: 1e-4, betas: [0.95, 0.98], weightDecay: 0.01 })
    using lionNoWd = new Lion()
    adam16.update(lin16, gLin16)
    adam16.update(lin16, gLin16) // second update hits cached state branch
    adamNoBc.update(lin16, gLin16)
    adamwNoWd.update(lin16, gLin16)
    lionWd.update(lin16, gLin16)
    lionNoWd.update(lin16, gLin16)

    // Also cover float32 SGD & Lion
    using lin32 = new Linear(4, 2)
    using g32W = ones([2, 4])
    using g32B = ones([2])
    sgdPlain.update(lin32, { weight: g32W, bias: g32B })
    lionNoWd.update(lin32, { weight: g32W, bias: g32B })

    assert.equal(adam16.dispose(), true)
    assert.equal(adam16.dispose(), false)

    // compileTrainStep validation, aux support, pre-initialized optimizer, traceCount === 1, and disposal
    using net = new Sequential(new Linear(4, 4), new ReLU(), new Linear(4, 2))
    using opt = new AdamW(1e-2)
    assert.throws(() => compileTrainStep('bad', opt, () => {}), MLXError)
    assert.throws(() => compileTrainStep(net, 'bad', () => {}), MLXError)
    assert.throws(() => compileTrainStep(net, opt, 'bad'), MLXError)

    net.freeze()
    assert.throws(() => compileTrainStep(net, opt, () => {}), MLXError)
    net.unfreeze()

    using bx = ones([3, 4])
    using by = array([0, 1, 0], { dtype: 'int32' })

    using stepAux = compileTrainStep(
      net,
      opt,
      (inX, inY) => {
        const logitsOut = net(inX)
        return [crossEntropy(logitsOut, inY), logitsOut]
      },
      { clipNorm: 1.0, clipEps: 1e-5, shapeless: false, hasAux: true }
    )
    using stepPreInit = compileTrainStep(
      net,
      opt,
      (inX, inY) => crossEntropy(net(inX), inY)
    )
    using preLoss = stepPreInit(bx, by)
    evalSync(preLoss)
    assert.equal(stepAux.available, true)
    assert.equal(stepAux.disposed, false)

    const [sLoss1, sLogits1] = stepAux(bx, by)
    const [sLoss2, sLogits2] = stepAux(bx, by)
    evalSync(sLoss1, sLogits1, sLoss2, sLogits2)
    assert.equal(stepAux.traceCount, 1)
    sLoss1.dispose()
    sLogits1.dispose()
    sLoss2.dispose()
    sLogits2.dispose()

    assert.equal(stepAux.dispose(), true)
    assert.equal(stepAux.dispose(), false)
    assert.equal(stepAux.disposed, true)
    assert.throws(() => stepAux(bx, by), MLXError)
  })
})
