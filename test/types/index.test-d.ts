import { array, zeros, type MLXArray } from 'mlx-core'
import {
  Module,
  Linear,
  QuantizedLinear,
  Embedding,
  QuantizedEmbedding,
  Sequential,
  ModuleList,
  ModuleDict,
  RMSNorm,
  LayerNorm,
  GroupNorm,
  InstanceNorm,
  Conv1d,
  Conv2d,
  ConvTranspose1d,
  ConvTranspose2d,
  Upsample,
  MaxPool1d,
  AvgPool1d,
  MaxPool2d,
  AvgPool2d,
  RoPE,
  SinusoidalPositionalEncoding,
  KVCache,
  RotatingKVCache,
  MultiHeadAttention,
  SwiGLU,
  Dropout,
  ReLU,
  SiLU,
  GELU,
  init,
  initGlorotUniform,
  quantize,
  dequantizeModel,
  valueAndGrad,
  compileTrainStep,
  AdamW,
  SGD,
  Lion,
  cosineDecay,
  joinSchedules,
  linearSchedule,
  clipGradNorm
} from 'mlx-nn'
import { Linear as SubpathLinear } from 'mlx-nn/layers'
import { crossEntropy, mseLoss, smoothL1Loss, huberLoss } from 'mlx-nn/losses'
import { Adam as SubpathAdam } from 'mlx-nn/optimizers'
import { loadWeights, saveWeights, resolveModelDir } from 'mlx-nn/io'

class CustomBlock extends Module<(x: MLXArray) => MLXArray> {
  fc: Linear
  norm: RMSNorm

  constructor () {
    super()
    this.fc = new Linear(16, 16, { bias: false })
    this.norm = new RMSNorm(16)
  }

  forward (x: MLXArray): MLXArray {
    return this.fc(this.norm(x))
  }
}

async function verifyTypes (): Promise<void> {
  using x = zeros([2, 16])
  using yTargets = array([0, 1], { dtype: 'int32' })
  using block = new CustomBlock()

  const out: MLXArray = block(x)
  const out2: MLXArray = block.forward(x)
  void out
  void out2

  const flat: Record<string, MLXArray> = block.flattenedParameters({ trainableOnly: true })
  block.update(flat, { strict: true, disposeOld: true })
  block.setDtype('float16', { predicate: (path) => path.endsWith('weight') })
  block.freeze({ keys: ['fc.weight'] }).unfreeze()
  const frozen: boolean = block.isFrozen()
  void frozen

  using seq = new Sequential(new SubpathLinear(16, 32), new ReLU(), new SiLU(), new GELU({ approximate: 'tanh' }))
  const seqOut: MLXArray = seq(x)
  void seqOut

  using list = new ModuleList([new Linear(16, 16)])
  list.push(new Linear(16, 16))
  const firstItem: Linear | undefined = list.at(0)
  void firstItem

  using dict = new ModuleDict({ proj: new Linear(16, 16) })
  const proj: Linear | undefined = dict.get('proj')
  void proj

  using emb = new Embedding(128, 64)
  using qEmb: QuantizedEmbedding = emb.toQuantized({ groupSize: 64, bits: 4, mode: 'affine' })
  using qLin: QuantizedLinear = new Linear(64, 32).toQuantized()
  quantize(block, { groupSize: 64, bits: 4 })
  dequantizeModel(block)
  void qEmb
  void qLin

  using ln = new LayerNorm(16)
  using gn = new GroupNorm(4, 16)
  using inorm = new InstanceNorm(16, { affine: true })
  using c1 = new Conv1d(16, 32, 3, { padding: 1 })
  using c2 = new Conv2d(16, 32, [3, 3], { stride: [1, 1] })
  using ct1 = new ConvTranspose1d(32, 16, 4, { stride: 2 })
  using ct2 = new ConvTranspose2d(32, 16, 4, { stride: 2 })
  using up = new Upsample({ scaleFactor: 2, mode: 'nearest' })
  using mp1 = new MaxPool1d(2)
  using ap1 = new AvgPool1d(2)
  using mp2 = new MaxPool2d([2, 2])
  using ap2 = new AvgPool2d(2, { stride: 2 })
  using rope = new RoPE(16)
  using spe = new SinusoidalPositionalEncoding(16)
  using kv = new KVCache({ step: 128 })
  using rkv = new RotatingKVCache({ maxSize: 64, keep: 4 })
  using mha = new MultiHeadAttention(64, 4, { numKvHeads: 2, qkNorm: true, rope: true })
  using ffn = new SwiGLU(64, 128)
  using drop = new Dropout(0.1)
  void [ln, gn, inorm, c1, c2, ct1, ct2, up, mp1, ap1, mp2, ap2, rope, spe, kv, rkv, mha, ffn, drop]

  const w1: MLXArray = init.glorotUniform([16, 16], { seed: 42 })
  const initFn = initGlorotUniform({ gain: 1.0 })
  const w2: MLXArray = initFn([16, 16])
  void [w1, w2]

  const ce: MLXArray = crossEntropy(x, yTargets, { labelSmoothing: 0.1 })
  const mse: MLXArray = mseLoss(x, x)
  const sl1: MLXArray = smoothL1Loss(x, x, { beta: 0.5 })
  const hub: MLXArray = huberLoss(x, x)
  void [ce, mse, sl1, hub]

  const sched = joinSchedules([linearSchedule(0, 1e-3, 10), cosineDecay(1e-3, 90)], [10])
  using opt = new AdamW({ learningRate: sched, weightDecay: 0.01 })
  using sgd = new SGD(1e-2, { momentum: 0.9, nesterov: true })
  using lion = new Lion({ learningRate: 1e-4 })
  using subAdam = new SubpathAdam(1e-3)
  void [sgd, lion, subAdam]

  using vag = valueAndGrad(block, (inp: MLXArray) => mseLoss(block(inp), inp))
  const [loss, grads] = vag(x)
  const [clipped, norm] = clipGradNorm(grads, 1.0)
  opt.update(block, clipped)
  void [loss, norm]

  using vagAux = valueAndGrad(
    block,
    (inp: MLXArray): [MLXArray, MLXArray] => {
      const pred = block(inp)
      return [mseLoss(pred, inp), pred]
    },
    { hasAux: true }
  )
  const [[lossA, auxA], gradsA] = vagAux(x)
  void [lossA, auxA, gradsA]

  using step = compileTrainStep(block, opt, (inp: MLXArray) => mseLoss(block(inp), inp), { clipNorm: 1.0 })
  const stepLoss: MLXArray = step(x)
  const traces: number = step.traceCount
  void [stepLoss, traces]

  const dir: string = resolveModelDir('.')
  await saveWeights(block, `${dir}/tmp.safetensors`)
  await loadWeights(block, `${dir}/tmp.safetensors`, { strict: true, dtype: 'float32' })
}

void verifyTypes
