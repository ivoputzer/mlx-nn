import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import {
  add,
  clearCache,
  evalSync,
  formatBytes,
  isMetalAvailable,
  matmul,
  max,
  memorySnapshot,
  mul,
  sub,
  tidy,
  zeros
} from 'mlx-core'
import { loadSafetensors } from 'mlx-core/io'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  AdamW,
  Module,
  MultiHeadAttention,
  QuantizedLinear,
  RMSNorm,
  SwiGLU,
  compileTrainStep,
  cosineDecay,
  init,
  loadWeights,
  mseLoss,
  quantize,
  saveWeights
} from '../index.js'

if (!isMetalAvailable()) {
  console.log('Skipping 03-qlora-adapter-surgery.js: no Apple Silicon Metal GPU device accessible.')
  process.exit(0)
}

class LoRALinear extends Module {
  constructor (baseLayer, { rank = 4, alpha = 8 } = {}) {
    super()
    this.base = baseLayer
    this.base.freeze()
    this.loraA = init.normal([baseLayer.inDims, rank], { std: 1 / Math.sqrt(baseLayer.inDims) })
    this.loraB = zeros([rank, baseLayer.outDims])
    Object.defineProperty(this, 'scale', { value: alpha / rank, enumerable: false })
  }

  forward (x) {
    return tidy(() => {
      const baseOut = this.base(x)
      const delta = mul(matmul(matmul(x, this.loraA), this.loraB), this.scale)
      return add(baseOut, delta)
    })
  }

  merge () {
    const dense = this.base.toLinear({ dtype: 'float32' })
    const mergedWeight = tidy(() =>
      add(dense.weight, mul(matmul(this.loraB.T, this.loraA.T), this.scale))
    )
    dense.update({ weight: mergedWeight }, { disposeOld: true })
    return dense
  }
}

class MiniTransformerBlock extends Module {
  constructor (dims = 128, heads = 4, hiddenDims = 256) {
    super()
    this.norm1 = new RMSNorm(dims)
    this.attn = new MultiHeadAttention(dims, heads, { numKvHeads: 2, rope: true })
    this.norm2 = new RMSNorm(dims)
    this.mlp = new SwiGLU(dims, hiddenDims)
  }

  forward (x) {
    return tidy(() => {
      const h = add(x, this.attn(this.norm1(x), { mask: 'causal' }))
      return add(h, this.mlp(this.norm2(h)))
    })
  }
}

function injectLoRA (block, rank = 4, alpha = 8) {
  block.attn.qProj = new LoRALinear(block.attn.qProj, { rank, alpha })
  block.attn.vProj = new LoRALinear(block.attn.vProj, { rank, alpha })
  block.mlp.downProj = new LoRALinear(block.mlp.downProj, { rank, alpha })
  return block
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-nn-qlora-'))

try {
  randomSeed(7)
  tidy(() => evalSync(randomNormal([1])))
  clearCache()
  const baselineMemory = memorySnapshot().active

  let totalParams = 0
  let trainableParams = 0
  let startLoss = 0
  let endLoss = 0
  let reloadErr = 0
  let mergeErr = 0

  {
    using x = randomNormal([4, 8, 128])
    using target = randomNormal([4, 8, 128])
    evalSync(x, target)

    // 1. Build float block -> quantize in-place to 4-bit -> freeze all base parameters
    using model = new MiniTransformerBlock(128, 4, 256)
    quantize(model, { bits: 4, groupSize: 64, mode: 'affine' })
    model.freeze()

    const baseCheckpoint = path.join(tmpDir, 'base-q4.safetensors')
    await saveWeights(model, baseCheckpoint)

    // 2. Inject trainable rank-4 LoRA adapters around frozen 4-bit projections
    injectLoRA(model, 4, 8)
    assert.ok(model.attn.qProj.base instanceof QuantizedLinear)

    const frozenQWeightRef = model.attn.qProj.base.weight
    const frozenDownScalesRef = model.mlp.downProj.base.scales

    totalParams = model.numParameters()
    trainableParams = model.numParameters({ trainableOnly: true })
    assert.ok(trainableParams < totalParams * 0.2)

    // 3. Compile 20 QLoRA fine-tuning steps (AdamW + cosineDecay + clipNorm)
    using optimizer = new AdamW({
      learningRate: cosineDecay(3e-2, 20, 1e-3),
      weightDecay: 1e-2
    })
    using trainStep = compileTrainStep(
      model,
      optimizer,
      (bx, by) => mseLoss(model(bx), by),
      { clipNorm: 1.0 }
    )

    for (let step = 0; step < 20; step++) {
      using loss = trainStep(x, target)
      const val = Number(loss.item())
      if (step === 0) startLoss = val
      if (step === 19) endLoss = val
    }

    assert.equal(trainStep.traceCount, 1)
    assert.equal(model.attn.qProj.base.weight, frozenQWeightRef, 'Frozen 4-bit base weight handle must never mutate')
    assert.equal(model.mlp.downProj.base.scales, frozenDownScalesRef, 'Frozen 4-bit scales handle must never mutate')

    // 4. Save ONLY the tiny trainable LoRA adapter dictionary & reload onto a fresh base block
    const adapterPath = path.join(tmpDir, 'adapters.safetensors')
    await saveWeights(model, adapterPath, {
      trainableOnly: true,
      metadata: { lora_rank: '4', lora_alpha: '8' }
    })

    using adapterBundle = await loadSafetensors(adapterPath)
    const adapterKeys = Object.keys(adapterBundle.tensors)
    assert.equal(adapterKeys.length, 6)
    assert.ok(adapterKeys.every(k => k.endsWith('.loraA') || k.endsWith('.loraB')))

    using expectedOut = model(x)
    evalSync(expectedOut)

    using reloaded = new MiniTransformerBlock(128, 4, 256)
    await loadWeights(reloaded, baseCheckpoint, { strict: true })
    reloaded.freeze()
    injectLoRA(reloaded, 4, 8)
    await loadWeights(reloaded, adapterPath, { strict: false })

    using reloadedOut = reloaded(x)
    reloadErr = tidy(() => Number(max(sub(expectedOut, reloadedOut).abs()).item()))

    // 5. Merge a LoRA adapter back into a dense Linear projection and verify numerical equivalence
    using unmergedProjOut = model.attn.qProj(x)
    using mergedLinear = model.attn.qProj.merge()
    using mergedProjOut = mergedLinear(x)
    mergeErr = tidy(() => Number(max(sub(unmergedProjOut, mergedProjOut).abs()).item()))
  }

  clearCache()
  const deltaBytes = memorySnapshot().active - baselineMemory

  console.log(
    `[03-qlora-adapter-surgery] trainable=${trainableParams}/${totalParams} | loss ${startLoss.toFixed(4)} -> ${endLoss.toFixed(4)} | reloadErr=${reloadErr} | mergeErr=${mergeErr.toExponential(2)} | activeDelta=${formatBytes(deltaBytes)}`
  )

  assert.ok(endLoss < startLoss * 0.75, `Expected QLoRA loss to decrease (${startLoss} -> ${endLoss})`)
  assert.equal(reloadErr, 0)
  assert.ok(mergeErr < 1e-4, `Expected merged LoRA projection parity (< 1e-4), got ${mergeErr}`)
  assert.equal(deltaBytes, 0, `Expected 0 B active Unified Memory delta, got ${deltaBytes} B`)
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true })
}
