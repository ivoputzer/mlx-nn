import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fuzz, test } from 'yieldx'
import {
  array,
  clearCache,
  concat,
  evalSync,
  isfinite,
  max,
  memorySnapshot,
  slice,
  sub,
  tidy
} from 'mlx-core'
import { randomNormal, randomRandint, randomSeed } from 'mlx-core/random'
import {
  AdamW,
  Embedding,
  KVCache,
  Linear,
  Module,
  ModuleDict,
  ModuleList,
  MultiHeadAttention,
  QuantizedEmbedding,
  QuantizedLinear,
  RMSNorm,
  RotatingKVCache,
  Sequential,
  SwiGLU,
  binaryCrossEntropy,
  compileTrainStep,
  cosineSimilarityLoss,
  crossEntropy,
  dequantizeModel,
  loadWeights,
  mseLoss,
  quantize,
  saveWeights,
  smoothL1Loss,
  valueAndGrad
} from '../../index.js'

function createMulberry32 (seed) {
  let t = seed >>> 0
  return () => {
    t = (t + 0x6D2B79F5) >>> 0
    let x = Math.imul(t ^ (t >>> 15), 1 | t)
    x ^= x + Math.imul(x ^ (x >>> 7), 61 | x)
    return ((x ^ (x >>> 14)) >>> 0) / 4294967296
  }
}

function pick (rng, items) {
  return items[Math.floor(rng() * items.length)]
}

function randInt (rng, low, highInclusive) {
  return low + Math.floor(rng() * (highInclusive - low + 1))
}

const SEEDS = Array.from({ length: 24 }, (_, idx) => 1001 + idx * 37)

class FuzzCompositeNet extends Module {
  constructor (vocabSize, dims, hiddenDims, outClasses, bias) {
    super()
    this.embed = new Embedding(vocabSize, dims)
    this.blocks = new ModuleList([
      new SwiGLU(dims, hiddenDims, { bias }),
      new RMSNorm(dims)
    ])
    this.heads = new ModuleDict({
      cls: new Linear(dims, outClasses, { bias }),
      aux: new Linear(dims, dims, { bias: false })
    })
  }

  forward (tokenIds) {
    return tidy(() => {
      let h = this.embed(tokenIds)
      for (const b of this.blocks) {
        h = b(h)
      }
      const aux = this.heads.get('aux')(h)
      return this.heads.get('cls')(aux)
    })
  }
}

export default async function * () {
  randomSeed(1)
  tidy(() => evalSync(randomNormal([1])))
  clearCache()
  const suiteStartActive = memorySnapshot().active

  yield * fuzz(
    SEEDS,
    seed => `seeded parameter-tree, quantize, safetensors & loss/AdamW fuzz [seed=${seed}]`,
    async seed => {
      clearCache()
      const iterBase = memorySnapshot().active
      const rng = createMulberry32(seed)
      randomSeed(seed)

      const groupSize = pick(rng, [32, 64])
      const bits = pick(rng, [4, 8])
      const dims = groupSize * randInt(rng, 1, 2)
      const hiddenDims = groupSize * randInt(rng, 1, 2)
      const vocabSize = randInt(rng, 8, 24)
      const outClasses = groupSize
      const batch = randInt(rng, 1, 4)
      const seqLen = randInt(rng, 2, 6)
      const useBias = rng() < 0.5

      const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), `mlx-nn-fuzz-${seed}-`))
      const ckptPath = path.join(tmpDir, 'model.safetensors')

      try {
        // 1. Parameter tree, freeze/unfreeze, setDtype, quantize -> save -> auto-quantize load
        {
          using net = new FuzzCompositeNet(vocabSize, dims, hiddenDims, outClasses, useBias)
          using tokens = randomRandint(0, vocabSize, [batch, seqLen], { dtype: 'int32' })

          const totalBefore = net.numParameters()
          net.freeze({ keys: ['embed'] })
          assert.equal(net.isFrozen('embed'), true)
          assert.ok(net.numParameters({ trainableOnly: true }) < totalBefore)
          net.unfreeze()
          assert.equal(net.numParameters({ trainableOnly: true }), totalBefore)

          quantize(net, { groupSize, bits, mode: 'affine' })
          assert.ok(net.embed instanceof QuantizedEmbedding)
          assert.ok(net.heads.get('cls') instanceof QuantizedLinear)

          using qOut = net(tokens)
          evalSync(qOut)
          assert.deepEqual(qOut.shape, [batch, seqLen, outClasses])

          await saveWeights(net, ckptPath)

          using freshNet = new FuzzCompositeNet(vocabSize, dims, hiddenDims, outClasses, useBias)
          await loadWeights(freshNet, ckptPath, { strict: true })
          assert.ok(freshNet.embed instanceof QuantizedEmbedding)
          assert.ok(freshNet.blocks[0].gateProj instanceof QuantizedLinear)

          using loadedOut = freshNet(tokens)
          const diff = tidy(() => Number(max(sub(qOut, loadedOut).abs()).item()))
          assert.equal(diff, 0)

          dequantizeModel(freshNet, { dtype: 'float32' })
          assert.ok(freshNet.embed instanceof Embedding)
          assert.ok(freshNet.heads.get('cls') instanceof Linear)
        }

        // 2. KVCache & RotatingKVCache + MultiHeadAttention equivalence
        {
          const numHeads = pick(rng, [2, 4])
          const numKvHeads = pick(rng, [1, 2])
          const attnDims = numHeads * 16
          using attn = new MultiHeadAttention(attnDims, numHeads, {
            numKvHeads,
            qkNorm: rng() < 0.5,
            rope: { traditional: rng() < 0.5 }
          })
          using seqX = randomNormal([batch, seqLen, attnDims])
          using fullAttn = attn(seqX, { mask: 'causal' })
          evalSync(fullAttn)

          using kv = new KVCache({ step: 8 })
          const pieces = []
          try {
            for (let t = 0; t < seqLen; t++) {
              using stepX = slice(seqX, [0, t, 0], [batch, t + 1, attnDims])
              pieces.push(attn(stepX, { cache: kv }))
            }
            const kvDiff = tidy(() => {
              const cat = concat(pieces, { axis: 1 })
              return Number(max(sub(fullAttn, cat).abs()).item())
            })
            assert.ok(kvDiff < 1e-4, `KVCache attention mismatch: ${kvDiff}`)
          } finally {
            for (const p of pieces) p.dispose()
          }

          using rotKv = new RotatingKVCache({ maxSize: 3, keep: 1 })
          for (let t = 0; t < seqLen + 2; t++) {
            using tok = randomNormal([batch, 1, attnDims])
            using stepOut = attn(tok, { cache: rotKv })
            evalSync(stepOut)
            assert.ok(rotKv.size <= 3)
          }
          assert.equal(rotKv.offset, seqLen + 2)
        }

        // 3. Losses + AdamW + compileTrainStep finite & zero-leak check
        {
          using mlp = new Sequential(new Linear(16, 16), new Linear(16, 5))
          using bx = randomNormal([batch, 16])
          using by = randomRandint(0, 5, [batch], { dtype: 'int32' })
          using bceTargets = array(new Float32Array(batch * 5).fill(0.5), [batch, 5])

          using vag = valueAndGrad(mlp, (inX, inY) => {
            const pred = mlp(inX)
            const lCe = crossEntropy(pred, inY, { labelSmoothing: 0.05 })
            const lBce = binaryCrossEntropy(pred, bceTargets)
            const lMse = mseLoss(pred, bceTargets)
            const lSl1 = smoothL1Loss(pred, bceTargets, { beta: 0.5 })
            const lCos = cosineSimilarityLoss(pred, bceTargets)
            return lCe.add(lBce).add(lMse).add(lSl1).add(lCos)
          })

          const [eagerLoss, grads] = vag(bx, by)
          const finiteOk = tidy(() => Boolean(isfinite(eagerLoss).item()))
          eagerLoss.dispose()
          for (const arr of Object.values(mlp.flattenedParameters())) {
            assert.equal(arr.available, true)
          }
          using opt = new AdamW(1e-3)
          opt.update(mlp, grads)
          // Dispose grads tree leaves
          const disposeTree = node => {
            if (!node || typeof node !== 'object') return
            if (typeof node.dispose === 'function') {
              node.dispose()
              return
            }
            for (const v of Object.values(node)) disposeTree(v)
          }
          disposeTree(grads)
          assert.equal(finiteOk, true)

          using stepFn = compileTrainStep(mlp, opt, (inX, inY) => crossEntropy(mlp(inX), inY), { clipNorm: 1.0 })
          using l1 = stepFn(bx, by)
          using l2 = stepFn(bx, by)
          evalSync(l1, l2)
          assert.equal(stepFn.traceCount, 1)
        }
      } finally {
        fs.rmSync(tmpDir, { recursive: true, force: true })
      }

      clearCache()
      const iterDelta = memorySnapshot().active - iterBase
      assert.equal(iterDelta, 0, `Seed ${seed} leaked ${iterDelta} B of active Unified Memory`)
    }
  )

  yield test`entire fuzz suite ends with 0 B active Unified Memory delta`(() => {
    clearCache()
    assert.equal(memorySnapshot().active - suiteStartActive, 0)
  })
}
