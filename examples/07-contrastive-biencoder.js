import assert from 'node:assert/strict'
import {
  add,
  arange,
  argmax,
  array,
  clearCache,
  cosineSimilarity,
  equal,
  evalSync,
  expandDims,
  formatBytes,
  greater,
  isMetalAvailable,
  l2Normalize,
  mean,
  meanPool,
  memorySnapshot,
  mul,
  tidy
} from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  AdamW,
  Embedding,
  Module,
  MultiHeadAttention,
  RMSNorm,
  SwiGLU,
  compileTrainStep,
  cosineDecay,
  cosineSimilarityLoss,
  crossEntropy
} from '../index.js'

if (!isMetalAvailable()) {
  console.log('Skipping 07-contrastive-biencoder.js: no Apple Silicon Metal GPU device accessible.')
  process.exit(0)
}

class ContrastiveBiEncoder extends Module {
  constructor (vocabSize = 64, dims = 64, heads = 4, hiddenDims = 128) {
    super()
    this.embed = new Embedding(vocabSize, dims)
    this.norm1 = new RMSNorm(dims)
    this.attn = new MultiHeadAttention(dims, heads, { qkNorm: true, rope: true })
    this.norm2 = new RMSNorm(dims)
    this.ffn = new SwiGLU(dims, hiddenDims)
    this.outNorm = new RMSNorm(dims)
  }

  forward (tokenIds, attentionMask) {
    return tidy(() => {
      let h = this.embed(tokenIds)
      // Broadcast [B, 1, 1, L] boolean key-padding mask for bidirectional attention
      const keyMask = expandDims(expandDims(greater(attentionMask, 0), 1), 1)
      h = add(h, this.attn(this.norm1(h), { mask: keyMask }))
      h = add(h, this.ffn(this.norm2(h)))
      const pooled = meanPool(this.outNorm(h), attentionMask)
      return l2Normalize(pooled)
    })
  }
}

randomSeed(2027)
tidy(() => evalSync(randomNormal([1])))
clearCache()
const baselineMemory = memorySnapshot().active

let initialLoss = 0
let finalLoss = 0
let recallAt1 = 0
let avgPosSim = 0
let traceCount = 0

{
  // 8 semantic query-document pairs with variable padding lengths (0 = PAD)
  using queryIds = array(
    [
      [2, 3, 4, 5, 0, 0],
      [8, 9, 10, 0, 0, 0],
      [14, 15, 16, 17, 18, 0],
      [20, 21, 22, 0, 0, 0],
      [26, 27, 28, 29, 0, 0],
      [32, 33, 34, 35, 36, 37],
      [40, 41, 42, 0, 0, 0],
      [46, 47, 48, 49, 0, 0]
    ],
    { dtype: 'int32' }
  )
  using docIds = array(
    [
      [3, 5, 6, 7, 2, 0],
      [9, 11, 12, 8, 0, 0],
      [15, 18, 19, 14, 0, 0],
      [21, 23, 24, 25, 20, 0],
      [27, 29, 30, 31, 0, 0],
      [34, 37, 38, 39, 32, 0],
      [41, 43, 44, 45, 0, 0],
      [47, 49, 50, 51, 52, 46]
    ],
    { dtype: 'int32' }
  )
  using queryMask = tidy(() => greater(queryIds, 0).astype('float32'))
  using docMask = tidy(() => greater(docIds, 0).astype('float32'))
  using labels = arange(0, 8, 1, { dtype: 'int32' })
  evalSync(queryIds, docIds, queryMask, docMask, labels)

  using encoder = new ContrastiveBiEncoder(64, 64, 4, 128)
  using optimizer = new AdamW({
    learningRate: cosineDecay(1.5e-2, 15, 1e-3),
    weightDecay: 1e-2
  })

  const temperature = 12.0
  using trainStep = compileTrainStep(
    encoder,
    optimizer,
    (qIds, qMask, dIds, dMask, pairLabels) => {
      const qEmb = encoder(qIds, qMask)
      const dEmb = encoder(dIds, dMask)
      const simLogits = mul(cosineSimilarity(qEmb, dEmb, { normalized: true }), temperature)
      const lossQ2D = crossEntropy(simLogits, pairLabels)
      const lossD2Q = crossEntropy(simLogits.T, pairLabels)
      const alignLoss = cosineSimilarityLoss(qEmb, dEmb)
      return add(mul(0.5, add(lossQ2D, lossD2Q)), alignLoss)
    },
    { clipNorm: 1.0 }
  )

  for (let step = 0; step < 15; step++) {
    using loss = trainStep(queryIds, queryMask, docIds, docMask, labels)
    const val = Number(loss.item())
    if (step === 0) initialLoss = val
    if (step === 14) finalLoss = val
  }

  traceCount = trainStep.traceCount

  // Evaluate retrieval Recall@1 and positive-pair cosine alignment
  tidy(() => {
    const qEmb = encoder(queryIds, queryMask)
    const dEmb = encoder(docIds, docMask)
    const simMatrix = cosineSimilarity(qEmb, dEmb, { normalized: true })
    const top1 = argmax(simMatrix, { axis: -1 })
    recallAt1 = Number(mean(equal(top1, labels).astype('float32')).item())
    avgPosSim = 1.0 - Number(cosineSimilarityLoss(qEmb, dEmb).item())
  })
}

clearCache()
const deltaBytes = memorySnapshot().active - baselineMemory

console.log(
  `[07-contrastive-biencoder] loss ${initialLoss.toFixed(4)} -> ${finalLoss.toFixed(4)} | Recall@1=${(recallAt1 * 100).toFixed(0)}% | posCosSim=${avgPosSim.toFixed(3)} | traceCount=${traceCount} | activeDelta=${formatBytes(deltaBytes)}`
)

assert.equal(traceCount, 1)
assert.ok(finalLoss < initialLoss * 0.3, `Expected contrastive loss to drop (${initialLoss} -> ${finalLoss})`)
assert.equal(recallAt1, 1.0, 'Expected 100% top-1 query-to-document retrieval Recall@1')
assert.ok(avgPosSim > 0.8, `Expected aligned positive cosine similarity > 0.8, got ${avgPosSim}`)
assert.equal(deltaBytes, 0, `Expected 0 B active Unified Memory delta, got ${deltaBytes} B`)
