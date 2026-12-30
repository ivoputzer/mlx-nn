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
  max,
  memorySnapshot,
  ones,
  sub,
  tidy
} from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomRandint, randomSeed, randomNormal } from 'mlx-core/random'
import {
  Embedding,
  Module,
  ModuleList,
  MultiHeadAttention,
  QuantizedEmbedding,
  QuantizedLinear,
  RMSNorm,
  SwiGLU,
  loadWeights,
  quantize
} from '../index.js'

if (!isMetalAvailable()) {
  console.log('Skipping 04-safetensors-sharded-roundtrip.js: no Apple Silicon Metal GPU device accessible.')
  process.exit(0)
}

class DecoderLayer extends Module {
  constructor (dims, heads, hiddenDims) {
    super()
    this.inputLayernorm = new RMSNorm(dims)
    this.selfAttn = new MultiHeadAttention(dims, heads, { numKvHeads: 2, qkNorm: true, rope: true })
    this.postAttentionLayernorm = new RMSNorm(dims)
    this.mlp = new SwiGLU(dims, hiddenDims)
  }

  forward (x) {
    return tidy(() => {
      const h = add(x, this.selfAttn(this.inputLayernorm(x), { mask: 'causal' }))
      return add(h, this.mlp(this.postAttentionLayernorm(h)))
    })
  }
}

class TiedMiniDecoder extends Module {
  constructor (vocabSize = 128, dims = 64, heads = 4, hiddenDims = 128) {
    super()
    this.embedTokens = new Embedding(vocabSize, dims)
    this.layers = new ModuleList([
      new DecoderLayer(dims, heads, hiddenDims),
      new DecoderLayer(dims, heads, hiddenDims)
    ])
    this.norm = new RMSNorm(dims)
  }

  forward (tokenIds) {
    return tidy(() => {
      let h = this.embedTokens(tokenIds)
      for (const layer of this.layers) {
        h = layer(h)
      }
      // Tied output projection via Embedding.asLinear / QuantizedEmbedding.asLinear
      return this.embedTokens.asLinear(this.norm(h))
    })
  }
}

function toSnakeCaseHfKey (jsKey) {
  const snake = jsKey.replace(/[A-Z]/g, ch => `_${ch.toLowerCase()}`)
  return `model.${snake}`
}

function sanitizeHfKeys (rawWeights) {
  const out = {}
  for (const [k, tensor] of Object.entries(rawWeights)) {
    // Strip redundant tied lm_head tensors when tie_word_embeddings=true
    if (k.startsWith('lm_head.')) continue
    const stripped = k.startsWith('model.') ? k.slice('model.'.length) : k
    const camel = stripped.replace(/_([a-z])/g, (_, ch) => ch.toUpperCase())
    out[camel] = tensor
  }
  return out
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-nn-sharded-hf-'))

try {
  randomSeed(2026)
  tidy(() => evalSync(randomNormal([1])))
  clearCache()
  const baselineMemory = memorySnapshot().active

  let maxLogitsErr = 0
  let modelBytes = 0

  // 1. Verify Set-deduplicated nbytes() and safe disposal on explicitly aliased/tied handles
  {
    using tiedCheck = new Module()
    const sharedWeight = ones([64, 64])
    tiedCheck.embedWeight = sharedWeight
    tiedCheck.lmHeadWeight = sharedWeight
    assert.equal(tiedCheck.numParameters(), 64 * 64)
    assert.equal(tiedCheck.nbytes(), 64 * 64 * 4)
  }

  // 2. Quantize a TiedMiniDecoder and export a 2-shard Hugging Face checkpoint directory
  {
    using tokens = randomRandint(0, 128, [2, 10], { dtype: 'int32' })
    evalSync(tokens)

    using exporter = new TiedMiniDecoder(128, 64, 4, 128)
    quantize(exporter, { bits: 4, groupSize: 64, mode: 'affine' })
    assert.ok(exporter.embedTokens instanceof QuantizedEmbedding)

    using refLogits = exporter(tokens)
    evalSync(refLogits)

    const flat = exporter.flattenedParameters()
    const shard1 = {}
    const shard2 = {}
    const weightMap = {}

    for (const [jsKey, tensor] of Object.entries(flat)) {
      const hfKey = toSnakeCaseHfKey(jsKey)
      if (jsKey.startsWith('layers.1.') || jsKey.startsWith('norm.')) {
        shard2[hfKey] = tensor
        weightMap[hfKey] = 'model-00002-of-00002.safetensors'
      } else {
        shard1[hfKey] = tensor
        weightMap[hfKey] = 'model-00001-of-00002.safetensors'
      }
    }

    // Include a redundant lm_head.weight in shard 2 to verify sanitize() disposes dropped shard tensors leak-free
    using redundantHead = ones([128, 8])
    shard2['lm_head.weight'] = redundantHead
    weightMap['lm_head.weight'] = 'model-00002-of-00002.safetensors'

    await saveSafetensors(path.join(tmpDir, 'model-00001-of-00002.safetensors'), shard1)
    await saveSafetensors(path.join(tmpDir, 'model-00002-of-00002.safetensors'), shard2)
    fs.writeFileSync(
      path.join(tmpDir, 'model.safetensors.index.json'),
      JSON.stringify({ metadata: { format: 'mlx' }, weight_map: weightMap }, null, 2)
    )
    fs.writeFileSync(
      path.join(tmpDir, 'config.json'),
      JSON.stringify(
        {
          model_type: 'qwen3',
          tie_word_embeddings: true,
          quantization: { bits: 4, group_size: 64, mode: 'affine' }
        },
        null,
        2
      )
    )

    // 3. Instantiate a fresh UNQUANTIZED float TiedMiniDecoder & load sharded checkpoint
    using loaded = new TiedMiniDecoder(128, 64, 4, 128)
    await loadWeights(loaded, tmpDir, { sanitize: sanitizeHfKeys, strict: true })

    assert.ok(loaded.embedTokens instanceof QuantizedEmbedding, 'Embedding should auto-promote to QuantizedEmbedding')
    assert.ok(loaded.layers[0].selfAttn.qProj instanceof QuantizedLinear, 'Linear should auto-promote to QuantizedLinear')
    assert.ok(loaded.layers[1].mlp.downProj instanceof QuantizedLinear, 'Shard-2 MLP should auto-promote to QuantizedLinear')

    modelBytes = loaded.nbytes()
    using loadedLogits = loaded(tokens)
    maxLogitsErr = tidy(() => Number(max(sub(refLogits, loadedLogits).abs()).item()))
  }

  clearCache()
  const deltaBytes = memorySnapshot().active - baselineMemory

  console.log(
    `[04-safetensors-sharded-roundtrip] shards=2 | modelSize=${formatBytes(modelBytes)} | maxAbsErr=${maxLogitsErr} | activeDelta=${formatBytes(deltaBytes)}`
  )

  assert.equal(maxLogitsErr, 0)
  assert.equal(deltaBytes, 0, `Expected 0 B active Unified Memory delta, got ${deltaBytes} B`)
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true })
}
