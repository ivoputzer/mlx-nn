import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import {
  add,
  clearCache,
  concat,
  evalSync,
  formatBytes,
  isMetalAvailable,
  max,
  memorySnapshot,
  slice,
  sub,
  tidy
} from 'mlx-core'
import { saveSafetensors } from 'mlx-core/io'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  KVCache,
  Module,
  MultiHeadAttention,
  QuantizedLinear,
  RMSNorm,
  SwiGLU,
  loadWeights,
  quantize
} from '../index.js'

if (!isMetalAvailable()) {
  console.log('Skipping 02-quantized-transformer-kvcache.js: no Apple Silicon Metal GPU device accessible.')
  process.exit(0)
}

class Qwen3Block extends Module {
  constructor (dims = 64, numHeads = 4, numKvHeads = 2, hiddenDims = 128) {
    super()
    this.inputLayernorm = new RMSNorm(dims)
    this.selfAttn = new MultiHeadAttention(dims, numHeads, {
      numKvHeads,
      qkNorm: true,
      rope: { base: 10000 }
    })
    this.postAttentionLayernorm = new RMSNorm(dims)
    this.mlp = new SwiGLU(dims, hiddenDims)
  }

  forward (x, options = {}) {
    return tidy(() => {
      const h = add(x, this.selfAttn(this.inputLayernorm(x), options))
      return add(h, this.mlp(this.postAttentionLayernorm(h)))
    })
  }
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-nn-qwen3-sharded-'))

try {
  randomSeed(2026)
  tidy(() => evalSync(randomNormal([1])))
  clearCache()
  const baselineMemory = memorySnapshot().active

  // 1. Export a 4-bit quantized sharded Hugging Face-style checkpoint directory
  {
    using exporter = new Qwen3Block(64, 4, 2, 128)
    quantize(exporter, { groupSize: 64, bits: 4, mode: 'affine' })
    const allFlat = exporter.flattenedParameters()

    const shard1 = {}
    const shard2 = {}
    const weightMap = {}
    for (const [k, tensor] of Object.entries(allFlat)) {
      if (k.startsWith('mlp.')) {
        shard2[k] = tensor
        weightMap[k] = 'model-00002-of-00002.safetensors'
      } else {
        shard1[k] = tensor
        weightMap[k] = 'model-00001-of-00002.safetensors'
      }
    }

    await saveSafetensors(path.join(tmpDir, 'model-00001-of-00002.safetensors'), shard1)
    await saveSafetensors(path.join(tmpDir, 'model-00002-of-00002.safetensors'), shard2)
    fs.writeFileSync(
      path.join(tmpDir, 'model.safetensors.index.json'),
      JSON.stringify({ metadata: { total_size: exporter.nbytes() }, weight_map: weightMap }, null, 2)
    )
    fs.writeFileSync(
      path.join(tmpDir, 'config.json'),
      JSON.stringify({ model_type: 'qwen3', quantization: { group_size: 64, bits: 4, mode: 'affine' } }, null, 2)
    )
  }

  // 2. Instantiate an UNQUANTIZED Qwen3Block and auto-promote to 4-bit on loadWeights()
  let maxDecodeDiff = 0
  {
    using block = new Qwen3Block(64, 4, 2, 128)
    await loadWeights(block, tmpDir, { strict: true })

    assert.ok(block.selfAttn.qProj instanceof QuantizedLinear, 'qProj should auto-promote to QuantizedLinear')
    assert.ok(block.mlp.gateProj instanceof QuantizedLinear, 'SwiGLU.gateProj should auto-promote to QuantizedLinear')

    using promptTokens = randomNormal([1, 6, 64])
    using fullReference = block(promptTokens, { mask: 'causal' })
    evalSync(fullReference)

    // Prefill 4 tokens, then decode 2 tokens autoregressively with KVCache
    using cache = new KVCache({ step: 16 })
    using prefillIn = slice(promptTokens, [0, 0, 0], [1, 4, 64])
    using step5In = slice(promptTokens, [0, 4, 0], [1, 5, 64])
    using step6In = slice(promptTokens, [0, 5, 0], [1, 6, 64])

    using prefillOut = block(prefillIn, { mask: 'causal', cache })
    using step5Out = block(step5In, { cache })
    using step6Out = block(step6In, { cache })

    maxDecodeDiff = tidy(() => {
      const incremental = concat([prefillOut, step5Out, step6Out], { axis: 1 })
      const diff = sub(fullReference, incremental).abs()
      return Number(max(diff).item())
    })

    assert.equal(cache.offset, 6)
  }

  clearCache()
  const deltaBytes = memorySnapshot().active - baselineMemory

  console.log(
    `[02-quantized-transformer-kvcache] KV-cache decode maxAbsErr=${maxDecodeDiff.toExponential(3)} | activeDelta=${formatBytes(deltaBytes)}`
  )

  assert.ok(maxDecodeDiff < 1e-4, `Expected incremental KVCache decode to match full pass (< 1e-4), got ${maxDecodeDiff}`)
  assert.equal(deltaBytes, 0, `Expected 0 B active Unified Memory delta, got ${deltaBytes} B`)
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true })
}
