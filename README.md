# `mlx-nn`
[![cd](https://img.shields.io/github/actions/workflow/status/ivoputzer/mlx-nn/cd.yml?style=flat-square&label=cd)](https://github.com/ivoputzer/mlx-nn/actions/workflows/cd.yml)
[![dependencies](https://img.shields.io/badge/dependencies-1%20(mlx--core)-blue.svg?style=flat-square&colorB=44CC11)](package.json)
[![linter](https://img.shields.io/badge/style-neostandard-brightgreen.svg?style=flat-square)](https://github.com/neostandard/neostandard)
[![coverage](https://img.shields.io/coverallsCoverage/github/ivoputzer/mlx-nn?branch=main&style=flat-square)](https://coveralls.io/github/ivoputzer/mlx-nn?branch=main)
[![platform](https://img.shields.io/badge/platform-darwin--arm64-blue.svg?style=flat-square)](https://github.com/ml-explore/mlx)
[![node](https://img.shields.io/badge/node-24%2B-blue.svg?style=flat-square)](https://nodejs.org/docs/latest-v24.x/api)
[![version](https://img.shields.io/npm/v/mlx-nn.svg?style=flat-square&colorB=007EC6)](https://www.npmjs.com/package/mlx-nn)
[![license](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square&colorB=007EC6)](https://spdx.org/licenses/MIT)

Pure-JavaScript neural network graph, parameter-tree, differentiable loss, functional optimizer, and local Hugging Face `.safetensors` engine for Apple Silicon Node.js (`>= 24.0.0`), layered directly on **`mlx-core`**.

* **Pure ESM & Zero Native Build**: 100% modern JavaScript + TypeScript `.d.ts` declarations; single runtime dependency (`mlx-core@^1.1.0`).
* **`compile()`-Native Design**: `Module` separates graph topology from pure `MLXArray` parameter trees, fusing forward, reverse-mode autograd, gradient clipping, and optimizer updates into a single compiled Metal step.
* **Auto-Quantizing `.safetensors` Loader**: Resolves local directories, sharded `model.safetensors.index.json` checkpoints, and `~/.cache/huggingface/hub` snapshots offline—automatically promoting `Linear` / `Embedding` layers to `QuantizedLinear` / `QuantizedEmbedding` when `*.scales` weights are present.
* **Deterministic Unified Memory**: First-class Node.js `using` (`[Symbol.dispose]`) across `Module`, `KVCache`, `RotatingKVCache`, `Optimizer`, and `compileTrainStep` with deduplicated handle tracking for tied weights.

## Installation

```bash
npm install mlx-core mlx-nn
```

> Requires macOS on Apple Silicon (`darwin-arm64`) and Node.js `>= 24.0.0`.

## Quick Start — Callable `Module` & Compiled `AdamW` Training

```js
import { randomNormal, randomRandint } from 'mlx-core/random'
import {
  AdamW, Linear, RMSNorm, Sequential, SiLU,
  compileTrainStep, cosineDecay, crossEntropy
} from 'mlx-nn'

using x = randomNormal([64, 32])
using y = randomRandint(0, 4, [64], { dtype: 'int32' })

using model = new Sequential(
  new Linear(32, 64),
  new RMSNorm(64),
  new SiLU(),
  new Linear(64, 4)
)

using optimizer = new AdamW({
  learningRate: cosineDecay(1e-2, 100, 1e-4),
  weightDecay: 1e-2
})

using trainStep = compileTrainStep(
  model,
  optimizer,
  (bx, by) => crossEntropy(model(bx), by),
  { clipNorm: 1.0 }
)

for (let step = 0; step < 100; step++) {
  using loss = trainStep(x, y)
  if (step % 25 === 0) console.log(`step ${step}: loss=${loss.item().toFixed(4)}`)
}
```

## Auto-Quantizing Hugging Face Weights & `KVCache`

Pre-download any `mlx-community/*` checkpoint once with the Hugging Face CLI (`hf download mlx-community/<model>`), then load directly from local disk or snapshot cache:

```js
import { tidy } from 'mlx-core'
import { KVCache, Module, MultiHeadAttention, RMSNorm, SwiGLU } from 'mlx-nn'
import { loadWeights } from 'mlx-nn/io'

class TransformerBlock extends Module {
  constructor (dims = 512, heads = 8, kvHeads = 2) {
    super()
    this.norm1 = new RMSNorm(dims)
    this.attn = new MultiHeadAttention(dims, heads, { numKvHeads: kvHeads, qkNorm: true, rope: true })
    this.norm2 = new RMSNorm(dims)
    this.mlp = new SwiGLU(dims, dims * 4)
  }

  forward (x, opts) {
    return tidy(() => {
      const h = x.add(this.attn(this.norm1(x), opts))
      return h.add(this.mlp(this.norm2(h)))
    })
  }
}

using block = new TransformerBlock()
// Automatically promotes Linear -> QuantizedLinear if checkpoint contains *.scales
await loadWeights(block, './path/to/sharded-or-single-checkpoint')

using cache = new KVCache({ step: 256 })
// Pass { mask: 'causal', cache } during prefill, then { cache } for single-token decode
```

## Subpath Exports

| Import Path | Contents |
| :--- | :--- |
| `mlx-nn` | Complete public API (`Module`, layers, initializers, losses, `valueAndGrad`, optimizers, I/O) |
| `mlx-nn/layers` | Containers, dense/quantized layers, norms, conv/pool, `RoPE`, `KVCache`, `MultiHeadAttention`, activations, `init` |
| `mlx-nn/losses` | `crossEntropy`, `binaryCrossEntropy`, `mseLoss`, `l1Loss`, `smoothL1Loss` (`huberLoss`), `klDivLoss`, `cosineSimilarityLoss` |
| `mlx-nn/optimizers` | `valueAndGrad`, `compileTrainStep`, `clipGradNorm`, `Optimizer`, `SGD`, `Adam`, `AdamW`, `Lion`, LR schedules |
| `mlx-nn/io` | `resolveModelDir`, `loadWeights`, `saveWeights` |

## Runnable Examples

Self-contained zero-leak showcases (`01`–`07`, covering compiled MLPs, 4-bit GQA + `KVCache`, QLoRA adapter surgery, sharded `.safetensors` + tied embeddings, Whisper/TTS 1D audio convs, 2D U-Net/VAE spatial blocks, and contrastive bi-encoders) live in **[`examples/`](./examples/README.md)** (`npm run test:examples`).

## License

[MIT](./LICENSE)
