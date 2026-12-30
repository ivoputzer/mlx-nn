# `mlx-nn` Examples

Self-contained, offline Apple Silicon Metal GPU showcases built on `mlx-nn` and `mlx-core`. Every example runs with synthetic weights/inputs in `< 0.5 s`, checks `isMetalAvailable()` gracefully, asserts numerical & structural invariants via `node:assert/strict`, and verifies `0 B` active Unified Memory drift after `clearCache()`.

Run all 7 examples end-to-end via:

```bash
npm run test:examples
```

## Catalog (`01`–`07`)

| Example | Blueprint For | Key Surface Exercised |
| :--- | :--- | :--- |
| [`01-mlp-compiled-train.js`](./01-mlp-compiled-train.js) | Core training loop | `Sequential`, `Linear`, `RMSNorm`, `SiLU`, `crossEntropy`, `cosineDecay`, `AdamW`, `compileTrainStep` (`traceCount === 1`) |
| [`02-quantized-transformer-kvcache.js`](./02-quantized-transformer-kvcache.js) | `mlx-lm` decode | `MultiHeadAttention` (GQA + QK-Norm + RoPE), `SwiGLU`, `KVCache`, auto-quantized `loadWeights` |
| [`03-qlora-adapter-surgery.js`](./03-qlora-adapter-surgery.js) | `mlx-lora` | `quantize`, `freeze()`, `trainableParameters()`, custom `LoRALinear` injection & `.merge()`, `saveWeights({ trainableOnly: true })` |
| [`04-safetensors-sharded-roundtrip.js`](./04-safetensors-sharded-roundtrip.js) | `mlx-nn/io` | 2-shard `model.safetensors.index.json` + `config.json`, `sanitize` HF key remapping, tied `Embedding.asLinear`, `QuantizedEmbedding` auto-promotion |
| [`05-whisper-conv-audio-encoder.js`](./05-whisper-conv-audio-encoder.js) | `mlx-whisper` / `mlx-tts` | `stftMagnitude` log-Mel frontend, 2-layer `Conv1d` stem, `GELU`, `SinusoidalPositionalEncoding`, `LayerNorm`, `ConvTranspose1d`, `InstanceNorm` |
| [`06-vision-unet-vae-block.js`](./06-vision-unet-vae-block.js) | `mlx-ocr` / `mlx-image` | `Conv2d`, `GroupNorm`, `MaxPool2d`, `ConvTranspose2d`, `Upsample`, `Dropout` (`train()` vs `eval()`), `huberLoss` (`smoothL1Loss`) |
| [`07-contrastive-biencoder.js`](./07-contrastive-biencoder.js) | `mlx-embeddings` | `Embedding`, `RoPE` `MultiHeadAttention`, masked `meanPool` + `l2Normalize`, symmetric InfoNCE `crossEntropy` + `cosineSimilarityLoss` |
