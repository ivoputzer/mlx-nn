import assert from 'node:assert/strict'
import {
  add,
  arange,
  array,
  clearCache,
  evalSync,
  formatBytes,
  isfinite,
  isMetalAvailable,
  log,
  matmul,
  maximum,
  memorySnapshot,
  min,
  tidy
} from 'mlx-core'
import { stftMagnitude } from 'mlx-core/fft'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  Conv1d,
  ConvTranspose1d,
  GELU,
  InstanceNorm,
  LayerNorm,
  LeakyReLU,
  Linear,
  Module,
  ModuleList,
  MultiHeadAttention,
  Sequential,
  SinusoidalPositionalEncoding
} from '../index.js'

if (!isMetalAvailable()) {
  console.log('Skipping 05-whisper-conv-audio-encoder.js: no Apple Silicon Metal GPU device accessible.')
  process.exit(0)
}

function buildMelFilterbank (nFreqs = 201, nMels = 80, sampleRate = 16000) {
  const hzToMel = hz => 2595 * Math.log10(1 + hz / 700)
  const melToHz = mel => 700 * (Math.pow(10, mel / 2595) - 1)
  const melMin = hzToMel(0)
  const melMax = hzToMel(sampleRate / 2)
  const melPoints = new Float32Array(nMels + 2)
  for (let i = 0; i < nMels + 2; i++) {
    melPoints[i] = melToHz(melMin + (i / (nMels + 1)) * (melMax - melMin))
  }

  const fftFreqs = new Float32Array(nFreqs)
  for (let k = 0; k < nFreqs; k++) {
    fftFreqs[k] = (k * (sampleRate / 2)) / (nFreqs - 1)
  }

  const fb = new Float32Array(nFreqs * nMels)
  for (let m = 0; m < nMels; m++) {
    const fLeft = melPoints[m]
    const fCenter = melPoints[m + 1]
    const fRight = melPoints[m + 2]
    for (let k = 0; k < nFreqs; k++) {
      const f = fftFreqs[k]
      let w = 0
      if (f >= fLeft && f <= fCenter && fCenter > fLeft) {
        w = (f - fLeft) / (fCenter - fLeft)
      } else if (f > fCenter && f <= fRight && fRight > fCenter) {
        w = (fRight - f) / (fRight - fCenter)
      }
      fb[k * nMels + m] = w
    }
  }
  return array(fb, [nFreqs, nMels])
}

class WhisperEncoderBlock extends Module {
  constructor (dims, heads) {
    super()
    this.attnLn = new LayerNorm(dims)
    this.attn = new MultiHeadAttention(dims, heads, { bias: true })
    this.mlpLn = new LayerNorm(dims)
    this.mlp = new Sequential(
      new Linear(dims, dims * 4),
      new GELU(),
      new Linear(dims * 4, dims)
    )
  }

  forward (x) {
    return tidy(() => {
      // Bidirectional encoder self-attention (unmasked across all audio frames)
      const h = add(x, this.attn(this.attnLn(x)))
      return add(h, this.mlp(this.mlpLn(h)))
    })
  }
}

class WhisperAudioPipeline extends Module {
  constructor (nMels = 80, dims = 64, heads = 4, vocoderChannels = 32) {
    super()
    this.conv1 = new Conv1d(nMels, dims, 3, { stride: 1, padding: 1 })
    this.conv2 = new Conv1d(dims, dims, 3, { stride: 2, padding: 1 })
    this.act = new GELU()
    this.posEmbed = new SinusoidalPositionalEncoding(dims)
    this.blocks = new ModuleList([
      new WhisperEncoderBlock(dims, heads),
      new WhisperEncoderBlock(dims, heads)
    ])
    this.lnPost = new LayerNorm(dims)

    // Vocoder-style transposed conv + InstanceNorm upsampling head (2x frame restoration)
    this.upsampleHead = new Sequential(
      new ConvTranspose1d(dims, vocoderChannels, 4, { stride: 2, padding: 1 }),
      new InstanceNorm(vocoderChannels, { affine: true }),
      new LeakyReLU(0.1)
    )
  }

  encode (logMel) {
    return tidy(() => {
      let x = this.act(this.conv1(logMel))
      x = this.act(this.conv2(x))
      const positions = arange(0, x.shape[1], 1, { dtype: 'int32' })
      x = add(x, this.posEmbed(positions))
      for (const block of this.blocks) {
        x = block(x)
      }
      return this.lnPost(x)
    })
  }

  forward (logMel) {
    return tidy(() => {
      const encoded = this.encode(logMel)
      const upsampled = this.upsampleHead(encoded)
      return { encoded, upsampled }
    })
  }
}

randomSeed(16000)
tidy(() => evalSync(randomNormal([1])))
clearCache()
const baselineMemory = memorySnapshot().active

let melShape = []
let encodedShape = []
let upsampledShape = []

{
  // Synthesize ~1 s (15,840 samples -> 100 exact 10 ms STFT frames) of 16 kHz multi-tone audio
  const sampleRate = 16000
  const numSamples = 15840
  const pcmData = new Float32Array(numSamples)
  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate
    pcmData[i] =
      0.5 * Math.sin(2 * Math.PI * 440 * t) +
      0.3 * Math.sin(2 * Math.PI * 1000 * t) +
      0.2 * Math.sin(2 * Math.PI * 2400 * t)
  }

  using pcm = array(pcmData, [1, numSamples])
  using melFb = buildMelFilterbank(201, 80, sampleRate)

  using logMel = tidy(() => {
    const powerSpec = stftMagnitude(pcm, {
      nFft: 400,
      hopLength: 160,
      center: true,
      power: true
    })
    const melSpec = matmul(powerSpec, melFb)
    return log(maximum(melSpec, 1e-10))
  })
  evalSync(logMel)
  melShape = logMel.shape

  using pipeline = new WhisperAudioPipeline(80, 64, 4, 32)
  const { encoded, upsampled } = pipeline(logMel)
  try {
    evalSync(encoded, upsampled)
    encodedShape = encoded.shape
    upsampledShape = upsampled.shape

    const allFinite = tidy(() =>
      Boolean(min(isfinite(encoded)).item()) && Boolean(min(isfinite(upsampled)).item())
    )
    assert.equal(allFinite, true)
  } finally {
    encoded.dispose()
    upsampled.dispose()
  }
}

clearCache()
const deltaBytes = memorySnapshot().active - baselineMemory

console.log(
  `[05-whisper-conv-audio-encoder] logMel=[${melShape.join('x')}] -> encoded=[${encodedShape.join('x')}] -> upsampled=[${upsampledShape.join('x')}] | activeDelta=${formatBytes(deltaBytes)}`
)

assert.deepEqual(melShape, [1, 100, 80])
assert.deepEqual(encodedShape, [1, 50, 64])
assert.deepEqual(upsampledShape, [1, 100, 32])
assert.equal(deltaBytes, 0, `Expected 0 B active Unified Memory delta, got ${deltaBytes} B`)
