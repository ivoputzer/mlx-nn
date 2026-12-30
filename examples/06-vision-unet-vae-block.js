import assert from 'node:assert/strict'
import {
  add,
  clearCache,
  concat,
  evalSync,
  formatBytes,
  isMetalAvailable,
  max,
  memorySnapshot,
  sub,
  tidy
} from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  AdamW,
  Conv2d,
  ConvTranspose2d,
  Dropout,
  GroupNorm,
  MaxPool2d,
  Module,
  Sequential,
  SiLU,
  Upsample,
  huberLoss,
  valueAndGrad
} from '../index.js'

if (!isMetalAvailable()) {
  console.log('Skipping 06-vision-unet-vae-block.js: no Apple Silicon Metal GPU device accessible.')
  process.exit(0)
}

class MiniUNetAutoencoder extends Module {
  constructor (inChannels = 3, baseChannels = 16) {
    super()
    this.encConv = new Sequential(
      new Conv2d(inChannels, baseChannels, 3, { padding: 1 }),
      new GroupNorm(4, baseChannels),
      new SiLU()
    )
    this.downPool = new MaxPool2d(2)

    this.bottleneck = new Sequential(
      new Conv2d(baseChannels, baseChannels * 2, 3, { padding: 1 }),
      new GroupNorm(8, baseChannels * 2),
      new SiLU(),
      new Dropout(0.15)
    )

    this.upDeconv = new ConvTranspose2d(baseChannels * 2, baseChannels, 2, { stride: 2 })
    this.upNearest = new Upsample({ scaleFactor: 2, mode: 'nearest' })

    this.decConv = new Sequential(
      new Conv2d(baseChannels * 2, baseChannels, 3, { padding: 1 }),
      new GroupNorm(4, baseChannels),
      new SiLU(),
      new Conv2d(baseChannels, inChannels, 1)
    )
  }

  forward (img) {
    return tidy(() => {
      const skip = this.encConv(img)
      const pooled = this.downPool(skip)
      const mid = this.bottleneck(pooled)
      const up = add(this.upDeconv(mid), this.upNearest(pooled))
      return this.decConv(concat([up, skip], { axis: -1 }))
    })
  }
}

randomSeed(32)
tidy(() => evalSync(randomNormal([1])))
clearCache()
const baselineMemory = memorySnapshot().active

let startLoss = 0
let evalLoss = 0
let trainModeDiff = 0
let evalModeDiff = 0

{
  using cleanImages = randomNormal([2, 32, 32, 3])
  using noisyImages = tidy(() => add(cleanImages, randomNormal([2, 32, 32, 3]).mul(0.35)))
  evalSync(cleanImages, noisyImages)

  using unet = new MiniUNetAutoencoder(3, 16)
  unet.train()

  // Verify stochastic Dropout variance in train() mode
  {
    using outA = unet(noisyImages)
    using outB = unet(noisyImages)
    trainModeDiff = tidy(() => Number(max(sub(outA, outB).abs()).item()))
  }

  using optimizer = new AdamW({ learningRate: 1e-2, weightDecay: 1e-3 })
  using lossAndGrad = valueAndGrad(unet, (inp, tgt) => huberLoss(unet(inp), tgt, { beta: 0.5 }))

  for (let step = 0; step < 16; step++) {
    const [loss, grads] = lossAndGrad(noisyImages, cleanImages)
    try {
      optimizer.update(unet, grads)
      evalSync(loss)
      if (step === 0) startLoss = Number(loss.item())
    } finally {
      loss.dispose()
      const disposeTree = node => {
        if (!node || typeof node !== 'object') return
        if (typeof node.dispose === 'function') {
          node.dispose()
          return
        }
        for (const v of Object.values(node)) disposeTree(v)
      }
      disposeTree(grads)
    }
  }

  // Switch to eval() mode: Dropout becomes deterministic identity
  unet.eval()
  {
    using evalOutA = unet(noisyImages)
    using evalOutB = unet(noisyImages)
    assert.deepEqual(evalOutA.shape, [2, 32, 32, 3])
    evalModeDiff = tidy(() => Number(max(sub(evalOutA, evalOutB).abs()).item()))
    evalLoss = tidy(() => Number(huberLoss(evalOutA, cleanImages, { beta: 0.5 }).item()))
  }
}

clearCache()
const deltaBytes = memorySnapshot().active - baselineMemory

console.log(
  `[06-vision-unet-vae-block] huberLoss ${startLoss.toFixed(4)} -> ${evalLoss.toFixed(4)} | trainDiff=${trainModeDiff.toFixed(3)} | evalDiff=${evalModeDiff} | activeDelta=${formatBytes(deltaBytes)}`
)

assert.ok(trainModeDiff > 0, 'Expected Dropout to be active in unet.train() mode')
assert.equal(evalModeDiff, 0, 'Expected deterministic output in unet.eval() mode')
assert.ok(evalLoss < startLoss * 0.65, `Expected denoising loss to drop (${startLoss} -> ${evalLoss})`)
assert.equal(deltaBytes, 0, `Expected 0 B active Unified Memory delta, got ${deltaBytes} B`)
