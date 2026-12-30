import assert from 'node:assert/strict'
import { clearCache, evalSync, formatBytes, isMetalAvailable, memorySnapshot, tidy } from 'mlx-core'
import { randomNormal, randomRandint, randomSeed } from 'mlx-core/random'
import {
  AdamW,
  Linear,
  RMSNorm,
  Sequential,
  SiLU,
  compileTrainStep,
  cosineDecay,
  crossEntropy
} from '../index.js'

if (!isMetalAvailable()) {
  console.log('Skipping 01-mlp-compiled-train.js: no Apple Silicon Metal GPU device accessible.')
  process.exit(0)
}

randomSeed(42)
tidy(() => evalSync(randomNormal([1])))
clearCache()
const baselineMemory = memorySnapshot().active

let initialLoss = 0
let finalLoss = 0
let traceCount = 0

{
  using x = randomNormal([64, 32])
  using y = randomRandint(0, 4, [64], { dtype: 'int32' })
  evalSync(x, y)

  using model = new Sequential(
    new Linear(32, 64),
    new RMSNorm(64),
    new SiLU(),
    new Linear(64, 4)
  )

  const schedule = cosineDecay(2e-2, 40, 1e-4)
  using optimizer = new AdamW({ learningRate: schedule, weightDecay: 1e-2 })
  using trainStep = compileTrainStep(
    model,
    optimizer,
    (bx, by) => crossEntropy(model(bx), by),
    { clipNorm: 1.0 }
  )

  for (let step = 0; step < 40; step++) {
    using loss = trainStep(x, y)
    const lossVal = Number(loss.item())
    if (step === 0) initialLoss = lossVal
    if (step === 39) finalLoss = lossVal
  }

  traceCount = trainStep.traceCount
}

clearCache()
const deltaBytes = memorySnapshot().active - baselineMemory

console.log(
  `[01-mlp-compiled-train] loss ${initialLoss.toFixed(4)} -> ${finalLoss.toFixed(4)} | traceCount=${traceCount} | activeDelta=${formatBytes(deltaBytes)}`
)

assert.equal(traceCount, 1, 'Expected fixed-shape compileTrainStep to trace exactly once')
assert.ok(finalLoss < initialLoss * 0.25, `Expected compiled training loss to drop significantly (${initialLoss} -> ${finalLoss})`)
assert.equal(deltaBytes, 0, `Expected 0 B active Unified Memory delta, got ${deltaBytes} B`)
