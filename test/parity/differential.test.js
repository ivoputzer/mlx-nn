import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it, before, after } from 'node:test'
import { fileURLToPath } from 'node:url'
import { clearCache, evalSync, max, memorySnapshot, stack, sub, tidy } from 'mlx-core'
import { loadSafetensors } from 'mlx-core/io'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  AdamW,
  AvgPool1d,
  AvgPool2d,
  Conv1d,
  Conv2d,
  GroupNorm,
  InstanceNorm,
  LayerNorm,
  Linear,
  MaxPool1d,
  MaxPool2d,
  MultiHeadAttention,
  QuantizedLinear,
  RMSNorm,
  SwiGLU,
  crossEntropy,
  valueAndGrad
} from '../../index.js'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const ORACLE_SCRIPT = path.join(__dirname, 'oracle.py')

function findPythonWithMlx () {
  const candidates = [
    process.env.MLX_PYTHON,
    '/opt/homebrew/Caskroom/miniconda/base/bin/python',
    'python3',
    'python'
  ].filter(Boolean)

  for (const bin of candidates) {
    const probe = spawnSync(bin, ['-c', 'import mlx.core, mlx.nn, mlx.optimizers'], {
      encoding: 'utf8'
    })
    if (probe.status === 0) {
      return bin
    }
  }
  throw new Error('Could not find a Python interpreter with `mlx` installed (set MLX_PYTHON)')
}

function maxAbsErr (a, b) {
  return tidy(() => Number(max(sub(a, b).abs()).item()))
}

describe('Python mlx.nn & mlx.optimizers Differential Parity', () => {
  let tmpDir
  let bundle
  let baselineMemory
  const report = {}

  before(async () => {
    randomSeed(1)
    tidy(() => evalSync(randomNormal([1])))
    clearCache()
    baselineMemory = memorySnapshot().active
    tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-nn-parity-'))
    const fixturePath = path.join(tmpDir, 'oracle.safetensors')
    const pyBin = findPythonWithMlx()
    const res = spawnSync(pyBin, [ORACLE_SCRIPT, fixturePath], { encoding: 'utf8' })
    if (res.status !== 0) {
      throw new Error(`oracle.py failed (${res.status}):\n${res.stderr || res.stdout}`)
    }
    bundle = await loadSafetensors(fixturePath)
  })

  after(() => {
    if (bundle) bundle.dispose()
    if (tmpDir) fs.rmSync(tmpDir, { recursive: true, force: true })
    clearCache()
    const leak = memorySnapshot().active - baselineMemory
    console.log('[parity maxAbsErr summary]', report, `| activeDelta=${leak} B`)
    assert.equal(leak, 0, `Expected 0 B active Unified Memory delta in parity suite, got ${leak} B`)
  })

  it('matches mlx.nn.Linear & QuantizedLinear', () => {
    const t = bundle.tensors
    using lin = new Linear(16, 10, { bias: true })
    lin.update({ weight: t['linear.weight'], bias: t['linear.bias'] }, { disposeOld: true })
    using linOut = lin(t['linear.x'])
    // Detach shared oracle refs before lin disposes
    lin.weight = null
    lin.bias = null
    const errLin = maxAbsErr(linOut, t['linear.y'])
    report.Linear = errLin
    assert.ok(errLin <= 1e-5, `Linear maxAbsErr=${errLin}`)

    using qlin = new QuantizedLinear(64, 32, { bias: true, groupSize: 64, bits: 4, mode: 'affine' })
    qlin.update(
      {
        weight: t['qlin.weight'],
        scales: t['qlin.scales'],
        biases: t['qlin.biases'],
        bias: t['qlin.bias']
      },
      { disposeOld: true }
    )
    using qlinOut = qlin(t['qlin.x'])
    qlin.weight = null
    qlin.scales = null
    qlin.biases = null
    qlin.bias = null
    const errQlin = maxAbsErr(qlinOut, t['qlin.y'])
    report.QuantizedLinear = errQlin
    assert.ok(errQlin <= 1e-5, `QuantizedLinear maxAbsErr=${errQlin}`)
  })

  it('matches mlx.nn.Conv1d & Conv2d', () => {
    const t = bundle.tensors
    using c1 = new Conv1d(8, 6, 3, { stride: 2, padding: 1, bias: true })
    c1.update({ weight: t['conv1d.weight'], bias: t['conv1d.bias'] }, { disposeOld: true })
    using c1Out = c1(t['conv1d.x'])
    c1.weight = null
    c1.bias = null
    const errC1 = maxAbsErr(c1Out, t['conv1d.y'])
    report.Conv1d = errC1
    assert.ok(errC1 <= 1e-5, `Conv1d maxAbsErr=${errC1}`)

    using c2 = new Conv2d(4, 6, 3, { stride: 2, padding: 1, bias: true })
    c2.update({ weight: t['conv2d.weight'], bias: t['conv2d.bias'] }, { disposeOld: true })
    using c2Out = c2(t['conv2d.x'])
    c2.weight = null
    c2.bias = null
    const errC2 = maxAbsErr(c2Out, t['conv2d.y'])
    report.Conv2d = errC2
    assert.ok(errC2 <= 1e-5, `Conv2d maxAbsErr=${errC2}`)
  })

  it('matches mlx.nn.MaxPool1d, AvgPool1d, MaxPool2d & AvgPool2d', () => {
    const t = bundle.tensors
    using mp1 = new MaxPool1d(3, 2, 1)
    using ap1 = new AvgPool1d(3, 2, 1)
    using mp2 = new MaxPool2d(3, 2, 1)
    using ap2 = new AvgPool2d(3, 2, 1)

    using mp1Out = mp1(t['pool1d.x'])
    using ap1Out = ap1(t['pool1d.x'])
    using mp2Out = mp2(t['pool2d.x'])
    using ap2Out = ap2(t['pool2d.x'])

    report.MaxPool1d = maxAbsErr(mp1Out, t['maxpool1d.y'])
    report.AvgPool1d = maxAbsErr(ap1Out, t['avgpool1d.y'])
    report.MaxPool2d = maxAbsErr(mp2Out, t['maxpool2d.y'])
    report.AvgPool2d = maxAbsErr(ap2Out, t['avgpool2d.y'])

    assert.ok(report.MaxPool1d <= 1e-6)
    assert.ok(report.AvgPool1d <= 1e-6)
    assert.ok(report.MaxPool2d <= 1e-6)
    assert.ok(report.AvgPool2d <= 1e-6)
  })

  it('matches mlx.nn.RMSNorm, LayerNorm, GroupNorm & InstanceNorm', () => {
    const t = bundle.tensors
    const x = t['norm.x']

    using rms = new RMSNorm(8, { eps: 1e-5 })
    rms.update({ weight: t['rmsnorm.weight'] }, { disposeOld: true })
    using rmsOut = rms(x)
    rms.weight = null
    report.RMSNorm = maxAbsErr(rmsOut, t['rmsnorm.y'])
    assert.ok(report.RMSNorm <= 1e-5)

    using ln = new LayerNorm(8, { eps: 1e-5, affine: true, bias: true })
    ln.update({ weight: t['layernorm.weight'], bias: t['layernorm.bias'] }, { disposeOld: true })
    using lnOut = ln(x)
    ln.weight = null
    ln.bias = null
    report.LayerNorm = maxAbsErr(lnOut, t['layernorm.y'])
    assert.ok(report.LayerNorm <= 1e-5)

    using gnPt = new GroupNorm(4, 8, { eps: 1e-5, affine: true, pytorchCompatible: true })
    gnPt.update({ weight: t['groupnorm.weight'], bias: t['groupnorm.bias'] }, { disposeOld: true })
    using gnPtOut = gnPt(x)
    gnPt.weight = null
    gnPt.bias = null
    report.GroupNorm = maxAbsErr(gnPtOut, t['groupnorm_pt.y'])
    assert.ok(report.GroupNorm <= 1e-5)

    using gnLeg = new GroupNorm(4, 8, { eps: 1e-5, affine: true, pytorchCompatible: false })
    gnLeg.update({ weight: t['groupnorm.weight'], bias: t['groupnorm.bias'] }, { disposeOld: true })
    using gnLegOut = gnLeg(x)
    gnLeg.weight = null
    gnLeg.bias = null
    report.GroupNormLegacy = maxAbsErr(gnLegOut, t['groupnorm_legacy.y'])
    assert.ok(report.GroupNormLegacy <= 1e-5)

    using inorm = new InstanceNorm(8, { eps: 1e-5, affine: true })
    inorm.update({ weight: t['instancenorm.weight'], bias: t['instancenorm.bias'] }, { disposeOld: true })
    using inormOut = inorm(x)
    inorm.weight = null
    inorm.bias = null
    report.InstanceNorm = maxAbsErr(inormOut, t['instancenorm.y'])
    assert.ok(report.InstanceNorm <= 1e-5)
  })

  it('matches mlx.nn.MultiHeadAttention & SwiGLU', () => {
    const t = bundle.tensors
    using mha = new MultiHeadAttention(32, 4, { bias: true })
    mha.update(
      {
        'qProj.weight': t['mha.qProj.weight'],
        'qProj.bias': t['mha.qProj.bias'],
        'kProj.weight': t['mha.kProj.weight'],
        'kProj.bias': t['mha.kProj.bias'],
        'vProj.weight': t['mha.vProj.weight'],
        'vProj.bias': t['mha.vProj.bias'],
        'outProj.weight': t['mha.outProj.weight'],
        'outProj.bias': t['mha.outProj.bias']
      },
      { disposeOld: true }
    )
    using mhaOut = mha(t['mha.x'], { mask: 'causal' })
    for (const proj of [mha.qProj, mha.kProj, mha.vProj, mha.outProj]) {
      proj.weight = null
      proj.bias = null
    }
    report.MultiHeadAttention = maxAbsErr(mhaOut, t['mha.y'])
    assert.ok(report.MultiHeadAttention <= 1e-5, `MultiHeadAttention maxAbsErr=${report.MultiHeadAttention}`)

    using ffn = new SwiGLU(16, 32, { bias: false })
    ffn.update(
      {
        'gateProj.weight': t['swiglu.gateProj.weight'],
        'upProj.weight': t['swiglu.upProj.weight'],
        'downProj.weight': t['swiglu.downProj.weight']
      },
      { disposeOld: true }
    )
    using ffnOut = ffn(t['swiglu.x'])
    ffn.gateProj.weight = null
    ffn.upProj.weight = null
    ffn.downProj.weight = null
    report.SwiGLU = maxAbsErr(ffnOut, t['swiglu.y'])
    assert.ok(report.SwiGLU <= 1e-5, `SwiGLU maxAbsErr=${report.SwiGLU}`)
  })

  it('matches mlx.nn.losses.cross_entropy & mlx.optimizers.AdamW', () => {
    const t = bundle.tensors
    using ceIdx = crossEntropy(t['ce.logits'], t['ce.targets'])
    using ceSmooth = crossEntropy(t['ce.logits'], t['ce.targets'], { labelSmoothing: 0.1 })
    using ceProbs = crossEntropy(t['ce.logits'], t['ce.probs'])

    report.crossEntropy = Math.max(
      maxAbsErr(ceIdx, t['ce.out_idx']),
      maxAbsErr(ceSmooth, t['ce.out_smooth']),
      maxAbsErr(ceProbs, t['ce.out_probs'])
    )
    assert.ok(report.crossEntropy <= 1e-5, `crossEntropy maxAbsErr=${report.crossEntropy}`)

    let maxAdamErr = 0
    for (const [tag, bc] of [['bc_true', true], ['bc_false', false]]) {
      using lin = new Linear(12, 4, { bias: true })
      lin.update(
        {
          weight: t[`adamw.${tag}.init_w`].astype('float32'),
          bias: t[`adamw.${tag}.init_b`].astype('float32')
        },
        { disposeOld: true }
      )
      // Ensure independent copies so lin owns its own handles
      lin.apply(p => p.add(0))

      using opt = new AdamW({
        learningRate: 1e-2,
        betas: [0.9, 0.999],
        eps: 1e-8,
        weightDecay: 0.02,
        biasCorrection: bc
      })
      using vag = valueAndGrad(lin, (bx, by) => crossEntropy(lin(bx), by))

      const stepLosses = []
      try {
        for (let s = 0; s < 5; s++) {
          const [loss, grads] = vag(t['adamw.x'], t['adamw.t'])
          stepLosses.push(loss)
          opt.update(lin, grads)
          grads.weight.dispose()
          grads.bias.dispose()
        }
        using stackedLosses = stack(stepLosses)
        maxAdamErr = Math.max(
          maxAdamErr,
          maxAbsErr(stackedLosses, t[`adamw.${tag}.losses`]),
          maxAbsErr(lin.weight, t[`adamw.${tag}.final_w`]),
          maxAbsErr(lin.bias, t[`adamw.${tag}.final_b`])
        )
      } finally {
        for (const l of stepLosses) l.dispose()
      }
    }

    report.AdamW = maxAdamErr
    assert.ok(report.AdamW <= 1e-5, `AdamW maxAbsErr=${report.AdamW}`)
  })
})
