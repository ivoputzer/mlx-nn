import assert from 'node:assert/strict'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { describe, it, before, beforeEach, afterEach } from 'node:test'
import { MLXError, clearCache, evalSync, memorySnapshot, ones, tidy, zeros } from 'mlx-core'
import { loadSafetensors, saveSafetensors } from 'mlx-core/io'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  Embedding,
  Linear,
  Module,
  QuantizedEmbedding,
  QuantizedLinear,
  loadWeights,
  quantize,
  resolveModelDir,
  saveWeights
} from '../../index.js'

describe('Local HF Cache Resolution & Auto-Quantizing Safetensors I/O', () => {
  let baseline
  let tmpRoot
  let savedHfHubCache
  let savedHfHome

  before(() => {
    randomSeed(1)
    tidy(() => evalSync(randomNormal([1])))
  })

  beforeEach(() => {
    clearCache()
    baseline = memorySnapshot().active
    tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'mlx-nn-io-unit-'))
    savedHfHubCache = process.env.HF_HUB_CACHE
    savedHfHome = process.env.HF_HOME
    delete process.env.HF_HUB_CACHE
    delete process.env.HF_HOME
  })

  afterEach(() => {
    if (savedHfHubCache === undefined) delete process.env.HF_HUB_CACHE
    else process.env.HF_HUB_CACHE = savedHfHubCache
    if (savedHfHome === undefined) delete process.env.HF_HOME
    else process.env.HF_HOME = savedHfHome

    fs.rmSync(tmpRoot, { recursive: true, force: true })
    clearCache()
    assert.equal(memorySnapshot().active - baseline, 0)
  })

  it('resolves local paths, ~ home paths, HF_HUB_CACHE, HF_HOME, and rejects path traversal', () => {
    assert.equal(resolveModelDir(tmpRoot), tmpRoot)
    assert.equal(resolveModelDir('~'), os.homedir())
    assert.equal(resolveModelDir('~/.'), os.homedir())

    // Security rejections
    assert.throws(() => resolveModelDir(''), MLXError)
    assert.throws(() => resolveModelDir('org/model\0bad'), MLXError)
    assert.throws(() => resolveModelDir('org/../etc'), MLXError)
    assert.throws(() => resolveModelDir(tmpRoot, 'bad-opts'), MLXError)
    assert.throws(() => resolveModelDir(tmpRoot, { revision: '../evil' }), MLXError)
    assert.throws(() => resolveModelDir(tmpRoot, { revision: 'a/b' }), MLXError)
    assert.throws(() => resolveModelDir(tmpRoot, { revision: '.' }), MLXError)
    assert.throws(() => resolveModelDir('not-a-valid-local-path-or-slug'), MLXError)
    assert.throws(() => resolveModelDir('./nonexistent-local-file-xyz'), MLXError)
    assert.throws(() => resolveModelDir('org/.'), MLXError)
    assert.throws(() => resolveModelDir('org/missing', { cacheDir: '' }), MLXError)

    // Default ~/.cache/huggingface/hub fallback missing message mentions `hf download`
    assert.throws(
      () => resolveModelDir('mlx-community/nonexistent-unit-test-repo-xyz'),
      err => err instanceof MLXError && err.message.includes('hf download mlx-community/nonexistent-unit-test-repo-xyz')
    )

    // Create mock HF cache structure under custom cacheDir, HF_HUB_CACHE, and HF_HOME
    const hubDir = path.join(tmpRoot, 'hf-home', 'hub')
    const repoDir = path.join(hubDir, 'models--mlx-community--tiny-test')
    const sha = 'a1b2c3d4e5f6'
    const snapDir = path.join(repoDir, 'snapshots', sha)
    fs.mkdirSync(snapDir, { recursive: true })
    fs.mkdirSync(path.join(repoDir, 'refs'), { recursive: true })
    fs.writeFileSync(path.join(repoDir, 'refs', 'main'), `${sha}\n`)

    // 1. Explicit cacheDir
    assert.equal(resolveModelDir('mlx-community/tiny-test', { cacheDir: hubDir }), snapDir)
    // 2. Direct commit SHA revision
    assert.equal(resolveModelDir('mlx-community/tiny-test', { revision: sha, cacheDir: hubDir }), snapDir)
    // 3. HF_HOME env
    process.env.HF_HOME = path.join(tmpRoot, 'hf-home')
    assert.equal(resolveModelDir('mlx-community/tiny-test'), snapDir)
    // 4. HF_HUB_CACHE env overrides HF_HOME
    process.env.HF_HUB_CACHE = hubDir
    assert.equal(resolveModelDir('mlx-community/tiny-test'), snapDir)
    // 5. ~ prefix in cacheDir
    assert.throws(() => resolveModelDir('mlx-community/missing-in-home', { cacheDir: '~/nonexistent-hf-cache-xyz' }), MLXError)

    // Corrupted ref file & missing snapshot directory
    fs.writeFileSync(path.join(repoDir, 'refs', 'corrupt-slash'), 'sub/dir')
    assert.throws(() => resolveModelDir('mlx-community/tiny-test', { revision: 'corrupt-slash', cacheDir: hubDir }), MLXError)
    fs.writeFileSync(path.join(repoDir, 'refs', 'dangling'), 'deadbeef999')
    assert.throws(() => resolveModelDir('mlx-community/tiny-test', { revision: 'dangling', cacheDir: hubDir }), MLXError)
  })

  it('saves and loads single files, directories, bundles, and in-memory maps with sanitize & dtype cast', async () => {
    class PairModel extends Module {
      constructor () {
        super()
        this.fc1 = new Linear(4, 3)
        this.fc2 = new Linear(3, 2, { bias: false })
      }
    }

    const singleFile = path.join(tmpRoot, 'single', 'model.safetensors')
    fs.mkdirSync(path.dirname(singleFile), { recursive: true })

    {
      using src = new PairModel()
      src.freeze({ keys: ['fc2'] })
      await src.saveWeights(singleFile, { metadata: { author: 'mlx-nn' } })

      const partialFile = path.join(tmpRoot, 'trainable.safetensors')
      await src.saveSafetensors(partialFile, { trainableOnly: true })

      using dst = new PairModel()
      await dst.loadWeights(path.dirname(singleFile), { strict: true, dtype: 'float16' })
      assert.equal(dst.fc1.weight.dtype, 'float16')

      // Load directly from single file path with sanitize + non-strict partial
      using dst2 = new PairModel()
      await dst2.loadSafetensors(partialFile, {
        strict: false,
        dtype: 'float32',
        sanitize: weights => ({ ...weights, 'ignored.extra': ones([1]) })
      })
    }

    // Load from SafetensorsBundle and plain tensor map (including shared tensor cast deduplication)
    {
      using bundle = await loadSafetensors(singleFile)
      using dstBundle = new PairModel()
      await loadWeights(dstBundle, bundle, { dtype: 'float32' })

      using sharedW = ones([2, 3], { dtype: 'float16' })
      class DualSameShape extends Module {
        constructor () {
          super()
          this.a = new Linear(3, 2, { bias: false })
          this.b = new Linear(3, 2, { bias: false })
        }
      }
      using dual = new DualSameShape()
      await loadWeights(dual, { 'a.weight': sharedW, 'b.weight': sharedW }, { dtype: 'float32' })
      assert.equal(dual.a.weight, dual.b.weight)
    }
  })

  it('auto-promotes Linear & Embedding across affine/mxfp4/mxfp8/nvfp4, config.json, and options.quantization', async () => {
    class AutoQuantNet extends Module {
      constructor () {
        super()
        this.emb = new Embedding(16, 64)
        this.lin = new Linear(64, 32, { bias: false })
        this.keepFloat = new Linear(32, 16, { bias: true })
      }
    }

    // 1. Shape-inferred 8-bit groupSize=32 affine without config.json
    const dirInferred = path.join(tmpRoot, 'inferred')
    fs.mkdirSync(dirInferred, { recursive: true })
    {
      using src = new AutoQuantNet()
      quantize(src, {
        groupSize: 32,
        bits: 8,
        mode: 'affine',
        predicate: p => p !== 'keepFloat'
      })
      await saveWeights(src, path.join(dirInferred, 'model.safetensors'))

      using dst = new AutoQuantNet()
      await loadWeights(dst, dirInferred)
      assert.ok(dst.emb instanceof QuantizedEmbedding)
      assert.equal(dst.emb.bits, 8)
      assert.equal(dst.emb.groupSize, 32)
      assert.ok(dst.lin instanceof QuantizedLinear)
      assert.ok(dst.keepFloat instanceof Linear)

      // Loading into already-quantized model skips re-promotion cleanly
      await loadWeights(dst, dirInferred)
    }

    // 2. Non-affine modes (mxfp4, mxfp8, nvfp4) + quantization_config + function/per-path quantization option
    for (const [mode, gs, bits] of [['mxfp4', 32, 4], ['mxfp8', 32, 8], ['nvfp4', 16, 4]]) {
      const mDir = path.join(tmpRoot, `mode-${mode}`)
      fs.mkdirSync(mDir, { recursive: true })
      using src = new Module()
      src.proj = new Linear(64, 16, { bias: false })
      quantize(src, { mode, groupSize: gs, bits })
      await saveWeights(src, path.join(mDir, 'model.safetensors'))

      using dst = new Module()
      dst.proj = new Linear(64, 16, { bias: false })
      await loadWeights(dst, path.join(mDir, 'model.safetensors'))
      assert.ok(dst.proj instanceof QuantizedLinear)
      assert.equal(dst.proj.mode, mode)
    }

    // 3. config.json quantization_config + per-layer override + explicit function & per-path options
    const cfgDir = path.join(tmpRoot, 'cfg-quant')
    fs.mkdirSync(cfgDir, { recursive: true })
    {
      using src = new Module()
      src.l1 = new Linear(64, 16, { bias: false })
      src.l2 = new Linear(64, 16, { bias: false })
      quantize(src, {
        predicate: p => (p === 'l1' ? { groupSize: 32, bits: 4 } : { groupSize: 64, bits: 8 })
      })
      await saveWeights(src, path.join(cfgDir, 'model.safetensors'))
      fs.writeFileSync(
        path.join(cfgDir, 'config.json'),
        JSON.stringify({
          quantization_config: {
            group_size: 64,
            bits: 8,
            mode: 'affine',
            l1: { groupSize: 32, bits: 4 }
          }
        })
      )

      using dst1 = new Module()
      dst1.l1 = new Linear(64, 16, { bias: false })
      dst1.l2 = new Linear(64, 16, { bias: false })
      await loadWeights(dst1, cfgDir)
      assert.equal(dst1.l1.groupSize, 32)
      assert.equal(dst1.l2.bits, 8)

      using dst2 = new Module()
      dst2.l1 = new Linear(64, 16, { bias: false })
      dst2.l2 = new Linear(64, 16, { bias: false })
      await loadWeights(dst2, path.join(cfgDir, 'model.safetensors'), {
        quantization: modPath => (modPath === 'l1' ? { groupSize: 32, bits: 4 } : null)
      })

      using dst3 = new Module()
      dst3.l1 = new Linear(64, 16, { bias: false })
      dst3.l2 = new Linear(64, 16, { bias: false })
      await loadWeights(dst3, path.join(cfgDir, 'model.safetensors'), {
        quantization: { l1: { group_size: 32, nbits: 4 }, group_size: 64, bits: 8 }
      })

      // Also cover config.json with `quantization: {}` and without quantization keys
      const plainCfgDir = path.join(tmpRoot, 'plain-cfg')
      fs.mkdirSync(plainCfgDir)
      await saveWeights(dst3, path.join(plainCfgDir, 'model.safetensors'))
      fs.writeFileSync(path.join(plainCfgDir, 'config.json'), JSON.stringify({ quantization: {} }))
      using dst4 = new Module()
      dst4.l1 = new Linear(64, 16, { bias: false })
      dst4.l2 = new Linear(64, 16, { bias: false })
      await loadWeights(dst4, plainCfgDir)

      fs.writeFileSync(path.join(plainCfgDir, 'config.json'), JSON.stringify({ model_type: 'demo' }))
      using dst5 = new Module()
      dst5.l1 = new Linear(64, 16, { bias: false })
      dst5.l2 = new Linear(64, 16, { bias: false })
      await loadWeights(dst5, plainCfgDir)

      // Custom toQuantized module without inDims/dims + non-strict unmatched .scales path
      class CustomQuantTarget extends Module {
        constructor () {
          super()
          this.weight = ones([2])
        }

        toQuantized (qOpts) {
          const upgraded = new Module()
          upgraded.weight = ones([2])
          upgraded.scales = ones([1])
          upgraded.biases = zeros([1])
          Object.defineProperty(upgraded, 'qOpts', { value: qOpts })
          return upgraded
        }
      }
      using customHolder = new Module()
      customHolder.custom = new CustomQuantTarget()
      using cW = ones([2])
      using cS = ones([1])
      using cB = zeros([1])
      using ghostS = ones([1])
      await loadWeights(
        customHolder,
        {
          'custom.weight': cW,
          'custom.scales': cS,
          'custom.biases': cB,
          'nonexistent.scales': ghostS
        },
        { strict: false }
      )
      assert.equal(customHolder.custom.qOpts.bits, 4)
      assert.equal(customHolder.custom.qOpts.groupSize, 64)
    }
  })

  it('handles sharded index edge cases, strict mismatches, and guarantees 0 B leak on every failure', async () => {
    using linWrap = new Module()
    linWrap.fc = new Linear(64, 16, { bias: true })

    // Argument validation errors
    await assert.rejects(() => loadWeights('not-mod', tmpRoot), MLXError)
    await assert.rejects(() => saveWeights('not-mod', path.join(tmpRoot, 'x.safetensors')), MLXError)
    await assert.rejects(() => loadWeights(linWrap, 12345), MLXError)
    await assert.rejects(() => loadWeights(linWrap, tmpRoot, { sanitize: 'bad' }), MLXError)
    await assert.rejects(() => loadWeights(linWrap, tmpRoot, { quantization: 123 }), MLXError)
    await assert.rejects(() => loadWeights(linWrap, tmpRoot), MLXError) // empty directory

    // Root unquantized module promotion error
    {
      using tmpFloatLin = new Linear(64, 16)
      using qSrc = tmpFloatLin.toQuantized()
      const qFile = path.join(tmpRoot, 'root-q.safetensors')
      await saveWeights(qSrc, qFile)
      using rootUnquant = new Linear(64, 16)
      await assert.rejects(() => loadWeights(rootUnquant, qFile), MLXError)
    }

    // Corrupt config.json & non-object config.json
    const badCfgDir = path.join(tmpRoot, 'bad-cfg')
    fs.mkdirSync(badCfgDir)
    await saveWeights(linWrap, path.join(badCfgDir, 'model.safetensors'))
    fs.writeFileSync(path.join(badCfgDir, 'config.json'), '{invalid-json')
    await assert.rejects(() => loadWeights(linWrap, badCfgDir), MLXError)
    fs.writeFileSync(path.join(badCfgDir, 'config.json'), '[]')
    await loadWeights(linWrap, badCfgDir)

    // Strict missing, unexpected, shape-mismatch & bad sanitize return — all must leak 0 B!
    const mismatchFile = path.join(tmpRoot, 'mismatch.safetensors')
    {
      using tA = ones([16, 64])
      using tExtra = ones([4])
      await saveSafetensors(mismatchFile, { 'fc.weight': tA, 'extra.key': tExtra })
    }
    // Missing 'fc.bias'
    await assert.rejects(() => loadWeights(linWrap, mismatchFile, { strict: true }), MLXError)
    // Sanitize dropping disk-owned extra.key and adding fc.bias succeeds cleanly
    await loadWeights(linWrap, mismatchFile, {
      strict: true,
      sanitize: ({ 'extra.key': _dropped, ...rest }) => ({ ...rest, 'fc.bias': zeros([16]) })
    })
    // Unexpected 'extra.key' when bias added via sanitize without dropping extra.key
    await assert.rejects(
      () =>
        loadWeights(linWrap, mismatchFile, {
          strict: true,
          sanitize: w => ({ ...w, 'fc.bias': zeros([16]) })
        }),
      MLXError
    )
    // Shape mismatch
    const wrongShapeFile = path.join(tmpRoot, 'wrong-shape.safetensors')
    {
      using wWrong = ones([9, 9])
      using bOk = zeros([16])
      await saveSafetensors(wrongShapeFile, { 'fc.weight': wWrong, 'fc.bias': bOk })
    }
    await assert.rejects(() => loadWeights(linWrap, wrongShapeFile, { strict: false }), MLXError)
    // Bad sanitize return
    await assert.rejects(
      () => loadWeights(linWrap, wrongShapeFile, { sanitize: () => null }),
      MLXError
    )

    // Sharded index error paths + unreferenced tensor in shard cleanup
    const shardDir = path.join(tmpRoot, 'sharded-edge')
    fs.mkdirSync(shardDir)
    {
      using w = ones([16, 64])
      using b = zeros([16])
      using unindexed = ones([5])
      await saveSafetensors(path.join(shardDir, 's1.safetensors'), {
        'fc.weight': w,
        'fc.bias': b,
        'unindexed.orphan': unindexed
      })
    }

    // 1. Corrupt index JSON
    fs.writeFileSync(path.join(shardDir, 'model.safetensors.index.json'), 'not-json')
    await assert.rejects(() => loadWeights(linWrap, shardDir), MLXError)

    // 2. Missing weight_map
    fs.writeFileSync(path.join(shardDir, 'model.safetensors.index.json'), '{}')
    await assert.rejects(() => loadWeights(linWrap, shardDir), MLXError)

    // 3. Traversal & absolute path escape in weight_map shard path
    fs.writeFileSync(
      path.join(shardDir, 'model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'fc.weight': '../outside.safetensors' } })
    )
    await assert.rejects(() => loadWeights(linWrap, shardDir), MLXError)
    fs.writeFileSync(
      path.join(shardDir, 'model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'fc.weight': '/tmp/outside.safetensors' } })
    )
    await assert.rejects(() => loadWeights(linWrap, shardDir), MLXError)

    // 4. Missing indexed tensor inside shard
    fs.writeFileSync(
      path.join(shardDir, 'model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'fc.weight': 's1.safetensors', 'missing.in.shard': 's1.safetensors' } })
    )
    await assert.rejects(() => loadWeights(linWrap, shardDir), MLXError)

    // 5. Valid shard load with unindexed tensor inside s1.safetensors -> unindexed tensor disposed cleanly!
    fs.writeFileSync(
      path.join(shardDir, 'model.safetensors.index.json'),
      JSON.stringify({ weight_map: { 'fc.weight': 's1.safetensors', 'fc.bias': 's1.safetensors' } })
    )
    await loadWeights(linWrap, shardDir, { strict: true })
  })
})
