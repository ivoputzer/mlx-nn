import assert from 'node:assert/strict'
import { describe, it, before, beforeEach, afterEach } from 'node:test'
import {
  MLXError,
  arange,
  array,
  clearCache,
  evalSync,
  eye,
  matmul,
  max,
  memorySnapshot,
  ones,
  scalar,
  sub,
  tidy,
  zeros
} from 'mlx-core'
import { randomKey, randomNormal, randomSeed } from 'mlx-core/random'
import {
  AvgPool1d,
  AvgPool2d,
  Conv1d,
  Conv2d,
  ConvTranspose1d,
  ConvTranspose2d,
  Dropout,
  ELU,
  Embedding,
  GELU,
  GLU,
  GroupNorm,
  Identity,
  InstanceNorm,
  KVCache,
  LayerNorm,
  LeakyReLU,
  Linear,
  MaxPool1d,
  MaxPool2d,
  Mish,
  Module,
  ModuleDict,
  ModuleList,
  MultiHeadAttention,
  QuantizedEmbedding,
  QuantizedLinear,
  RMSNorm,
  ReLU,
  RoPE,
  RotatingKVCache,
  Sequential,
  SiLU,
  Sigmoid,
  SinusoidalPositionalEncoding,
  SwiGLU,
  Tanh,
  Upsample,
  dequantizeModel,
  elu,
  glu,
  init,
  initConstant,
  initGlorotNormal,
  initGlorotUniform,
  initHeNormal,
  initHeUniform,
  initNormal,
  initOnes,
  initOrthogonal,
  initUniform,
  initXavierNormal,
  initXavierUniform,
  initZeros,
  leakyRelu,
  mish,
  quantize,
  swiglu
} from '../../index.js'

describe('Initializers, Containers, Layers, Quantization & KV Caches', () => {
  let baseline

  before(() => {
    randomSeed(1)
    tidy(() => evalSync(randomNormal([1])))
  })

  beforeEach(() => {
    clearCache()
    baseline = memorySnapshot().active
  })

  afterEach(() => {
    clearCache()
    assert.equal(memorySnapshot().active - baseline, 0)
  })

  it('covers all weight initializers in direct, template, Int32Array, and curried modes', () => {
    using tmplFloat = zeros([4, 4], { dtype: 'float16' })
    using tmplInt = array([[1, 2], [3, 4]], { dtype: 'int32' })
    using key = randomKey(7)

    // constant / zeros / ones
    using c1 = initConstant([2, 3], 0.25)
    using c2 = init.constant(0.5, 'float16')(tmplFloat)
    using c3 = init.constant(1.5, { dtype: 'float32' })(new Int32Array([2, 2]))
    assert.deepEqual(c1.shape, [2, 3])
    assert.equal(c2.dtype, 'float16')
    assert.equal(c3.dtype, 'float32')

    using z1 = initZeros([2, 2])
    using z2 = init.zeros('float16')([2, 2])
    using z3 = init.zeros({ dtype: 'bfloat16' })(tmplInt)
    using o1 = initOnes(tmplInt)
    using oFloat = initOnes(tmplFloat)
    assert.equal(oFloat.dtype, 'float16')
    using o2 = init.ones('float16')([2, 2])
    using o3 = init.ones()([2])
    assert.equal(z2.dtype, 'float16')
    assert.equal(z3.dtype, 'bfloat16')
    assert.equal(o1.dtype, 'float32')
    assert.equal(o2.dtype, 'float16')
    assert.deepEqual(o3.shape, [2])

    // uniform & normal
    using u1 = initUniform([4, 4], { low: -1, high: 1, seed: 10 })
    using u2 = init.uniform({ low: 0, high: 2, dtype: 'float16' })([4, 4], { key })
    using u3 = init.uniform()([2, 2], { seed: 9 })
    using u4 = init.uniform({ seed: 8 })([2, 2])
    using u5 = initUniform([2, 2])
    using n1 = initNormal([4, 4], { mean: 1, std: 0.5, key })
    using n2 = initNormal([4, 4], { loc: 0, scale: 0.2, seed: 11 })
    using n3 = init.normal({ mean: 0, std: 1, dtype: 'float32' })([4, 4], { seed: 12 })
    using n4 = init.normal({ loc: 0, scale: 1 })([4, 4])
    using n5 = initNormal([2, 2])
    using n6 = init.normal()([2, 2])
    assert.ok(u1 && u2 && u3 && u4 && u5 && n1 && n2 && n3 && n4 && n5 && n6 && z1)

    // glorot / xavier / he (2D + 3D + fan_in/fan_out + default mode)
    using gu1 = initGlorotUniform([6, 4], { gain: 1.2, seed: 1 })
    using gu2 = initXavierUniform({ gain: 1.0, dtype: 'float16' })([4, 3, 2])
    using gn1 = initGlorotNormal([6, 4], { seed: 2 })
    using gn2 = initXavierNormal({ gain: 0.8, dtype: 'float32' })([6, 4], { seed: 3 })
    using hu1 = initHeUniform([6, 4], { mode: 'fan_in', seed: 4 })
    using hu2 = init.heUniform({ mode: 'fan_out', gain: Math.SQRT2, dtype: 'float32' })([6, 4])
    using hu3 = initHeUniform([4, 4])
    using hn1 = initHeNormal([6, 4], { mode: 'fan_out', seed: 5 })
    using hn2 = init.heNormal({ mode: 'fan_in', gain: 1.0, dtype: 'float16' })([6, 4])
    using hn3 = initHeNormal([4, 4])
    assert.ok(gu1 && gu2 && gn1 && gn2 && hu1 && hu2 && hu3 && hn1 && hn2 && hn3)

    // orthogonal: tall (8x4), wide (4x8), 3D (4x2x2), gain, float16, curried
    using orthTall = initOrthogonal([8, 4], { seed: 42 })
    const errTall = tidy(() => {
      const gram = matmul(orthTall.T, orthTall)
      return Number(max(sub(gram, eye(4)).abs()).item())
    })
    assert.ok(errTall < 1e-4)

    using orthWide = initOrthogonal([4, 8], { gain: 2.0, dtype: 'float16', seed: 43 })
    assert.equal(orthWide.dtype, 'float16')
    using orth3d = init.orthogonal({ gain: 1.0, dtype: 'float32' })([4, 2, 2], { seed: 44 })
    assert.deepEqual(orth3d.shape, [4, 2, 2])

    // Error paths
    assert.throws(() => init.zeros()('not-a-shape'), MLXError)
    assert.throws(() => initZeros([-1]), MLXError)
    assert.throws(() => initUniform([2, 2], { key, seed: 1 }), MLXError)
    assert.throws(() => initGlorotUniform([4]), MLXError)
    assert.throws(() => initGlorotUniform([0, 4]), MLXError)
    assert.throws(() => initHeUniform([4, 4], { mode: 'invalid' }), MLXError)
    assert.throws(() => init.heUniform({ mode: 'invalid' }), MLXError)
    assert.throws(() => init.heNormal({ mode: 'invalid' }), MLXError)
    assert.throws(() => initOrthogonal([4]), MLXError)
    assert.throws(() => initOrthogonal([0, 4]), MLXError)
  })

  it('covers Identity, Sequential, ModuleList, and ModuleDict', () => {
    using id = new Identity()
    using x = ones([2, 4])
    assert.equal(id(x), x)

    assert.throws(() => new ModuleList('bad'), MLXError)
    assert.throws(() => new ModuleList(['not-mod']), MLXError)
    using list = new ModuleList([new Linear(4, 4)])
    list.push(new ReLU())
    assert.equal(list.length, 2)
    assert.ok(list[0] instanceof Linear)
    assert.ok(list.at(-1) instanceof ReLU)
    list[1] = new SiLU()
    assert.ok(list[1] instanceof SiLU)
    assert.throws(() => { list[1] = 'bad' }, MLXError)
    assert.throws(() => list.at(1.5), MLXError)
    assert.equal([...list].length, 2)

    assert.throws(() => new ModuleDict('bad'), MLXError)
    using dict = new ModuleDict({ a: new ReLU() })
    dict.set('b', new SiLU())
    assert.equal(dict.size, 2)
    assert.equal(dict.has('a'), true)
    assert.equal(dict.get('missing'), undefined)
    assert.deepEqual(dict.keys(), ['a', 'b'])
    assert.equal(dict.values().length, 2)
    assert.equal(dict.entries().length, 2)
    assert.equal([...dict].length, 2)
    assert.equal(dict.delete('a'), true)
    assert.equal(dict.delete('a'), false)
    assert.throws(() => dict.set('bad.dot', new ReLU()), MLXError)
    assert.throws(() => dict.set('c', 'not-mod'), MLXError)

    using seqEmpty = new Sequential()
    assert.equal(seqEmpty(x), x)
    using seq1 = new Sequential(new Linear(4, 4), new ReLU())
    using seq2 = new Sequential([new Linear(4, 4), new ReLU()])
    using y1 = seq1(x)
    using y2 = seq2(x)
    assert.deepEqual(y1.shape, [2, 4])
    assert.deepEqual(y2.shape, [2, 4])
  })

  it('covers Linear, QuantizedLinear, Embedding, QuantizedEmbedding, quantize & dequantizeModel', () => {
    using x = ones([2, 64])
    using x16 = x.astype('float16')
    using linNoBias = new Linear(64, 16, { bias: false, dtype: 'float16' })
    assert.ok(linNoBias.toString().includes('bias=false'))
    using outNoBias = linNoBias(x16)
    assert.deepEqual(outNoBias.shape, [2, 16])

    using qlDirect = new QuantizedLinear(64, 16)
    using qlAffineNoBias = new QuantizedLinear(64, 16, { bias: false })
    using qlMxfp4 = new QuantizedLinear(64, 16, { bias: false, mode: 'mxfp4' })
    using qlMxfp8 = new QuantizedLinear(64, 16, { bias: false, mode: 'mxfp8' })
    using qlNvfp4 = new QuantizedLinear(64, 16, { bias: false, mode: 'nvfp4' })
    assert.ok(qlDirect.toString().includes('groupSize=64'))
    using qlOut = qlDirect(x)
    using qlMxfpOut = qlMxfp4(x)
    assert.ok(qlMxfp8 && qlNvfp4 && qlOut && qlMxfpOut)

    using restored1 = qlDirect.toLinear({ dtype: 'float16' })
    using restored1Same = qlDirect.toLinear({ dtype: 'float32' })
    assert.equal(restored1Same.weight.dtype, 'float32')
    using restored2 = qlMxfp4.toLinear()
    using restored3 = qlAffineNoBias.toLinear()
    assert.equal(restored1.weight.dtype, 'float16')
    assert.equal(restored2.weight.dtype, 'float16')
    assert.equal(restored3.weight.dtype, 'float16')
    assert.throws(() => QuantizedLinear.fromLinear('bad'), MLXError)

    using emb = new Embedding(16, 64)
    assert.ok(emb.toString().includes('numEmbeddings=16'))
    using idx1d = array([1, 3, 5], { dtype: 'int32' })
    using idx0d = scalar(2, 'int32')
    using embOut = emb(idx1d)
    using embLinOut = emb.asLinear(x)
    assert.deepEqual(embOut.shape, [3, 64])
    assert.deepEqual(embLinOut.shape, [2, 16])

    using qeDirect = new QuantizedEmbedding(16, 64)
    using qeMxfp4 = new QuantizedEmbedding(16, 64, { mode: 'mxfp4' })
    using qeMxfp8 = new QuantizedEmbedding(16, 64, { mode: 'mxfp8' })
    using qeNvfp4 = new QuantizedEmbedding(16, 64, { mode: 'nvfp4' })
    assert.ok(qeDirect.toString().includes('numEmbeddings=16'))
    using qeOut1d = qeDirect(idx1d)
    using qeOut0d = qeDirect(idx0d)
    using qeOutMxfp = qeMxfp4(idx1d)
    using qeLin = qeDirect.asLinear(x16)
    using qeLinMxfp = qeMxfp4.asLinear(x16)
    assert.deepEqual(qeOut1d.shape, [3, 64])
    assert.deepEqual(qeOut0d.shape, [64])
    assert.deepEqual(qeLin.shape, [2, 16])
    assert.ok(qeMxfp8 && qeNvfp4 && qeOutMxfp && qeLinMxfp)

    using embBack1 = qeDirect.toEmbedding({ dtype: 'float32' })
    using embBack2 = qeMxfp4.toEmbedding()
    assert.equal(embBack1.weight.dtype, 'float32')
    assert.equal(embBack2.weight.dtype, 'float16')
    assert.throws(() => QuantizedEmbedding.fromEmbedding('bad'), MLXError)

    // quantize & dequantizeModel with predicate & modes
    class SmallLM extends Module {
      constructor () {
        super()
        this.tok = new Embedding(16, 64)
        this.fc = new Linear(64, 32)
        this.skip = new Linear(64, 16)
      }
    }
    using lm = new SmallLM()
    assert.throws(() => quantize('bad'), MLXError)
    assert.throws(() => quantize(lm, { predicate: 'bad' }), MLXError)
    assert.throws(() => dequantizeModel('bad'), MLXError)
    assert.throws(() => dequantizeModel(lm, { predicate: 'bad' }), MLXError)

    // No-op dequantize when nothing is quantized yet
    dequantizeModel(lm)

    quantize(lm, {
      mode: 'mxfp4',
      predicate: p => {
        if (p === 'skip') return false
        if (p === 'tok') return { mode: 'affine', groupSize: 64, bits: 4 }
        return true
      }
    })
    assert.ok(lm.tok instanceof QuantizedEmbedding)
    assert.ok(lm.fc instanceof QuantizedLinear)
    assert.equal(lm.fc.mode, 'mxfp4')
    assert.ok(lm.skip instanceof Linear)

    // Re-running quantize skips already-quantized layers
    quantize(lm, { predicate: p => p !== 'skip' })

    dequantizeModel(lm, { dtype: 'float16', predicate: p => p === 'fc' })
    assert.ok(lm.fc instanceof Linear)
    assert.equal(lm.fc.weight.dtype, 'float16')
    assert.ok(lm.tok instanceof QuantizedEmbedding)
    dequantizeModel(lm)
    assert.ok(lm.tok instanceof Embedding)

    // Also cover mxfp8 / nvfp4 default branches in quantize()
    using m8 = new Module()
    m8.l = new Linear(64, 16, { bias: false })
    quantize(m8, { mode: 'mxfp8' })
    using nv4 = new Module()
    nv4.l = new Linear(64, 16, { bias: false })
    quantize(nv4, { mode: 'nvfp4' })

    // Custom dummy quantized module that lacks toLinear/toEmbedding
    using customQ = new Module()
    customQ.sub = new ReLU()
    Object.defineProperty(customQ.sub, 'isQuantized', { value: true })
    dequantizeModel(customQ)
  })

  it('covers Normalizations, Convolutions, Upsample, and 1D/2D Pooling', () => {
    using x4d = ones([2, 4, 4, 8])
    using x3d = ones([2, 6, 8])

    using rms1 = new RMSNorm(8, 1e-6)
    using rms2 = new RMSNorm(8)
    assert.ok(rms1.toString().includes('eps=0.000001'))
    using rOut = rms2(x3d)

    using ln1 = new LayerNorm(8, { affine: false })
    using ln2 = new LayerNorm(8, { affine: true, bias: false })
    using ln3 = new LayerNorm(8, { eps: 1e-6, dtype: 'float16' })
    assert.ok(ln2.toString().includes('bias=false') && ln3.bias)
    using lnOut1 = ln1(x3d)
    using lnOut2 = ln2(x3d)

    assert.throws(() => new GroupNorm(3, 8), MLXError)
    using gn1 = new GroupNorm(4, 8, { affine: false, pytorchCompatible: true })
    using gn2 = new GroupNorm(4, 8, { affine: false, pytorchCompatible: false })
    using gn3 = new GroupNorm(4, 8, { affine: true, pytorchCompatible: false })
    using gn4 = new GroupNorm(4, 8, { eps: 1e-6, dtype: 'float16' })
    assert.ok(gn1.toString().includes('numGroups=4') && gn4.weight)
    using gnOut1 = gn1(x4d)
    using gnOut2 = gn2(x4d)
    using gnOut3 = gn3(x3d)
    using bad1d = ones([8])
    assert.throws(() => gn2(bad1d), MLXError)

    using in1 = new InstanceNorm(8)
    using in2 = new InstanceNorm(8, { eps: 1e-6, affine: true, dtype: 'float16' })
    assert.ok(in2.toString().includes('affine=true'))
    using inOut1 = in1(x4d)
    using inOut2 = in2(x3d)
    assert.ok(rOut && lnOut1 && lnOut2 && gnOut1 && gnOut2 && gnOut3 && inOut1 && inOut2)

    // Convolutions & Transposed Convolutions
    assert.throws(() => new Conv1d(8, 6, 3, { groups: 5 }), MLXError)
    assert.throws(() => new Conv2d(8, 6, 3, { groups: 5 }), MLXError)
    assert.throws(() => new Conv2d(8, 8, [3]), MLXError)
    assert.throws(() => new ConvTranspose1d(8, 6, 3, { groups: 5 }), MLXError)
    assert.throws(() => new ConvTranspose2d(8, 6, 3, { groups: 5 }), MLXError)

    using c1 = new Conv1d(8, 4, 3, { padding: 1, bias: false })
    using c1Full = new Conv1d(8, 4, 3, { stride: 2, dilation: 2, bias: true, dtype: 'float16' })
    using c2 = new Conv2d(8, 4, [3, 3], { stride: 1, padding: [1, 1], dilation: 1, bias: false })
    using c2Full = new Conv2d(8, 4, new Int32Array([3, 3]), { bias: true, dtype: 'float16' })
    using ct1 = new ConvTranspose1d(4, 8, 3, { stride: 2, padding: 1, outputPadding: 1, bias: true })
    using ct1NoBias = new ConvTranspose1d(4, 8, 3, { dilation: 1, bias: false, dtype: 'float16' })
    using ct2 = new ConvTranspose2d(4, 8, 2, { stride: 2, padding: 0, dilation: 1, outputPadding: 0, bias: false })
    using ct2Full = new ConvTranspose2d(4, 8, 2, { bias: true, dtype: 'float16' })
    assert.ok(c1Full.bias && c2Full.bias && ct2Full.bias)
    using yC1 = c1(x3d)
    using yC1h = yC1.astype('float16')
    using yCt1Nb = ct1NoBias(yC1h)
    assert.ok(yCt1Nb)
    using yCt1 = ct1(yC1)
    using yC2 = c2(x4d)
    using yCt2 = ct2(yC2)
    assert.deepEqual(yCt1.shape, [2, 12, 8])
    assert.deepEqual(yCt2.shape, [2, 8, 8, 8])

    // Upsample
    assert.throws(() => new Upsample({ mode: 'bilinear' }), MLXError)
    assert.throws(() => new Upsample({ scaleFactor: [2, 2, 2] }), MLXError)
    assert.throws(() => new Upsample({ scaleFactor: 'bad' }), MLXError)
    using upInt = new Upsample()
    using up1Tuple = new Upsample({ scaleFactor: [2] })
    using up2Tuple = new Upsample({ scaleFactor: [2, 3] })
    assert.ok(upInt.toString().includes('scaleFactor=2'))
    assert.ok(up2Tuple.toString().includes('scaleFactor=[2, 3]'))
    using up3dA = upInt(x3d)
    using up3dB = up1Tuple(x3d)
    using up4dA = upInt(x4d)
    using up4dB = up1Tuple(x4d)
    using up4dC = up2Tuple(x4d)
    assert.deepEqual(up3dA.shape, [2, 12, 8])
    assert.deepEqual(up3dB.shape, [2, 12, 8])
    assert.deepEqual(up4dA.shape, [2, 8, 8, 8])
    assert.deepEqual(up4dB.shape, [2, 8, 8, 8])
    assert.deepEqual(up4dC.shape, [2, 8, 12, 8])
    assert.throws(() => up2Tuple(x3d), MLXError)
    assert.throws(() => upInt(bad1d), MLXError)

    // Pooling (fast non-overlapping path + strided/padded path + options object + errors)
    using mp1Fast = new MaxPool1d(2)
    using ap1Fast = new AvgPool1d(2)
    using mp1Opt = new MaxPool1d(3, { stride: 2, padding: 1 })
    using ap1Opt = new AvgPool1d(3, {})
    using mp1Pos = new MaxPool1d(3, 2, 1)
    using ap1Pos = new AvgPool1d(3, 2, 1)
    using mp2Fast = new MaxPool2d(2)
    using ap2Fast = new AvgPool2d(2)
    using mp2Opt = new MaxPool2d([3, 3], { stride: [2, 2], padding: [1, 1] })
    using ap2Opt = new AvgPool2d(2, {})
    using mp2Pos = new MaxPool2d(3, 2, 1)
    using ap2Pos = new AvgPool2d(3, 2, 1)
    assert.ok(mp1Fast.toString().includes('kernelSize=2') && c1.toString().includes('kernelSize=3'))
    assert.ok(ap1Fast.toString().includes('kernelSize=2') && c2.toString().includes('kernelSize=[3, 3]'))
    assert.ok(mp2Fast.toString().includes('kernelSize=[2, 2]') && ct1.toString().includes('outputPadding=1'))
    assert.ok(ap2Fast.toString().includes('kernelSize=[2, 2]') && ct2.toString().includes('outputPadding=[0, 0]'))

    using o1 = mp1Fast(x3d)
    using o2 = ap1Fast(x3d)
    using o3 = mp1Opt(x3d)
    using o4 = ap1Opt(x3d)
    using o5 = mp2Fast(x4d)
    using o6 = ap2Fast(x4d)
    using o7 = mp2Opt(x4d)
    using o8 = ap2Opt(x4d)
    using o9 = mp1Pos(x3d)
    using o10 = ap1Pos(x3d)
    using o11 = mp2Pos(x4d)
    using o12 = ap2Pos(x4d)
    assert.ok(o1 && o2 && o3 && o4 && o5 && o6 && o7 && o8 && o9 && o10 && o11 && o12)

    using short3d = ones([1, 1, 2])
    using short4d = ones([1, 1, 1, 2])
    assert.throws(() => mp1Fast(x4d), MLXError)
    assert.throws(() => mp1Fast(short3d), MLXError)
    assert.throws(() => mp2Fast(x3d), MLXError)
    assert.throws(() => mp2Fast(short4d), MLXError)
  })

  it('covers RoPE, SinusoidalPositionalEncoding, KVCache, RotatingKVCache, MultiHeadAttention, Activations & Dropout', () => {
    // RoPE
    assert.throws(() => new RoPE(3), MLXError)
    using rope = new RoPE(8, { traditional: true, base: 5000, scale: 1.0 })
    assert.ok(rope.toString().includes('traditional=true'))
    using rx = ones([1, 2, 4, 8])
    using ry1 = rope(rx, 2)
    using ry2 = rope(rx, { offset: 2 })
    using ry3 = rope(rx, {})
    assert.ok(ry1 && ry2 && ry3)

    // SinusoidalPositionalEncoding
    assert.throws(() => new SinusoidalPositionalEncoding(3), MLXError)
    using spe2 = new SinusoidalPositionalEncoding(2, { minFreq: 1e-3, maxFreq: 2.0, cosFirst: true, fullTurns: true, scale: 1.0 })
    using spe8 = new SinusoidalPositionalEncoding(8)
    assert.ok(spe2.toString().includes('cosFirst=true'))
    using posInt = arange(0, 4, 1, { dtype: 'int32' })
    using posFloat = arange(0, 4, 1, { dtype: 'float32' })
    using peA = spe2(posInt)
    using peB = spe8(posFloat)
    assert.deepEqual(peA.shape, [4, 2])
    assert.deepEqual(peB.shape, [4, 8])

    // KVCache & RotatingKVCache
    using kvDefault = new KVCache()
    assert.equal(kvDefault.step, 256)
    using kv = new KVCache({ step: 4 })
    using kStep = ones([1, 2, 2, 8])
    using vStep = ones([1, 2, 2, 8])
    kv.updateAndFetch(kStep, vStep)
    kv.updateAndFetch(kStep, vStep)
    assert.equal(kv.offset, 4)

    // Validation errors on KV caches
    using bad3d = ones([1, 2, 8])
    using mismatchSeq = ones([1, 2, 3, 8])
    using mismatchDim = ones([1, 2, 2, 16])
    assert.throws(() => kv.updateAndFetch(bad3d, bad3d), MLXError)
    assert.throws(() => kv.updateAndFetch(kStep, mismatchSeq), MLXError)
    assert.throws(() => kv.updateAndFetch(mismatchDim, mismatchDim), MLXError)
    kv.reset()
    assert.equal(kv.offset, 0)
    assert.equal(kv.dispose(), false)

    assert.throws(() => new RotatingKVCache({ maxSize: 2, keep: 3 }), MLXError)
    // keep = 0 (default)
    using rkv0 = new RotatingKVCache({ maxSize: 3 })
    assert.equal(rkv0.size, 0)
    rkv0.updateAndFetch(kStep, vStep)
    rkv0.updateAndFetch(kStep, vStep)
    assert.equal(rkv0.size, 3)
    assert.equal(rkv0.offset, 4)
    rkv0.reset()
    assert.equal(rkv0.size, 0)

    // keep === maxSize
    using rkvFullKeep = new RotatingKVCache({ maxSize: 2, keep: 2 })
    rkvFullKeep.updateAndFetch(kStep, vStep)
    rkvFullKeep.updateAndFetch(kStep, vStep)
    assert.equal(rkvFullKeep.size, 2)

    // 0 < keep < maxSize
    using rkvSink = new RotatingKVCache({ maxSize: 3, keep: 1 })
    rkvSink.updateAndFetch(kStep, vStep)
    rkvSink.updateAndFetch(kStep, vStep)
    assert.equal(rkvSink.size, 3)

    // MultiHeadAttention variants & errors
    assert.throws(() => new MultiHeadAttention(16, 4, { numKvHeads: 3 }), MLXError)
    assert.throws(() => new MultiHeadAttention(15, 4), MLXError)
    assert.throws(() => new MultiHeadAttention(16, 4, { qkNorm: 'bad' }), MLXError)
    assert.throws(() => new MultiHeadAttention(16, 4, { rope: 123 }), MLXError)

    using customRope = new RoPE(8)
    using mha1 = new MultiHeadAttention(16, 2, {
      headDim: 8,
      bias: true,
      dtype: 'float32',
      scale: 0.25,
      qkNorm: { eps: 1e-6 },
      rope: customRope
    })
    using mha2 = new MultiHeadAttention(16, 2, { qkNorm: true, rope: true })
    using mha3 = new MultiHeadAttention(16, 2, { rope: { base: 10000 } })
    using mha4 = new MultiHeadAttention(16, 2)
    assert.ok(mha2.toString().includes('qkNorm=true') && mha4)

    using q3 = ones([1, 3, 16])
    using kv3 = ones([1, 3, 16])
    using addMask = zeros([1, 1, 3, 3])
    using mhaCache = new KVCache()
    using mOut1 = mha1(q3, 'causal')
    using mOut2 = mha1(q3, addMask)
    using mOut3 = mha1(q3, kv3, 'causal')
    using mOut4 = mha1(q3, kv3, kv3, { mask: addMask, offset: 1 })
    using mOut5 = mha2(q3, {})
    using mOut6 = mha3(q3, { cache: mhaCache })
    assert.ok(mOut1 && mOut2 && mOut3 && mOut4 && mOut5 && mOut6)
    using bad2d = ones([3, 16])
    assert.throws(() => mha1(bad2d), MLXError)

    // Activations, GLU, SwiGLU, Dropout
    using actIn = array([[-1.0, 0.5, 2.0, -0.5]])
    using lr1 = leakyRelu(actIn)
    using lr2 = leakyRelu(actIn, { negativeSlope: 0.2 })
    using lr3 = leakyRelu(actIn, {})
    using el1 = elu(actIn)
    using el2 = elu(actIn, { alpha: 0.5 })
    using el3 = elu(actIn, {})
    using mi1 = mish(actIn)
    using gl1 = glu(actIn)
    using gl2 = glu(actIn, { axis: -1 })
    using gl3 = glu(actIn, {})
    using sw1 = swiglu(actIn)
    using sw2 = swiglu(actIn, { axis: -1 })
    using sw3 = swiglu(actIn, {})
    using sw4 = swiglu(actIn, actIn)
    assert.throws(() => glu(actIn, 1.5), MLXError)
    assert.throws(() => swiglu(actIn, 1.5), MLXError)
    assert.ok(lr1 && lr2 && lr3 && el1 && el2 && el3 && mi1 && gl1 && gl2 && gl3 && sw1 && sw2 && sw3 && sw4)

    assert.throws(() => new GELU('bad'), MLXError)
    assert.throws(() => new GLU(1.5), MLXError)
    using gBoolT = new GELU(true)
    using gBoolF = new GELU(false)
    using gStr = new GELU('tanh')
    using gObjT = new GELU({ approximate: true })
    using gObjF = new GELU({ approximate: false })
    using gObjStr = new GELU({ approximate: 'tanh' })
    using modSilu = new SiLU()
    using modLr = new LeakyReLU({ negativeSlope: 0.1 })
    using modLrNum = new LeakyReLU(0.2)
    using modLrDef = new LeakyReLU({})
    using modElu = new ELU({ alpha: 1.2 })
    using modEluNum = new ELU(0.5)
    using modEluDef = new ELU({})
    using modMish = new Mish()
    using modSig = new Sigmoid()
    using modTanh = new Tanh()
    using modGlu = new GLU({ axis: -1 })
    using modGluDef = new GLU({})
    using modSwiglu = new SwiGLU(8, 16)
    using modSwiglu16 = new SwiGLU(8, 16, { bias: true, dtype: 'float16' })

    assert.equal(gBoolT.toString(), 'GELU(approximate=tanh)')
    assert.equal(modLr.toString(), 'LeakyReLU(negativeSlope=0.1)')
    assert.equal(modElu.toString(), 'ELU(alpha=1.2)')
    assert.equal(modGlu.toString(), 'GLU(axis=-1)')
    assert.ok(modSwiglu.toString().includes('hiddenDims=16') && gObjStr && modLrNum && modEluNum && modSwiglu16)
    assert.ok(gBoolF && gStr && gObjT && gObjF && modLrDef && modEluDef && modGluDef)

    using aOut1 = gBoolT(actIn)
    using aOutSilu = modSilu(actIn)
    using aOut2 = modLr(actIn)
    using aOut3 = modElu(actIn)
    using aOut4 = modMish(actIn)
    using aOut5 = modSig(actIn)
    using aOut6 = modTanh(actIn)
    using aOut7 = modGlu(actIn)
    using xSwi = ones([1, 2, 8])
    using aOut8 = modSwiglu(xSwi)
    assert.ok(aOut1 && aOutSilu && aOut2 && aOut3 && aOut4 && aOut5 && aOut6 && aOut7 && aOut8)

    // Dropout
    assert.throws(() => new Dropout(-0.1), MLXError)
    assert.throws(() => new Dropout(1.0), MLXError)
    using dZero = new Dropout({ p: 0 })
    using dDef = new Dropout({})
    using dHalf = new Dropout(0.5)
    assert.equal(dHalf.toString(), 'Dropout(p=0.5)')
    assert.equal(dZero(actIn), actIn)
    using key = randomKey(99)
    using dropped = dHalf(actIn, { key })
    using droppedNoKey = dHalf(actIn)
    evalSync(dropped, droppedNoKey)
    dHalf.eval()
    assert.equal(dHalf(actIn), actIn)
    assert.ok(dDef)
  })
})
