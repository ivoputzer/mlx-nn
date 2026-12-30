import assert from 'node:assert/strict'
import { describe, it, before, beforeEach, afterEach } from 'node:test'
import util from 'node:util'
import { MLXError, array, clearCache, evalSync, memorySnapshot, ones, tidy, zeros } from 'mlx-core'
import { randomNormal, randomSeed } from 'mlx-core/random'
import {
  Linear,
  Module,
  ModuleDict,
  ModuleList,
  ReLU,
  Sequential
} from '../../index.js'
import {
  assertBoolean,
  assertFiniteNumber,
  assertFloatDType,
  assertLiveTensor,
  assertNonNegativeInt,
  assertPositiveFinite,
  assertPositiveInt,
  assertSafeKey,
  collectArraysFromTree,
  defineSafeProperty,
  disposeRemovedArrays,
  ensurePlainOptions,
  isPlainObject,
  shapesEqual,
  splitSafeDotPath
} from '../../lib/_internal.js'
import { replaceSubmoduleAtPath, resolveSubmoduleSlot } from '../../lib/module.js'

describe('Module Base Kernel & _internal Helpers', () => {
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

  it('validates all _internal guards and prototype-pollution defenses', () => {
    assert.equal(isPlainObject(null), false)
    assert.equal(isPlainObject(42), false)
    assert.equal(isPlainObject([]), false)
    assert.equal(isPlainObject(new Date()), false)
    assert.equal(isPlainObject({}), true)
    assert.equal(isPlainObject(Object.create(null)), true)

    assert.deepEqual(ensurePlainOptions(undefined, 'fn'), {})
    assert.deepEqual(ensurePlainOptions(null, 'fn'), {})
    assert.throws(() => ensurePlainOptions('bad', 'fn'), MLXError)

    assert.throws(() => assertSafeKey('', 'ctx'), MLXError)
    assert.throws(() => assertSafeKey('a\0b', 'ctx'), MLXError)
    assert.throws(() => assertSafeKey('__proto__', 'ctx'), MLXError)
    assert.throws(() => assertSafeKey('constructor', 'ctx'), MLXError)
    assert.throws(() => assertSafeKey('prototype', 'ctx'), MLXError)

    assert.deepEqual(splitSafeDotPath('a.0.weight', 'ctx'), ['a', '0', 'weight'])
    assert.throws(() => splitSafeDotPath('a..b', 'ctx'), MLXError)
    assert.throws(() => splitSafeDotPath('a.__proto__.b', 'ctx'), MLXError)
    assert.throws(() => splitSafeDotPath('a.constructor.b', 'ctx'), MLXError)
    assert.throws(() => splitSafeDotPath('a.prototype.b', 'ctx'), MLXError)

    const obj = {}
    defineSafeProperty(obj, 'safe', 123)
    assert.equal(obj.safe, 123)

    assert.equal(shapesEqual([2, 3], [2, 3]), true)
    assert.equal(shapesEqual([2, 3], [2]), false)
    assert.equal(shapesEqual([2, 3], [2, 4]), false)

    assert.equal(assertPositiveInt(3, 'fn', 'p'), 3)
    assert.throws(() => assertPositiveInt(0, 'fn', 'p'), MLXError)
    assert.throws(() => assertPositiveInt(1.5, 'fn', 'p'), MLXError)

    assert.equal(assertNonNegativeInt(0, 'fn', 'p'), 0)
    assert.throws(() => assertNonNegativeInt(-1, 'fn', 'p'), MLXError)

    assert.equal(assertFiniteNumber(0, 'fn', 'p'), 0)
    assert.throws(() => assertFiniteNumber(NaN, 'fn', 'p'), MLXError)

    assert.equal(assertPositiveFinite(0.5, 'fn', 'p'), 0.5)
    assert.throws(() => assertPositiveFinite(0, 'fn', 'p'), MLXError)

    assert.equal(assertBoolean(true, 'fn', 'p'), true)
    assert.throws(() => assertBoolean(1, 'fn', 'p'), MLXError)

    assert.equal(assertFloatDType('float16', 'fn'), 'float16')
    assert.throws(() => assertFloatDType('int32', 'fn'), MLXError)

    assert.throws(() => assertLiveTensor({}, 'fn'), MLXError)
    const tmp = zeros([2])
    assert.equal(assertLiveTensor(tmp, 'fn'), tmp)
    tmp.dispose()
    assert.throws(() => assertLiveTensor(tmp, 'fn'), MLXError)

    const a1 = zeros([1])
    const a2 = ones([1])
    const collected = collectArraysFromTree({ list: [a1, 'skip'], nested: { t: a2 } })
    assert.equal(collected.size, 2)
    const freed = disposeRemovedArrays(collected, new Set([a2]))
    assert.equal(freed, 1)
    assert.equal(a1.available, false)
    assert.equal(disposeRemovedArrays(collected, new Set([a2])), 0)
    a2.dispose()
  })

  it('supports callable ergonomics, instanceof, toString, util.inspect & unimplemented forward', () => {
    using bare = new Module()
    assert.equal(typeof bare, 'function')
    assert.ok(bare instanceof Module)
    assert.equal(bare.toString(), 'Module()')
    assert.equal(util.inspect(bare), 'Module()')
    assert.throws(() => bare(), MLXError)

    class CustomWithExtra extends Module {
      constructor () {
        super()
        this.arrMods = [new Linear(2, 2, { bias: false }), 'not-mod']
        this.dictMods = { a: new ReLU(), b: 123 }
        this.list = new ModuleList([new ReLU()])
        this.map = new ModuleDict({ r: new ReLU() })
        this._privateBuf = zeros([2])
      }

      extraRepr () {
        return 'custom=true'
      }

      forward (x) {
        return this.arrMods[0](x)
      }
    }

    using custom = new CustomWithExtra()
    const repr = custom.toString()
    assert.ok(repr.includes('CustomWithExtra('))
    assert.ok(repr.includes('custom=true'))
    assert.ok(repr.includes('(arrMods.0): Linear'))
    assert.ok(repr.includes('(dictMods.a): ReLU()'))
    assert.ok(repr.includes('(list): ModuleList('))
    assert.ok(repr.includes('(map): ModuleDict('))

    using x = ones([1, 2])
    using y = custom(x)
    assert.deepEqual(y.shape, [1, 2])
  })

  it('discovers complex parameter trees, handles dangerous keys, and deduplicates tied weights', () => {
    using pollutedLeaf1 = ones([1])
    using pollutedLeaf2 = ones([1])

    class ComplexTree extends Module {
      constructor () {
        super()
        const shared = ones([2, 2])
        this.wSharedA = shared
        this.wSharedB = shared
        this.intBuffer = array([1, 2], { dtype: 'int32' })
        this.tensorArray = [ones([2]), zeros([2])]
        this.plainParams = { alpha: ones([1]), meta: 'ignored' }
        Object.defineProperty(this.plainParams, '__proto__', {
          value: pollutedLeaf1,
          enumerable: true,
          configurable: true
        })
        this.emptyMeta = { count: 3, tags: ['a', 'b'] }
        this.subList = new ModuleList([new Linear(2, 2, { bias: false }), new ReLU()])
        this.subDict = new ModuleDict({ lin: new Linear(2, 2, { bias: false }), act: new ReLU() })
        this.rawModArr = [new ReLU(), new Linear(2, 2, { bias: false })]
        Object.defineProperty(this, 'prototype', {
          value: pollutedLeaf2,
          enumerable: true,
          configurable: true
        })
      }
    }

    using model = new ComplexTree()
    const params = model.parameters()
    assert.ok(params.wSharedA === params.wSharedB)
    assert.equal(Array.isArray(params.subList), true)
    assert.deepEqual(params.subList[1], {})
    assert.equal(params.emptyMeta, undefined)

    // ModuleList root parameters / trainableParameters / flattenedParameters
    const subListParams = model.subList.parameters()
    assert.equal(Array.isArray(subListParams), true)
    const subListTrainable = model.subList.trainableParameters()
    assert.equal(Array.isArray(subListTrainable), true)

    // Freeze one element of tensorArray to exercise array partial-freeze slot preservation
    model.freeze({ keys: 'tensorArray.0' })
    assert.equal(model.isFrozen('tensorArray.0'), true)
    assert.equal(model.isFrozen('tensorArray.1'), false)
    const trainable = model.trainableParameters()
    assert.deepEqual(trainable.tensorArray[0], {})
    assert.equal(trainable.intBuffer, undefined)

    const flatAll = model.flattenedParameters()
    const flatTrain = model.flattenedParameters({ trainableOnly: true })
    assert.ok(Object.hasOwn(flatAll, 'intBuffer'))
    assert.equal(Object.hasOwn(flatTrain, 'intBuffer'), false)
    assert.equal(Object.hasOwn(flatTrain, 'tensorArray.0'), false)
    assert.ok(Object.hasOwn(flatTrain, 'tensorArray.1'))

    // numParameters & nbytes deduplicate wSharedA / wSharedB!
    const uniqueCount = model.numParameters()
    // shared(4) + intBuffer(2) + tensorArray(2+2) + alpha(1) + subList.0(4) + subDict.lin(4) + rawModArr.1(4) = 23
    assert.equal(uniqueCount, 23)
    assert.equal(model.nbytes(), 23 * 4)

    // Update ONLY wSharedA -> wSharedB still holds original shared handle, so it MUST NOT be disposed!
    const origShared = model.wSharedA
    const replacementA = zeros([2, 2])
    model.update({ wSharedA: replacementA }, { strict: true, disposeOld: true })
    assert.equal(origShared.available, true, 'Tied weight still used by wSharedB must remain live!')

    // Now update wSharedB too -> origShared has zero remaining owners, so it MUST be disposed!
    model.update({ wSharedB: replacementA }, { strict: true, disposeOld: true })
    assert.equal(origShared.available, false, 'Unreferenced old tied weight must be disposed once!')

    // Re-assigning the exact same handle must NOT dispose it
    model.update({ wSharedA: replacementA }, { strict: true, disposeOld: true })
    assert.equal(replacementA.available, true)
  })

  it('covers Module.update strict/non-strict, nested/flat, disposeOld=false, and error paths', () => {
    using seq = new Sequential(new Linear(3, 2, { bias: true }), new ReLU())
    using z23 = zeros([2, 3])
    using z99 = zeros([9, 9])
    using z1 = zeros([1])
    assert.throws(() => seq.update('invalid'), MLXError)
    assert.throws(() => seq.update({ 'layers.0.weight': 123 }), MLXError)
    assert.throws(() => seq.update({ bogusContainer: {} }, { strict: true }), MLXError)
    assert.throws(() => seq.update({ bogusArr: [] }, { strict: true }), MLXError)
    assert.throws(() => seq.update({ 'layers.99.weight': z23 }, { strict: true }), MLXError)
    assert.throws(() => seq.update({ 'layers.0': z23 }, { strict: true }), MLXError)
    assert.throws(() => seq.update({ 'layers.0.weight': z99 }, { strict: true }), MLXError)
    assert.throws(() => seq.update({ '__proto__.polluted': z1 }), MLXError)

    // Non-strict ignores unknown paths and allows shape override
    using extra = zeros([5])
    seq.update({ 'unknown.path': extra }, { strict: false })
    assert.equal(extra.available, true)

    // Nested update with empty container {} for ReLU and disposeOld: false
    const oldW = seq.layers[0].weight
    const nextW = ones([2, 3])
    seq.update({ layers: [{ weight: nextW }, {}] }, { strict: true, disposeOld: false })
    assert.equal(oldW.available, true)
    oldW.dispose()

    // Null slot update support
    class NullableParamMod extends Module {
      constructor () {
        super()
        this.optParam = null
      }
    }
    using npm = new NullableParamMod()
    npm.update({ optParam: ones([2]) })
    assert.deepEqual(npm.optParam.shape, [2])
  })

  it('covers setDtype, freeze/unfreeze/isFrozen, train/eval, introspection, apply & dispose', () => {
    class InspectNet extends Module {
      constructor () {
        super()
        const tied = ones([2, 2])
        this.a = tied
        this.b = tied
        this.idx = array([0, 1], { dtype: 'int32' })
        this.fc = new Linear(2, 2)
        this.list = new ModuleList([new Linear(2, 2, { bias: false }), new ReLU()])
        this.dict = new ModuleDict({ sub: new Linear(2, 2, { bias: false }), empty: new ModuleList() })
        this.arrWrap = [new Linear(2, 2, { bias: false }), 'str']
        this.objWrap = { inner: new Linear(2, 2, { bias: false }), num: 5 }
        this.plainArr = [1, 2, 3]
        this.plainObj = { a: 1, b: 'two' }
        const emptySub = new Module()
        emptySub.innerEmpty = new ModuleList()
        this.emptyNested = emptySub
        Object.defineProperty(this.objWrap, 'constructor', {
          value: new ReLU(),
          enumerable: true,
          configurable: true
        })
        // Shared alias to cover visited cycle protection
        this.aliasFc = this.fc
      }
    }

    using net = new InspectNet()

    // setDtype validation, predicate, tied weight preservation & no-op when already matching
    assert.throws(() => net.setDtype('float16', { predicate: 'bad' }), MLXError)
    net.setDtype('float16', { predicate: p => p === 'a' || p === 'b' })
    assert.equal(net.a.dtype, 'float16')
    assert.equal(net.a, net.b, 'Tied handles must stay tied after setDtype!')
    assert.equal(net.fc.weight.dtype, 'float32')
    assert.equal(net.idx.dtype, 'int32')
    net.setDtype('float16', { predicate: () => false })
    net.setDtype('float32')
    assert.equal(net.a.dtype, 'float32')

    // freeze / unfreeze / isFrozen edge cases
    using emptyLeaf = new ReLU()
    assert.equal(emptyLeaf.isFrozen(), false)
    emptyLeaf.freeze()
    assert.equal(emptyLeaf.isFrozen(), true)

    assert.equal(net.isFrozen(), false)
    net.freeze({ recurse: false })
    assert.equal(net.isFrozen('a'), true)
    assert.equal(net.isFrozen('fc'), false)
    net.freeze({ recurse: true })
    assert.equal(net.isFrozen(), true)
    assert.equal(net.isFrozen('fc.weight'), true)

    // Unfreezing a single parameter on an all-frozen module keeps sibling keys frozen!
    net.unfreeze({ keys: ['fc.bias'] })
    assert.equal(net.isFrozen('fc.bias'), false)
    assert.equal(net.isFrozen('fc.weight'), true)
    assert.equal(net.isFrozen('fc'), false)
    assert.equal(net.isFrozen(), false)

    net.freeze({ keys: ['fc'] })
    assert.equal(net.isFrozen('fc'), true)
    net.unfreeze({ keys: 'fc' })
    assert.equal(net.isFrozen('fc'), false)
    net.unfreeze({ recurse: false })
    net.unfreeze({ recurse: true })
    assert.equal(net.isFrozen(), false)

    // Error branches on freeze / unfreeze / isFrozen
    assert.throws(() => net.freeze({ keys: 123 }), MLXError)
    assert.throws(() => net.unfreeze({ keys: 123 }), MLXError)
    assert.throws(() => net.freeze({ keys: 'missing.key' }), MLXError)
    assert.throws(() => net.freeze({ keys: 'a.deeper.missing' }), MLXError)
    assert.throws(() => net.freeze({ keys: 'objWrap.num' }), MLXError)
    assert.throws(() => net.unfreeze({ keys: 'objWrap.num' }), MLXError)
    assert.throws(() => net.isFrozen('objWrap.num'), MLXError)

    // train / eval
    net.eval()
    assert.equal(net.training, false)
    assert.equal(net.fc.training, false)
    net.train(true)
    assert.equal(net.training, true)
    assert.equal(net.fc.training, true)

    // children / modules / namedModules / leafModules
    const ch = net.children()
    assert.ok(ch.fc instanceof Linear)
    assert.ok(Array.isArray(net.list.children()))
    assert.equal(net.list.children().length, 2)

    const leaves = net.leafModules()
    assert.ok(leaves.fc instanceof Linear)
    assert.ok(Array.isArray(net.list.leafModules()))
    assert.equal(net.dict.get('empty').leafModules().length, 0)

    // apply & applyToModules
    assert.throws(() => net.apply('not-fn'), MLXError)
    assert.throws(() => net.apply(() => 'not-tensor'), MLXError)
    assert.throws(() => net.applyToModules('not-fn'), MLXError)

    emptyLeaf.apply(x => x)
    net.apply(p => (p.dtype === 'float32' ? p.mul(2) : p))
    assert.equal(net.a, net.b, 'Tied parameters stay tied after Module.apply!')

    const visitedPaths = []
    net.applyToModules(prefix => visitedPaths.push(prefix))
    assert.equal(visitedPaths[0], '')
    assert.ok(visitedPaths.includes('fc'))

    // resolveSubmoduleSlot & replaceSubmoduleAtPath edge cases
    assert.equal(resolveSubmoduleSlot(net, '').target, net)
    assert.equal(resolveSubmoduleSlot(net, '_frozenKeys').found, false)
    assert.equal(resolveSubmoduleSlot(net, 'list.-1').found, false)
    assert.equal(resolveSubmoduleSlot(net, 'list.99').found, false)
    assert.equal(resolveSubmoduleSlot(net, 'dict.missing').found, false)
    assert.equal(resolveSubmoduleSlot(net, 'arrWrap.99').found, false)
    assert.equal(resolveSubmoduleSlot(net, 'objWrap.missing').found, false)
    assert.equal(resolveSubmoduleSlot(net, 'a.sub').found, false)
    assert.throws(() => replaceSubmoduleAtPath(net, '', new ReLU()), MLXError)
    assert.throws(() => replaceSubmoduleAtPath(net, 'nonexistent', new ReLU()), MLXError)

    const oldArrMod = net.arrWrap[0]
    const oldDictMod = net.dict.get('sub')
    const oldObjMod = net.objWrap.inner
    using rep1 = new ReLU()
    replaceSubmoduleAtPath(net, 'list.1', rep1)
    assert.equal(net.list[1], rep1)
    using rep2 = new ReLU()
    replaceSubmoduleAtPath(net, 'arrWrap.0', rep2)
    using rep3 = new ReLU()
    replaceSubmoduleAtPath(net, 'dict.sub', rep3)
    using rep4 = new ReLU()
    replaceSubmoduleAtPath(net, 'objWrap.inner', rep4)
    oldArrMod.dispose()
    oldDictMod.dispose()
    oldObjMod.dispose()

    // Idempotent dispose
    assert.equal(net.dispose(), true)
    assert.equal(net.dispose(), false)
  })
})
