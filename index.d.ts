import type {
  DTypeName,
  DisposableTransformCallable,
  FloatingDTypeName,
  GeluApproximation,
  MLXArray,
  QuantizationMode,
  QuantizeOptions,
  SafetensorsBundle
} from 'mlx-core'

export declare const version: string

// ============================================================================
// 1. MODULE KERNEL & PARAMETER TREES
// ============================================================================

export type ParameterTree =
  | MLXArray
  | ParameterTree[]
  | { [key: string]: ParameterTree }

export interface FlattenedParametersOptions {
  trainableOnly?: boolean
}

export interface ModuleUpdateOptions {
  strict?: boolean
  disposeOld?: boolean
}

export interface SetDtypeOptions {
  predicate?: ((path: string, param: MLXArray) => boolean) | null
}

export interface FreezeOptions {
  recurse?: boolean
  keys?: string | readonly string[] | null
}

export interface Module<Fn extends (...args: any[]) => any = (...args: any[]) => any> {
  (...args: Parameters<Fn>): ReturnType<Fn>
}

export declare class Module<Fn extends (...args: any[]) => any = (...args: any[]) => any> {
  training: boolean
  constructor ()
  forward (...args: Parameters<Fn>): ReturnType<Fn>
  extraRepr (): string
  toString (): string

  parameters (): Record<string, any> | any[]
  trainableParameters (): Record<string, any> | any[]
  flattenedParameters (options?: FlattenedParametersOptions): Record<string, MLXArray>
  update (parameters: Record<string, any> | any[], options?: ModuleUpdateOptions): this
  setDtype (dtype: FloatingDTypeName, options?: SetDtypeOptions): this

  freeze (options?: FreezeOptions): this
  unfreeze (options?: FreezeOptions): this
  isFrozen (key?: string): boolean

  train (mode?: boolean): this
  eval (): this

  children (): Record<string, any> | Module[]
  namedModules (): Array<[string, Module]>
  modules (): Module[]
  leafModules (): Record<string, any> | any[]
  apply (fn: (param: MLXArray, path: string) => MLXArray): this
  applyToModules (fn: (prefix: string, mod: Module) => void): this

  numParameters (options?: FlattenedParametersOptions): number
  nbytes (options?: FlattenedParametersOptions): number

  loadWeights (pathOrRepoOrTensors: WeightSource, options?: LoadWeightsOptions): Promise<this>
  loadSafetensors (pathOrRepoOrTensors: WeightSource, options?: LoadWeightsOptions): Promise<this>
  saveWeights (filePath: string, options?: SaveWeightsOptions): Promise<void>
  saveSafetensors (filePath: string, options?: SaveWeightsOptions): Promise<void>

  dispose (): boolean
  [Symbol.dispose] (): void
}

// ============================================================================
// 2. SAFETENSORS & LOCAL HUGGING FACE SNAPSHOT I/O (mlx-nn/io)
// ============================================================================

export type WeightSource = string | SafetensorsBundle | Record<string, MLXArray>

export interface ResolveModelDirOptions {
  revision?: string
  cacheDir?: string | null
}

export type QuantizationConfigInput =
  | QuantizeOptions
  | Record<string, QuantizeOptions | number | string>
  | ((modulePath: string, target: Module) => QuantizeOptions | null | undefined)

export interface LoadWeightsOptions {
  strict?: boolean
  sanitize?: ((weights: Record<string, MLXArray>) => Record<string, MLXArray>) | null
  dtype?: FloatingDTypeName | null
  quantization?: QuantizationConfigInput | null
}

export interface SaveWeightsOptions {
  metadata?: Record<string, string> | null
  trainableOnly?: boolean
}

export declare function resolveModelDir (
  repoOrPath: string,
  options?: ResolveModelDirOptions
): string

export declare function loadWeights<M extends Module> (
  model: M,
  pathOrRepoOrTensors: WeightSource,
  options?: LoadWeightsOptions
): Promise<M>

export declare function saveWeights (
  model: Module,
  filePath: string,
  options?: SaveWeightsOptions
): Promise<void>

// ============================================================================
// 3. WEIGHT INITIALIZERS (init.* & init*)
// ============================================================================

export type ShapeOrTemplate = readonly number[] | Int32Array | MLXArray

export interface InitRandomOptions {
  dtype?: FloatingDTypeName
  key?: MLXArray | null
  seed?: number | bigint | null
}

export interface InitUniformOptions extends InitRandomOptions {
  low?: number
  high?: number
}

export interface InitNormalOptions extends InitRandomOptions {
  mean?: number
  std?: number
  loc?: number
  scale?: number
}

export interface InitGainOptions extends InitRandomOptions {
  gain?: number
}

export interface InitHeOptions extends InitGainOptions {
  mode?: 'fan_in' | 'fan_out'
}

export type InitializerFn = (target: ShapeOrTemplate, options?: InitRandomOptions) => MLXArray

export declare function constant (
  target: ShapeOrTemplate,
  value: number,
  options?: { dtype?: FloatingDTypeName }
): MLXArray
export declare function constant (
  value: number,
  options?: { dtype?: FloatingDTypeName } | FloatingDTypeName
): (target: ShapeOrTemplate) => MLXArray

export declare function zeros (
  target: ShapeOrTemplate,
  options?: { dtype?: FloatingDTypeName }
): MLXArray
export declare function zeros (
  options?: { dtype?: FloatingDTypeName } | FloatingDTypeName
): (target: ShapeOrTemplate) => MLXArray

export declare function ones (
  target: ShapeOrTemplate,
  options?: { dtype?: FloatingDTypeName }
): MLXArray
export declare function ones (
  options?: { dtype?: FloatingDTypeName } | FloatingDTypeName
): (target: ShapeOrTemplate) => MLXArray

export declare function uniform (target: ShapeOrTemplate, options?: InitUniformOptions): MLXArray
export declare function uniform (options?: InitUniformOptions): InitializerFn

export declare function normal (target: ShapeOrTemplate, options?: InitNormalOptions): MLXArray
export declare function normal (options?: InitNormalOptions): InitializerFn

export declare function glorotUniform (target: ShapeOrTemplate, options?: InitGainOptions): MLXArray
export declare function glorotUniform (options?: InitGainOptions): InitializerFn

export declare function xavierUniform (target: ShapeOrTemplate, options?: InitGainOptions): MLXArray
export declare function xavierUniform (options?: InitGainOptions): InitializerFn

export declare function glorotNormal (target: ShapeOrTemplate, options?: InitGainOptions): MLXArray
export declare function glorotNormal (options?: InitGainOptions): InitializerFn

export declare function xavierNormal (target: ShapeOrTemplate, options?: InitGainOptions): MLXArray
export declare function xavierNormal (options?: InitGainOptions): InitializerFn

export declare function heUniform (target: ShapeOrTemplate, options?: InitHeOptions): MLXArray
export declare function heUniform (options?: InitHeOptions): InitializerFn

export declare function heNormal (target: ShapeOrTemplate, options?: InitHeOptions): MLXArray
export declare function heNormal (options?: InitHeOptions): InitializerFn

export declare function orthogonal (target: ShapeOrTemplate, options?: InitGainOptions): MLXArray
export declare function orthogonal (options?: InitGainOptions): InitializerFn

export {
  constant as initConstant,
  zeros as initZeros,
  ones as initOnes,
  uniform as initUniform,
  normal as initNormal,
  glorotUniform as initGlorotUniform,
  xavierUniform as initXavierUniform,
  glorotNormal as initGlorotNormal,
  xavierNormal as initXavierNormal,
  heUniform as initHeUniform,
  heNormal as initHeNormal,
  orthogonal as initOrthogonal
}

export declare const init: Readonly<{
  constant: typeof constant
  zeros: typeof zeros
  ones: typeof ones
  uniform: typeof uniform
  normal: typeof normal
  glorotUniform: typeof glorotUniform
  xavierUniform: typeof xavierUniform
  glorotNormal: typeof glorotNormal
  xavierNormal: typeof xavierNormal
  heUniform: typeof heUniform
  heNormal: typeof heNormal
  orthogonal: typeof orthogonal
}>

// ============================================================================
// 4. CONTAINERS, LAYERS, QUANTIZATION SURGERY & KV CACHES (mlx-nn/layers)
// ============================================================================

export interface Identity {
  <T = MLXArray>(x: T): T
}

export declare class Identity extends Module {
  forward<T = MLXArray> (x: T): T
}

export declare class ModuleList<M extends Module = Module> extends Module {
  [index: number]: M
  readonly length: number
  constructor (modules?: readonly M[])
  push (...items: M[]): number
  at (index: number): M | undefined
  [Symbol.iterator] (): IterableIterator<M>
}

export declare class ModuleDict<M extends Module = Module> extends Module {
  readonly size: number
  constructor (entries?: Record<string, M>)
  has (key: string): boolean
  get (key: string): M | undefined
  set (key: string, mod: M): this
  delete (key: string): boolean
  keys (): string[]
  values (): M[]
  entries (): Array<[string, M]>
  [Symbol.iterator] (): IterableIterator<[string, M]>
}

export declare class Sequential extends Module<(x: MLXArray) => MLXArray> {
  layers: ModuleList
  constructor (...layers: Module[])
  constructor (layers: readonly Module[])
  forward (x: MLXArray): MLXArray
}

export interface LinearOptions {
  bias?: boolean
  dtype?: FloatingDTypeName
}

export declare class Linear extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  bias?: MLXArray
  readonly inDims: number
  readonly outDims: number
  readonly hasBias: boolean
  constructor (inDims: number, outDims: number, options?: LinearOptions)
  forward (x: MLXArray): MLXArray
  toQuantized (options?: QuantizeOptions): QuantizedLinear
}

export interface QuantizedLinearOptions extends QuantizeOptions {
  bias?: boolean
}

export declare class QuantizedLinear extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  scales: MLXArray
  biases?: MLXArray
  bias?: MLXArray
  readonly inDims: number
  readonly outDims: number
  readonly groupSize: number
  readonly bits: number
  readonly mode: QuantizationMode
  readonly isQuantized: true
  constructor (inDims: number, outDims: number, options?: QuantizedLinearOptions)
  forward (x: MLXArray): MLXArray
  static fromLinear (linear: Linear, options?: QuantizeOptions): QuantizedLinear
  toLinear (options?: { dtype?: FloatingDTypeName | null }): Linear
}

export interface EmbeddingOptions {
  dtype?: FloatingDTypeName
}

export declare class Embedding extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  readonly numEmbeddings: number
  readonly dims: number
  constructor (numEmbeddings: number, dims: number, options?: EmbeddingOptions)
  forward (x: MLXArray): MLXArray
  asLinear (x: MLXArray): MLXArray
  toQuantized (options?: QuantizeOptions): QuantizedEmbedding
}

export declare class QuantizedEmbedding extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  scales: MLXArray
  biases?: MLXArray
  readonly numEmbeddings: number
  readonly dims: number
  readonly groupSize: number
  readonly bits: number
  readonly mode: QuantizationMode
  readonly isQuantized: true
  constructor (numEmbeddings: number, dims: number, options?: QuantizeOptions)
  forward (x: MLXArray): MLXArray
  asLinear (x: MLXArray): MLXArray
  static fromEmbedding (embedding: Embedding, options?: QuantizeOptions): QuantizedEmbedding
  toEmbedding (options?: { dtype?: FloatingDTypeName | null }): Embedding
}

export interface ModelQuantizeOptions extends QuantizeOptions {
  predicate?: ((path: string, mod: Module) => boolean | QuantizeOptions) | null
}

export interface ModelDequantizeOptions {
  dtype?: FloatingDTypeName | null
  predicate?: ((path: string, mod: Module) => boolean) | null
}

export declare function quantize<M extends Module> (model: M, options?: ModelQuantizeOptions): M
export declare function dequantizeModel<M extends Module> (model: M, options?: ModelDequantizeOptions): M

export interface RMSNormOptions {
  eps?: number
  dtype?: FloatingDTypeName
}

export declare class RMSNorm extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  readonly dims: number
  readonly eps: number
  constructor (dims: number, options?: RMSNormOptions | number)
  forward (x: MLXArray): MLXArray
}

export interface LayerNormOptions {
  eps?: number
  affine?: boolean
  bias?: boolean
  dtype?: FloatingDTypeName
}

export declare class LayerNorm extends Module<(x: MLXArray) => MLXArray> {
  weight?: MLXArray
  bias?: MLXArray
  readonly dims: number
  readonly eps: number
  readonly affine: boolean
  readonly hasBias: boolean
  constructor (dims: number, options?: LayerNormOptions)
  forward (x: MLXArray): MLXArray
}

export interface GroupNormLayerOptions {
  eps?: number
  affine?: boolean
  pytorchCompatible?: boolean
  dtype?: FloatingDTypeName
}

export declare class GroupNorm extends Module<(x: MLXArray) => MLXArray> {
  weight?: MLXArray
  bias?: MLXArray
  readonly numGroups: number
  readonly dims: number
  readonly eps: number
  readonly affine: boolean
  readonly pytorchCompatible: boolean
  constructor (numGroups: number, dims: number, options?: GroupNormLayerOptions)
  forward (x: MLXArray): MLXArray
}

export interface InstanceNormOptions {
  eps?: number
  affine?: boolean
  dtype?: FloatingDTypeName
}

export declare class InstanceNorm extends Module<(x: MLXArray) => MLXArray> {
  weight?: MLXArray
  bias?: MLXArray
  readonly dims: number
  readonly eps: number
  readonly affine: boolean
  constructor (dims: number, options?: InstanceNormOptions)
  forward (x: MLXArray): MLXArray
}

export interface Conv1dLayerOptions {
  stride?: number
  padding?: number
  dilation?: number
  groups?: number
  bias?: boolean
  dtype?: FloatingDTypeName
}

export declare class Conv1d extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  bias?: MLXArray
  readonly inChannels: number
  readonly outChannels: number
  readonly kernelSize: number
  readonly stride: number
  readonly padding: number
  readonly dilation: number
  readonly groups: number
  constructor (inChannels: number, outChannels: number, kernelSize: number, options?: Conv1dLayerOptions)
  forward (x: MLXArray): MLXArray
}

export type SpatialPair = number | readonly [number, number] | Int32Array

export interface Conv2dLayerOptions {
  stride?: SpatialPair
  padding?: SpatialPair
  dilation?: SpatialPair
  groups?: number
  bias?: boolean
  dtype?: FloatingDTypeName
}

export declare class Conv2d extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  bias?: MLXArray
  readonly inChannels: number
  readonly outChannels: number
  readonly kernelSize: [number, number]
  readonly stride: [number, number]
  readonly padding: [number, number]
  readonly dilation: [number, number]
  readonly groups: number
  constructor (inChannels: number, outChannels: number, kernelSize: SpatialPair, options?: Conv2dLayerOptions)
  forward (x: MLXArray): MLXArray
}

export interface ConvTranspose1dLayerOptions extends Conv1dLayerOptions {
  outputPadding?: number
}

export declare class ConvTranspose1d extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  bias?: MLXArray
  readonly inChannels: number
  readonly outChannels: number
  readonly kernelSize: number
  readonly stride: number
  readonly padding: number
  readonly dilation: number
  readonly outputPadding: number
  readonly groups: number
  constructor (inChannels: number, outChannels: number, kernelSize: number, options?: ConvTranspose1dLayerOptions)
  forward (x: MLXArray): MLXArray
}

export interface ConvTranspose2dLayerOptions extends Conv2dLayerOptions {
  outputPadding?: SpatialPair
}

export declare class ConvTranspose2d extends Module<(x: MLXArray) => MLXArray> {
  weight: MLXArray
  bias?: MLXArray
  readonly inChannels: number
  readonly outChannels: number
  readonly kernelSize: [number, number]
  readonly stride: [number, number]
  readonly padding: [number, number]
  readonly dilation: [number, number]
  readonly outputPadding: [number, number]
  readonly groups: number
  constructor (inChannels: number, outChannels: number, kernelSize: SpatialPair, options?: ConvTranspose2dLayerOptions)
  forward (x: MLXArray): MLXArray
}

export interface UpsampleOptions {
  scaleFactor?: number | readonly [number] | readonly [number, number] | Int32Array
  mode?: 'nearest'
}

export declare class Upsample extends Module<(x: MLXArray) => MLXArray> {
  readonly scaleFactor: number | readonly number[] | Int32Array
  readonly mode: 'nearest'
  constructor (options?: UpsampleOptions)
  forward (x: MLXArray): MLXArray
}

export interface Pool1dOptions {
  stride?: number
  padding?: number
}

export declare class MaxPool1d extends Module<(x: MLXArray) => MLXArray> {
  readonly kernelSize: number
  readonly stride: number
  readonly padding: number
  constructor (kernelSize: number, strideOrOptions?: number | Pool1dOptions, padding?: number)
  forward (x: MLXArray): MLXArray
}

export declare class AvgPool1d extends Module<(x: MLXArray) => MLXArray> {
  readonly kernelSize: number
  readonly stride: number
  readonly padding: number
  constructor (kernelSize: number, strideOrOptions?: number | Pool1dOptions, padding?: number)
  forward (x: MLXArray): MLXArray
}

export interface Pool2dOptions {
  stride?: SpatialPair
  padding?: SpatialPair
}

export declare class MaxPool2d extends Module<(x: MLXArray) => MLXArray> {
  readonly kernelSize: [number, number]
  readonly stride: [number, number]
  readonly padding: [number, number]
  constructor (kernelSize: SpatialPair, strideOrOptions?: SpatialPair | Pool2dOptions, padding?: SpatialPair)
  forward (x: MLXArray): MLXArray
}

export declare class AvgPool2d extends Module<(x: MLXArray) => MLXArray> {
  readonly kernelSize: [number, number]
  readonly stride: [number, number]
  readonly padding: [number, number]
  constructor (kernelSize: SpatialPair, strideOrOptions?: SpatialPair | Pool2dOptions, padding?: SpatialPair)
  forward (x: MLXArray): MLXArray
}

export interface RoPEOptions {
  traditional?: boolean
  base?: number
  scale?: number
}

export declare class RoPE extends Module<(x: MLXArray, offset?: number | MLXArray | { offset?: number | MLXArray }) => MLXArray> {
  readonly dims: number
  readonly traditional: boolean
  readonly base: number
  readonly scale: number
  constructor (dims: number, options?: RoPEOptions)
  forward (x: MLXArray, offset?: number | MLXArray | { offset?: number | MLXArray }): MLXArray
}

export interface SinusoidalPositionalEncodingOptions {
  minFreq?: number
  maxFreq?: number
  scale?: number | null
  cosFirst?: boolean
  fullTurns?: boolean
}

export declare class SinusoidalPositionalEncoding extends Module<(x: MLXArray) => MLXArray> {
  readonly dims: number
  readonly minFreq: number
  readonly maxFreq: number
  readonly scale: number
  readonly cosFirst: boolean
  readonly fullTurns: boolean
  constructor (dims: number, options?: SinusoidalPositionalEncodingOptions)
  forward (x: MLXArray): MLXArray
}

export interface KVCacheLike {
  keys: MLXArray | null
  values: MLXArray | null
  offset: number
  updateAndFetch (keys: MLXArray, values: MLXArray): [MLXArray, MLXArray]
  reset (): this
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface KVCacheOptions {
  step?: number
}

export declare class KVCache implements KVCacheLike {
  step: number
  keys: MLXArray | null
  values: MLXArray | null
  offset: number
  constructor (options?: KVCacheOptions)
  updateAndFetch (keys: MLXArray, values: MLXArray): [MLXArray, MLXArray]
  reset (): this
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface RotatingKVCacheOptions {
  maxSize: number
  keep?: number
}

export declare class RotatingKVCache implements KVCacheLike {
  readonly maxSize: number
  readonly keep: number
  readonly size: number
  keys: MLXArray | null
  values: MLXArray | null
  offset: number
  constructor (options: RotatingKVCacheOptions)
  updateAndFetch (keys: MLXArray, values: MLXArray): [MLXArray, MLXArray]
  reset (): this
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface AttentionCallOptions {
  mask?: MLXArray | 'causal' | null
  cache?: KVCacheLike | null
  offset?: number | MLXArray
}

export interface MultiHeadAttentionOptions {
  numKvHeads?: number
  headDim?: number
  bias?: boolean
  qkNorm?: boolean | RMSNormOptions
  rope?: RoPE | boolean | (RoPEOptions & { dims?: number }) | null
  scale?: number
  dtype?: FloatingDTypeName
}

export interface MultiHeadAttention {
  (queries: MLXArray, optionsOrMask?: AttentionCallOptions | MLXArray | 'causal' | null): MLXArray
  (
    queries: MLXArray,
    keys: MLXArray,
    values?: MLXArray | AttentionCallOptions | 'causal' | null,
    options?: AttentionCallOptions | MLXArray | 'causal' | null
  ): MLXArray
}

export declare class MultiHeadAttention extends Module {
  qProj: Linear | QuantizedLinear
  kProj: Linear | QuantizedLinear
  vProj: Linear | QuantizedLinear
  outProj: Linear | QuantizedLinear
  qNorm?: RMSNorm
  kNorm?: RMSNorm
  rope?: RoPE
  readonly dims: number
  readonly numHeads: number
  readonly numKvHeads: number
  readonly headDim: number
  readonly scale: number
  readonly hasBias: boolean
  readonly hasQkNorm: boolean
  constructor (dims: number, numHeads: number, options?: MultiHeadAttentionOptions)
  forward (queries: MLXArray, optionsOrMask?: AttentionCallOptions | MLXArray | 'causal' | null): MLXArray
  forward (
    queries: MLXArray,
    keys: MLXArray,
    values?: MLXArray | AttentionCallOptions | 'causal' | null,
    options?: AttentionCallOptions | MLXArray | 'causal' | null
  ): MLXArray
}

// Activations, FFN & Dropout
export {
  relu,
  silu,
  gelu,
  sigmoid,
  tanh,
  softmax,
  logSoftmax
} from 'mlx-core'

export declare function leakyRelu (
  x: MLXArray,
  negativeSlope?: number | { negativeSlope?: number }
): MLXArray

export declare function elu (
  x: MLXArray,
  alpha?: number | { alpha?: number }
): MLXArray

export declare function mish (x: MLXArray): MLXArray

export declare function glu (
  x: MLXArray,
  axis?: number | { axis?: number }
): MLXArray

export declare function swiglu (
  xOrGate: MLXArray,
  upOrAxis?: MLXArray | number | { axis?: number }
): MLXArray

export declare class ReLU extends Module<(x: MLXArray) => MLXArray> {
  forward (x: MLXArray): MLXArray
}

export declare class SiLU extends Module<(x: MLXArray) => MLXArray> {
  forward (x: MLXArray): MLXArray
}

export declare class GELU extends Module<(x: MLXArray) => MLXArray> {
  readonly approximate: GeluApproximation
  constructor (options?: { approximate?: GeluApproximation | boolean } | GeluApproximation | boolean)
  forward (x: MLXArray): MLXArray
}

export declare class LeakyReLU extends Module<(x: MLXArray) => MLXArray> {
  readonly negativeSlope: number
  constructor (negativeSlope?: number | { negativeSlope?: number })
  forward (x: MLXArray): MLXArray
}

export declare class ELU extends Module<(x: MLXArray) => MLXArray> {
  readonly alpha: number
  constructor (alpha?: number | { alpha?: number })
  forward (x: MLXArray): MLXArray
}

export declare class Mish extends Module<(x: MLXArray) => MLXArray> {
  forward (x: MLXArray): MLXArray
}

export declare class Sigmoid extends Module<(x: MLXArray) => MLXArray> {
  forward (x: MLXArray): MLXArray
}

export declare class Tanh extends Module<(x: MLXArray) => MLXArray> {
  forward (x: MLXArray): MLXArray
}

export declare class GLU extends Module<(x: MLXArray) => MLXArray> {
  readonly axis: number
  constructor (axis?: number | { axis?: number })
  forward (x: MLXArray): MLXArray
}

export interface SwiGLUOptions {
  bias?: boolean
  dtype?: FloatingDTypeName
}

export declare class SwiGLU extends Module<(x: MLXArray) => MLXArray> {
  gateProj: Linear | QuantizedLinear
  upProj: Linear | QuantizedLinear
  downProj: Linear | QuantizedLinear
  readonly dims: number
  readonly hiddenDims: number
  readonly hasBias: boolean
  constructor (dims: number, hiddenDims: number, options?: SwiGLUOptions)
  forward (x: MLXArray): MLXArray
}

export declare class Dropout extends Module<(x: MLXArray, options?: { key?: MLXArray | null }) => MLXArray> {
  readonly p: number
  constructor (p?: number | { p?: number })
  forward (x: MLXArray, options?: { key?: MLXArray | null }): MLXArray
}

// ============================================================================
// 5. DIFFERENTIABLE LOSSES (mlx-nn/losses)
// ============================================================================

export type LossReduction = 'mean' | 'sum' | 'none'

export interface LossReductionOptions {
  reduction?: LossReduction
}

export interface CrossEntropyOptions extends LossReductionOptions {
  weights?: MLXArray | null
  axis?: number
  labelSmoothing?: number
}

export interface BinaryCrossEntropyOptions extends LossReductionOptions {
  withLogits?: boolean
  weights?: MLXArray | null
}

export interface SmoothL1LossOptions extends LossReductionOptions {
  beta?: number
  delta?: number
}

export interface KlDivLossOptions extends LossReductionOptions {
  axis?: number
  logTarget?: boolean
}

export interface CosineSimilarityLossOptions extends LossReductionOptions {
  axis?: number
  eps?: number
}

export declare function crossEntropy (
  logits: MLXArray,
  targets: MLXArray,
  options?: CrossEntropyOptions
): MLXArray

export declare function binaryCrossEntropy (
  inputs: MLXArray,
  targets: MLXArray,
  options?: BinaryCrossEntropyOptions
): MLXArray

export declare function mseLoss (
  predictions: MLXArray,
  targets: MLXArray,
  options?: LossReductionOptions
): MLXArray

export declare function l1Loss (
  predictions: MLXArray,
  targets: MLXArray,
  options?: LossReductionOptions
): MLXArray

export declare function smoothL1Loss (
  predictions: MLXArray,
  targets: MLXArray,
  options?: SmoothL1LossOptions
): MLXArray

export declare function huberLoss (
  predictions: MLXArray,
  targets: MLXArray,
  options?: SmoothL1LossOptions
): MLXArray

export declare function klDivLoss (
  inputs: MLXArray,
  targets: MLXArray,
  options?: KlDivLossOptions
): MLXArray

export declare function cosineSimilarityLoss (
  x1: MLXArray,
  x2: MLXArray,
  options?: CosineSimilarityLossOptions
): MLXArray

// ============================================================================
// 6. AUTOGRAD BRIDGE, SCHEDULES, OPTIMIZERS & COMPILED STEP (mlx-nn/optimizers)
// ============================================================================

export interface ValueAndGradOptions {
  hasAux?: boolean
}

export declare function valueAndGrad<Args extends unknown[], Aux> (
  model: Module,
  lossFn: (...args: Args) => [MLXArray, Aux],
  options?: { hasAux?: true }
): DisposableTransformCallable<(...args: Args) => [[MLXArray, Aux], Record<string, any>]>

export declare function valueAndGrad<Args extends unknown[]> (
  model: Module,
  lossFn: (...args: Args) => MLXArray,
  options?: { hasAux?: false }
): DisposableTransformCallable<(...args: Args) => [MLXArray, Record<string, any>]>

export declare function valueAndGrad (
  model: Module,
  lossFn: (...args: any[]) => any,
  options?: ValueAndGradOptions
): DisposableTransformCallable<(...args: any[]) => any>

export type LearningRateSchedule = (step: MLXArray | number) => MLXArray
export type LearningRateOrSchedule = number | LearningRateSchedule

export declare function constantSchedule (value: number): LearningRateSchedule

export declare function exponentialDecay (
  init: number,
  decayRate: number,
  transitionSteps?: number,
  options?: { staircase?: boolean; end?: number | null }
): LearningRateSchedule

export declare function stepDecay (
  init: number,
  decayRate: number,
  stepSize: number
): LearningRateSchedule

export declare function cosineDecay (
  init: number,
  decaySteps: number,
  end?: number | { end?: number }
): LearningRateSchedule

export declare function linearSchedule (
  init: number,
  end: number,
  steps: number
): LearningRateSchedule

export declare function joinSchedules (
  schedules: readonly LearningRateSchedule[],
  boundaries: readonly number[]
): LearningRateSchedule

export declare function clipGradNorm<T> (
  grads: T,
  maxNorm: number,
  options?: { eps?: number }
): [T, MLXArray]

export interface OptimizerState {
  step?: MLXArray
  learningRate?: MLXArray
  paramState?: Record<string, any> | any[]
}

export declare class Optimizer {
  state: OptimizerState
  readonly step: MLXArray | null
  readonly learningRate: MLXArray | null
  constructor (learningRate: LearningRateOrSchedule, className?: string)
  initSingle (param: MLXArray): Record<string, MLXArray>
  applySingle (
    grad: MLXArray,
    param: MLXArray,
    paramState: Record<string, MLXArray>,
    lr: MLXArray,
    step: MLXArray
  ): [MLXArray, Record<string, MLXArray>]
  init (parameters: Record<string, any> | any[]): this
  applyFunctional<T> (grads: T, parameters: T, state: OptimizerState): [T, OptimizerState]
  applyGradients<T> (grads: T, parameters: T): T
  update<M extends Module> (model: M, grads: Record<string, any> | any[]): M
  dispose (): boolean
  [Symbol.dispose] (): void
}

export interface SGDOptions {
  learningRate?: LearningRateOrSchedule
  momentum?: number
  weightDecay?: number
  dampening?: number
  nesterov?: boolean
}

export declare class SGD extends Optimizer {
  readonly momentum: number
  readonly weightDecay: number
  readonly dampening: number
  readonly nesterov: boolean
  constructor (learningRate: LearningRateOrSchedule, options?: Omit<SGDOptions, 'learningRate'>)
  constructor (options: SGDOptions)
}

export interface AdamOptions {
  learningRate?: LearningRateOrSchedule
  betas?: readonly [number, number]
  eps?: number
  biasCorrection?: boolean
}

export declare class Adam extends Optimizer {
  readonly betas: [number, number]
  readonly eps: number
  readonly biasCorrection: boolean
  constructor (learningRate?: LearningRateOrSchedule, options?: Omit<AdamOptions, 'learningRate'>)
  constructor (options?: AdamOptions)
}

export interface AdamWOptions extends AdamOptions {
  weightDecay?: number
}

export declare class AdamW extends Adam {
  readonly weightDecay: number
  constructor (learningRate?: LearningRateOrSchedule, options?: Omit<AdamWOptions, 'learningRate'>)
  constructor (options?: AdamWOptions)
}

export interface LionOptions {
  learningRate?: LearningRateOrSchedule
  betas?: readonly [number, number]
  weightDecay?: number
}

export declare class Lion extends Optimizer {
  readonly betas: [number, number]
  readonly weightDecay: number
  constructor (learningRate?: LearningRateOrSchedule, options?: Omit<LionOptions, 'learningRate'>)
  constructor (options?: LionOptions)
}

export interface CompileTrainStepOptions {
  clipNorm?: number | null
  clipEps?: number
  shapeless?: boolean
  hasAux?: boolean
}

export interface CompiledTrainStepRunner<Fn extends (...args: any[]) => any>
  extends DisposableTransformCallable<Fn> {
  readonly traceCount: number
}

export declare function compileTrainStep<Args extends unknown[], Aux> (
  model: Module,
  optimizer: Optimizer,
  lossFn: (...args: Args) => [MLXArray, Aux],
  options?: CompileTrainStepOptions
): CompiledTrainStepRunner<(...args: Args) => [MLXArray, Aux]>

export declare function compileTrainStep<Args extends unknown[]> (
  model: Module,
  optimizer: Optimizer,
  lossFn: (...args: Args) => MLXArray,
  options?: CompileTrainStepOptions
): CompiledTrainStepRunner<(...args: Args) => MLXArray>

export type { DTypeName, FloatingDTypeName, MLXArray, QuantizationMode, QuantizeOptions, SafetensorsBundle }
