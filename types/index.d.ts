/** A series: one number, or one array of channels, per timestamp. Gaps (NaN) are not allowed. */
export type Series = ArrayLike<number> | ArrayLike<ArrayLike<number>>;

/** A JEPA version: its network, its targets and its loss */
export type Variant =
  | 'lejepa' | 'ijepa' | 'tsjepa' | 'tjepa' | 'vjepa' | 'vjepa21' | 'cjepa' | 'sjepa'
  | 'salt' | 'vicreg' | 'kerjepa' | 'lpjepa' | 'lambdajepa' | 'lenepa' | 'lewm' | 'cfjepa';

/**
 * What a timestamp is scored with: `pred`, the error of the prediction of hidden patches; `embed`, the Mahalanobis
 * distance of the patch embedding from those of the training data; `window`, the same for whole windows; `combined`,
 * the mean of `pred` and `embed`; `multiscale`, the mean of `embed` and `window`.
 */
export type Score = 'pred' | 'embed' | 'combined' | 'window' | 'multiscale';

/** Which patches are hidden: a random set, one block, the last ones, or a block or the last ones by chance */
export type MaskMode = 'random' | 'block' | 'forecast' | 'mixed';

export interface TSJEPAODOptions {
  /** Default `'lejepa'` */
  variant?: Variant;
  /** Constants of the version that differ from the published ones, for example `{ covWeight: 5 }` for `'vicreg'` */
  variantParams?: Record<string, number | [number, number] | null>;
  /** Timestamps per window, a multiple of `patchLen`. Default 100 */
  windowSize?: number;
  /** Timestamps per patch. Default 10 */
  patchLen?: number;
  /** Timestamps between two windows that are scored. A larger step is faster and coarser. Default 1 */
  step?: number;
  /** Timestamps between two training windows. Default half of `patchLen` */
  trainStep?: number | null;
  /** The network is trained on a random sample if there are more windows. Default 5000 */
  maxTrainWindows?: number;
  /** Width of the embeddings, a multiple of `nHeads`. Default 64 */
  dModel?: number;
  /** Default 4 */
  nHeads?: number;
  /** Layers of the encoder. Default 2 */
  nLayers?: number;
  /** Layers of the predictor. Default 1 */
  predLayers?: number;
  /** Layer normalisation at the end of the encoder. Default: as the version has it */
  encoderNorm?: boolean | null;
  /** Default `'block'`. Ignored by `'lenepa'`, `'lewm'` and `'cfjepa'`, which have no masks */
  maskMode?: MaskMode;
  /** Share of the patches that is hidden. Default 0.3 */
  maskRatio?: number;
  /** Masks per window when scoring. Default: all positions of a block, or 8 random masks */
  nMaskSamples?: number | null;
  /** Weight of SIGReg in `'lejepa'`. Default 0.05 */
  sigregWeight?: number;
  /** Random directions of the sliced regularisers. Default 128 */
  sigregSlices?: number;
  /** Momentum of the target encoder at the start. Default: as the version has it */
  emaMomentum?: number | null;
  /** Weight of an additional loss that rebuilds the input, for `'lejepa'` and `'ijepa'`. Default 0 */
  reconWeight?: number;
  /** Default `'multiscale'` */
  score?: Score;
  /** How the scores of the windows over a timestamp are joined. Default `'mean'` */
  scoreAggregation?: 'mean' | 'max';
  /** Default 10 */
  epochs?: number;
  /** Learning rate. Default 0.001 */
  lr?: number;
  /** Default 0.0001 */
  weightDecay?: number;
  /** Default 64 */
  batchSize?: number;
  /** Largest norm of the gradient, or null. Default 1 */
  gradClip?: number | null;
  /** Default 42 */
  randomState?: number;
  /** Expected share of anomalies in the training series; it sets the threshold. Default 0.1 */
  contamination?: number;
}

export type Progress =
  /** After every training step. `done` and `total` count steps; `'teacher'` is the first stage of `'salt'` */
  | { stage: 'train' | 'teacher'; done: number; total: number; epoch: number; epochs: number; loss: number }
  /** `done` and `total` count windows */
  | { stage: 'calibrate' | 'score'; done: number; total: number };

export interface RunOptions {
  onProgress?: (progress: Progress) => void;
}

/** Detects anomalies in a time series with a JEPA. The counterpart of the class of this name in the Python package. */
export class TSJEPAOD {
  constructor(options?: TSJEPAODOptions);
  /** The options with all defaults filled in */
  readonly options: Required<TSJEPAODOptions>;
  readonly fitted: boolean;
  /** Scores of the training series, or null before `fit` */
  readonly decisionScores: Float64Array | null;
  /** 1 where the training series is above the threshold, or null before `fit` */
  readonly labels: Uint8Array | null;
  /** The (1 - contamination) quantile of the training scores, or null before `fit` */
  readonly threshold: number | null;

  /** Fit on a (mostly normal) series. Blocks the thread: see `fitInWorkers` for pages. */
  fit(X: Series, run?: RunOptions): this;
  /** One score per timestamp, higher for more abnormal. Timestamps without a score get the threshold. */
  decisionFunction(X: Series, run?: RunOptions): Float64Array;
  /** 1 for timestamps whose score is above the threshold */
  predict(X: Series, run?: RunOptions): Uint8Array;
  /** 1 for scores above a threshold, by default that of the detector */
  label(scores: ArrayLike<number>, threshold?: number): Uint8Array;

  /** The fitted detector as a safetensors file, which the Rust crate jepa-od-rs reads as well */
  toBytes(): Uint8Array;
  /** Read a detector that `toBytes` or jepa-od-rs wrote. Runs no code from the file. */
  static fromBytes(bytes: Uint8Array | ArrayBuffer): TSJEPAOD;
}

export const VARIANTS: readonly Variant[];
export const SCORES: readonly Score[];
export const MASK_MODES: readonly MaskMode[];
export const DEFAULTS: Readonly<Required<TSJEPAODOptions>>;
