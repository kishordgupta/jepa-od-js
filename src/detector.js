// The detector: train on windows of a series, then score every timestamp.
//
// Everything that runs over many windows is a "pass": ranges of windows are added to a sum, and sums can be merged.
// The methods `fitting` and `scoring` are generators that yield the passes they need and get the sums back: `run`
// below does this on one thread, and workers.js spreads the ranges over several workers.
import { constant, Tape } from './tape.js';
import { numpyChoice, TorchRng } from './random.js';
import { evalMasks, roundEven } from './masks.js';
import { Params } from './layers.js';
import { addRows, gaussian, mergeMoments, moments, quadratic } from './linalg.js';
import { RECIPES } from './variants.js';
import { resolveOptions } from './options.js';
import { train } from './train.js';
import { readModel, writeModel } from './model-file.js';

const MAX_CALIBRATION_WINDOWS = 50000;
/** Windows per range of a pass */
export const GRAIN = 64;

/** Check a series and store it row by row */
export function toSeries(X) {
  if (X === null || typeof X !== 'object' || typeof X.length !== 'number') throw new TypeError('The series must be an array with one number, or one array of channels, per timestamp.');
  const n = X.length, single = typeof X[0] === 'number', C = single ? 1 : X[0]?.length;
  if (n === 0 || !C) throw new RangeError('The series is empty.');
  const v = new Float64Array(n * C);
  for (let t = 0; t < n; t++) {
    const row = single ? null : X[t];
    if (!single && row?.length !== C) throw new RangeError(`Every timestamp needs ${C} channels; row ${t} has ${row?.length ?? 'none'}.`);
    for (let c = 0; c < C; c++) {
      const x = single ? X[t] : row[c];
      if (typeof x !== 'number' || !Number.isFinite(x)) throw new RangeError(`The series holds ${String(x)} at timestamp ${t}, channel ${c}. Fill the gaps first.`);
      v[t * C + c] = x;
    }
  }
  return { v, n, C };
}

/** numpy.percentile */
export function percentile(values, q) {
  const s = Float64Array.from(values).sort(), at = q / 100 * (s.length - 1), i = Math.floor(at);
  return i + 1 < s.length ? s[i] + (at - i) * (s[i + 1] - s[i]) : s[i];
}

// Count, sum and sum of squares, of which mean and standard deviation are made
const spread = () => ({ n: 0, sum: 0, squares: 0 });
const addValue = (s, x) => { s.n++; s.sum += x; s.squares += x * x; };
const mergeSpread = (a, b) => { a.n += b.n; a.sum += b.sum; a.squares += b.squares; };
const scaleOf = ({ n, sum, squares }) => { const mean = sum / n; return { mean, std: Math.max(Math.sqrt(Math.max(0, squares / n - mean * mean)), 1e-8) }; };

export class TSJEPAOD {
  constructor(options = {}) { this.options = resolveOptions(options); this.reset(); }

  reset() {
    /** Statistics of the training data: everything a pass needs besides the network and the series */
    this.stats = {};
    this.net = this.params = this.series = null;
    this.cache = new Map();
    /** Scores of the training series, the threshold on them, and 1 where a score is above it */
    this.decisionScores = this.labels = this.threshold = null;
  }

  get fitted() { return this.threshold !== null; }

  /** Create the network for a number of channels, with the initial weights that PyTorch draws */
  build(channels) {
    const o = this.options, recipe = RECIPES[o.variant], T = this.T = o.windowSize / o.patchLen;
    this.channels = channels;
    this.nMask = Math.min(T - 1, Math.max(1, roundEven(o.maskRatio * T)));
    const p = new Params(new TorchRng(o.randomState));
    this.net = new recipe.network(p, {
      T, I: o.patchLen * channels, D: o.dModel, heads: o.nHeads, layers: o.nLayers, predLayers: o.predLayers, patchLen: o.patchLen, channels,
      encoderNorm: o.encoderNorm ?? recipe.encoderNorm ?? false, params: { ...recipe.params, ...o.variantParams }, slices: o.sigregSlices, sigregWeight: o.sigregWeight, reconWeight: o.reconWeight
    });
    this.params = p.list;
    this.masks = this.net.masks?.() ?? evalMasks(T, this.nMask, o.maskMode, o.nMaskSamples, new TorchRng(o.randomState + 1));
  }

  /** Values of the windows that start at the given timestamps */
  windows(starts) {
    const { v, C } = this.series, L = this.options.windowSize * C, out = new Float32Array(starts.length * L);
    for (let i = 0; i < starts.length; i++) out.set(v.subarray(starts[i] * C, starts[i] * C + L), i * L);
    return out;
  }

  setSeries({ v, n, C }) {
    const { mean, std } = this.stats.input, out = new Float32Array(v.length);
    for (let i = 0; i < v.length; i++) out[i] = (v[i] - mean[i % C]) / std[i % C];
    this.series = { v: out, n, C };
  }

  /** Errors (per window, mask and hidden patch) and embeddings (per window and patch) */
  raw(starts) {
    const { errors, embeddings } = this.net.errors(new Tape(), constant(this.windows(starts), this.options.patchLen * this.channels), starts.length, this.masks);
    return { errors, embeddings: embeddings.v };
  }

  // ---- passes ----------------------------------------------------------------------------------------------------
  // moments: errors and covariance of the embeddings, per patch or per window. distances: Mahalanobis distances from
  // that Gaussian. score: sums (or maxima) and counts per timestamp.

  /** The empty sum of a pass */
  begin({ op, whole }) {
    if (op === 'moments') return { errors: spread(), moments: moments(this.options.dModel * (whole ? this.T : 1)) };
    if (op === 'distances') return spread();
    const { n } = this.series, { score, scoreAggregation } = this.options, names = { combined: ['pred', 'embed'], multiscale: ['embed', 'window'] }[score] ?? [score];
    return Object.fromEntries(names.map(name => [name, { value: new Float64Array(n).fill(scoreAggregation === 'max' ? -Infinity : 0), count: new Uint32Array(n) }]));
  }

  /** Add the windows [from, to) of a pass to a sum */
  work({ op, whole, starts }, sum, from, to) {
    const { step, windowSize, patchLen, dModel: D } = this.options, { T, masks, cache, stats } = this;
    const at = Int32Array.from({ length: to - from }, (_, i) => starts ? starts[from + i] : (from + i) * step);
    const distances = (embeddings, { mean, precision }, use) => { const size = mean.length, room = new Float64Array(size); for (let i = 0; i * size < embeddings.length; i++) use(quadratic(precision, embeddings, i * size, mean, room), i); };
    if (op === 'distances') { // the embeddings are still there if this thread did the range before
      distances(cache.get(from) ?? this.raw(at).embeddings, whole ? stats.window : stats.token, d => addValue(sum, d));
      cache.delete(from);
      return;
    }
    const { errors, embeddings } = this.raw(at);
    if (op === 'moments') {
      cache.set(from, embeddings);
      for (const e of errors) addValue(sum.errors, e);
      addRows(sum.moments, embeddings);
      return;
    }
    const max = this.options.scoreAggregation === 'max', per = masks.rows * masks.m;
    const add = ({ value, count }, start, length, x) => { for (let t = start; t < start + length; t++) { count[t]++; if (!max) value[t] += x; else if (x > value[t]) value[t] = x; } };
    if (sum.pred) for (let i = 0; i < errors.length; i++) add(sum.pred, at[Math.floor(i / per)] + masks.tgt[i % per] * patchLen, patchLen, (errors[i] - stats.error.mean) / stats.error.std);
    if (sum.embed) distances(embeddings, stats.token, (d, i) => add(sum.embed, at[Math.floor(i / T)] + i % T * patchLen, patchLen, d));
    if (sum.window) distances(embeddings, stats.window, (d, i) => add(sum.window, at[i], windowSize, d));
  }

  /** Add one sum of a pass to another */
  merge({ op }, a, b) {
    if (op === 'moments') { mergeSpread(a.errors, b.errors); mergeMoments(a.moments, b.moments); }
    else if (op === 'distances') mergeSpread(a, b);
    else for (const name of Object.keys(a)) for (let t = 0, max = this.options.scoreAggregation === 'max'; t < a[name].count.length; t++) {
      a[name].count[t] += b[name].count[t];
      a[name].value[t] = max ? Math.max(a[name].value[t], b[name].value[t]) : a[name].value[t] + b[name].value[t];
    }
    return a;
  }

  // ---- fitting and scoring ---------------------------------------------------------------------------------------
  *fitting(series, report) {
    const o = this.options, { v, n, C } = series;
    if (n < o.windowSize + o.patchLen) throw new RangeError(`The series has ${n} timestamps; windowSize ${o.windowSize} and patchLen ${o.patchLen} need at least ${o.windowSize + o.patchLen}.`);
    this.reset();
    const mean = new Float64Array(C), std = new Float64Array(C);
    for (let i = 0; i < v.length; i++) mean[i % C] += v[i] / n;
    for (let i = 0; i < v.length; i++) std[i % C] += (v[i] - mean[i % C]) ** 2 / n;
    this.stats.input = { mean, std: std.map(s => Math.sqrt(s) + 1e-8) };
    this.setSeries(series);
    this.build(C);

    const every = o.trainStep ?? Math.max(1, o.patchLen >> 1), count = Math.floor((n - o.windowSize) / every) + 1;
    const starts = (count > o.maxTrainWindows ? numpyChoice(o.randomState, count, o.maxTrainWindows) : Int32Array.from({ length: count }, (_, i) => i)).map(i => i * every);
    const { ema } = RECIPES[o.variant];
    train(this.net, this.params, new TorchRng(o.randomState), starts.length, rows => this.windows(Array.from(rows, r => starts[r])), {
      ...o, T: this.T, I: o.patchLen * C, nMask: this.nMask, ema: ema && { ...ema, momentum: o.emaMomentum ?? ema.momentum }
    }, report);

    const patches = yield { op: 'moments', stage: 'calibrate', starts, n: starts.length };
    this.stats.error = scaleOf(patches.errors);
    this.stats.token = gaussian(patches.moments);
    this.stats.patchDistance = scaleOf(yield { op: 'distances', stage: 'calibrate', starts, n: starts.length });
    if (o.score === 'window' || o.score === 'multiscale') { // a Gaussian of whole windows, at the scoring step
      const all = Math.floor((n - o.windowSize) / o.step) + 1, used = Math.min(all, MAX_CALIBRATION_WINDOWS), pass = { stage: 'calibrate', whole: true, n: used };
      pass.starts = Int32Array.from({ length: used }, (_, i) => o.step * (used === all ? i : roundEven(i * ((all - 1) / (used - 1)))));
      this.stats.window = gaussian((yield { op: 'moments', ...pass }).moments);
      this.stats.windowDistance = scaleOf(yield { op: 'distances', ...pass });
    }
    const { scores, valid } = yield* this.pass(), known = scores.filter((_, t) => valid[t]);
    if (!known.every(Number.isFinite)) throw new Error('The scores are not finite: training may have diverged.');
    this.threshold = percentile(known, 100 * (1 - o.contamination));
    this.decisionScores = scores.map((s, t) => valid[t] ? s : this.threshold);
    this.labels = this.label(this.decisionScores);
    this.series = null;
  }

  *scoring(series) {
    if (!this.fitted) throw new Error('Call fit first.');
    if (series.C !== this.channels) throw new RangeError(`The detector was fitted on ${this.channels} channels, the series has ${series.C}.`);
    if (series.n < this.options.windowSize) throw new RangeError(`The series has ${series.n} timestamps, fewer than windowSize (${this.options.windowSize}).`);
    this.setSeries(series);
    const { scores, valid } = yield* this.pass();
    this.series = null;
    return scores.map((s, t) => valid[t] ? s : this.threshold);
  }

  *pass() {
    const { n } = this.series, { windowSize, step, score, scoreAggregation } = this.options, max = scoreAggregation === 'max', { patchDistance, windowDistance } = this.stats;
    const sums = yield { op: 'score', stage: 'score', starts: null, n: Math.floor((n - windowSize) / step) + 1 };
    // scores that are averaged are standardised first; the errors are already
    const same = { mean: 0, std: 1 }, scales = { pred: same, embed: score === 'embed' ? same : patchDistance, window: score === 'window' ? same : windowDistance };
    const scores = new Float64Array(n), valid = new Uint8Array(n);
    for (let t = 0; t < n; t++) {
      let known = 0;
      for (const [name, { value, count }] of Object.entries(sums)) if (count[t]) { known++; scores[t] += ((max ? value[t] : value[t] / count[t]) - scales[name].mean) / scales[name].std; }
      if (known) { valid[t] = 1; scores[t] /= known; }
    }
    return { scores, valid };
  }

  /** Run a generator of passes on this thread */
  run(steps, report) {
    let state = steps.next();
    while (!state.done) {
      const pass = state.value, sum = this.begin(pass);
      for (let from = 0; from < pass.n; from += GRAIN) { const to = Math.min(pass.n, from + GRAIN); this.work(pass, sum, from, to); report?.({ stage: pass.stage, done: to, total: pass.n }); }
      state = steps.next(sum);
    }
    return state.value;
  }

  /** Everything that `fit` found, as plain values that can be sent to a worker */
  snapshot() { return { channels: this.channels, tensors: this.params.map(p => p.v), stats: this.stats, threshold: this.threshold, decisionScores: this.decisionScores }; }
  restore({ channels, tensors, stats, threshold, decisionScores }) {
    this.build(channels);
    this.params.forEach((p, i) => { p.v = tensors[i]; });
    Object.assign(this, { stats, threshold, decisionScores, labels: decisionScores && this.label(decisionScores, threshold) });
    return this;
  }

  /** Fit on a (mostly normal) series: one number, or one array of channels, per timestamp */
  fit(X, { onProgress } = {}) { this.run(this.fitting(toSeries(X), onProgress), onProgress); return this; }

  /** One anomaly score per timestamp, higher for more abnormal */
  decisionFunction(X, { onProgress } = {}) { return this.run(this.scoring(toSeries(X)), onProgress); }

  /** 1 for anomalies: timestamps whose score is above the threshold */
  predict(X, options) { return this.label(this.decisionFunction(X, options)); }

  label(scores, threshold = this.threshold) { return Uint8Array.from(scores, s => s > threshold ? 1 : 0); }

  /** The fitted detector as a safetensors file, which jepa-od-rs can read as well */
  toBytes() {
    if (!this.fitted) throw new Error('Call fit first.');
    return writeModel(this);
  }

  /** Read a detector that `toBytes` or jepa-od-rs wrote */
  static fromBytes(bytes) { return readModel(bytes, options => new TSJEPAOD(options)); }
}
