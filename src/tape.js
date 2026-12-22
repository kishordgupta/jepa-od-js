// Tensors and backpropagation. A tensor is n rows of d numbers; sequences are stored as rows next to each other, so
// that "T rows per group" is a batch of sequences of length T. A tape records how to push gradients back through every
// operation. Results are stored in single precision, as in PyTorch, and sums run in double precision.
import { inputGradient, multiply, weightGradient } from './kernels.js';

export const tensor = (n, d, withGrad = false) => ({ n, d, v: new Float32Array(n * d), g: withGrad ? new Float32Array(n * d) : null });
export const constant = (v, d) => ({ n: v.length / d, d, v, g: null });
export const detach = x => ({ n: x.n, d: x.d, v: x.v, g: null });

const EPS = 1e-5; // of layer and batch normalisation

// Complementary error function, relative error below 1.2e-7
function erfc(x) {
  const z = Math.abs(x), t = 1 / (1 + 0.5 * z);
  const r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
    t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
  return x >= 0 ? r : 2 - r;
}

export class Tape {
  /** grad: record gradients. train: batch normalisation uses the batch instead of its running statistics. */
  constructor({ grad = false, train = false } = {}) { this.grad = grad; this.train = train; this.steps = []; }

  /** A tape for a network that takes no part in the gradient, such as a target encoder. */
  frozen() { return new Tape({ train: this.train }); }
  result(n, d, ...inputs) { return tensor(n, d, this.grad && inputs.some(x => x.g)); }
  record(y, step) { if (y.g) this.steps.push(step); return y; }
  backward() { for (let i = this.steps.length - 1; i >= 0; i--) this.steps[i](); this.steps = []; }

  /** x W^T + b, with W stored as [outputs, inputs] */
  linear(x, W, b) {
    const N = x.n, I = x.d, O = W.n, y = this.result(N, O, x, W, b);
    multiply(N, I, O, x.v, W.v, b.v, y.v);
    return this.record(y, () => {
      if (x.g) inputGradient(N, I, O, y.g, W.v, x.g);
      if (b.g) for (let i = 0; i < y.g.length; i++) b.g[i % O] += y.g[i];
      if (W.g) weightGradient(N, I, O, y.g, x.v, W.g);
    });
  }

  /** One affine map per position. W is [positions * inputs, outputs], b is [positions, outputs]. */
  tokenLinear(x, W, b) {
    const I = x.d, O = b.d, T = b.n, N = x.n, y = this.result(N, O, x, W, b), xv = x.v, yv = y.v, Wv = W.v;
    for (let n = 0; n < N; n++) {
      const t = n % T, r = n * O;
      for (let o = 0; o < O; o++) yv[r + o] = b.v[t * O + o];
      for (let i = 0; i < I; i++) { const u = xv[n * I + i], w = (t * I + i) * O; for (let o = 0; o < O; o++) yv[r + o] += u * Wv[w + o]; }
    }
    return this.record(y, () => {
      for (let n = 0; n < N; n++) {
        const t = n % T, r = n * O;
        for (let o = 0; o < O; o++) b.g[t * O + o] += y.g[r + o];
        for (let i = 0; i < I; i++) {
          const u = xv[n * I + i], w = (t * I + i) * O;
          let sum = 0;
          for (let o = 0; o < O; o++) { const g = y.g[r + o]; W.g[w + o] += u * g; sum += g * Wv[w + o]; }
          if (x.g) x.g[n * I + i] += sum;
        }
      }
    });
  }

  /** a + b, where b is repeated if it has fewer rows */
  add(a, b) {
    const y = this.result(a.n, a.d, a, b), N = y.v.length, L = b.v.length, av = a.v, bv = b.v, yv = y.v;
    for (let s = 0; s < N; s += L) for (let i = 0; i < L; i++) yv[s + i] = av[s + i] + bv[i];
    return this.record(y, () => {
      const { g } = y, ag = a.g, bg = b.g;
      if (ag) for (let i = 0; i < N; i++) ag[i] += g[i];
      if (bg) for (let s = 0; s < N; s += L) for (let i = 0; i < L; i++) bg[i] += g[s + i];
    });
  }

  /** The given rows of x, in the given order */
  pick(x, rows) {
    const D = x.d, y = this.result(rows.length, D, x);
    for (let i = 0; i < rows.length; i++) { const a = rows[i] * D, r = i * D; for (let j = 0; j < D; j++) y.v[r + j] = x.v[a + j]; }
    return this.record(y, () => { for (let i = 0; i < rows.length; i++) { const a = rows[i] * D, r = i * D; for (let j = 0; j < D; j++) x.g[a + j] += y.g[r + j]; } });
  }

  /** Rows [from, to) of every group of T rows */
  slice(x, T, from, to) {
    if (from === 0 && to === T) return x;
    const M = to - from, rows = new Int32Array(x.n / T * M);
    for (let i = 0; i < rows.length; i++) rows[i] = Math.floor(i / M) * T + from + i % M;
    return this.pick(x, rows);
  }

  /** The rows of several tensors, joined group by group */
  join(groups, ...parts) {
    const D = parts[0].d, total = parts.reduce((s, p) => s + p.v.length, 0), y = this.result(total / D, D, ...parts), W = total / groups;
    const each = f => { let at = 0; for (const p of parts) { const L = p.v.length / groups; for (let g = 0; g < groups; g++) f(p, g * L, g * W + at, L); at += L; } };
    each((p, from, to, L) => y.v.set(p.v.subarray(from, from + L), to));
    return this.record(y, () => each((p, from, to, L) => { if (p.g) for (let i = 0; i < L; i++) p.g[from + i] += y.g[to + i]; }));
  }

  /** Tensors with equal numbers of rows, side by side */
  beside(...parts) {
    const N = parts[0].n, D = parts.reduce((s, p) => s + p.d, 0), y = this.result(N, D, ...parts);
    const each = f => { let at = 0; for (const p of parts) { f(p, at); at += p.d; } };
    each((p, at) => { for (let n = 0; n < N; n++) for (let j = 0; j < p.d; j++) y.v[n * D + at + j] = p.v[n * p.d + j]; });
    return this.record(y, () => each((p, at) => { if (p.g) for (let n = 0; n < N; n++) for (let j = 0; j < p.d; j++) p.g[n * p.d + j] += y.g[n * D + at + j]; }));
  }

  /** Columns [from, to) */
  columns(x, from, to) {
    const D = to - from, y = this.result(x.n, D, x);
    for (let n = 0; n < x.n; n++) for (let j = 0; j < D; j++) y.v[n * D + j] = x.v[n * x.d + from + j];
    return this.record(y, () => { for (let n = 0; n < x.n; n++) for (let j = 0; j < D; j++) x.g[n * x.d + from + j] += y.g[n * D + j]; });
  }

  clamp(x, low, high) {
    const y = this.result(x.n, x.d, x);
    for (let i = 0; i < y.v.length; i++) y.v[i] = Math.min(high, Math.max(low, x.v[i]));
    return this.record(y, () => { for (let i = 0; i < y.g.length; i++) if (x.v[i] >= low && x.v[i] <= high) x.g[i] += y.g[i]; });
  }

  /** Every group of T rows averaged along the rows to `out` rows, as `F.adaptive_avg_pool1d` does */
  pool(x, T, out) {
    const D = x.d, B = x.n / T, y = this.result(B * out, D, x);
    const each = f => { for (let o = 0; o < out; o++) { const from = Math.floor(o * T / out), to = Math.ceil((o + 1) * T / out); for (let b = 0; b < B; b++) for (let t = from; t < to; t++) f((b * out + o) * D, (b * T + t) * D, 1 / (to - from)); } };
    each((r, a, w) => { for (let j = 0; j < D; j++) y.v[r + j] += w * x.v[a + j]; });
    return this.record(y, () => each((r, a, w) => { for (let j = 0; j < D; j++) x.g[a + j] += w * y.g[r + j]; }));
  }
  /** Mean of every group of T rows */
  mean(x, T) { return this.pool(x, T, 1); }

  /** mean + noise * exp(logvar / 2) */
  sample(mean, logvar, noise) {
    const y = this.result(mean.n, mean.d, mean, logvar);
    for (let i = 0; i < y.v.length; i++) y.v[i] = mean.v[i] + noise[i] * Math.exp(0.5 * logvar.v[i]);
    return this.record(y, () => { for (let i = 0; i < y.g.length; i++) { mean.g[i] += y.g[i]; logvar.g[i] += y.g[i] * 0.5 * noise[i] * Math.exp(0.5 * logvar.v[i]); } });
  }

  /** Every row divided by its length */
  unit(x) {
    const D = x.d, y = this.result(x.n, D, x), inv = new Float32Array(x.n);
    for (let n = 0; n < x.n; n++) {
      let s = 0;
      for (let i = n * D; i < (n + 1) * D; i++) s += x.v[i] * x.v[i];
      inv[n] = 1 / Math.max(Math.sqrt(s), 1e-12);
      for (let i = n * D; i < (n + 1) * D; i++) y.v[i] = x.v[i] * inv[n];
    }
    return this.record(y, () => {
      for (let n = 0; n < x.n; n++) { let s = 0; for (let i = n * D; i < (n + 1) * D; i++) s += y.g[i] * y.v[i]; for (let i = n * D; i < (n + 1) * D; i++) x.g[i] += inv[n] * (y.g[i] - s * y.v[i]); }
    });
  }

  relu(x) {
    const y = this.result(x.n, x.d, x);
    for (let i = 0; i < y.v.length; i++) y.v[i] = x.v[i] > 0 ? x.v[i] : 0;
    return this.record(y, () => { for (let i = 0; i < y.g.length; i++) if (x.v[i] > 0) x.g[i] += y.g[i]; });
  }

  gelu(x) {
    const y = this.result(x.n, x.d, x), xv = x.v, cdf = y.g && new Float32Array(xv.length);
    for (let i = 0; i < xv.length; i++) { const c = 0.5 * erfc(-xv[i] * Math.SQRT1_2); y.v[i] = xv[i] * c; if (cdf) cdf[i] = c; }
    return this.record(y, () => { for (let i = 0; i < xv.length; i++) x.g[i] += y.g[i] * (cdf[i] + xv[i] * 0.3989422804014327 * Math.exp(-0.5 * xv[i] * xv[i])); });
  }

  /** Layer normalisation of every row, with an optional scale w and shift b */
  layerNorm(x, w, b) {
    const D = x.d, y = w ? this.result(x.n, D, x, w, b) : this.result(x.n, D, x), h = w ? new Float32Array(x.v.length) : y.v, inv = new Float32Array(x.n);
    for (let n = 0; n < x.n; n++) {
      const a = n * D; let m = 0, s = 0;
      for (let i = 0; i < D; i++) m += x.v[a + i];
      m /= D;
      for (let i = 0; i < D; i++) { const e = x.v[a + i] - m; s += e * e; }
      const r = inv[n] = 1 / Math.sqrt(s / D + EPS);
      for (let i = 0; i < D; i++) h[a + i] = (x.v[a + i] - m) * r;
      if (w) for (let i = 0; i < D; i++) y.v[a + i] = h[a + i] * w.v[i] + b.v[i];
    }
    return this.record(y, () => {
      for (let n = 0; n < x.n; n++) {
        const a = n * D; let m = 0, c = 0;
        for (let i = 0; i < D; i++) { const g = y.g[a + i], q = w ? g * w.v[i] : g; if (w) { w.g[i] += g * h[a + i]; b.g[i] += g; } m += q; c += q * h[a + i]; }
        m /= D; c /= D;
        if (x.g) for (let i = 0; i < D; i++) x.g[a + i] += inv[n] * ((w ? y.g[a + i] * w.v[i] : y.g[a + i]) - m - c * h[a + i]);
      }
    });
  }

  /** `nn.BatchNorm1d` over all rows. In training the running statistics move by a tenth towards those of the batch. */
  batchNorm(x, { weight: w, bias: b, running_mean: mean, running_var: variance }) {
    const D = x.d, N = x.n, xv = x.v, L = xv.length, y = this.result(N, D, x, w, b), m = new Float64Array(D), s = new Float64Array(D), h = new Float32Array(L);
    if (this.train) {
      for (let r = 0; r < L; r += D) for (let j = 0; j < D; j++) m[j] += xv[r + j] / N;
      for (let r = 0; r < L; r += D) for (let j = 0; j < D; j++) { const e = xv[r + j] - m[j]; s[j] += e * e / N; }
      for (let j = 0; j < D; j++) { mean.v[j] = 0.9 * mean.v[j] + 0.1 * m[j]; variance.v[j] = 0.9 * variance.v[j] + 0.1 * s[j] * N / Math.max(1, N - 1); }
    } else { m.set(mean.v); s.set(variance.v); }
    for (let j = 0; j < D; j++) s[j] = 1 / Math.sqrt(s[j] + EPS);
    for (let r = 0; r < L; r += D) for (let j = 0; j < D; j++) { h[r + j] = (xv[r + j] - m[j]) * s[j]; y.v[r + j] = h[r + j] * w.v[j] + b.v[j]; }
    return this.record(y, () => {
      const { g } = y, sum = new Float64Array(D), along = new Float64Array(D);
      for (let r = 0; r < L; r += D) for (let j = 0; j < D; j++) { sum[j] += g[r + j]; along[j] += g[r + j] * h[r + j]; }
      for (let j = 0; j < D; j++) { w.g[j] += along[j]; b.g[j] += sum[j]; }
      if (!this.train) { sum.fill(0); along.fill(0); }
      if (x.g) for (let r = 0; r < L; r += D) for (let j = 0; j < D; j++) x.g[r + j] += w.v[j] * s[j] * (g[r + j] - (sum[j] + h[r + j] * along[j]) / N);
    });
  }

  /** Multi-head self-attention within groups of T rows. qkv holds queries, keys and values side by side. */
  attention(qkv, T, heads, causal) {
    const W = qkv.d, D = W / 3, d = D / heads, B = qkv.n / T, scale = 1 / Math.sqrt(d), y = this.result(qkv.n, D, qkv), v = qkv.v;
    const P = new Float32Array(B * heads * T * T), row = new Float64Array(T);
    for (let b = 0; b < B; b++) for (let h = 0; h < heads; h++) for (let i = 0; i < T; i++) {
      const J = causal ? i + 1 : T, q = (b * T + i) * W + h * d, p = ((b * heads + h) * T + i) * T, o = (b * T + i) * D + h * d;
      let max = -Infinity, z = 0;
      for (let j = 0; j < J; j++) { const k = (b * T + j) * W + D + h * d; let s = 0; for (let e = 0; e < d; e++) s += v[q + e] * v[k + e]; s *= scale; row[j] = s; if (s > max) max = s; }
      for (let j = 0; j < J; j++) z += (row[j] = Math.exp(row[j] - max));
      for (let j = 0; j < J; j++) { const a = P[p + j] = row[j] / z, k = (b * T + j) * W + 2 * D + h * d; for (let e = 0; e < d; e++) y.v[o + e] += a * v[k + e]; }
    }
    return this.record(y, () => {
      const g = qkv.g;
      for (let b = 0; b < B; b++) for (let h = 0; h < heads; h++) for (let i = 0; i < T; i++) {
        const J = causal ? i + 1 : T, q = (b * T + i) * W + h * d, p = ((b * heads + h) * T + i) * T, o = (b * T + i) * D + h * d;
        let m = 0;
        for (let j = 0; j < J; j++) { const k = (b * T + j) * W + 2 * D + h * d, a = P[p + j]; let s = 0; for (let e = 0; e < d; e++) { const u = y.g[o + e]; s += u * v[k + e]; g[k + e] += a * u; } row[j] = s; m += a * s; }
        for (let j = 0; j < J; j++) { const c = P[p + j] * (row[j] - m) * scale, k = (b * T + j) * W + D + h * d; for (let e = 0; e < d; e++) { g[q + e] += c * v[k + e]; g[k + e] += c * v[q + e]; } }
      }
    });
  }

  /** `Conv1d` with stride = kernel inside every patch. A row holds a patch, one time step after the other. */
  patchConv(x, W, b, channels, kernel) { // W is [outputs, channels * kernel]
    const O = W.n, steps = Math.floor(x.d / channels / kernel), D = O * steps, y = this.result(x.n, D, x, W, b);
    const each = f => { for (let n = 0; n < x.n; n++) for (let o = 0; o < O; o++) for (let s = 0; s < steps; s++) f(n * D + o * steps + s, o, n * x.d + s * kernel * channels); };
    each((r, o, a) => { let sum = b.v[o]; for (let c = 0; c < channels; c++) for (let k = 0; k < kernel; k++) sum += W.v[(o * channels + c) * kernel + k] * x.v[a + k * channels + c]; y.v[r] = sum; });
    return this.record(y, () => each((r, o, a) => { const g = y.g[r]; b.g[o] += g; for (let c = 0; c < channels; c++) for (let k = 0; k < kernel; k++) W.g[(o * channels + c) * kernel + k] += g * x.v[a + k * channels + c]; }));
  }

  /**
   * Dilated depthwise `Conv1d` with zero padding along the T rows of every group. W is [channels, kernel], with a
   * multiple of three taps, which are done three at a time.
   */
  depthwiseConv(x, T, W, b, dilation) {
    const D = x.d, K = W.d, B = x.n / T, xv = x.v, y = this.result(x.n, D, x, W, b), taps = new Float32Array(K * D); // [kernel, channels]
    for (let j = 0; j < D; j++) for (let k = 0; k < K; k++) taps[k * D + j] = W.v[j * K + k];
    // one(k, r, a): tap k from row a of x to row r of y. three(k, r, a, step): taps k to k + 2, from rows `step` apart.
    const each = (one, three) => {
      for (let k = 0; k < K; k += 3) {
        const shift = k * dilation - dilation * (K - 1) / 2, from = Math.max(0, -shift), to = Math.max(from, Math.min(T, T - shift - 2 * dilation));
        for (let g = 0; g < B * T; g += T) {
          for (let t = from; t < to; t++) three(k * D, (g + t) * D, (g + t + shift) * D, dilation * D);
          for (let i = 0; i < 3; i++) { const s = shift + i * dilation; for (let t = Math.max(0, -s); t < Math.min(T, T - s); t++) if (t < from || t >= to) one((k + i) * D, (g + t) * D, (g + t + s) * D); }
        }
      }
    };
    const yv = y.v;
    for (let r = 0; r < yv.length; r += D) yv.set(b.v, r);
    each(
      (k, r, a) => { for (let j = 0; j < D; j++) yv[r + j] += taps[k + j] * xv[a + j]; },
      (k, r, a, step) => { const l = k + D, m = l + D, c = a + step, e = c + step; for (let j = 0; j < D; j++) yv[r + j] += taps[k + j] * xv[a + j] + taps[l + j] * xv[c + j] + taps[m + j] * xv[e + j]; }
    );
    return this.record(y, () => {
      const yg = y.g, xg = x.g, tg = new Float64Array(K * D);
      for (let r = 0; r < yg.length; r += D) for (let j = 0; j < D; j++) b.g[j] += yg[r + j];
      each(
        (k, r, a) => { for (let j = 0; j < D; j++) { const g = yg[r + j]; tg[k + j] += g * xv[a + j]; xg[a + j] += g * taps[k + j]; } },
        (k, r, a, step) => {
          const l = k + D, m = l + D, c = a + step, e = c + step;
          for (let j = 0; j < D; j++) { const g = yg[r + j]; tg[k + j] += g * xv[a + j]; tg[l + j] += g * xv[c + j]; tg[m + j] += g * xv[e + j]; xg[a + j] += g * taps[k + j]; xg[c + j] += g * taps[l + j]; xg[e + j] += g * taps[m + j]; }
        }
      );
      for (let j = 0; j < D; j++) for (let k = 0; k < K; k++) W.g[j * K + k] += tg[k * D + j];
    });
  }
}
