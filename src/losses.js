// Losses and regularisers. Each returns its value and adds `weight` times its gradient to the inputs that have one, so
// that `tape.backward()` can start from there.
import { Tape } from './tape.js';
import { inverse } from './linalg.js';

export function mse(a, b, weight = 1) {
  const N = a.v.length;
  let sum = 0;
  for (let i = 0; i < N; i++) { const e = a.v[i] - b.v[i], g = 2 * e * weight / N; sum += e * e; if (a.g) a.g[i] += g; if (b.g) b.g[i] -= g; }
  return sum / N;
}

/** Mean absolute error, with an optional weight per row */
export function l1(a, b, weight = 1, rows = null) {
  const N = a.v.length;
  let sum = 0;
  for (let i = 0; i < N; i++) { const e = a.v[i] - b.v[i], w = rows ? rows[Math.floor(i / a.d)] : 1, g = Math.sign(e) * w * weight / N; sum += Math.abs(e) * w; if (a.g) a.g[i] += g; if (b.g) b.g[i] -= g; }
  return sum / N;
}

/** KL divergence between two diagonal Gaussians, KL(q || p), summed over the dimensions and averaged over the rows */
export function gaussianKl(q, p, weight = 1) {
  const n = q.mean.n, w = 0.5 * weight / n;
  let sum = 0;
  for (let i = 0; i < q.mean.v.length; i++) {
    const lq = q.logvar.v[i], lp = p.logvar.v[i], d = q.mean.v[i] - p.mean.v[i], ip = Math.exp(-lp), r = (Math.exp(lq) + d * d) * ip;
    sum += lp - lq + r - 1;
    q.mean.g[i] += w * 2 * d * ip; p.mean.g[i] -= w * 2 * d * ip;
    q.logvar.g[i] += w * (Math.exp(lq) * ip - 1); p.logvar.g[i] += w * (1 - r);
  }
  return 0.5 * sum / n;
}

/** Variance across tensors of equal size, averaged over all elements */
export function disagreement(views, weight = 1) {
  const V = views.length, N = views[0].v.length;
  let sum = 0;
  for (let i = 0; i < N; i++) {
    let m = 0;
    for (const x of views) m += x.v[i] / V;
    for (const x of views) { const e = x.v[i] - m; sum += e * e; x.g[i] += 2 * weight * e / (V * N); }
  }
  return sum / (V * N);
}

// Which rows of an embedding form a sample: row(g, n) = g * gs + n * ns
export const byPosition = (z, T) => ({ G: T, N: z.n / T, gs: 1, ns: T });
export const byWindow = (z, T) => ({ G: z.n / T, N: T, gs: T, ns: 1 });
export const allRows = z => ({ G: 1, N: z.n, gs: 0, ns: 1 });

/** Random unit directions, [slices, D]. PyTorch draws them as [D, slices]. */
function directions(D, slices, rng) {
  const drawn = rng.randn(D * slices), A = new Float32Array(D * slices);
  for (let m = 0; m < slices; m++) {
    let s = 0;
    for (let i = 0; i < D; i++) s += drawn[i * slices + m] ** 2;
    s = 1 / Math.max(Math.sqrt(s), 1e-12);
    for (let i = 0; i < D; i++) A[m * D + i] = drawn[i * slices + m] * s;
  }
  return { n: slices, d: D, v: A, g: null };
}
const project = (tape, z, A) => tape.linear(z, A, { n: 1, d: A.n, v: new Float32Array(A.n), g: null });

/** SIGReg of LeJEPA: the Epps-Pulley statistic that pulls random 1-D projections of every group towards N(0, 1). */
export function sigreg(z, { G, N, gs, ns }, slices, rng, weight = 1) {
  // The 17 knots on [-5, 5] are symmetric, so eight are enough: the one at zero adds nothing.
  const K = 8, dt = 0.625, M = slices, f = new Float64Array(K), w = new Float64Array(K);
  for (let k = 0; k < K; k++) { const t = (k + 1) * dt; f[k] = Math.exp(-0.5 * t * t); w[k] = 2 * dt * f[k] * (k === K - 1 ? 0.5 : 1); }
  const tape = new Tape({ grad: true }), proj = project(tape, z, directions(z.d, M, rng));
  const cos = new Float64Array(N * K), sin = new Float64Array(N * K), re = new Float64Array(K), im = new Float64Array(K);
  let loss = 0;
  for (let g = 0; g < G; g++) for (let m = 0; m < M; m++) {
    re.fill(0); im.fill(0);
    for (let n = 0; n < N; n++) {
      const u = proj.v[(g * gs + n * ns) * M + m] * dt, c1 = Math.cos(u), s1 = Math.sin(u);
      let c = 1, s = 0;
      for (let k = 0; k < K; k++) { const next = c * c1 - s * s1; s = s * c1 + c * s1; c = next; cos[n * K + k] = c; sin[n * K + k] = s; re[k] += c / N; im[k] += s / N; }
    }
    for (let k = 0; k < K; k++) loss += N * w[k] * ((re[k] - f[k]) ** 2 + im[k] ** 2) / (G * M);
    for (let n = 0; n < N; n++) { let d = 0; for (let k = 0; k < K; k++) d += w[k] * 2 * (k + 1) * dt * (im[k] * cos[n * K + k] - (re[k] - f[k]) * sin[n * K + k]); proj.g[(g * gs + n * ns) * M + m] = d * weight / (G * M); }
  }
  tape.backward();
  return loss;
}

/** VICReg's variance term: a hinge on the standard deviation of every dimension */
export function variance(z, { G, N, gs, ns }, weight = 1) {
  const D = z.d;
  let loss = 0;
  for (let g = 0; g < G; g++) for (let j = 0; j < D; j++) {
    let m = 0, s = 0;
    for (let n = 0; n < N; n++) m += z.v[(g * gs + n * ns) * D + j] / N;
    for (let n = 0; n < N; n++) s += (z.v[(g * gs + n * ns) * D + j] - m) ** 2 / (N - 1);
    const std = Math.sqrt(s + 1e-4);
    if (std >= 1) continue;
    loss += (1 - std) / (G * D);
    for (let n = 0; n < N; n++) { const i = (g * gs + n * ns) * D + j; z.g[i] -= weight * (z.v[i] - m) / (std * (N - 1) * G * D); }
  }
  return loss;
}

// Rows of group g minus their mean
function centred(z, { N, gs, ns }, g) {
  const D = z.d, mean = new Float64Array(D), e = new Float64Array(N * D);
  for (let n = 0; n < N; n++) for (let j = 0; j < D; j++) mean[j] += z.v[(g * gs + n * ns) * D + j] / N;
  for (let n = 0; n < N; n++) for (let j = 0; j < D; j++) e[n * D + j] = z.v[(g * gs + n * ns) * D + j] - mean[j];
  return { mean, e };
}
function covarianceOf(e, N, D) {
  const C = new Float64Array(D * D), scale = 1 / Math.max(1, N - 1);
  for (let n = 0; n < N; n++) for (let i = 0; i < D; i++) { const f = e[n * D + i] * scale; for (let j = 0; j <= i; j++) C[i * D + j] += f * e[n * D + j]; }
  for (let i = 0; i < D; i++) for (let j = 0; j < i; j++) C[j * D + i] = C[i * D + j];
  return C;
}

/** VICReg's covariance term: squared off-diagonal covariances, per dimension or per pair of dimensions */
export function covariance(z, groups, weight = 1, pairwise = false) {
  const { G, N, gs, ns } = groups, D = z.d, per = 1 / (G * (pairwise ? D * Math.max(1, D - 1) : D));
  let loss = 0;
  for (let g = 0; g < G; g++) {
    const { e } = centred(z, groups, g), C = covarianceOf(e, N, D);
    for (let i = 0; i < D; i++) C[i * D + i] = 0;
    for (let i = 0; i < D * D; i++) loss += C[i] * C[i] * per;
    const f = 4 * weight * per / Math.max(1, N - 1);
    for (let n = 0; n < N; n++) { const at = (g * gs + n * ns) * D; for (let i = 0; i < D; i++) { let s = 0; for (let j = 0; j < D; j++) s += C[i * D + j] * e[n * D + j]; z.g[at + i] += f * s; } }
  }
  return loss;
}

/** KerJEPA's Cramer-Wold MMD to N(0, sigma^2 I), in closed form */
export function cramerWold(z, { G, N, gs, ns }, sigma, weight = 1) {
  if (N < 2) return 0;
  const D = z.d, h = (4 / (3 * N)) ** 0.2 * sigma, gamma = 1 / (2 * h * h), a = 4 * gamma / Math.max(1, 2 * D - 3), s = 1 + 2 * gamma * sigma * sigma;
  let loss = 1 / Math.sqrt(1 + 4 * gamma * sigma * sigma);
  for (let g = 0; g < G; g++) for (let n = 0; n < N; n++) {
    const p = (g * gs + n * ns) * D;
    let sq = 0;
    for (let j = 0; j < D; j++) sq += z.v[p + j] ** 2;
    const c = 1 / Math.sqrt(1 + a / s * sq), fc = weight * 2 * a * c ** 3 / (s ** 1.5 * N * G);
    loss -= 2 * c / (Math.sqrt(s) * N * G);
    for (let j = 0; j < D; j++) z.g[p + j] += fc * z.v[p + j];
    for (let m = 0; m < n; m++) {
      const q = (g * gs + m * ns) * D;
      let d2 = 0;
      for (let j = 0; j < D; j++) d2 += (z.v[p + j] - z.v[q + j]) ** 2;
      const k = 1 / Math.sqrt(1 + a * d2), f = weight * 2 * a * k ** 3 / (N * (N - 1) * G);
      loss += 2 * k / (N * (N - 1) * G);
      for (let j = 0; j < D; j++) { const u = f * (z.v[p + j] - z.v[q + j]); z.g[p + j] -= u; z.g[q + j] += u; }
    }
  }
  return loss;
}

/** RDMReg of Rectified LpJEPA: sorted projections matched to those of samples of a rectified Laplace or Gaussian */
export function rectifiedMatch(z, { G, N, gs, ns }, { p, meanShift }, slices, rng, weight = 1) {
  const D = z.d, M = slices, A = directions(D, M, rng), y = { n: G * N, d: D, v: new Float32Array(G * N * D), g: null };
  if (p === 2) { const e = rng.randn(y.v.length); for (let i = 0; i < e.length; i++) y.v[i] = Math.max(0, meanShift + e[i]); }
  else for (let i = 0; i < y.v.length; i++) { const u = Math.min(1 - 1e-7, Math.max(1e-7, rng.uniform())) - 0.5; y.v[i] = Math.max(0, meanShift - Math.sign(u) * Math.log1p(-2 * Math.abs(u)) / Math.SQRT2); }
  const tape = new Tape({ grad: true }), zp = project(tape, z, A), yp = project(new Tape(), y, A), own = new Float32Array(N), order = new Array(N), scale = 1 / (G * N * M);
  let loss = 0;
  for (let g = 0; g < G; g++) for (let m = 0; m < M; m++) {
    for (let n = 0; n < N; n++) { own[n] = yp.v[(g * N + n) * M + m]; order[n] = (g * gs + n * ns) * M + m; }
    own.sort(); order.sort((i, j) => zp.v[i] - zp.v[j]);
    for (let n = 0; n < N; n++) { const e = zp.v[order[n]] - own[n]; loss += e * e * scale; zp.g[order[n]] = 2 * e * scale * weight; }
  }
  tape.backward();
  return loss;
}

/** SACReg of lambda-JEPA: the divergence between the Gaussian of the embeddings and N(0, I), per dimension */
export function sacReg(z, eps, rng, weight = 1) {
  if (z.n < 2) return 0;
  if (z.n < 2 * z.d) { // too few rows for a covariance of full rank: look at random orthonormal directions
    const k = Math.max(1, z.n >> 1), tape = new Tape({ grad: true }), low = project(tape, z, orthonormal(rng.randn(z.d * k), z.d, k)), loss = sacOf(low, eps, weight);
    tape.backward();
    return loss;
  }
  return sacOf(z, eps, weight);
}
function sacOf(z, eps, weight) {
  const D = z.d, N = z.n, { mean, e } = centred(z, allRows(z), 0), C = covarianceOf(e, N, D), P = new Float64Array(D * D);
  let loss = -D;
  for (let i = 0; i < D; i++) { C[i * D + i] += eps; loss += mean[i] ** 2 + C[i * D + i]; }
  const inv = inverse(C, D);
  if (!inv) return NaN;
  for (let i = 0, k = 0; i < D; i++) for (let j = 0; j <= i; j++) P[i * D + j] = P[j * D + i] = inv.packed[k++];
  for (let n = 0; n < N; n++) for (let i = 0; i < D; i++) { let s = 0; for (let j = 0; j < D; j++) s += P[i * D + j] * e[n * D + j]; z.g[n * D + i] += weight / D * (mean[i] / N + (e[n * D + i] - s) / (N - 1)); }
  return 0.5 * (loss - inv.logdet) / D;
}
/** Orthonormal columns that span those of a (D, k) matrix, returned as rows */
function orthonormal(X, D, k) {
  const Q = new Float32Array(k * D);
  for (let c = 0; c < k; c++) {
    const q = Float64Array.from({ length: D }, (_, i) => X[i * k + c]);
    for (let pass = 0; pass < 2; pass++) for (let b = 0; b < c; b++) { let s = 0; for (let i = 0; i < D; i++) s += q[i] * Q[b * D + i]; for (let i = 0; i < D; i++) q[i] -= s * Q[b * D + i]; }
    const norm = Math.hypot(...q);
    for (let i = 0; i < D; i++) Q[c * D + i] = q[i] / norm;
  }
  return { n: k, d: D, v: Q, g: null };
}
