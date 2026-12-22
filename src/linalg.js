// Symmetric positive definite matrices. The packed form holds the lower triangle row by row.

/** Lower Cholesky factor of a full (n, n) matrix, or null if the matrix is not positive definite */
export function cholesky(A, n) {
  const L = new Float64Array(n * n);
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = A[i * n + j];
    for (let k = 0; k < j; k++) s -= L[i * n + k] * L[j * n + k];
    if (i !== j) L[i * n + j] = s / L[j * n + j];
    else if (s > 0) L[i * n + i] = Math.sqrt(s);
    else return null;
  }
  return L;
}

/** Inverse in packed form and log determinant, or null */
export function inverse(A, n) {
  const L = cholesky(A, n);
  if (!L) return null;
  let logdet = 0;
  const M = new Float64Array(n * n), out = new Float64Array(n * (n + 1) / 2); // M is the inverse of L, by rows
  for (let i = 0; i < n; i++) {
    logdet += 2 * Math.log(L[i * n + i]);
    for (let k = 0; k < i; k++) { const f = L[i * n + k]; if (f !== 0) for (let j = 0; j <= k; j++) M[i * n + j] -= f * M[k * n + j]; }
    M[i * n + i] = 1;
    for (let j = 0; j <= i; j++) M[i * n + j] /= L[i * n + i];
  }
  for (let k = 0; k < n; k++) for (let i = 0, at = 0; i <= k; i++) { const f = M[k * n + i]; for (let j = 0; j <= i; j++) out[at++] += f * M[k * n + j]; }
  return { packed: out, logdet };
}

/** d^T P d for the row of x at `at` minus `mean`, with P in packed form */
export function quadratic(P, x, at, mean, work) {
  const n = mean.length;
  let total = 0;
  for (let i = 0, k = 0; i < n; i++) {
    const di = work[i] = x[at + i] - mean[i];
    let s = 0;
    for (let j = 0; j < i; j++) s += P[k++] * work[j];
    total += di * (2 * s + P[k++] * di);
  }
  return total;
}

/** Count, sum and packed sum of outer products of D-dimensional rows. Moments of parts can be merged. */
export const moments = D => ({ D, n: 0, sum: new Float64Array(D), cross: new Float64Array(D * (D + 1) / 2) });
export function addRows(m, x) {
  const { D, sum, cross } = m, N = x.length / D, N4 = N - N % 4;
  for (let i = 0; i < x.length; i++) sum[i % D] += x[i];
  for (let r = 0; r < N4; r += 4) { // four rows at a time
    const a = r * D, b = a + D, c = b + D, d = c + D;
    for (let i = 0, k = 0; i < D; i++) { const p = x[a + i], q = x[b + i], u = x[c + i], v = x[d + i]; for (let j = 0; j <= i; j++) cross[k++] += p * x[a + j] + q * x[b + j] + u * x[c + j] + v * x[d + j]; }
  }
  for (let r = N4; r < N; r++) for (let i = 0, k = 0, a = r * D; i < D; i++) { const p = x[a + i]; for (let j = 0; j <= i; j++) cross[k++] += p * x[a + j]; }
  m.n += N;
  return m;
}
export function mergeMoments(m, other) {
  m.n += other.n;
  for (let i = 0; i < m.D; i++) m.sum[i] += other.sum[i];
  for (let i = 0; i < m.cross.length; i++) m.cross[i] += other.cross[i];
  return m;
}

/** Mean and packed inverse covariance, with the ridge that the Python package adds */
export function gaussian({ D, n, sum, cross }) {
  const mean = sum.map(v => v / n), cov = new Float64Array(D * D);
  let trace = 0;
  for (let i = 0, k = 0; i < D; i++) { for (let j = 0; j <= i; j++) cov[i * D + j] = (cross[k++] - n * mean[i] * mean[j]) / Math.max(1, n - 1); trace += cov[i * D + i]; }
  for (let i = 0; i < D; i++) cov[i * D + i] += 1e-3 * Math.max(trace / D, 1e-6);
  const inv = inverse(cov, D);
  if (!inv) throw new Error('The embeddings have no valid covariance: training may have diverged.');
  return { mean, precision: inv.packed };
}
