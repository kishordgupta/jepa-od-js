// Matrix products, where nearly all time is spent: y = x W^T + b and its gradients, for N rows with I inputs and O
// outputs. Working on blocks of rows and outputs saves loads and is three to five times faster than plain loops.

export function multiply(N, I, O, x, W, b, y) {
  const N2 = N - N % 2, O4 = O - O % 4;
  for (let n = 0; n < N2; n += 2) for (let o = 0; o < O4; o += 4) {
    const a = n * I, c = a + I, r = n * O + o, q = r + O, w0 = o * I, w1 = w0 + I, w2 = w1 + I, w3 = w2 + I;
    let s0 = b[o], s1 = b[o + 1], s2 = b[o + 2], s3 = b[o + 3], z0 = s0, z1 = s1, z2 = s2, z3 = s3;
    for (let i = 0; i < I; i++) {
      const u = x[a + i], v = x[c + i], p0 = W[w0 + i], p1 = W[w1 + i], p2 = W[w2 + i], p3 = W[w3 + i];
      s0 += u * p0; s1 += u * p1; s2 += u * p2; s3 += u * p3;
      z0 += v * p0; z1 += v * p1; z2 += v * p2; z3 += v * p3;
    }
    y[r] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
    y[q] = z0; y[q + 1] = z1; y[q + 2] = z2; y[q + 3] = z3;
  }
  for (let n = 0; n < N; n++) for (let o = n < N2 ? O4 : 0; o < O; o++) { let s = b[o]; for (let i = 0; i < I; i++) s += x[n * I + i] * W[o * I + i]; y[n * O + o] = s; }
}

/** gx += gy W */
export function inputGradient(N, I, O, gy, W, gx) {
  const N2 = N - N % 2, O4 = O - O % 4;
  for (let n = 0; n < N2; n += 2) for (let o = 0; o < O4; o += 4) {
    const a = n * I, c = a + I, r = n * O + o, q = r + O, w0 = o * I, w1 = w0 + I, w2 = w1 + I, w3 = w2 + I;
    const g0 = gy[r], g1 = gy[r + 1], g2 = gy[r + 2], g3 = gy[r + 3], h0 = gy[q], h1 = gy[q + 1], h2 = gy[q + 2], h3 = gy[q + 3];
    for (let i = 0; i < I; i++) {
      const p0 = W[w0 + i], p1 = W[w1 + i], p2 = W[w2 + i], p3 = W[w3 + i];
      gx[a + i] += g0 * p0 + g1 * p1 + g2 * p2 + g3 * p3;
      gx[c + i] += h0 * p0 + h1 * p1 + h2 * p2 + h3 * p3;
    }
  }
  for (let n = 0; n < N; n++) for (let o = n < N2 ? O4 : 0; o < O; o++) { const g = gy[n * O + o]; for (let i = 0; i < I; i++) gx[n * I + i] += g * W[o * I + i]; }
}

/** gW += gy^T x */
export function weightGradient(N, I, O, gy, x, gW) {
  const N4 = N - N % 4, O2 = O - O % 2;
  for (let n = 0; n < N4; n += 4) for (let o = 0; o < O2; o += 2) {
    const a = n * I, b = a + I, c = b + I, d = c + I, r = n * O + o, w = o * I, v = w + I;
    const g0 = gy[r], g1 = gy[r + O], g2 = gy[r + 2 * O], g3 = gy[r + 3 * O], h0 = gy[r + 1], h1 = gy[r + O + 1], h2 = gy[r + 2 * O + 1], h3 = gy[r + 3 * O + 1];
    for (let i = 0; i < I; i++) {
      const x0 = x[a + i], x1 = x[b + i], x2 = x[c + i], x3 = x[d + i];
      gW[w + i] += g0 * x0 + g1 * x1 + g2 * x2 + g3 * x3;
      gW[v + i] += h0 * x0 + h1 * x1 + h2 * x2 + h3 * x3;
    }
  }
  for (let n = 0; n < N; n++) for (let o = n < N4 ? O2 : 0; o < O; o++) { const g = gy[n * O + o]; for (let i = 0; i < I; i++) gW[o * I + i] += g * x[n * I + i]; }
}
