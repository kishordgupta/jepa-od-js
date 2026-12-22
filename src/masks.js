// Which patches are the context and which are predicted.

/** Python's round(): halves go to the even neighbour */
export const roundEven = x => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r; };

/** rows of m hidden patches each -> { rows, c, m, ctx, tgt }, where ctx lists the c = T - m visible patches */
function maskSet(hidden, T) {
  const rows = hidden.length, m = hidden[0].length, c = T - m, ctx = new Int32Array(rows * c), tgt = new Int32Array(rows * m);
  hidden.forEach((h, r) => {
    const isHidden = new Set(h);
    tgt.set(h, r * m);
    for (let t = 0, i = r * c; t < T; t++) if (!isHidden.has(t)) ctx[i++] = t;
  });
  return { rows, c, m, ctx, tgt };
}
const block = (start, m) => Int32Array.from({ length: m }, (_, i) => start + i);

/** One split per window, for training */
export function sampleMasks(B, T, m, mode, rng) {
  const last = T - m;
  if (mode === 'random') {
    const u = rng.rand(B * T);
    return maskSet(Array.from({ length: B }, (_, b) => Int32Array.from(Array.from({ length: T }, (_, t) => t).sort((i, j) => u[b * T + i] - u[b * T + j]).slice(0, m)).sort()), T);
  }
  const start = Array.from({ length: B }, () => rng.randint(0, last + 1)); // drawn in every mode, as in Python
  if (mode === 'forecast') start.fill(last);
  if (mode === 'mixed') rng.rand(B).forEach((u, b) => { if (u < 0.5) start[b] = last; });
  return maskSet(start.map(s => block(s, m)), T);
}

/** The splits that every window is scored with */
export function evalMasks(T, m, mode, samples, rng) {
  const last = T - m;
  if (mode === 'forecast') return maskSet([block(last, m)], T);
  if (mode === 'random') {
    const rows = [], wanted = samples ?? 8;
    while (rows.length < wanted) {
      const order = rng.randperm(T);
      for (let g = 0; g + m <= T && rows.length < wanted; g += m) rows.push(order.slice(g, g + m).sort());
    }
    return maskSet(rows, T);
  }
  let starts = Int32Array.from({ length: last + 1 }, (_, i) => i);
  if (samples !== null && samples < starts.length) starts = rng.randperm(starts.length).slice(0, samples).sort();
  return maskSet(Array.from(starts, s => block(s, m)), T);
}

/** Every patch from `context` on is predicted from the ones before it */
export const leadingContext = (T, context) => ({ rows: 1, c: context, m: T - context, ctx: block(0, context), tgt: block(context, T - context) });

/**
 * Where the patches of the masked sequences are: `*Pos` are positions in the window, `*Rows` are rows of a tensor with
 * B windows of T patches. In training sequence r is window r with mask r; when scoring, every window has all masks.
 */
export function place(masks, B, T, shared) {
  const K = shared ? masks.rows : 1, R = B * K, out = { R, K, c: masks.c, m: masks.m };
  for (const [name, idx, n] of [['ctx', masks.ctx, masks.c], ['tgt', masks.tgt, masks.m]]) {
    const pos = out[name + 'Pos'] = new Int32Array(R * n), rows = out[name + 'Rows'] = new Int32Array(R * n);
    for (let r = 0; r < R; r++) for (let i = 0; i < n; i++) { const p = idx[(shared ? r % K : r) * n + i]; pos[r * n + i] = p; rows[r * n + i] = Math.floor(r / K) * T + p; }
  }
  return out;
}
