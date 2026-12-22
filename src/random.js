// The random streams of PyTorch and NumPy, reproduced. Both are a Mersenne Twister (MT19937) that turn its 32-bit
// outputs into numbers in their own ways. Drawing the same numbers is what makes a detector return the scores of the
// Python package for the same `randomState`. A port of the generator of jepa-od-rs. Not for cryptography.

const N = 624, M = 397;

class Mt19937 {
  constructor(seed) {
    const s = this.state = new Uint32Array(N);
    s[0] = seed >>> 0;
    for (let i = 1; i < N; i++) s[i] = Math.imul(1812433253, s[i - 1] ^ (s[i - 1] >>> 30)) + i;
    this.index = N;
  }

  next() {
    if (this.index >= N) this.refill();
    let y = this.state[this.index++];
    y ^= y >>> 11;
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    return (y ^ (y >>> 18)) >>> 0;
  }

  refill() {
    const s = this.state;
    for (let i = 0; i < N; i++) {
      const y = (s[i] & 0x80000000) | (s[(i + 1) % N] & 0x7fffffff);
      s[i] = s[(i + M) % N] ^ (y >>> 1) ^ (y & 1 ? 0x9908b0df : 0);
    }
    this.index = 0;
  }
}

/** A `torch.Generator` on the CPU. */
export class TorchRng {
  constructor(seed) {
    this.mt = new Mt19937(seed);
    this.spare = null; // second value of the last pair of the scalar normal sampler
  }

  /** One draw of `torch.rand`: 24 random bits. */
  uniform() { return (this.mt.next() & 0xffffff) / 16777216; }

  /** One double-precision uniform draw: 53 random bits. */
  uniform64() {
    const high = this.mt.next(), low = this.mt.next();
    return ((high & 0x1fffff) * 4294967296 + low) / 9007199254740992;
  }

  /** `torch.rand(n)` */
  rand(n) {
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = this.uniform();
    return out;
  }

  /** `tensor.uniform_(-bound, bound)` on n elements */
  uniformAround(n, bound) {
    const low = Math.fround(-bound), width = Math.fround(Math.fround(bound) - low), out = new Float32Array(n);
    for (let i = 0; i < n; i++) out[i] = Math.fround(this.uniform() * width) + low;
    return out;
  }

  /** `torch.randn(n)`: in blocks of sixteen from 32-bit uniforms, or one at a time when there are fewer than sixteen */
  randn(n) {
    if (n < 16) return Float32Array.from({ length: n }, () => this.normal64());
    const out = this.rand(n);
    let start = 0;
    for (; start + 16 <= n; start += 16) boxMuller(out, start);
    if (start < n) {
      for (let i = n - 16; i < n; i++) out[i] = this.uniform();
      boxMuller(out, n - 16);
    }
    return out;
  }

  normal64() {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
    const u1 = this.uniform64(), u2 = this.uniform64(), r = Math.sqrt(-2 * Math.log1p(-u2)), a = 2 * Math.PI * u1;
    this.spare = r * Math.sin(a);
    return r * Math.cos(a);
  }

  /** One draw of `torch.randint(low, high)`, without the upper end */
  randint(low, high) { return low + this.mt.next() % (high - low); }

  /** `torch.randperm(n)` */
  randperm(n) {
    const out = Int32Array.from({ length: n }, (_, i) => i);
    for (let i = 0; i < n - 1; i++) { const j = i + this.mt.next() % (n - i), t = out[i]; out[i] = out[j]; out[j] = t; }
    return out;
  }

  /** `torch.empty((), dtype=torch.int64).random_()`: what a `DataLoader` draws at the start of an epoch */
  skipInt64() { this.mt.next(); this.mt.next(); }
}

// The first eight uniforms give the radii, the last eight the angles.
function boxMuller(data, at) {
  for (let j = at; j < at + 8; j++) {
    const r = Math.sqrt(-2 * Math.log(1 - data[j])), a = 2 * Math.PI * data[j + 8];
    data[j] = r * Math.cos(a);
    data[j + 8] = r * Math.sin(a);
  }
}

/** `numpy.random.RandomState(seed).choice(n, size, replace=False)`, in ascending order */
export function numpyChoice(seed, n, size) {
  const mt = new Mt19937(seed), out = Int32Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const mask = 0xffffffff >>> Math.clz32(i);
    let j;
    do j = (mt.next() & mask) >>> 0; while (j > i);
    const t = out[i]; out[i] = out[j]; out[j] = t;
  }
  return out.slice(0, size).sort();
}

/** The batches of one epoch of a shuffling PyTorch `DataLoader`, with the draws that it takes from its generator. */
export function* shuffledBatches(rng, n, batchSize) {
  rng.skipInt64();
  const order = rng.randperm(n), dropLast = n >= batchSize;
  for (let at = 0; ; at += batchSize) {
    const batch = order.subarray(Math.min(at, n), Math.min(at + batchSize, n));
    if (batch.length < batchSize) rng.randperm(n); // the sampler draws once more when it runs out
    if (batch.length === 0 || (dropLast && batch.length < batchSize)) return;
    yield batch;
    if (batch.length < batchSize) return;
  }
}
export const batchesPerEpoch = (n, batchSize) => Math.max(1, Math.floor(n / batchSize));
