// CF-JEPA: a random crop of the window is the context, and linear predictors map it to the three zones after it.
import { constant } from '../tape.js';
import { linear } from '../layers.js';
import { allRows, covariance, disagreement, l1, variance } from '../losses.js';
import { leadingContext, roundEven } from '../masks.js';

/** Dilated depthwise convolutions with a residual connection: one embedding per time step */
class DilatedEncoder {
  constructor(p, channels, D, blocks) {
    this.input = p.linear('encoder.inp', channels, D);
    this.blocks = Array.from({ length: blocks }, (_, i) => {
      const at = `encoder.blocks.${i}.`;
      return { convs: [3, 9, 15].map((k, j) => p.conv(at + 'convs.' + j, [D, 1, k])), norm: p.batchNorm(at + 'bn', D), point: p.conv(at + 'point', [D, D, 1]) };
    });
    this.out = p.linear('encoder.out', D, D);
  }
  run(t, x, T) {
    let h = linear(t, this.input, x);
    this.blocks.forEach(({ convs, norm, point }, i) => {
      const y = convs.map(({ W, b }) => t.depthwiseConv(h, T, W, b, 2 ** i)).reduce((a, b) => t.add(a, b));
      h = t.add(h, linear(t, point, t.gelu(t.batchNorm(y, norm))));
    });
    return linear(t, this.out, h);
  }
}

export class CfJepa {
  constructor(p, s) {
    this.s = s;
    this.W = s.T * s.patchLen;
    this.ratio = s.params.cropRatio ?? (this.W >= 50 ? [0.367, 0.418] : [0.6, 0.8]);
    this.context = Math.min(s.T - 1, Math.max(1, roundEven(0.5 * (this.ratio[0] + this.ratio[1]) * s.T)));
    this.encoder = new DilatedEncoder(p, s.channels, s.D, s.params.nBlocks);
    this.zones = [0, 1, 2].map(i => p.linear('predictors.' + i, s.D, s.D));
    for (const { W, b } of this.zones) { W.v = p.rng.randn(s.D * s.D).map((v, i) => 1e-3 * v + (i % (s.D + 1) === 0 ? 1 : 0)); b.v.fill(0); }
    this.target = p.copy(this.encoder, 'encoder', 'target_encoder');
  }
  masks() { return leadingContext(this.s.T, this.context); }
  series(x) { return constant(x.v, this.s.channels); }

  /** Unit-length predictions and targets of the zones between `start` and the end of the window */
  *compare(t, crop, L, full, start) {
    const R = this.W - start, n = Math.min(3, R);
    for (let i = 0, at = start; i < n; i++) {
      const steps = Math.floor(R / n) + (i < R % n ? 1 : 0);
      yield [t.unit(linear(t, this.zones[i], t.pool(crop, L, steps))), t.unit(t.slice(full, this.W, at, at + steps)), steps / R];
      at += steps;
    }
  }

  loss(t, x, step) {
    const { params: { nCrops, varWeight, covWeight, invWeight } } = this.s, { W, ratio: [low, high] } = this, xs = this.series(x), full = this.target.run(t.frozen(), xs, W), crops = [];
    for (let i = 0; i < nCrops; i++) {
      const L = Math.min(W - 1, Math.max(2, Math.floor((low + (high - low) * step.rng.uniform()) * W))), start = step.rng.randint(0, W - L + 1);
      crops.push({ L, start, z: this.encoder.run(t, t.slice(xs, W, start, start + L), L) });
    }
    const ahead = crops.filter(c => c.start + c.L < W).length, weight = 1 - (step.epoch + 1) / Math.max(1, step.epochs);
    let horizon = 0;
    for (const { z, L, start } of crops) for (const [pred, target, share] of this.compare(t, z, L, full, start + L)) horizon += l1(pred, target, weight * share / ahead) * share / ahead;
    const pooled = t.join(1, ...crops.map(c => t.mean(c.z, c.L)));
    variance(pooled, allRows(pooled), varWeight);
    covariance(pooled, allRows(pooled), covWeight);
    for (const parts of [2, 4, 8]) disagreement(crops.map(c => t.pool(c.z, c.L, parts)), invWeight / 3);
    return horizon;
  }

  errors(t, x, B) {
    const { T, patchLen, D } = this.s, { W, context } = this, xs = this.series(x), full = this.target.run(t, xs, W), L = context * patchLen;
    const crop = this.encoder.run(t, t.slice(xs, W, 0, L), L), errors = new Float32Array(B * (T - context));
    let at = 0;
    for (const [pred, target] of this.compare(t, crop, L, full, L)) {
      const steps = pred.n / B;
      for (let i = 0; i < pred.v.length; i++) { const row = Math.floor(i / D), b = Math.floor(row / steps), patch = Math.floor((at + row % steps) / patchLen); errors[b * (T - context) + patch] += Math.abs(pred.v[i] - target.v[i]) / (D * patchLen); }
      at += steps;
    }
    return { errors, embeddings: t.pool(full, W, T) };
  }
}
