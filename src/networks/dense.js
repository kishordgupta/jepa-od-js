// V-JEPA 2.1: predictions of all patches, visible ones included, at several depths of the encoder.
import { detach } from '../tape.js';
import { linear, mlp, rowErrors, runMlp, Stack, tokenize } from '../layers.js';
import { l1 } from '../losses.js';
import { place, roundEven } from '../masks.js';
import { predictorSize } from './jepa.js';

export class VJepa21 {
  constructor(p, s) {
    this.s = s;
    const n = Math.max(1, Math.min(s.params.maxLevels, s.layers)), size = predictorSize(s);
    this.levels = [...new Set(Array.from({ length: n }, (_, i) => roundEven(s.layers * (i + 1) / n) - 1))];
    this.tokenizer = p.tokenizer('tokenizer', s.T, s.I, s.D);
    this.pos = p.randn('pos', s.T, [s.T, s.D], 0.02);
    this.encoder = new Stack(p, 'encoder', { dim: s.D, heads: s.heads, layers: s.layers, finalNorm: s.encoderNorm });
    this.target = p.copy(this.encoder, 'encoder', 'target_encoder');
    this.fuse = mlp(p, 'fuse', [this.levels.length * s.D, s.D, size.dim]);
    this.mask = p.randn('mask_token', 1, [size.dim], 0.02);
    this.predPos = p.randn('pred_pos', s.T, [s.T, size.dim], 0.02);
    this.predictor = new Stack(p, 'predictor', size);
    this.out = this.levels.map((_, i) => p.linear('pred_out.' + i, size.dim, s.D));
  }

  /** Normalised outputs of an encoder after the chosen layers */
  outputs(t, encoder, tokens, T) {
    const out = [];
    const last = encoder.run(t, tokens, T, { each: (h, i) => { if (this.levels.includes(i) && i < this.s.layers - 1) out.push(t.layerNorm(h)); } });
    return [...out, t.layerNorm(last)];
  }

  pass(t, x, B, masks, shared) {
    const at = place(masks, B, this.s.T, shared), tokens = t.add(tokenize(t, this.tokenizer, x), this.pos), T = at.c + at.m;
    const targets = this.outputs(t.frozen(), this.target, detach(tokens), this.s.T);
    const fused = runMlp(t, this.fuse, t.beside(...this.outputs(t, this.encoder, t.pick(tokens, at.ctxRows), at.c)));
    const c = t.add(fused, t.pick(this.predPos, at.ctxPos)), q = t.add(t.pick(this.predPos, at.tgtPos), this.mask);
    return { at, T, targets, hidden: this.predictor.run(t, t.join(at.R, c, q), T, { from: shared ? at.c : 0 }) };
  }

  loss(t, x, step) {
    const { at, T, targets, hidden } = this.pass(t, x, step.B, step.masks()), { contextWeight, warmup } = this.s.params, n = targets.length;
    const ramp = warmup <= 0 ? 1 : Math.min(1, step.frac / warmup), weights = new Float32Array(at.R * at.c);
    for (let i = 0; i < weights.length; i++) { // by the distance to the nearest hidden patch
      const r = Math.floor(i / at.c) * at.m;
      let near = Infinity;
      for (let j = r; j < r + at.m; j++) near = Math.min(near, Math.abs(at.ctxPos[i] - at.tgtPos[j]));
      weights[i] = contextWeight * ramp / Math.sqrt(Math.max(1, near));
    }
    let loss = 0;
    targets.forEach((target, i) => {
      const pred = linear(t, this.out[i], hidden);
      loss += l1(t.slice(pred, T, at.c, T), t.pick(target, at.tgtRows), 1 / n) / n;
      l1(t.slice(pred, T, 0, at.c), t.pick(target, at.ctxRows), 1 / n, weights);
    });
    return loss;
  }

  errors(t, x, B, masks) {
    const { at, targets, hidden } = this.pass(t, x, B, masks, true), last = targets.at(-1);
    return { errors: rowErrors(linear(t, this.out.at(-1), hidden), t.pick(last, at.tgtRows)), embeddings: last };
  }
}
