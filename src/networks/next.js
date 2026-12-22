// Causal versions without masks: the Transformer predicts the embedding of the next patch.
import { linear, mlp, rowErrors, runMlp, Stack } from '../layers.js';
import { byPosition, byWindow, mse, sigreg } from '../losses.js';
import { leadingContext } from '../masks.js';

class NextPatch {
  backbone(p) {
    const { s } = this;
    this.pos = p.randn('pos', s.T, [s.T, s.D], 0.02);
    this.body = new Stack(p, 'backbone', { dim: s.D, heads: s.heads, layers: s.layers, finalNorm: s.encoderNorm });
  }
  causal(t, z) { return this.body.run(t, t.add(z, this.pos), this.s.T, { causal: true }); }
  /** All but the last prediction, and all but the first target */
  shift(t, pred, target) { const { T } = this.s; return [t.slice(pred, T, 0, T - 1), t.slice(target, T, 1, T)]; }
  masks() { return leadingContext(this.s.T, 1); }
  errors(t, x) { const { pred, target, embeddings } = this.pass(t, x); return { errors: rowErrors(...this.shift(t, pred, target)), embeddings }; }
}

export class LeWm extends NextPatch {
  constructor(p, s) {
    super();
    this.s = s;
    this.tokenizer = mlp(p, 'tokenizer', [s.I, s.D, s.D]);
    this.head = p.linear('head', s.D, s.D);
    this.backbone(p);
  }
  pass(t, x) { const z = runMlp(t, this.tokenizer, x); return { pred: linear(t, this.head, this.causal(t, z)), target: z, embeddings: z }; }
  loss(t, x, step) {
    const { pred, target } = this.pass(t, x), loss = mse(...this.shift(t, pred, target));
    sigreg(target, byPosition(target, this.s.T), this.s.slices, step.rng, this.s.params.sigregWeight);
    return loss;
  }
}

export class LeNepa extends NextPatch {
  constructor(p, s) {
    super();
    this.s = s;
    this.tokenizer = p.linear('tokenizer', s.I, s.D);
    this.projector = { up: p.linear('projector.0', s.D, 2 * s.D), norm: p.batchNorm('projector.1', 2 * s.D), down: p.linear('projector.3', 2 * s.D, 64) };
    this.backbone(p);
  }
  project(t, h) { const { up, norm, down } = this.projector; return linear(t, down, t.relu(t.batchNorm(linear(t, up, h), norm))); }
  pass(t, x) { const z = linear(t, this.tokenizer, x), y = this.causal(t, z), target = this.project(t, z); return { pred: this.project(t, y), target, embeddings: y }; }
  loss(t, x, step) {
    const { pred, target } = this.pass(t, x), [a, b] = this.shift(t, pred, target), loss = mse(a, b, a.d) * a.d; // summed over the dimensions
    for (const u of [target, pred]) sigreg(u, byWindow(u, this.s.T), this.s.slices, step.rng, 0.5 * this.s.params.sigregWeight);
    return loss;
  }
}
