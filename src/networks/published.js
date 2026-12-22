// TS-JEPA and T-JEPA with the networks of their papers: fixed positions, their own patch embedding or block, and a
// target encoder that copies the whole encoder.
import { detach } from '../tape.js';
import { linear, norm, rowErrors, sincos, Stack, tokenize } from '../layers.js';
import { l1, mse } from '../losses.js';
import { place } from '../masks.js';
import { fillIn } from './jepa.js';

class ConvEncoder {
  constructor(p, s) {
    const k = Math.max(1, Math.min(3, s.patchLen));
    Object.assign(this, { T: s.T, channels: s.channels, k, pos: sincos(s.T, s.D, 10000) });
    this.conv = p.conv('encoder.tokenizer.conv', [s.D, s.channels, k]);
    this.fc = p.linear('encoder.tokenizer.fc', s.D * Math.floor(s.patchLen / k), s.D);
    this.body = new Stack(p, 'encoder.body', { dim: s.D, heads: s.heads, layers: s.layers, ff: 4 * s.D, finalNorm: s.encoderNorm });
  }
  run(t, x, rows, T) {
    const tokens = t.add(linear(t, this.fc, t.patchConv(x, this.conv.W, this.conv.b, this.channels, this.k)), this.pos);
    return this.body.run(t, rows ? t.pick(tokens, rows) : tokens, T);
  }
}

export class TsJepa {
  constructor(p, s) {
    const { D, T } = this.s = s;
    this.encoder = new ConvEncoder(p, s);
    this.predictor = { input: p.linear('pred_in', D, D), pos: sincos(T, D, 10000), mask: p.fill('mask_token', D, 0), body: new Stack(p, 'predictor', { dim: D, heads: s.heads, layers: s.predLayers, ff: 4 * D, finalNorm: true }), out: p.linear('pred_out', D, D) };
    p.redrawLinear();
    this.target = p.copy(this.encoder, 'encoder', 'target_encoder');
  }
  embeddings(t, x) { const f = t.frozen(); return f.layerNorm(this.target.run(f, x, null, this.s.T)); }
  predict(t, x, at) { return linear(t, this.predictor.out, fillIn(t, this.predictor, this.encoder.run(t, x, at.ctxRows, at.c), at)); }
  loss(t, x, step) { const at = place(step.masks(), step.B, this.s.T); return l1(this.predict(t, x, at), t.pick(this.embeddings(t, x), at.tgtRows)); }
  errors(t, x, B, masks) {
    const at = place(masks, B, this.s.T, true), all = this.embeddings(t, x);
    return { errors: rowErrors(this.predict(t, x, at), t.pick(all, at.tgtRows)), embeddings: all };
  }
}

/** T-JEPA's block: a post-norm ReLU Transformer, then LayerNorm, Linear and LayerNorm. Without them it is pre-norm. */
class NormHeadStack {
  constructor(p, name, size, normed) {
    this.body = new Stack(p, name, { ...size, relu: true, postNorm: normed });
    this.norm1 = normed ? p.norm(name + '.norm1', size.dim) : null;
    this.fc = p.linear(name + '.fc', size.dim, size.dim);
    this.norm2 = normed ? p.norm(name + '.norm2', size.dim) : null;
  }
  run(t, x, T, rows) {
    x = this.body.run(t, x, T, rows);
    x = linear(t, this.fc, this.norm1 ? norm(t, this.norm1, x) : x);
    return this.norm2 ? norm(t, this.norm2, x) : x;
  }
}

class RegisterEncoder {
  constructor(p, s, size) {
    Object.assign(this, { T: s.T, pos: sincos(s.T, s.D, 100) });
    this.tokenizer = p.tokenizer('encoder.tokenizer', s.T, s.I, s.D);
    this.register = p.randn('encoder.reg', 1, [1, s.D], 0.02);
    this.body = new NormHeadStack(p, 'encoder.body', size, s.encoderNorm);
  }
  run(t, x, rows, T) {
    let tokens = t.add(tokenize(t, this.tokenizer, x), this.pos);
    if (rows) tokens = t.pick(tokens, rows);
    const R = tokens.n / T;
    return this.body.run(t, t.join(R, tokens, t.pick(this.register, new Int32Array(R))), T + 1, { to: T }); // drops the output of the register
  }
}

export class TJepa {
  constructor(p, s) {
    const { D, T } = this.s = s, size = { dim: D, heads: s.heads, layers: s.layers, ff: 4 * D };
    this.encoder = new RegisterEncoder(p, s, size);
    this.predictor = { input: p.linear('pred_in', D, D), pos: sincos(T, D, 10000), mask: p.randn('mask_token', 1, [D], 0.02), body: new NormHeadStack(p, 'predictor', { ...size, layers: s.predLayers }, true), norm: p.norm('pred_norm', D), out: p.linear('pred_out', D, D) };
    p.redrawLinear();
    this.target = p.copy(this.encoder, 'encoder', 'target_encoder');
  }
  embeddings(t, x) { return this.target.run(t.frozen(), detach(x), null, this.s.T); }
  predict(t, x, at) { const { predictor: q } = this; return linear(t, q.out, norm(t, q.norm, fillIn(t, q, this.encoder.run(t, x, at.ctxRows, at.c), at))); }
  loss(t, x, step) { const at = place(step.masks(), step.B, this.s.T); return mse(this.predict(t, x, at), t.pick(this.embeddings(t, x), at.tgtRows)); }
  errors(t, x, B, masks) {
    const at = place(masks, B, this.s.T, true), all = this.embeddings(t, x);
    return { errors: rowErrors(this.predict(t, x, at), t.pick(all, at.tgtRows)), embeddings: all };
  }
}
