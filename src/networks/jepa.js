// The network that most versions share, and the versions that change its targets or its loss.
//
//   visible patches --encoder--> h --predictor (+ mask tokens)--> prediction
//   all patches     --target encoder--> embeddings --pick the hidden ones--> target
import { detach } from '../tape.js';
import { linear, mlp, rowErrors, runMlp, Stack, tokenize } from '../layers.js';
import { byPosition, allRows, covariance, cramerWold, gaussianKl, l1, mse, rectifiedMatch, sacReg, sigreg, variance } from '../losses.js';
import { place, roundEven } from '../masks.js';

/** Sizes of the predictor: half as wide as the encoder */
export const predictorSize = s => { const dim = Math.max(16, s.D >> 1); return { dim, heads: Math.max(1, Math.min(s.heads, dim >> 4)), layers: s.predLayers, finalNorm: true }; };

/** The mask tokens and the embedded context, joined and sent through a Transformer. Returns the hidden patches. */
export function fillIn(t, { input, mask, pos, body }, h, at, prefix = null) {
  const c = t.add(linear(t, input, h), t.pick(pos, at.ctxPos)), q = t.add(t.pick(pos, at.tgtPos), mask);
  const parts = prefix ? [prefix, c, q] : [c, q], T = parts.length - 2 + at.c + at.m;
  return body.run(t, t.join(at.R, ...parts), T, { from: T - at.m });
}

/** Tokenizer, learned positions and Transformer of one encoder */
class TokenEncoder {
  constructor(p, s, prefix, body, bodyPrefix = prefix + body) {
    this.T = s.T;
    this.tokenizer = p.tokenizer(prefix + 'tokenizer', s.T, s.I, s.D);
    this.pos = p.randn(prefix + 'pos', s.T, [s.T, s.D], 0.02);
    this.body = new Stack(p, bodyPrefix, { dim: s.D, heads: s.heads, layers: s.layers, finalNorm: s.encoderNorm });
  }
  embed(t, x) { return t.add(tokenize(t, this.tokenizer, x), this.pos); }
}

export class Jepa {
  constructor(p, s, { ema = false, rectified = false } = {}) {
    this.s = s;
    this.rectified = rectified;
    this.online = new TokenEncoder(p, s, '', 'encoder', rectified ? 'encoder.body' : 'encoder');
    this.target = ema ? p.copy(this.online.body, 'encoder', 'target_encoder') : null;
    const size = predictorSize(s);
    this.predictor = {
      input: p.linear('pred_in', s.D, size.dim), mask: p.randn('mask_token', 1, [size.dim], 0.02),
      pos: p.randn('pred_pos', s.T, [s.T, size.dim], 0.02), body: new Stack(p, 'predictor', size), out: p.linear('pred_out', size.dim, s.D)
    };
    this.recon = s.reconWeight > 0 ? p.tokenizer('recon_head', s.T, s.D, s.I) : null;
    this.extra?.(p);
  }

  encode(t, tokens, T) { const h = this.online.body.run(t, tokens, T); return this.rectified ? t.relu(h) : h; }
  /** Embeddings of all patches, as the targets are taken from */
  encodeTarget(t, tokens) {
    if (!this.target) return this.encode(t, tokens, this.s.T);
    const f = t.frozen();
    return f.layerNorm(this.target.run(f, detach(tokens), this.s.T));
  }
  predict(t, h, at, prefix) { return linear(t, this.predictor.out, fillIn(t, this.predictor, h, at, prefix)); }

  /** Predictions, targets and embeddings for one set of masks */
  pass(t, x, B, masks, shared) {
    const at = place(masks, B, this.s.T, shared), tokens = this.online.embed(t, x);
    const h = this.encode(t, t.pick(tokens, at.ctxRows), at.c), all = this.encodeTarget(t, tokens);
    return { at, h, all, pred: this.predict(t, h, at), target: t.pick(all, at.tgtRows) };
  }

  /** Subclasses add their terms here. `all` has a gradient if the encoder is shared. */
  regularise() { return 0; }
  predictionLoss(pred, target, weight) { return mse(pred, target, weight); }

  loss(t, x, step) {
    const { pred, target, all } = this.pass(t, x, step.B, step.masks()), loss = this.predictionLoss(pred, detach(target), 1);
    this.regularise(t, all, step);
    if (this.recon) mse(tokenize(t, this.recon, all), x, this.s.reconWeight);
    return loss;
  }

  errors(t, x, B, masks) {
    const { pred, target, all } = this.pass(t, x, B, masks, true);
    return { errors: rowErrors(pred, target), embeddings: all };
  }
}

export class LeJepa extends Jepa {
  predictionLoss(pred, target) { return mse(pred, target, 1 - this.s.sigregWeight); }
  regularise(t, all, step) { sigreg(all, byPosition(all, this.s.T), this.s.slices, step.rng, this.s.sigregWeight); }
}
export class IJepa extends Jepa { constructor(p, s) { super(p, s, { ema: true }); } }
export class VJepa extends IJepa { predictionLoss(pred, target, weight) { return l1(pred, target, weight); } }

export class VicReg extends Jepa {
  regularise(t, all) {
    const { varWeight, covWeight } = this.s.params, groups = byPosition(all, this.s.T);
    variance(all, groups, varWeight);
    covariance(all, groups, covWeight, true);
  }
}
export class LpJepa extends Jepa {
  constructor(p, s) { super(p, s, { rectified: true }); }
  regularise(t, all, step) { rectifiedMatch(all, byPosition(all, this.s.T), this.s.params, this.s.slices, step.rng, this.s.params.regWeight); }
}
export class LambdaJepa extends Jepa {
  regularise(t, all, step) { sacReg(all, this.s.params.eps, step.rng, this.s.params.regWeight); }
}

/** Predicts targets that are standardised by running statistics */
export class KerJepa extends Jepa {
  extra(p) { this.mean = p.fill('tgt_mean', this.s.D, 0, 'buffer'); this.variance = p.add('tgt_var', 1, [1], Float32Array.of(1), 'buffer'); }
  pass(t, x, B, masks, shared) {
    const out = super.pass(t, x, B, masks, shared), { D } = this.s;
    if (t.train) {
      const { v, n } = out.all, m = new Float64Array(D);
      let s = 0;
      for (let i = 0; i < v.length; i++) m[i % D] += v[i] / n;
      for (let i = 0; i < v.length; i++) s += (v[i] - m[i % D]) ** 2 / ((n - 1) * D);
      for (let j = 0; j < D; j++) this.mean.v[j] = 0.99 * this.mean.v[j] + 0.01 * m[j];
      this.variance.v[0] = 0.99 * this.variance.v[0] + 0.01 * s;
    }
    const scale = 1 / Math.sqrt(Math.max(this.variance.v[0], 1e-8));
    out.target = { ...detach(out.target), v: out.target.v.map((v, i) => (v - this.mean.v[i % D]) * scale) };
    return out;
  }
  regularise(t, all) { cramerWold(all, byPosition(all, this.s.T), this.s.params.priorScale, this.s.params.regWeight); }
}

/** I-JEPA plus VICReg on the projected context embeddings of two mask draws */
export class CJepa extends IJepa {
  extra(p) { this.projector = mlp(p, 'projector', [this.s.D, 2 * this.s.D, this.s.D]); }
  loss(t, x, step) {
    const { vicregWeight: w, simWeight, varWeight, covWeight } = this.s.params, z = [];
    let loss = 0;
    for (const masks of [step.masks(), step.masks()]) {
      const { h, at, pred, target } = this.pass(t, x, step.B, masks);
      loss += 0.5 * mse(pred, target, 0.5);
      z.push(runMlp(t, this.projector, t.mean(h, at.c)));
    }
    mse(z[0], z[1], w * simWeight);
    for (const v of z) { variance(v, allRows(v), 0.5 * w * varWeight); covariance(v, allRows(v), w * covWeight); }
    return loss;
  }
}

/** I-JEPA whose predictor also receives a Gaussian latent. Scores use the mean of what the context says about it. */
export class SJepa extends IJepa {
  extra(p) {
    const { D } = this.s, L = this.L = this.s.params.latentDim || Math.max(8, D >> 2);
    this.prior = mlp(p, 'prior_net', [D, D, 2 * L]);
    this.posterior = mlp(p, 'post_net', [2 * D, D, 2 * L]);
    this.latentIn = p.linear('latent_in', L, this.predictor.input.W.n);
  }
  gaussian(t, net, x) { const y = runMlp(t, net, x), L = this.L; return { mean: t.columns(y, 0, L), logvar: t.clamp(t.columns(y, L, 2 * L), -8, 8) }; }
  predict(t, h, at, z = this.gaussian(t, this.prior, t.mean(h, at.c)).mean) { return super.predict(t, h, at, linear(t, this.latentIn, z)); }
  loss(t, x, step) {
    const masks = step.masks(), noise = step.rng.randn(step.B * this.L), at = place(masks, step.B, this.s.T), tokens = this.online.embed(t, x);
    const h = this.encode(t, t.pick(tokens, at.ctxRows), at.c), target = t.pick(this.encodeTarget(t, tokens), at.tgtRows), context = t.mean(h, at.c);
    const p = this.gaussian(t, this.prior, context), q = this.gaussian(t, this.posterior, t.beside(context, t.mean(target, at.m)));
    const loss = mse(this.predict(t, h, at, t.sample(q.mean, q.logvar, noise)), target);
    gaussianKl(q, p, this.s.params.klWeight / (at.m * this.s.D));
    return loss;
  }
}

/** A teacher learns to rebuild hidden values, is frozen, and a student learns to predict the teacher's embeddings. */
export class Salt extends Jepa {
  extra(p) {
    const { s } = this, size = predictorSize(s), start = p.list.length;
    this.teacher = new TokenEncoder(p, s, 'teacher.', 'body');
    this.decoder = {
      input: p.linear('dec_in', s.D, size.dim), mask: p.randn('dec_mask', 1, [size.dim], 0.02),
      pos: p.randn('dec_pos', s.T, [s.T, size.dim], 0.02), body: new Stack(p, 'decoder', size), out: p.linear('dec_out', size.dim, s.I)
    };
    this.teacherParams = new Set(p.list.slice(start));
  }
  stages(epochs) {
    const teacher = epochs > 0 ? Math.max(1, roundEven(epochs * this.s.params.teacherShare)) : 0, ofTeacher = q => this.teacherParams.has(q);
    return [
      { name: 'teacher', epochs: teacher, trains: ofTeacher, loss: (...args) => this.rebuild(...args) },
      { name: 'train', epochs: epochs > 0 ? Math.max(1, epochs - teacher) : 0, trains: q => !ofTeacher(q), loss: (...args) => this.loss(...args) }
    ];
  }
  rebuild(t, x, step) {
    const at = place(step.masks(), step.B, this.s.T), { teacher, decoder } = this;
    const h = teacher.body.run(t, t.pick(teacher.embed(t, x), at.ctxRows), at.c);
    return mse(linear(t, decoder.out, fillIn(t, decoder, h, at)), t.pick(x, at.tgtRows));
  }
  encodeTarget(t, tokens, x = this.x) { const f = t.frozen(); return f.layerNorm(this.teacher.body.run(f, this.teacher.embed(f, x), this.s.T)); }
  pass(t, x, ...rest) { this.x = x; const out = super.pass(t, x, ...rest); this.x = null; return out; }
  predictionLoss(pred, target, weight) { return l1(pred, target, weight); }
  errors(t, x, B, masks) { return { ...super.errors(t, x, B, masks), embeddings: this.encode(t, this.online.embed(t, x), this.s.T) }; }
}
