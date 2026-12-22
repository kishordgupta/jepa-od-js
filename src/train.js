// The training loop: AdamW, gradient clipping, a cosine learning rate per epoch, and moving-average targets.
import { constant, Tape } from './tape.js';
import { batchesPerEpoch, shuffledBatches } from './random.js';
import { sampleMasks } from './masks.js';
import { momentumAt } from './variants.js';

class AdamW {
  constructor(params, weightDecay) { this.decay = weightDecay; this.steps = 0; this.slots = params.map(p => ({ p, m: new Float32Array(p.v.length), s: new Float32Array(p.v.length) })); }
  step(lr) {
    const k = ++this.steps, a = lr / (1 - 0.9 ** k), c = 1 / Math.sqrt(1 - 0.999 ** k), keep = 1 - lr * this.decay;
    for (const { p: { v, g }, m, s } of this.slots) for (let i = 0; i < v.length; i++) {
      m[i] = 0.9 * m[i] + 0.1 * g[i];
      s[i] = 0.999 * s[i] + 0.001 * g[i] * g[i];
      v[i] = v[i] * keep - a * m[i] / (Math.sqrt(s[i]) * c + 1e-8);
    }
  }
}

function clip(params, max) {
  let sum = 0;
  for (const { g } of params) for (let i = 0; i < g.length; i++) sum += g[i] * g[i];
  const norm = Math.sqrt(sum), f = max / (norm + 1e-6);
  if (max && f < 1) for (const { g } of params) for (let i = 0; i < g.length; i++) g[i] *= f;
  return norm;
}

/**
 * Train a network. `windows(rows)` returns the tokens of the given training windows.
 * o: { epochs, lr, weightDecay, batchSize, gradClip, maskMode, nMask, T, I, ema }
 */
export function train(net, params, rng, n, windows, o, report) {
  const byName = new Map(params.map(p => [p.name, p]));
  const pairs = o.ema ? params.filter(p => p.name.startsWith('target_')).map(p => [p, byName.get(p.name.slice(7))]) : [];
  const stages = net.stages?.(o.epochs) ?? [{ name: 'train', epochs: o.epochs, trains: () => true, loss: (...args) => net.loss(...args) }];
  const perEpoch = batchesPerEpoch(n, o.batchSize), steps = stages.reduce((s, x) => s + x.epochs * perEpoch, 0);
  let done = 0;
  for (const { name, epochs, trains, loss } of stages) {
    const trained = params.filter(p => p.trainable && trains(p)), adam = new AdamW(trained, o.weightDecay), total = Math.max(1, epochs * perEpoch);
    for (const p of trained) p.g = new Float32Array(p.v.length);
    for (let epoch = 0, step = 0; epoch < epochs; epoch++) {
      const lr = o.lr * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * epoch / epochs)));
      let sum = 0, count = 0;
      for (const rows of shuffledBatches(rng, n, o.batchSize)) {
        const B = rows.length, share = Math.min(1, step / total), tape = new Tape({ grad: true, train: true });
        for (const p of trained) p.g.fill(0);
        const value = loss(tape, constant(windows(rows), o.I), { B, rng, share, frac: share, epoch, epochs, masks: () => sampleMasks(B, o.T, o.nMask, o.maskMode, rng) });
        tape.backward();
        if (!Number.isFinite(value + clip(trained, o.gradClip))) throw new Error('Training diverged. Try a smaller learning rate (`lr`).');
        adam.step(lr);
        if (pairs.length) {
          const m = momentumAt(o.ema, o.ema.momentum, share);
          for (const [target, online] of pairs) for (let i = 0; i < target.v.length; i++) target.v[i] = target.kind === 'buffer' ? online.v[i] : m * target.v[i] + (1 - m) * online.v[i];
        }
        step++; done++; count++; sum += value;
        report?.({ stage: name, epoch: epoch + 1, epochs, done, total: steps, loss: sum / count });
      }
    }
    for (const p of trained) p.g = null;
  }
}
