// The tensors of a network, drawn in PyTorch's order, and the layers made of them.
import { constant } from './tape.js';

export class Params {
  constructor(rng) { this.rng = rng; this.list = []; }

  /** Register a tensor of n rows. Kinds: weight, linear (weight of a linear layer), bias (of one), buffer. */
  add(name, n, shape, v, kind = 'weight') {
    const t = { name, n, d: v.length / n, v, g: null, shape, kind, trainable: kind !== 'buffer' };
    this.list.push(t);
    return t;
  }

  randn(name, n, shape, scale) { return this.add(name, n, shape, this.rng.randn(shape.reduce((a, b) => a * b)).map(v => v * scale)); }
  fill(name, d, value, kind) { return this.add(name, 1, [d], new Float32Array(d).fill(value), kind); }
  linear(name, I, O) { return this.affine(name, O, [O, I], 1 / Math.sqrt(I), ['linear', 'bias']); }
  conv(name, shape) { return this.affine(name, shape[0], shape, 1 / Math.sqrt(shape[1] * shape[2])); }
  affine(name, O, shape, bound, kinds = []) {
    const W = this.add(name + '.weight', O, shape, this.rng.uniformAround(shape.reduce((a, b) => a * b), bound), kinds[0]);
    return { W, b: this.add(name + '.bias', 1, [O], this.rng.uniformAround(O, bound), kinds[1]) };
  }
  norm(name, D) { return { w: this.fill(name + '.weight', D, 1), b: this.fill(name + '.bias', D, 0) }; }
  batchNorm(name, D) {
    return { weight: this.fill(name + '.weight', D, 1), bias: this.fill(name + '.bias', D, 0), running_mean: this.fill(name + '.running_mean', D, 0, 'buffer'), running_var: this.fill(name + '.running_var', D, 1, 'buffer') };
  }
  /** One affine map per patch position */
  tokenizer(name, T, I, O) { return { W: this.randn(name + '.weight', T * I, [T, I, O], 1 / Math.sqrt(I)), b: this.add(name + '.bias', T, [T, O], new Float32Array(T * O)) }; }

  /** T-JEPA's initialisation of the linear layers. The truncation at 100 standard deviations never applies. */
  redrawLinear() {
    for (const t of this.list) { if (t.kind === 'linear') t.v = this.rng.randn(t.v.length).map(v => v * 0.02); if (t.kind === 'bias') t.v.fill(0); }
  }

  /** A frozen copy of a layer whose tensor names start with `to` instead of `from` */
  copy(layer, from, to) {
    if (layer === null || typeof layer !== 'object' || ArrayBuffer.isView(layer)) return layer;
    if (layer.kind) { const t = this.add(to + layer.name.slice(from.length), layer.n, layer.shape, layer.v.slice(), layer.kind); t.trainable = false; return t; }
    if (Array.isArray(layer)) return layer.map(x => this.copy(x, from, to));
    const out = Object.create(Object.getPrototypeOf(layer));
    for (const key of Object.keys(layer)) out[key] = this.copy(layer[key], from, to);
    return out;
  }
}

export const linear = (t, layer, x) => t.linear(x, layer.W, layer.b);
export const norm = (t, layer, x) => t.layerNorm(x, layer.w, layer.b);
export const tokenize = (t, layer, x) => t.tokenLinear(x, layer.W, layer.b);

/** Linear, GELU, Linear: the entries 0 and 2 of a `nn.Sequential` */
export const mlp = (p, name, [I, H, O]) => [p.linear(name + '.0', I, H), p.linear(name + '.2', H, O)];
export const runMlp = (t, [first, second], x) => linear(t, second, t.gelu(linear(t, first, x)));

/** `nn.TransformerEncoder`, with an optional layer normalisation at the end */
export class Stack {
  constructor(p, name, { dim: D, heads, layers, ff = 2 * D, relu = false, postNorm = false, finalNorm = false }) {
    Object.assign(this, { heads, relu, postNorm });
    const at = `${name}.layers.layers.`, first = at + '0', attn = first + '.self_attn';
    // PyTorch creates the output layer of the attention first, then draws the input weights and clears the output bias
    const inW = p.add(attn + '.in_proj_weight', 3 * D, [3 * D, D], new Float32Array(3 * D * D)), inB = p.fill(attn + '.in_proj_bias', 3 * D, 0), out = p.linear(attn + '.out_proj', D, D);
    inW.v = p.rng.uniformAround(3 * D * D, Math.sqrt(6 / (4 * D)));
    out.b.v.fill(0);
    this.layers = [{ in: { W: inW, b: inB }, out, up: p.linear(first + '.linear1', D, ff), down: p.linear(first + '.linear2', ff, D), n1: p.norm(first + '.norm1', D), n2: p.norm(first + '.norm2', D) }];
    // the layers of a PyTorch encoder start as copies of the first one
    for (let i = 1; i < layers; i++) { const start = p.list.length; this.layers.push(p.copy(this.layers[0], first, at + i)); for (const q of p.list.slice(start)) q.trainable = true; }
    this.norm = finalNorm ? p.norm(name + '.norm', D) : null;
  }

  /** x holds sequences of T rows. Only the rows [from, to) of each are returned. */
  run(t, x, T, { causal = false, from = 0, to = T, each } = {}) {
    const attend = (l, x) => linear(t, l.out, t.attention(linear(t, l.in, x), T, this.heads, causal));
    const feed = (l, x) => { const h = linear(t, l.up, x); return linear(t, l.down, this.relu ? t.relu(h) : t.gelu(h)); };
    this.layers.forEach((l, i) => {
      if (this.postNorm) { x = norm(t, l.n1, t.add(x, attend(l, x))); x = norm(t, l.n2, t.add(x, feed(l, x))); }
      else { x = t.add(x, attend(l, norm(t, l.n1, x))); x = t.add(x, feed(l, norm(t, l.n2, x))); }
      each?.(x, i);
    });
    x = t.slice(x, T, from, to);
    return this.norm ? norm(t, this.norm, x) : x;
  }
}

/** Fixed sinusoidal positions */
export function sincos(T, D, base) {
  const half = (D + 1) >> 1, v = new Float32Array(T * D);
  for (let t = 0; t < T; t++) for (let j = 0; j < D; j++) { const a = Math.fround(t * Math.fround(Math.exp(j % half * Math.fround(-Math.log(base) / half)))); v[t * D + j] = j < half ? Math.sin(a) : Math.cos(a); }
  return constant(v, D);
}

/** Squared error of every row, averaged over the columns */
export function rowErrors(a, b) {
  const out = new Float32Array(a.n);
  for (let i = 0; i < a.v.length; i++) out[Math.floor(i / a.d)] += (a.v[i] - b.v[i]) ** 2 / a.d;
  return out;
}
