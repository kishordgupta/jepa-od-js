// Fitted detectors as safetensors files, in the layout of jepa-od-rs 0.1: tensors of the network under their names in
// the Python package, statistics in double precision, and the options as JSON in the metadata.

const HEADER = 'jepa-od-rs', FORMAT = 1;
const snake = key => key.replace(/[A-Z]/g, c => '_' + c.toLowerCase());
const camel = key => key.replace(/_([a-z])/g, (_, c) => c.toUpperCase());
const rename = (object, by) => Object.fromEntries(Object.entries(object).map(([k, v]) => [by(k), v]));

/** Packed lower triangle -> full symmetric matrix, and back */
function unpack(P, D) { const out = new Float64Array(D * D); for (let i = 0, k = 0; i < D; i++) for (let j = 0; j <= i; j++) out[i * D + j] = out[j * D + i] = P[k++]; return out; }
function pack(A, D) { const out = new Float64Array(D * (D + 1) / 2); for (let i = 0, k = 0; i < D; i++) for (let j = 0; j <= i; j++) out[k++] = A[i * D + j]; return out; }

export function writeModel(d) {
  const { stats, options } = d, tensors = new Map();
  const doubles = (name, v) => tensors.set(name, ['F64', [v.length], v]);
  for (const p of d.params) tensors.set('net.' + p.name, ['F32', p.shape, p.v]);
  doubles('input.mean', stats.input.mean); doubles('input.std', stats.input.std);
  const scales = [stats.error, { mean: 0, std: 1 }, stats.patchDistance];
  for (const name of ['token', 'window']) if (stats[name]) { doubles(name + '.mean', stats[name].mean); doubles(name + '.precision', unpack(stats[name].precision, stats[name].mean.length)); }
  if (stats.window) scales.push(stats.windowDistance);
  doubles('scores.' + options.score, d.decisionScores);
  const mu = d.decisionScores.reduce((a, b) => a + b) / d.decisionScores.length, sigma = Math.sqrt(d.decisionScores.reduce((a, b) => a + (b - mu) ** 2, 0) / d.decisionScores.length);
  const header = {
    format: FORMAT, kind: 'time-series', n_features: d.channels, config: { ...rename(options, snake), variant_params: rename(options.variantParams, snake) }, scales,
    states: [{ score: options.score, threshold: d.threshold, mu, sigma, contamination: options.contamination }]
  };

  // doubles first, so that every tensor is aligned
  const index = { __metadata__: { [HEADER]: JSON.stringify(header) } }, order = [...tensors].sort(([a, [ta]], [b, [tb]]) => tb.localeCompare(ta) || (a < b ? -1 : 1));
  let size = 0;
  for (const [name, [dtype, shape, v]] of order) { index[name] = { dtype, shape, data_offsets: [size, size + v.byteLength] }; size += v.byteLength; }
  let json = new TextEncoder().encode(JSON.stringify(index));
  if (json.length % 8) { const padded = new Uint8Array(json.length + 8 - json.length % 8).fill(32); padded.set(json); json = padded; }
  const out = new Uint8Array(8 + json.length + size);
  new DataView(out.buffer).setBigUint64(0, BigInt(json.length), true);
  out.set(json, 8);
  let at = 8 + json.length;
  for (const [, [, , v]] of order) { out.set(new Uint8Array(v.buffer, v.byteOffset, v.byteLength), at); at += v.byteLength; }
  return out;
}

export function readModel(input, create) {
  const bytes = input instanceof ArrayBuffer ? new Uint8Array(input) : input, bad = why => { throw new Error('Not a valid detector file: ' + why + '.'); };
  if (!ArrayBuffer.isView(bytes) || bytes.byteLength < 8) bad('it is too short');
  const length = Number(new DataView(bytes.buffer, bytes.byteOffset, 8).getBigUint64(0, true)), start = 8 + length;
  if (start > bytes.byteLength) bad('its header is cut off');
  let index, header;
  try { index = JSON.parse(new TextDecoder().decode(new Uint8Array(bytes.buffer, bytes.byteOffset + 8, length))); header = JSON.parse(index.__metadata__[HEADER]); } catch { bad('it has no readable header'); }
  if (header?.format !== FORMAT) bad(`its format is ${header?.format}, this version reads ${FORMAT}`);
  if (header.kind !== 'time-series') bad(`it holds a detector of the kind "${header.kind}"`);

  const read = (name, dtype, size) => {
    const Type = dtype === 'F64' ? Float64Array : Float32Array, info = Object.hasOwn(index, name) ? index[name] : bad(`the tensor ${name} is missing`), [from, to] = info.data_offsets ?? [];
    if (info.dtype !== dtype || !(from >= 0 && to >= from && start + to <= bytes.byteLength) || (to - from) % Type.BYTES_PER_ELEMENT || (size !== undefined && (to - from) / Type.BYTES_PER_ELEMENT !== size)) bad(`the tensor ${name} has another type or size`);
    const v = new Type(bytes.buffer.slice(bytes.byteOffset + start + from, bytes.byteOffset + start + to)); // a copy, also of a Buffer
    return v.every(Number.isFinite) ? v : bad(`the tensor ${name} is not finite`);
  };
  const { dropout = 0, variant_params: params = {}, ...config } = header.config, channels = header.n_features;
  if (dropout) bad('it was trained with dropout, which this package does not have');
  const d = create({ ...rename(config, camel), variantParams: rename(params, camel) }), { dModel: D, score } = d.options;
  if (!(Number.isSafeInteger(channels) && channels > 0)) bad('it has no channels');
  const stored = Object.values(index).reduce((s, t) => s + (t.shape ? t.shape.reduce((a, b) => a * b, 1) : 0), 0);
  if (D * D > stored || channels * d.options.patchLen > stored || d.options.windowSize / d.options.patchLen > 8192) bad('its options do not fit to its tensors');
  d.build(channels);
  const gaussianOf = (name, size) => ({ mean: read(name + '.mean', 'F64', size), precision: pack(read(name + '.precision', 'F64', size * size), size) });
  const { scales, states } = header, state = states.find(s => s.score === score) ?? bad('it has no threshold for its score'), whole = scales.length > 3;
  if (!scales.every(s => Number.isFinite(s.mean) && s.std > 0) || !Number.isFinite(state.threshold)) bad('its header holds impossible values');
  if (!whole && (score === 'window' || score === 'multiscale')) bad('it lacks the statistics of the window score');
  return d.restore({
    channels, tensors: d.params.map(p => read('net.' + p.name, 'F32', p.v.length)), threshold: state.threshold, decisionScores: read('scores.' + score, 'F64'),
    stats: { input: { mean: read('input.mean', 'F64', channels), std: read('input.std', 'F64', channels) }, error: scales[0], token: gaussianOf('token', D), patchDistance: scales[2], ...(whole && { window: gaussianOf('window', D * d.T), windowDistance: scales[3] }) }
  });
}
