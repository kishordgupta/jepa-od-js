import assert from 'node:assert/strict';
import { test } from 'node:test';
import { TSJEPAOD, VARIANTS } from '../src/index.js';
import { percentile } from '../src/detector.js';
import { fitInWorkers, scoreInWorkers } from '../src/workers.js';

const small = { windowSize: 40, patchLen: 5, dModel: 16, nHeads: 2, batchSize: 32, sigregSlices: 32, epochs: 1 };
const wave = (n, shift = 0) => Array.from({ length: n }, (_, t) => [Math.sin(0.25 * t + shift) + 0.1 * Math.sin(1.7 * t), 1 + 2 * Math.cos(0.1 * t)]);
const near = (a, b, limit = 1e-9) => { assert.equal(a.length, b.length); a.forEach((x, i) => assert.ok(Math.abs(x - b[i]) <= limit * (1 + Math.abs(x)), `${x} and ${b[i]} at ${i}`)); };

test('finds a change of shape', () => {
  const rough = (n, shift) => wave(n, shift).map(([a, b], t) => [a + 0.05 * Math.sin(t * t), b + 0.05 * Math.cos(3 * t * t)]), X = rough(1200, 0), Y = rough(400, 1);
  for (let t = 200; t < 240; t++) Y[t][0] = Math.sin(0.9 * t);
  const d = new TSJEPAOD({ ...small, variant: 'lewm', score: 'embed', epochs: 5, contamination: 0.01 }).fit(X), s = d.decisionFunction(Y), found = d.predict(Y), share = (a, b) => found.slice(a, b).reduce((x, y) => x + y) / (b - a);
  assert.ok(share(200, 240) > 0.9 && share(0, 190) < 0.05 && share(250, 400) < 0.05, `${share(200, 240)} ${share(0, 190)} ${share(250, 400)}`);
  assert.deepEqual(found, d.label(s));
});

test('one channel can be a plain array', () => {
  const X = wave(300).map(r => r[0]), a = new TSJEPAOD(small).fit(X), b = new TSJEPAOD(small).fit(X.map(x => [x])), c = new TSJEPAOD(small).fit(Float64Array.from(X));
  assert.deepEqual(a.decisionScores, b.decisionScores);
  assert.deepEqual(a.decisionScores, c.decisionScores);
  assert.equal(a.decisionScores.length, 300);
  assert.equal(a.labels.reduce((x, y) => x + y), 30);
});

test('timestamps that nothing predicts get the threshold', () => {
  const d = new TSJEPAOD({ ...small, variant: 'lewm', score: 'pred' }).fit(wave(300));
  for (let t = 0; t < 5; t++) assert.equal(d.decisionScores[t], d.threshold);
  assert.notEqual(d.decisionScores[5], d.threshold);
});

test('every version survives a round trip through a file', () => {
  const X = wave(200), Y = wave(90, 0.5);
  for (const variant of VARIANTS) for (const score of variant === 'lejepa' ? ['pred', 'multiscale'] : ['pred']) {
    const d = new TSJEPAOD({ ...small, variant, score }).fit(X), copy = TSJEPAOD.fromBytes(d.toBytes());
    assert.deepEqual(copy.options, d.options);
    assert.equal(copy.threshold, d.threshold);
    assert.deepEqual(copy.labels, d.labels);
    assert.deepEqual(copy.decisionFunction(Y), d.decisionFunction(Y), variant);
  }
});

test('files can be read from any kind of buffer', () => {
  const d = new TSJEPAOD(small).fit(wave(100)), bytes = d.toBytes(), inside = new Uint8Array(bytes.length + 3);
  inside.set(bytes, 3);
  for (const input of [bytes.buffer, Buffer.from(bytes), inside.subarray(3)]) assert.equal(TSJEPAOD.fromBytes(input).threshold, d.threshold);
});

test('damaged files are refused', () => {
  const bytes = new TSJEPAOD(small).fit(wave(100)).toBytes(), length = Number(new DataView(bytes.buffer).getBigUint64(0, true));
  const patched = (from, to) => {
    const before = new TextDecoder().decode(bytes.subarray(8, 8 + length)), header = new TextEncoder().encode(before.replaceAll(from, to)), out = new Uint8Array(8 + header.length + bytes.length - 8 - length);
    assert.ok(before.includes(from));
    new DataView(out.buffer).setBigUint64(0, BigInt(header.length), true);
    out.set(header, 8);
    out.set(bytes.subarray(8 + length), 8 + header.length);
    return out;
  };
  assert.throws(() => TSJEPAOD.fromBytes(new Uint8Array(3)), /too short/);
  assert.throws(() => TSJEPAOD.fromBytes(bytes.slice(0, 200)), /cut off/);
  assert.throws(() => TSJEPAOD.fromBytes(bytes.slice(0, -8)), /type or size/);
  assert.throws(() => TSJEPAOD.fromBytes(patched('\\"format\\":1', '\\"format\\":9')), /format is 9/);
  assert.throws(() => TSJEPAOD.fromBytes(patched('net.pos', 'net.sop')), /net\.pos is missing/);
  assert.throws(() => TSJEPAOD.fromBytes(patched('\\"d_model\\":16', '\\"d_model\\":32')), /type or size/);
  assert.throws(() => TSJEPAOD.fromBytes(patched('\\"d_model\\":16', '\\"d_model\\":9999998')), /do not fit/);
});

test('wrong options and input give clear errors', () => {
  const bad = (options, message) => assert.throws(() => new TSJEPAOD(options), message);
  bad({ window_size: 40 }, /Unknown option "window_size"/);
  bad({ variant: 'jepa' }, /variant must be one of lejepa/);
  bad({ windowSize: 45 }, /multiple of patchLen/);
  bad({ dModel: 30 }, /multiple of nHeads/);
  bad({ epochs: 1.5 }, /epochs must be a whole number/);
  bad({ lr: NaN }, /lr must be positive/);
  bad({ variantParams: { covWeight: 1 } }, /no constant of the variant lejepa/);
  bad({ variant: 'cfjepa', variantParams: { cropRatio: [0.9, 0.1] } }, /two rising numbers/);
  bad({ variant: 'ijepa', reconWeight: 1, maskRatio: 1 }, /maskRatio/);
  const d = new TSJEPAOD(small);
  assert.throws(() => d.decisionFunction(wave(90)), /Call fit first/);
  assert.throws(() => d.fit(wave(44)), /need at least 45/);
  assert.throws(() => d.fit([]), /empty/);
  assert.throws(() => d.fit('abc'), /must be an array|holds/);
  assert.throws(() => d.fit([[1, 2], [3]]), /row 1 has 1/);
  assert.throws(() => d.fit([1, NaN, 2]), /NaN at timestamp 1/);
  d.fit(wave(100));
  assert.throws(() => d.decisionFunction(wave(90).map(r => r[0])), /fitted on 2 channels/);
  assert.throws(() => d.decisionFunction(wave(39)), /fewer than windowSize/);
});

test('constant channels and training without epochs work', () => {
  const X = wave(120).map(([a]) => [a, 7]);
  for (const variant of VARIANTS) assert.ok(new TSJEPAOD({ ...small, variant, epochs: 0 }).fit(X).decisionScores.every(Number.isFinite), variant);
  assert.ok(new TSJEPAOD({ ...small, epochs: 2 }).fit(X).decisionScores.every(Number.isFinite));
});

test('percentiles interpolate as in NumPy', () => {
  near([percentile([3, 1, 2, 10], 90)], [7.9]);
  assert.equal(percentile([5], 90), 5);
});

test('workers return what the calling thread returns', async () => {
  const X = wave(420), Y = wave(200, 0.5);
  for (const [variant, score, scoreAggregation] of [['lejepa', 'multiscale', 'mean'], ['lenepa', 'combined', 'max'], ['cfjepa', 'pred', 'mean']]) {
    const options = { ...small, variant, score, scoreAggregation }, d = new TSJEPAOD(options).fit(X), stages = new Set();
    const w = await fitInWorkers(X, options, { workers: 3, onProgress: p => { assert.ok(p.done <= p.total); stages.add(p.stage); } });
    assert.deepEqual([...stages], ['train', 'calibrate', 'score']);
    near([w.threshold], [d.threshold]);
    near(w.decisionScores, d.decisionScores);
    near(await scoreInWorkers(w, Y, { workers: 2 }), d.decisionFunction(Y));
    near(w.decisionFunction(Y), d.decisionFunction(Y));
  }
});

test('work in workers can be stopped and reports errors', async () => {
  const stop = new AbortController();
  await assert.rejects(fitInWorkers(wave(400), { ...small, epochs: 1000 }, { workers: 2, signal: stop.signal, onProgress: () => stop.abort() }), { name: 'AbortError' });
  await assert.rejects(fitInWorkers(wave(400), small, { signal: AbortSignal.abort() }), { name: 'AbortError' });
  await assert.rejects(fitInWorkers(wave(30), small), { name: 'RangeError', message: /need at least 45/ });
  await assert.rejects(fitInWorkers(wave(400), { epochs: -1 }), /epochs/);
  await assert.rejects(fitInWorkers(wave(400), small, { workers: 0 }), /workers must be/);
  await assert.rejects(scoreInWorkers(new TSJEPAOD(small), wave(100)), /Call fit first/);
  await assert.rejects(fitInWorkers(wave(400), { ...small, lr: 1e30, epochs: 3 }, { workers: 1 }), /diverged/);
});
