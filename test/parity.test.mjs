// The scores of the Python package, reproduced from the same seed. The references are those of jepa-od-rs: they were
// made with jepa-od 0.9.0 and PyTorch 2.15.0.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { SCORES, TSJEPAOD, VARIANTS } from '../src/index.js';
import { deviation, openFixture } from './fixture.mjs';

const f = openFixture('time_series'), train = f.rows('train'), series = f.rows('test');
const small = { windowSize: 40, patchLen: 5, dModel: 16, nHeads: 2, batchSize: 32, sigregSlices: 32 };
// In these two, a bias in front of a batch normalisation has no gradient but its rounding error, which Adam turns into
// full steps. The Python package differs as much from itself on another machine.
const noisy = ['lenepa', 'cfjepa'];

for (const variant of VARIANTS) for (const epochs of [0, 3]) test(`${variant} after ${epochs} epochs`, () => {
  const d = new TSJEPAOD({ ...small, variant, epochs, score: 'multiscale' }).fit(train), limit = epochs && noisy.includes(variant) ? 0.2 : 1e-4;
  const threshold = f.values(`${variant}/${epochs}/threshold`)[0];
  assert.ok(Math.abs(d.threshold - threshold) < limit, `threshold ${d.threshold} instead of ${threshold}`);
  for (const score of SCORES) {
    d.options.score = score;
    const off = deviation(d.decisionFunction(series), f.values(`${variant}/${epochs}/${score}`));
    assert.ok(off < limit, `score ${score} is off by ${off.toExponential(1)} standard deviations`);
  }
});

test('the default score is multiscale', () => {
  const d = new TSJEPAOD({ ...small, epochs: 3 }).fit(train);
  assert.equal(d.options.score, 'multiscale');
  assert.ok(deviation(d.decisionFunction(series), f.values('lejepa/3/multiscale')) < 1e-4);
});

test('training changes the references', () => {
  for (const variant of VARIANTS) assert.ok(deviation(f.values(`${variant}/0/pred`), f.values(`${variant}/3/pred`)) > 0.01, variant);
});

const options = {
  random: { maskMode: 'random', maskRatio: 0.5, nMaskSamples: 5 },
  forecast: { maskMode: 'forecast' },
  mixed: { maskMode: 'mixed', nMaskSamples: 3, scoreAggregation: 'max' },
  recon: { reconWeight: 0.5, encoderNorm: true, step: 3 },
  ema: { variant: 'ijepa', emaMomentum: 0.9, reconWeight: 0.1, randomState: 7 },
  params: { variant: 'vicreg', variantParams: { covWeight: 5 }, gradClip: null }
};
for (const [name, given] of Object.entries(options)) test(`options: ${name}`, () => {
  const d = new TSJEPAOD({ ...small, epochs: 2, score: 'combined', ...given }).fit(train);
  const off = deviation(d.decisionFunction(series), f.values(`option/${name}`));
  assert.ok(off < 1e-4, `off by ${off.toExponential(1)} standard deviations`);
});
