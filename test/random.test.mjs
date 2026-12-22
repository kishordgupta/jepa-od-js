import assert from 'node:assert/strict';
import { test } from 'node:test';
import { numpyChoice, shuffledBatches, TorchRng } from '../src/random.js';

// Reference values: PyTorch 2.15.0 and NumPy 2.5.5
const close = (got, want) => { assert.equal(got.length, want.length); got.forEach((x, i) => assert.ok(Math.abs(x - want[i]) < 1e-6, `${x} instead of ${want[i]}`)); };

test('the streams of a torch.Generator', () => {
  const g = new TorchRng(42);
  close(g.rand(5), [0.88226926, 0.91500396, 0.38286376, 0.95930564, 0.3904482]);
  close(g.randn(5), [0.32575187, -0.86762816, 1.5231339, 0.66466486, -1.0324477]);
  close(g.randn(3), [-0.2770332, -0.16713426, -0.10789635]);
  const block = g.randn(40);
  close(block.slice(0, 4), [1.0783176, 0.8008005, 1.6806206, 0.3558598]);
  close([block[35]], [-0.17219082]);
  assert.deepEqual([...g.randperm(10)], [7, 9, 5, 3, 2, 6, 1, 8, 0, 4]);
  assert.deepEqual(Array.from({ length: 6 }, () => g.randint(3, 17)), [16, 15, 14, 8, 8, 14]);
  g.skipInt64();
  g.uniformAround(4, 0.3);
  assert.deepEqual([...g.randperm(1000).slice(0, 8)], [861, 189, 630, 966, 301, 210, 67, 175]);
  close(g.rand(2), [0.90993816, 0.71350795]);
});

test('numpy.random.RandomState.choice without replacement, sorted', () => {
  assert.deepEqual([...numpyChoice(42, 5321, 10)], [1878, 5035, 3753, 4724, 555, 5095, 530, 4144, 333, 4256].sort((a, b) => a - b));
});

test('an epoch visits every row at most once', () => {
  for (const [n, batches, rows] of [[10, 2, 8], [12, 3, 12], [3, 1, 3]]) {
    const seen = [...shuffledBatches(new TorchRng(0), n, 4)];
    assert.equal(seen.length, batches);
    assert.equal(new Set(seen.flatMap(b => [...b])).size, rows);
  }
});
