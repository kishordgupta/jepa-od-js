# jepa-od-js

[![CI](https://github.com/kishordgupta/jepa-od-js/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/kishordgupta/jepa-od-js/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/jepa-od-js.svg)](https://www.npmjs.com/package/jepa-od-js)
[![License: BSD-2-Clause](https://img.shields.io/badge/license-BSD--2--Clause-blue.svg)](LICENSE)

Anomaly detection in time series with Joint-Embedding Predictive Architectures (JEPA), in plain
JavaScript. It trains and scores **in the browser, without a server**, and in Node.js. There are no
dependencies, no WebAssembly and no model files to download.

It is a port of `TSJEPAOD` from the Python package [jepa-od](https://github.com/kishordgupta/jepa-od), with
its sixteen stable JEPA versions. **The same options and seed give the same scores**, up to rounding.

A JEPA learns by predicting the representation of a hidden part of an input from the visible part. The
detector scores a timestamp by how badly that prediction fails (`pred`) and by how far its embedding lies
from those of the training data (`embed`).

**Try it:** the [demo page](https://kishordgupta.github.io/jepa-od-js/) finds anomalies in a CSV file of
yours. The file does not leave the page.

## Install

```bash
npm install jepa-od-js
```

Or without a build step, as one script that defines `JepaOd`:

```html
<script src="https://cdn.jsdelivr.net/npm/jepa-od-js@0.2"></script>
```

## Use

In a page, let Web Workers do the work, so that the page stays responsive:

```js
import { fitInWorkers, scoreInWorkers } from 'jepa-od-js/workers';

// one row per timestamp, one column per channel; a plain array of numbers is one channel
const train = Array.from({ length: 600 }, (_, t) => [Math.sin(0.2 * t), Math.cos(0.1 * t)]);
const test = train.map(([a, b], t) => (t >= 300 && t < 320 ? [a, 1.5] : [a, b]));

const detector = await fitInWorkers(train, { variant: 'lewm', epochs: 5 }, {
  onProgress: ({ stage, done, total }) => console.log(stage, done / total)
});
const scores = await scoreInWorkers(detector, test);  // one per timestamp, higher = more abnormal
const labels = detector.label(scores);                // 1 above the fitted threshold
```

Both functions also take `workers` (how many) and `signal` (an `AbortSignal` that stops them), and work in
Node.js with worker threads. The same without workers, for scripts and small data:

```js
import { TSJEPAOD } from 'jepa-od-js';

const series = Array.from({ length: 400 }, (_, t) => Math.sin(0.2 * t));
const detector = new TSJEPAOD({ variant: 'lewm', score: 'combined', epochs: 5 }).fit(series);

const scores = detector.decisionFunction(series);
const labels = detector.predict(series);
detector.threshold;                                   // from the option `contamination`

const file = detector.toBytes();                      // a Uint8Array: store it, download it, send it
const same = TSJEPAOD.fromBytes(file);
```

Gaps (`NaN`) are errors: fill them first. Fit on data that is mostly normal, with at least a few hundred
timestamps.

## Options

They have the names and defaults of the Python package, in camelCase. The most useful ones:

| option | default | |
|---|---|---|
| `variant` | `'lejepa'` | the JEPA version, see below |
| `score` | `'multiscale'` | `pred`, `embed`, `combined`, `window` or `multiscale`, see below |
| `windowSize`, `patchLen` | 100, 10 | timestamps the model sees at once, and timestamps per token |
| `epochs` | 10 | passes over the training windows |
| `maxTrainWindows` | 5000 | at most so many windows are used for training; fewer is faster |
| `step` | 1 | score every n-th window; more is faster and coarser |
| `contamination` | 0.1 | expected share of anomalies in the training data; sets the threshold |
| `randomState` | 42 | the seed |

The [type definitions](types/index.d.ts) describe all of them, and `DEFAULTS` lists them.

| score | what it measures | unit |
|---|---|---|
| `pred` | distance between the predicted and the actual embedding of a hidden patch | one patch |
| `embed` | Mahalanobis distance of a patch embedding to the Gaussian of the training embeddings | one patch |
| `combined` | mean of `pred` and `embed` after standardising each | one patch |
| `window` | Mahalanobis distance of the embeddings of a whole window | one window |
| `multiscale` | mean of `embed` and `window` after standardising each | both |

`window` suits anomalies that last longer than a patch and is blunt on single points; `pred`, `embed` and
`combined` are the opposite. `multiscale` is the default, as in the Python package from 0.12 on; up to 0.1 of
this package and 0.11 of jepa-od it was `pred`. It is ahead of `pred` on recorded series and behind it on
series with short anomalies: the page
[Choosing](https://kishordgupta.github.io/jepa-od/choosing.html) has the numbers. For short anomalies pass
`score: 'pred'`.

## JEPA versions

| `variant` | | paper |
|---|---|---|
| `lejepa` | hidden patches from visible ones, with the regulariser SIGReg | LeJEPA |
| `vicreg` | the same with variance and covariance terms | VICReg |
| `kerjepa` | the same with a kernel distance to a normal distribution | [2512.19605](https://arxiv.org/abs/2512.19605) |
| `lpjepa` | the same with sparse embeddings that are not negative | [2602.01456](https://arxiv.org/abs/2602.01456) |
| `lambdajepa` | the same with a regulariser on the covariance of all embeddings | [2609.35288](https://arxiv.org/abs/2609.35288) |
| `ijepa` | targets from a moving average (EMA) of the encoder | I-JEPA |
| `vjepa` | `ijepa` with the absolute error | [2404.08471](https://arxiv.org/abs/2404.08471) |
| `vjepa21` | also predicts the visible patches, at several depths | [2603.14482](https://arxiv.org/abs/2603.14482) |
| `cjepa` | `ijepa` with VICReg on two views | [2410.19560](https://arxiv.org/abs/2410.19560) |
| `sjepa` | `ijepa` with a stochastic latent variable | [2611.09302](https://arxiv.org/abs/2611.09302) |
| `salt` | targets from a frozen teacher that was trained first | [2509.24317](https://arxiv.org/abs/2509.24317) |
| `tsjepa`, `tjepa` | the published networks for time series and for tables, on patches | TS-JEPA, T-JEPA |
| `lewm` | the next patch from the patches before it; the fastest | [2603.19312](https://arxiv.org/abs/2603.19312) |
| `lenepa` | the next patch, in a projected space | [2607.00958](https://arxiv.org/abs/2607.00958) |
| `cfjepa` | what follows a crop, with convolutions; the slowest | [2606.07031](https://arxiv.org/abs/2606.07031) |

`variantParams` overrides the constants of a version, for example `{ covWeight: 5 }` for `vicreg`.

## The same scores as the Python package

Initial weights, batch order, masks and projections come from the random number generators of PyTorch and
NumPy, which this package reproduces. The tests compare all sixteen versions, untrained and trained, and all
five scores with values stored from jepa-od 0.9.0 and PyTorch 2.15:

| | largest difference, in standard deviations of the score |
|---|---|
| untrained networks, all versions | 2e-5 |
| trained, 14 of 16 versions | 2e-5 |
| trained `lenepa`, `cfjepa` | 2e-3, 1e-1 |

`lenepa` and `cfjepa` have biases in front of a batch normalisation. Their true gradient is zero, and Adam
turns the rounding error that is left into full steps, so any two implementations differ there. Rounding
differences also grow with the number of training steps. Other PyTorch versions can draw other numbers.

Deliberate differences: every `fit` starts from the seed, also the second one of the same detector, and
input that is not finite is an error.

Detector files are [safetensors](https://github.com/huggingface/safetensors) files in the layout of the Rust
port [jepa-od-rs](https://github.com/kishordgupta/jepa-od-rs) 0.1. **A detector trained there can score in a web
page, and the other way round**, for the sixteen versions here, if it was trained without dropout.

## Speed

Default options but the score `pred`, a synthetic series of 5,000 timestamps with 3 channels, one run each on an Apple M3 Max with
16 cores. JavaScript with Node.js 26 and 8 workers; Python with jepa-od 0.11.0 and PyTorch 2.15 on the CPU.

| `variant` | fit, one thread | fit, workers | fit, Python | score, one thread | score, workers | score, Python |
|---|---:|---:|---:|---:|---:|---:|
| `lejepa` | 29 s | 17 s | 4.9 s | 11 s | 1.6 s | 0.7 s |
| `ijepa` | 23 s | 12 s | 2.2 s | 11 s | 1.6 s | 0.7 s |
| `lewm` | 11 s | 9.5 s | 1.6 s | 1.5 s | 0.2 s | 0.2 s |
| `vicreg`, `window` score | 43 s | 19 s | 3.5 s | 12 s | 1.7 s | 0.7 s |
| `cfjepa` | 137 s | 121 s | 39 s | 17 s | 2.4 s | 2.5 s |

The default score `multiscale` takes longer than `pred`: for `lejepa` about 1.4 times for the fit on one thread,
1.2 times with workers, and 1.1 times for scoring.

Training itself runs on one worker, because every step needs the one before it. For a faster fit, lower
`maxTrainWindows` or `epochs`, choose `lewm`, or fit with jepa-od-rs and load the
file here.

## What is not here

- The experimental versions of the Python package, dropout, and the tabular detectors `JEPAOD` and `TJEPAOD`.
- WebGPU or WebAssembly kernels.

## Notes for pages

- The workers start from a `blob:` URL, so that no bundler needs a setting. If the Content-Security-Policy of
  your page does not allow `worker-src blob:`, serve the worker as a file and pass
  `createWorker: () => new Worker(new URL('jepa-od-js/worker', import.meta.url), { type: 'module' })`. Vite builds
  this as it is; esbuild does not bundle such addresses, so give it the worker as an entry point of its own.
- `import 'jepa-od-js'` and `'jepa-od-js/workers'` are ES modules for current browsers and Node.js 20.16 or later.
- Loading a detector file runs no code from it; see [SECURITY.md](https://github.com/kishordgupta/jepa-od-js/blob/main/SECURITY.md).

## Which detector to use

No detector is best on every kind of data, so run a simple baseline next to it. The
[study](https://github.com/kishordgupta/jepa-od/tree/study) and the
[documentation of jepa-od](https://kishordgupta.github.io/jepa-od/) help with the choice of a score and a version,
and hold for this package as well. Leave `encoderNorm` at its default: a final layer normalisation on the encoder
of `lejepa` can invert the scores of extreme inputs.

## Contributing and citing

[CONTRIBUTING.md](https://github.com/kishordgupta/jepa-od-js/blob/main/CONTRIBUTING.md) says how to set up the
repository and what a change needs. To cite the software, use
[CITATION.cff](https://github.com/kishordgupta/jepa-od-js/blob/main/CITATION.cff).

## License

[BSD 2-Clause](LICENSE). The demo page, which is not part of the package, contains the font Poppins under the
[SIL Open Font License](demo/fonts/OFL.txt), and taxi data from the
[Numenta Anomaly Benchmark](https://github.com/numenta/NAB) under the [MIT license](demo/data/NAB-LICENSE.txt).
