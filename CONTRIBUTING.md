# Contributing to jepa-od-js

Bug reports, parity fixes, speed-ups and documentation are all welcome. By
taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Before you start

- **Bugs and parity gaps:** open an issue with a small reproduction. If the
  result differs from the Python package, include the versions of jepa-od and
  PyTorch, the data (or the code that generates it) and both outputs.
- **New versions or API changes:** open an issue first so the design can be
  agreed before you write the code.
- **Security problems:** do not open a public issue. See
  [SECURITY.md](SECURITY.md).

## Development setup

You need Node.js 20.16 or later. There is nothing to install.

```bash
git clone https://github.com/kishordgupta/jepa-od-js.git
cd jepa-od-js
npm test
```

`npm test` first runs `scripts/build.mjs`, which writes `dist/` and the demo page
`site/index.html`; open that file in a browser to try a change.
`npm run check-types` checks the type definitions and downloads TypeScript for it.

## Where things are

| | |
|---|---|
| `src/random.js` | the random numbers of PyTorch and NumPy |
| `src/tape.js`, `src/kernels.js` | operations with their gradients |
| `src/networks/`, `src/variants.js` | the JEPA versions |
| `src/train.js`, `src/detector.js` | training and scoring |
| `src/worker.js`, `src/workers.js` | the same in workers |
| `src/model-file.js` | detector files |

## Guidelines

- **Dependencies.** The package has none, and that is a feature.
- **Parity.** The scores must stay those of the Python package. Order the draws
  of random numbers, and as far as possible the additions, as PyTorch does.
  `test/fixtures/time_series.safetensors` has the reference values.
- **Detector files** must stay readable by jepa-od-rs, and the other way round.
- **Top-level names** must be unique in `src/`, because the build joins the
  modules into one script. It stops if they are not.
- **Tests.** A bug fix needs a test that fails without the fix.
- **Docs.** User-visible changes need an entry under `[Unreleased]` in
  [CHANGELOG.md](CHANGELOG.md), and options an entry in `types/index.d.ts`.

## Pull requests

- Keep each pull request to one logical change.
- Write commit subjects in the imperative mood ("Add the glimpse version").
- Fill in the pull request template; link the issue it closes.

## Licence

Contributions are accepted under the project's
[BSD 2-Clause licence](LICENSE).
