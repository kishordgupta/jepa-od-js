# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html). While the
version is `0.x`, a minor release may contain breaking changes; they are
called out under **Changed** or **Removed**.

## [Unreleased]

## [0.2.0] - 2026-12-25

### Changed

- **The default of `score` is `'multiscale'`; it was `'pred'`**, as in jepa-od
  from 0.12 on. A detector made without `score` gives other scores, another
  threshold and other labels than before. For those of 0.1.0 pass
  `score: 'pred'`. Detector files keep the score they were saved with.

## [0.1.0] - 2026-12-24

First release.

### Added

- `TSJEPAOD`, the time-series detector of the Python package jepa-od, with its
  sixteen stable JEPA versions, all five scores, all mask modes and the same
  scores for the same options and seed.
- `fitInWorkers` and `scoreInWorkers`, which run it in Web Workers or in the
  worker threads of Node.js, with progress and cancellation.
- `toBytes` and `fromBytes` for detector files, which jepa-od-rs 0.1 reads and
  writes as well.
- `dist/jepa-od.js`, everything as one script for pages without a build step.
- Type definitions, and a demo page that finds anomalies in a CSV file.

[Unreleased]: https://github.com/kishordgupta/jepa-od-js/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/kishordgupta/jepa-od-js/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/kishordgupta/jepa-od-js/releases/tag/v0.1.0
