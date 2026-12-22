# Security Policy

## Supported versions

Security fixes are made on the latest released `0.x` version and on `main`.

## Reporting a vulnerability

Please do not report security problems in public issues or pull requests.

Use GitHub's private reporting instead: open the repository's
[Security tab](https://github.com/kishordgupta/jepa-od-js/security/advisories/new)
and choose **Report a vulnerability**. Include:

- the affected version or commit,
- a description of the problem and its impact,
- a minimal reproduction if you have one.

You can expect an acknowledgement within 7 days. Once a fix is ready, a patched
release and a GitHub security advisory are published, with credit to the
reporter unless they prefer otherwise.

## Scope

jepa-od-js is a numerical library without dependencies. It makes no network
requests and stores nothing. Detector files are data: `TSJEPAOD.fromBytes`
checks the options, names, types and shapes in a file and runs no code from it.
Problems in scope include crafted files or input that get past these checks or
that use up memory or time out of proportion to their size.
