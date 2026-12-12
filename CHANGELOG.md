# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Python packages use the equivalent PEP 440 spelling; see [docs/versioning.md](docs/versioning.md).

## [Unreleased]

### Added

- Unified command-line interface with `sneppx-alg` and the short alias `sneppx`; see [docs/cli.md](docs/cli.md).
- `sneppx-alg version` shows the installed version, Python version, platform and install method.
- `sneppx-alg update` checks PyPI and upgrades in place, and reports when the installation is already up to date. It supports `--check`, `--pre`, `--version`, `--dry-run`, `--yes` and `--json`.
- `sneppx-alg doctor` and `sneppx-alg info` for installation diagnostics.
- `sneppx-alg init` to list, describe and sample the parameter initializers, and to compute gains and fan values.
- `sneppx-alg sched` to list and describe the learning-rate schedulers and print their per-epoch curves.
- `sneppx-alg train`, `serve`, `experiment`, `eval`, `quantize`, `rlhf` and `onnx` forward to the existing tools.
- Version tooling that keeps SemVer and PEP 440 spellings synchronized across project files.
- A release workflow that sends alpha and beta versions to TestPyPI and release candidates and stable versions to PyPI.
- `RELEASING.md` and `docs/versioning.md`.

## [1.5.3]

See the [release notes](https://github.com/SneppX/sneppx-alg/releases/tag/v1.5.3).

[Unreleased]: https://github.com/SneppX/sneppx-alg/compare/v1.5.3...HEAD
[1.5.3]: https://github.com/SneppX/sneppx-alg/releases/tag/v1.5.3
