---
description: "How to find beginner-friendly SneppX-ALG issues, choose a scoped task, and make a first contribution from a fork."
---

# Good First Issues — sneppx-alg

New to the codebase? Start with the live
[`good first issue`](https://github.com/SneppX/sneppx-alg/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
list. The label may be empty at times. The beginner-friendly areas below are
suggestions, not pre-approved GitHub issues; ask a maintainer to confirm scope
before starting a substantial task.

## How to pick one

1. Browse the [open good-first-issue list](https://github.com/SneppX/sneppx-alg/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22).
2. Pick something that matches your skills (Python, C, docs, tests).
3. Comment that you would like to work on it and wait for a maintainer to confirm scope if the change is substantial.
4. Fork, create a focused branch, implement, test, and open a PR. No contributor-tier promotion is required.

## Beginner-friendly areas

### Python bindings (`bindings/python/SneppX_ALG/`)

- Add unit tests for an untested module (see `tests/python/` for the pattern).
- Add a new `nn` module or `optim` optimizer following the existing wrappers.
- Improve docstrings / type hints.

### Documentation (`docs/`)

- Fix typos, clarify build instructions, add examples.
- Add a tutorial (see `docs/tutorials/` for the format).
- Improve the API reference (`docs/api/python.md`).

### Tests (`tests/python/`)

- Add edge-case tests for existing ops.
- Add regression tests for fixed bugs.

### Benchmarks (`benchmarks/`, `tests/benchmark/`)

- Add a new benchmark for an op not yet covered.
- Update `docs/benchmarks.md` with fresh numbers.

## Before you start

- Read [`CONTRIBUTING.md`](https://github.com/SneppX/sneppx-alg/blob/main/CONTRIBUTING.md) and [`CODE_OF_CONDUCT.md`](https://github.com/SneppX/sneppx-alg/blob/main/CODE_OF_CONDUCT.md).
- Build and run one test to confirm your environment works:

  ```powershell
  $env:PYTHONPATH = "bindings/python"
  python -m pytest tests/python/test_tensor.py -q -p no:cacheprovider
  ```

- Follow the commit-message convention: `<area>: <description>` (e.g. `optim: add load_state_dict to SparseAdam`).

## Getting help

- 💬 [Discussions](https://github.com/SneppX/sneppx-alg/discussions) — Q&A and ideas.
- 🐛 [Issues](https://github.com/SneppX/sneppx-alg/issues) — bugs and feature requests.
- 📚 [Contributor Tiers](CONTRIBUTOR_TIERS.md) — the full contribution ladder.

## Not sure where to start?

Look for issues labeled `good first issue` or `documentation`. If the live list is empty or the available tasks are too advanced, open a Discussion and ask for a small, well-scoped starter task. The `help wanted` label does not automatically mean a task is beginner-level.
