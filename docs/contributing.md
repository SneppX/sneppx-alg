---
description: "Development setup, testing guidance, coding conventions, and contribution workflow for SneppX-ALG."
---

# Contributing

Contributions are welcome. Anyone may open issues and Discussions, fork the repository, and submit a pull request without first earning a contributor tier. Tiers describe additional upstream permissions, not eligibility to participate.

## Development setup

```bash
git clone https://github.com/SneppX/sneppx-alg.git
cd sneppx-alg
python -m pip install -e ".[dev]"
```

## Running tests

Start with a focused test file. The full native/Python test matrix and platform-specific guidance are documented in [TESTING.md](TESTING.md):

```powershell
$env:PYTHONPATH = "bindings/python"
python -m pytest tests/python/test_tensor.py -q -p no:cacheprovider
```

## Coding conventions

- `SNEPPX_` prefix for all public C functions, types, and macros
- `void` in empty parameter lists
- Return `int` (0 success, -1 error) for most API functions
- Python: `Tensor.data` is a COPY — rebuild perturbed tensors for FD checks
- Python: `Module.__setattr__` auto-registers Tensor attrs as params
- Additive-only: never rename/remove existing public items

## Pull request process

1. Fork the repository and create a focused feature branch.
2. Check the issue or ask a maintainer which base branch to target.
3. Explain the behavior change and link the related issue.
4. Run focused tests and formatting checks.
5. Open a PR from your fork and respond to review feedback.

A contributor-tier promotion is not required to submit a PR. Upstream write access, approvals, and merge permissions are controlled separately by maintainers and GitHub repository permissions.

## Good first issues

Look for issues labeled `good first issue`. This live list may be empty; `help wanted` does not automatically mean a task is beginner-level. If no suitable issue exists, ask in Discussions for a small, well-scoped starter task.

## Documentation

Docs use MkDocs Material. To preview:

```bash
python -m pip install -e ".[docs]"
mkdocs serve
```
