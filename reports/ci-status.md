# CI workflow status

- Commit: `22a0d04832cd0565fccc3d49588de5b45feaa1d6`
- Message: ci: add the auto-format bot that applies the repository formatters to main (repairs formatting checks)
- Overall: failing
- Failing: 1
- Passing: 4
- Still running: 6
- Updated: 2026-12-12 08:58:36 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Python package artifact validation | failure | python-bindings wheel and sdist | python-bindings wheel and sdist: Compare published PyPI 1.5.2 autograd source with the current bindings build | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954967987) | [log](ci-logs/python-package-artifact-validation.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954967974) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968051) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968003) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968040) | [log](ci-logs/lint-docs-checks.txt) |

## Still running

CI, Code Formatting Check, Dependency SBOM and license inventory, Publish documentation to GitHub Pages, Repository-wide formatting verification, Secret scan
