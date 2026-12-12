# CI workflow status

- Commit: `1e38b2537c4727d826e975211c3b45c2e8b4e9c5`
- Message: ci: audit every workflow of the latest commit into reports/ci-status.md with logs
- Overall: failing
- Failing: 2
- Passing: 4
- Still running: 5
- Updated: 2026-12-12 07:26:38 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Python package artifact validation | failure | model-hub wheel and sdist, repository-root wheel and sdist, python-bindings wheel and sdist | model-hub wheel and sdist: Validate package build-root metadata; repository-root wheel and sdist: Validate package build-root metadata; python-bindings wheel and sdist: Validate package build-root metadata | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716266) | [log](ci-logs/python-package-artifact-validation.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716263) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716339) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716315) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716233) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716306) | [log](ci-logs/lint-docs-checks.txt) |

## Still running

CI, Code Formatting Check, Dependency SBOM and license inventory, Publish documentation to GitHub Pages, Secret scan
