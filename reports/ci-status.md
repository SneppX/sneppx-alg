# CI workflow status

- Commit: `bdf300936340dec15156612ef9cfeab882f28756`
- Message: security: fix URL open vulnerability in test_vizmon.py
- Overall: failing
- Failing: 2
- Passing: 7
- Still running: 2
- Updated: 2026-12-15 13:47:44 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045454) | [log](ci-logs/code-formatting-check.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045444) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045377) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045409) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045347) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045334) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045467) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045371) | [log](ci-logs/python-package-artifact-validation.txt) |
| Secret scan | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49554045504) | [log](ci-logs/secret-scan.txt) |

## Still running

Dependency SBOM and license inventory, Publish documentation to GitHub Pages
