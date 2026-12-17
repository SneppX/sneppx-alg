# CI workflow status

- Commit: `a31f4be647c6873c419b1bbea2113c2ad785e131`
- Message: docs: add clickable SneppX-bot profile card
- Overall: failing
- Failing: 2
- Passing: 6
- Still running: 5
- Updated: 2026-12-17 18:17:23 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122607404) | [log](ci-logs/code-formatting-check.txt) |
| Secret scan | failure | gitleaks full-history scan | gitleaks full-history scan: Scan entire git history | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122607279) | [log](ci-logs/secret-scan.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| Auto format | skipped | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122623179) | [log](ci-logs/auto-format.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122607409) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122607267) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122607376) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122607824) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/50122607436) | [log](ci-logs/python-package-artifact-validation.txt) |

## Still running

CI, CodeQL, Dependency SBOM and license inventory, Publish documentation to GitHub Pages, Repository-wide formatting verification
