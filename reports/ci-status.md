# CI workflow status

- Commit: `74d86edc9eb053267cb3de95f058380591250dcf`
- Message: fix(ci): retry code size report push on concurrent bot commits
- Overall: failing
- Failing: 1
- Passing: 4
- Still running: 6
- Updated: 2026-12-15 21:03:16 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Code Formatting Check | cancelled | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49646362157) | [log](ci-logs/code-formatting-check.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49646362108) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49646362099) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49646362141) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49646362194) | [log](ci-logs/python-package-artifact-validation.txt) |

## Still running

CI, CUDA software fallback compile, Dependency SBOM and license inventory, Publish documentation to GitHub Pages, Repository-wide formatting verification, Secret scan
