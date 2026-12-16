# CI workflow status

- Commit: `d6d772a55daad1a6fe7a7b7ef1c917a3ea1d7557`
- Message: fix: preserve Gitleaks allowlist regex escaping
- Overall: failing
- Failing: 1
- Passing: 5
- Still running: 7
- Updated: 2026-12-16 19:27:26 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Secret scan | failure | gitleaks full-history scan | gitleaks full-history scan: Scan entire git history | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49883602915) | [log](ci-logs/secret-scan.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| Auto format | skipped | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49883618635) | [log](ci-logs/auto-format.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49883603010) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49883602961) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49883602941) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49883603021) | [log](ci-logs/python-package-artifact-validation.txt) |

## Still running

CI, CUDA software fallback compile, Code Formatting Check, CodeQL, Dependency SBOM and license inventory, Publish documentation to GitHub Pages, Repository-wide formatting verification
