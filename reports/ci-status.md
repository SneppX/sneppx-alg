# CI workflow status

- Commit: `7bb2ca999521a68042ef59e2ec0693c96a2486d9`
- Message: security: scope SneppX-bot tokens to this repository
- Overall: failing
- Failing: 2
- Passing: 10
- Still running: 2
- Updated: 2026-12-16 19:21:28 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| CodeQL | cancelled | Analyze (csharp), Analyze (python), Analyze (javascript-typescript), Analyze (c-cpp), Analyze (go), Analyze (actions), Analyze (rust) | - | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878530881) | [log](ci-logs/codeql.txt) |
| Secret scan | failure | gitleaks full-history scan | gitleaks full-history scan: Scan entire git history | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531467) | [log](ci-logs/secret-scan.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| Auto format | skipped | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878545550) | [log](ci-logs/auto-format.txt) |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531501) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531383) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531430) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code Formatting Check | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531411) | [log](ci-logs/code-formatting-check.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531436) | [log](ci-logs/code-size-report.txt) |
| Dependabot Updates | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878627984) | [log](ci-logs/dependabot-updates.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531372) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531420) | [log](ci-logs/python-package-artifact-validation.txt) |
| Repository-wide formatting verification | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49878531368) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Still running

Dependency SBOM and license inventory, Publish documentation to GitHub Pages
