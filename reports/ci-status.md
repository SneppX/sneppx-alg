# CI workflow status

- Commit: `3e34494b3d361f3325eddf1134e2e4279129f0a9`
- Message: test(docs): guard mkdocs nav and add nav/packaging checks to CI
- Overall: failing
- Failing: 3
- Passing: 6
- Still running: 2
- Updated: 2026-12-15 21:00:54 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645561165) | [log](ci-logs/code-formatting-check.txt) |
| Code size report | failure | loc | loc: Commit report to main | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560478) | [log](ci-logs/code-size-report.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560329) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560449) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560366) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560252) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560417) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560250) | [log](ci-logs/python-package-artifact-validation.txt) |
| Secret scan | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/49645560573) | [log](ci-logs/secret-scan.txt) |

## Still running

Dependency SBOM and license inventory, Publish documentation to GitHub Pages
