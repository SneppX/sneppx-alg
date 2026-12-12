# CI workflow status

- Commit: `ae2de3cd6a6d7e1c05dfd6b616d2fc3ff9b8130f`
- Message: ci: show key warning lines in the status comment and add the SneppX-bot self-test
- Overall: failing
- Failing: 3
- Passing: 5
- Still running: 4
- Updated: 2026-12-12 10:10:28 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Bot self test | failure | Check that SneppX-bot can act | Check that SneppX-bot can act: Create a SneppX-bot token | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386475) | [log](ci-logs/bot-self-test.txt) |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386654) | [log](ci-logs/code-formatting-check.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386524) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386439) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386460) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386488) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386539) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386449) | [log](ci-logs/python-package-artifact-validation.txt) |

## Still running

CI, Dependency SBOM and license inventory, Publish documentation to GitHub Pages, Secret scan
