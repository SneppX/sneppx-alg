# CI workflow status

- Commit: `ae2de3cd6a6d7e1c05dfd6b616d2fc3ff9b8130f`
- Message: ci: show key warning lines in the status comment and add the SneppX-bot self-test
- Overall: failing
- Failing: 4
- Passing: 8
- Still running: 0
- Updated: 2026-12-12 10:11:24 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Bot self test | failure | Check that SneppX-bot can act | Check that SneppX-bot can act: Create a SneppX-bot token | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386475) | [log](ci-logs/bot-self-test.txt) |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386654) | [log](ci-logs/code-formatting-check.txt) |
| Publish documentation to GitHub Pages | failure | build-and-publish | build-and-publish: Validate notebooks, navigation, and build the site | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386526) | [log](ci-logs/publish-documentation-to-github-pages.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386524) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386473) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386439) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386460) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386488) | [log](ci-logs/code-size-report.txt) |
| Dependency SBOM and license inventory | success | 22 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386482) | [log](ci-logs/dependency-sbom-and-license-inventory.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386539) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386449) | [log](ci-logs/python-package-artifact-validation.txt) |
| Secret scan | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48961386649) | [log](ci-logs/secret-scan.txt) |
