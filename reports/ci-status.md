# CI workflow status

- Commit: `1e38b2537c4727d826e975211c3b45c2e8b4e9c5`
- Message: ci: audit every workflow of the latest commit into reports/ci-status.md with logs
- Overall: failing
- Failing: 4
- Passing: 7
- Still running: 0
- Updated: 2026-12-12 07:27:52 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716305) | [log](ci-logs/code-formatting-check.txt) |
| Publish documentation to GitHub Pages | failure | build-and-publish | build-and-publish: Validate notebooks, navigation, and build the site | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716298) | [log](ci-logs/publish-documentation-to-github-pages.txt) |
| Python package artifact validation | failure | model-hub wheel and sdist, repository-root wheel and sdist, python-bindings wheel and sdist | model-hub wheel and sdist: Validate package build-root metadata; repository-root wheel and sdist: Validate package build-root metadata; python-bindings wheel and sdist: Validate package build-root metadata | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716266) | [log](ci-logs/python-package-artifact-validation.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716263) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716284) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716339) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716315) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716233) | [log](ci-logs/code-size-report.txt) |
| Dependency SBOM and license inventory | success | 22 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716221) | [log](ci-logs/dependency-sbom-and-license-inventory.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716306) | [log](ci-logs/lint-docs-checks.txt) |
| Secret scan | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48946716289) | [log](ci-logs/secret-scan.txt) |
