# CI workflow status

- Commit: `22a0d04832cd0565fccc3d49588de5b45feaa1d6`
- Message: ci: add the auto-format bot that applies the repository formatters to main (repairs formatting checks)
- Overall: failing
- Failing: 4
- Passing: 7
- Still running: 0
- Updated: 2026-12-12 08:59:56 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968015) | [log](ci-logs/code-formatting-check.txt) |
| Publish documentation to GitHub Pages | failure | build-and-publish | build-and-publish: Validate notebooks, navigation, and build the site | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968107) | [log](ci-logs/publish-documentation-to-github-pages.txt) |
| Python package artifact validation | failure | python-bindings wheel and sdist | python-bindings wheel and sdist: Compare published PyPI 1.5.2 autograd source with the current bindings build | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954967987) | [log](ci-logs/python-package-artifact-validation.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954967961) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968006) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954967974) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968051) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968003) | [log](ci-logs/code-size-report.txt) |
| Dependency SBOM and license inventory | success | 22 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968012) | [log](ci-logs/dependency-sbom-and-license-inventory.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968040) | [log](ci-logs/lint-docs-checks.txt) |
| Secret scan | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48954968004) | [log](ci-logs/secret-scan.txt) |
