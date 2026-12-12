# CI workflow status

- Commit: `ce35d55b4b7404fda1e7adf48af7871e3f5b69b9`
- Message: fix(packaging): register sneppx-alg and sneppx in the root pyproject (repairs Python package artifact validation)
- Overall: failing
- Failing: 4
- Passing: 8
- Still running: 0
- Updated: 2026-12-12 07:37:32 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Code Formatting Check | failure | Verify repository formatting | Verify repository formatting: Verify all configured formatters and linters | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604303) | [log](ci-logs/code-formatting-check.txt) |
| Publish documentation to GitHub Pages | failure | build-and-publish | build-and-publish: Validate notebooks, navigation, and build the site | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604276) | [log](ci-logs/publish-documentation-to-github-pages.txt) |
| Python package artifact validation | failure | python-bindings wheel and sdist | python-bindings wheel and sdist: Compare published PyPI 1.5.2 autograd source with the current bindings build | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604270) | [log](ci-logs/python-package-artifact-validation.txt) |
| Repository-wide formatting verification | failure | Verify all configured formatters and linters | Verify all configured formatters and linters: Verify tracked source files without modifying the worktree | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604255) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604240) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604285) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604245) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604343) | [log](ci-logs/code-size-report.txt) |
| Dependency Graph | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947607799) | [log](ci-logs/dependency-graph.txt) |
| Dependency SBOM and license inventory | success | 22 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604373) | [log](ci-logs/dependency-sbom-and-license-inventory.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604307) | [log](ci-logs/lint-docs-checks.txt) |
| Secret scan | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604300) | [log](ci-logs/secret-scan.txt) |
