# CI workflow status

- Commit: `ce35d55b4b7404fda1e7adf48af7871e3f5b69b9`
- Message: fix(packaging): register sneppx-alg and sneppx in the root pyproject (repairs Python package artifact validation)
- Overall: failing
- Failing: 1
- Passing: 5
- Still running: 6
- Updated: 2026-12-12 07:35:18 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Python package artifact validation | failure | python-bindings wheel and sdist | python-bindings wheel and sdist: Compare published PyPI 1.5.2 autograd source with the current bindings build | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604270) | [log](ci-logs/python-package-artifact-validation.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604285) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604245) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604343) | [log](ci-logs/code-size-report.txt) |
| Dependency Graph | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947607799) | [log](ci-logs/dependency-graph.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48947604307) | [log](ci-logs/lint-docs-checks.txt) |

## Still running

CI, Code Formatting Check, Dependency SBOM and license inventory, Publish documentation to GitHub Pages, Repository-wide formatting verification, Secret scan
