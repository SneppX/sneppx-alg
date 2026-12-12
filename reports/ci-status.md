# CI workflow status

- Commit: `afb16ef97968b5262decd3f31549d1548589545e`
- Message: ci: compare against the latest published wheel instead of the removed 1.5.2 (repairs Python package artifact validation)
- Overall: failing
- Failing: 1
- Passing: 8
- Still running: 2
- Updated: 2026-12-12 09:21:27 UTC

## Failing workflows

| Workflow | Result | Failed jobs | Failed steps | Run | Log |
| --- | --- | --- | --- | --- | --- |
| Publish documentation to GitHub Pages | failure | build-and-publish | build-and-publish: Validate notebooks, navigation, and build the site | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934513) | [log](ci-logs/publish-documentation-to-github-pages.txt) |

## Passing workflows

| Workflow | Result | Jobs | Run | Log |
| --- | --- | --- | --- | --- |
| CI | success | 2 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934563) | [log](ci-logs/ci.txt) |
| CUDA software fallback compile | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934485) | [log](ci-logs/cuda-software-fallback-compile.txt) |
| Cleanup merged automation branches | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934478) | [log](ci-logs/cleanup-merged-automation-branches.txt) |
| Code Formatting Check | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934547) | [log](ci-logs/code-formatting-check.txt) |
| Code size report | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934476) | [log](ci-logs/code-size-report.txt) |
| Lint & Docs Checks | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934520) | [log](ci-logs/lint-docs-checks.txt) |
| Python package artifact validation | success | 3 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934535) | [log](ci-logs/python-package-artifact-validation.txt) |
| Repository-wide formatting verification | success | 1 | [run](https://github.com/SneppX/sneppx-alg/actions/runs/48956934585) | [log](ci-logs/repository-wide-formatting-verification.txt) |

## Still running

Dependency SBOM and license inventory, Secret scan
