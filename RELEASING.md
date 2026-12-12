# Releasing SneppX-ALG

This page describes how releases are cut. Nothing is published, tagged or released without explicit maintainer approval, including releases proposed by automated agents.

## Version scheme

`VERSION` holds the canonical SemVer string, for example `2.0.0-alpha.1`. Python metadata uses the PEP 440 spelling (`2.0.0a1`). `scripts/sync_version.py` writes both forms into every file that needs one. See [docs/versioning.md](docs/versioning.md).

| Stage | `VERSION` example | Published to |
| --- | --- | --- |
| Alpha | `2.0.0-alpha.1` | TestPyPI |
| Beta | `2.0.0-beta.1` | TestPyPI |
| Release candidate | `2.0.0-rc.1` | PyPI (pre-release) |
| Stable | `2.0.0` | PyPI |

## Release steps

1. Decide the next version and agree it with the maintainer.
2. Set it: `python scripts/sync_version.py set X.Y.Z` (or `bump patch|minor|major`, `pre alpha|beta|rc`, `release`).
3. Confirm every file agrees: `python scripts/sync_version.py --check`.
4. Update `CHANGELOG.md`: move items from Unreleased into a dated section for the new version.
5. Update the version and date in `CITATION.cff` when releasing a stable version.
6. Wait for the CI run on `main` to pass.
7. Create a GitHub release whose tag is exactly `python scripts/sync_version.py --tag` (for example `v1.5.4`). Mark alpha, beta and rc releases as pre-releases; the workflow also sets this flag.
8. Approve the environment deployment in the Actions tab if the `pypi` or `testpypi` environment requires a reviewer.
9. Check the package page on PyPI or TestPyPI and run a clean install of the new version.

## What the release workflow checks

The workflow in `.github/workflows/release.yml` runs on a published GitHub release or a manual dispatch. Before anything is uploaded it:

- verifies that `VERSION`, both `pyproject.toml` files and the other synchronized files agree;
- requires the release tag to equal `v` plus the contents of `VERSION`;
- builds the wheel and source distribution, and runs `twine check --strict`;
- checks license files inside the artifacts;
- installs the wheel in a clean environment and runs a smoke test.

Alpha and beta versions can only reach TestPyPI. Release candidates and stable versions go to PyPI. Publishing uses trusted publishing, so no API token is stored in the repository.

## If something goes wrong

- A published version can never be replaced on PyPI. Fix the problem and release the next version.
- If a version is broken, yank it on PyPI so new installs skip it, then publish a fixed version.
- If the workflow fails before upload, fix the cause on `main` and re-run it; no version number is lost.
