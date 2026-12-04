---
description: "How the SneppX-ALG documentation site is built, validated and published to GitHub Pages with MkDocs Material and mike."
---

# Documentation Site: Build, Validate, and Publish

The public documentation is a Material for MkDocs site configured by
[`mkdocs.yml`](https://github.com/SneppX/sneppx-alg/blob/main/mkdocs.yml). Its canonical URL is:

`https://SneppX.github.io/sneppx-alg/`

The source of truth is the `docs/` directory on the repository's `main`
branch. Do not edit generated site output as a substitute for source changes.

## Current automation

The repository has independent CI and documentation workflows:

- `.github/workflows/ci.yml`: CPU-safe Python tests and a native build/test job.
- `.github/workflows/lint-docs.yml`: source parsing, README integrity, SEO,
  navigation, and selected documentation checks.
- `.github/workflows/docs-build.yml`: validation-branch/PR build that generates
  Doxygen and Git-browser data, validates tutorial notebooks, and runs
  `mkdocs build --strict` without publishing anything.
- `.github/workflows/docs-pages.yml`: full strict build and GitHub Pages publish.

A successful YAML lint is not a successful site build. Verify the strict build,
all applicable CI workflows for the exact source commit, and the published URL
separately.

The Pages workflow runs on every `main` push so changes to public native headers,
`main`, and version tags cannot silently leave Doxygen or the source browser
stale. The browser indexes `main` and tags only; generated `gh-pages` output and
short-lived CI branches are excluded. A normal `main` push publishes the `dev` documentation preview; it does
not promote the source package version to `latest`. A published, non-prerelease
GitHub Release builds its matching versioned docs. The `latest` alias is aligned
to the latest stable version actually published on PyPI, and only when that
version's documentation directory exists. A manual workflow dispatch also builds
the `dev` preview; it cannot promote an unreleased source version to `latest`.

## Build prerequisites

Use the documentation extra and install the RSS plugin configured in
`mkdocs.yml`:

```powershell
python -m pip install -e ".[docs]"
python -m pip check
```

The Material social-card feature may require platform image libraries. If a
build fails in the social plugin, follow the upstream Material for MkDocs
installation guidance for the host operating system.

## Validate locally

From the repository root:

```powershell
python scripts/validate_tutorial_notebooks.py
python scripts/build_git_browser_index.py --output docs/git-browser-data --branches main
python -c "import yaml; yaml.safe_load(open('mkdocs.yml', encoding='utf-8'))"
mkdocs build --strict
python scripts/check_docs_size.py --site-dir site
```

The YAML parse check is intentionally separate so configuration errors are
reported before the full site build. Strict mode catches navigation and
Markdown reference problems. A full build can still require generated
Doxygen output referenced by `docs/api/index.md`.

Before publishing, verify:

1. The MkDocs build exits successfully with `--strict`.
2. All new pages are included in `nav:` where appropriate.
3. Internal links resolve in the generated site.
4. No private paths, tokens, credentials, or local machine details appear.
5. Security and capability claims match implementation and test evidence.
6. The built site has been reviewed in a browser at desktop and mobile widths.

## Publish to GitHub Pages

Publishing requires repository write access and the correct Pages source
configuration. The GitHub Pages settings are not inferred from this document;
confirm them in **Settings → Pages** before deploying.

The deployment workflow publishes versioned documentation to the `gh-pages`
branch using `mike`. GitHub Pages must be configured to publish from that
branch at its root. The workflow uses these rules:

- A normal `main` push deploys the `dev` preview only.
- A published, non-prerelease GitHub Release deploys the tag-matched package
  version, after verifying the tag matches `pyproject.toml`.
- The `latest` alias is moved only to the latest stable version reported by
  PyPI, and only if that version already has a built documentation directory.
- Manual workflow dispatch deploys `dev`; it does not promote `latest`.
- Root `sitemap.xml` and deterministic `sitemap.xml.gz` are copied/generated
  from the stable `latest` target. Root `llms.txt` and repository-browser assets
  are refreshed from the just-built documentation version.

Do not manually promote `latest` from the source `pyproject.toml` version:
the source version can be ahead of the latest published package. Do not use
`mkdocs gh-deploy --force` for this versioned site; it can replace version
history managed by `mike`. Confirm the resulting Pages deployment in
**Actions → Deployments** (or the Pages environment) and open the canonical
URL after GitHub reports deployment success.

## Generated output budgets

The build enforces explicit size limits so generated references cannot silently
bloat the Pages deployment:

- Doxygen HTML: **60 MiB maximum**. The reference covers public headers; source
  browsing and per-function call graphs are disabled.
- Git-browser data: **12 MiB maximum**. It indexes `main` and version tags, not
  generated Pages output or temporary CI branches.
- Complete MkDocs site: **120 MiB maximum**.

The browser uses NUL-safe Git search parsing and bounded search results. These
limits are checked by the documentation size-budget script in both validation
and publishing workflows.

## Versioned documentation

The `mike` plugin is configured for optional versioned documentation. Version
publishing is a separate release operation; do not change the default version
until that version has been built and checked.

## External mirrors

A Vercel mirror has been referenced in older project notes, but this repository
does not contain its deployment configuration. Treat mirror ownership,
project settings, and current availability as unverified until checked in the
separate hosting project. GitHub Pages remains the canonical URL configured
by `site_url`.

## Operational policy

- Keep source documentation in `docs/`.
- Keep site configuration in `mkdocs.yml`.
- Do not commit generated `site/` output to `main`.
- Do not claim a deployment succeeded based only on a successful local build.
- Preserve the existing CI workflows; the old statement that all workflow files
  are forbidden is obsolete and contradicted by the repository itself.
