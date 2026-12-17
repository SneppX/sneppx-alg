"""Static integration checks for repository browser and GitHub workflows."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
BROWSER = (ROOT / "docs/javascripts/git-browser.js").read_text(encoding="utf-8")
PAGE = (ROOT / "docs/code-browser/index.md").read_text(encoding="utf-8")
MKDOCS = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
DEPLOY = (ROOT / ".github/workflows/docs-pages.yml").read_text(encoding="utf-8")
DOCS_BUILD = (ROOT / ".github/workflows/docs-build.yml").read_text(encoding="utf-8")
CLEANUP = (ROOT / ".github/workflows/cleanup-stale-branches.yml").read_text(
    encoding="utf-8"
)
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
BINDINGS_PYPROJECT = (ROOT / "bindings/python/pyproject.toml").read_text(
    encoding="utf-8"
)
OPTIM = (ROOT / "bindings/python/SneppX_ALG/interface_bindings/optim.py").read_text(
    encoding="utf-8"
)
AUTODOC = (ROOT / "docs/api/autodoc.md").read_text(encoding="utf-8")
THEME = MKDOCS


def assert_contains(source: str, *fragments: str) -> None:
    for fragment in fragments:
        assert fragment in source


def test_source_views_share_language_aware_highlighter():
    assert "window.SneppXGitHighlighter.language(path)" in BROWSER
    assert re.search(r'highlightedLine\(\s*line\s*\|\|\s*" "\s*,\s*lang\s*\)', BROWSER)
    assert re.search(
        r'source\.replace\(/\\r\\n/g\s*,\s*"\\n"\)\.split\("\\n"\)', BROWSER
    )


def test_highlighter_and_browser_are_registered_in_load_order():
    assert MKDOCS.index("javascripts/git-browser-highlighter.js") < MKDOCS.index(
        "javascripts/git-browser.js"
    )
    assert "git-browser-highlighter.js" not in PAGE


def test_root_404_deployment_includes_both_browser_assets():
    assert_contains(
        DEPLOY,
        'cp "$DEPLOYED_DOCS_VERSION/javascripts/git-browser-highlighter.js" '
        "javascripts/git-browser-highlighter.js",
        'cp "$DEPLOYED_DOCS_VERSION/javascripts/git-browser.js" '
        "javascripts/git-browser.js",
        '<link rel="stylesheet" href="/sneppx-alg/stylesheets/git-browser.css">',
        '<script src="/sneppx-alg/javascripts/git-browser-highlighter.js" '
        "defer></script>",
        '<script src="/sneppx-alg/javascripts/git-browser.js" defer></script>',
    )


def test_theme_keeps_dark_default_and_supports_light_mode():
    assert THEME.index("scheme: slate") < THEME.index("scheme: default")
    assert "Switch to light mode" in THEME
    assert "Switch to dark mode" in THEME
    assert "prefers-color-scheme: light" not in THEME


def test_pages_workflow_stages_root_browser_assets():
    assert_contains(
        DEPLOY,
        "git add robots.txt sitemap.xml 404.html "
        "javascripts/git-browser-highlighter.js "
        "javascripts/git-browser.js stylesheets/git-browser.css "
        "git-browser-data index.html llms.txt",
    )


def test_pages_workflow_stages_latest_stable_version_html():
    assert_contains(DEPLOY, 'git add "$LATEST_DOCS_VERSION"')


def test_root_fallback_uses_root_browser_assets_not_versioned_paths():
    assert_contains(
        DEPLOY,
        "/sneppx-alg/javascripts/git-browser-highlighter.js",
        "/sneppx-alg/javascripts/git-browser.js",
    )
    assert "/sneppx-alg/latest/javascripts/git-browser-highlighter.js" not in DEPLOY


def test_pages_workflow_does_not_promote_unreleased_source_to_latest():
    assert_contains(
        DEPLOY,
        'mike deploy --message "$commit_subject" --push dev',
        'mike deploy --message "$commit_subject" --push "$VERSION"',
        'git branch --force gh-pages refs/remotes/origin/gh-pages',
        'current_latest="$(git show gh-pages:latest 2>/dev/null || true)"',
        'mike alias --message "$commit_subject" --update-aliases "$LATEST_PYPI_VERSION" latest',
        'if [ "$EVENT_NAME" = "release" ]; then',
        "No published documentation exists for PyPI",
    )


def test_pages_workflow_batches_alias_update_with_dev_deployment():
    assert_contains(
        DEPLOY,
        'git branch --force gh-pages refs/remotes/origin/gh-pages',
        'current_latest="$(git show gh-pages:latest 2>/dev/null || true)"',
        'mike alias --message "$commit_subject" --update-aliases "$LATEST_PYPI_VERSION" latest',
    )
    assert (
        'mike alias --message "$commit_subject" --push --update-aliases '
        '"$LATEST_PYPI_VERSION" latest'
    ) not in DEPLOY


def test_pages_workflow_requires_release_tag_to_match_project_version():
    assert "RELEASE_TAG" in DEPLOY
    assert (
        'if [ "$RELEASE_TAG" != "v$VERSION" ] && [ "$RELEASE_TAG" != "$VERSION" ]; then'
        in DEPLOY
    )


def test_pages_workflow_only_deploys_from_main_or_stable_release():
    assert_contains(
        DEPLOY,
        "github.event.release.prerelease == false",
        "github.ref == 'refs/heads/main'",
    )


def test_pages_workflow_updates_root_metadata_from_correct_versions():
    assert_contains(
        DEPLOY,
        'python - "$LATEST_DOCS_VERSION/sitemap.xml" sitemap.xml',
        'cp "$DEPLOYED_DOCS_VERSION/llms.txt" llms.txt',
        'cp -R "$DEPLOYED_DOCS_VERSION/git-browser-data" git-browser-data',
    )


def test_pages_workflow_reads_mike_latest_symlink_and_filters_404_sitemap_entries():
    assert_contains(
        DEPLOY,
        'LATEST_DOCS_VERSION="$(readlink latest)"',
        'python - "$LATEST_DOCS_VERSION/sitemap.xml" sitemap.xml',
        "if grep -q '/404/' sitemap.xml; then",
    )
    assert 'LATEST_DOCS_VERSION="$(cat latest)"' not in DEPLOY


def test_docs_build_workflow_validates_without_publishing():
    assert "permissions:\n  contents: read" in DOCS_BUILD
    assert "mkdocs build --strict" in DOCS_BUILD
    assert "mike deploy" not in DOCS_BUILD
    assert "git push" not in DOCS_BUILD


def test_docs_build_installs_pytest_before_running_navigation_tests():
    assert 'python -m pip install "pytest>=7.0"' in DOCS_BUILD
    assert "python -m pytest tests/test_validate_mkdocs_nav.py" in DOCS_BUILD


def test_docs_dependencies_pin_compatible_mkdocstrings_versions():
    for project in (PYPROJECT, BINDINGS_PYPROJECT):
        assert_contains(
            project,
            '"mkdocstrings[python]==1.0.7"',
            '"mkdocs-autorefs==1.4.4"',
        )


def test_cleanup_rechecks_the_branch_tip_before_deletion():
    assert_contains(
        CLEANUP,
        'git rev-parse --verify "$remote_ref^{commit}"',
        'if [ "$branch_tip" != "$sha" ]; then',
        'git merge-base --is-ancestor "$branch_tip" "$main_ref"',
    )


def test_cleanup_handles_branches_disappearing_during_scan():
    assert_contains(
        CLEANUP,
        "couldn.t find remote ref",
        "HTTP 404",
        "it was already deleted",
    )


def test_docs_api_reference_links_to_repository_configuration():
    assert "https://github.com/SneppX/sneppx-alg/blob/main/mkdocs.yml" in AUTODOC
    assert "../../mkdocs.yml" not in AUTODOC


def test_adamw_parameter_has_a_type_annotation():
    assert_contains(OPTIM, "ParameterInput =", "params: ParameterInput")


def test_pages_workflow_validates_root_and_stable_seo_metadata():
    assert_contains(
        DEPLOY,
        'python "$RUNNER_TEMP/validate_docs_seo.py" "$LATEST_DOCS_VERSION" '
        "--root-page index.html --root-alias latest",
    )
