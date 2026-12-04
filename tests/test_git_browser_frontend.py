"""Static integration checks for repository browser and GitHub workflows."""

import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
BROWSER = (ROOT / "docs/javascripts/git-browser.js").read_text(encoding="utf-8")
PAGE = (ROOT / "docs/code-browser/index.md").read_text(encoding="utf-8")
MKDOCS = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
DEPLOY = (ROOT / ".github/workflows/docs-pages.yml").read_text(encoding="utf-8")
DOCS_BUILD = (ROOT / ".github/workflows/docs-build.yml").read_text(encoding="utf-8")
CLEANUP = (ROOT / ".github/workflows/cleanup-stale-branches.yml").read_text(encoding="utf-8")
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
THEME = MKDOCS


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
    assert (
        'cp "$DEPLOYED_DOCS_VERSION/javascripts/git-browser-highlighter.js" javascripts/git-browser-highlighter.js'
        in DEPLOY
    )
    assert 'cp "$DEPLOYED_DOCS_VERSION/javascripts/git-browser.js" javascripts/git-browser.js' in DEPLOY
    assert '<link rel="stylesheet" href="/sneppx-alg/stylesheets/git-browser.css">' in DEPLOY
    assert '<script src="/sneppx-alg/javascripts/git-browser-highlighter.js" defer></script>' in DEPLOY
    assert '<script src="/sneppx-alg/javascripts/git-browser.js" defer></script>' in DEPLOY


def test_theme_keeps_dark_default_and_supports_light_mode():
    assert THEME.index("scheme: slate") < THEME.index("scheme: default")
    assert "Switch to light mode" in THEME
    assert "Switch to dark mode" in THEME
    assert "prefers-color-scheme: light" not in THEME


def test_pages_workflow_stages_root_browser_assets():
    assert (
        "git add robots.txt sitemap.xml 404.html javascripts/git-browser-highlighter.js "
        "javascripts/git-browser.js stylesheets/git-browser.css git-browser-data index.html llms.txt"
    ) in DEPLOY


def test_root_fallback_uses_root_browser_assets_not_versioned_paths():
    assert "/sneppx-alg/javascripts/git-browser-highlighter.js" in DEPLOY
    assert "/sneppx-alg/javascripts/git-browser.js" in DEPLOY
    assert "/sneppx-alg/latest/javascripts/git-browser-highlighter.js" not in DEPLOY


def test_pages_workflow_does_not_promote_unreleased_source_to_latest():
    assert "mike deploy --push dev" in DEPLOY
    assert 'mike deploy --push "$VERSION"' in DEPLOY
    assert 'mike alias --push --update-aliases "$LATEST_PYPI_VERSION" latest' in DEPLOY
    assert 'if [ "$EVENT_NAME" = "release" ]; then' in DEPLOY
    assert "No published documentation exists for PyPI" in DEPLOY


def test_pages_workflow_requires_release_tag_to_match_project_version():
    assert "RELEASE_TAG" in DEPLOY
    assert 'if [ "$RELEASE_TAG" != "v$VERSION" ] && [ "$RELEASE_TAG" != "$VERSION" ]; then' in DEPLOY


def test_pages_workflow_updates_root_metadata_from_correct_versions():
    assert 'cp "$LATEST_DOCS_VERSION/sitemap.xml" sitemap.xml' in DEPLOY
    assert 'cp "$DEPLOYED_DOCS_VERSION/llms.txt" llms.txt' in DEPLOY
    assert 'cp -R "$DEPLOYED_DOCS_VERSION/git-browser-data" git-browser-data' in DEPLOY


def test_docs_build_workflow_validates_without_publishing():
    assert "permissions:\n  contents: read" in DOCS_BUILD
    assert "mkdocs build --strict" in DOCS_BUILD
    assert "mike deploy" not in DOCS_BUILD
    assert "git push" not in DOCS_BUILD


def test_docs_build_installs_pytest_before_running_navigation_tests():
    assert 'python -m pip install "pytest>=7.0"' in DOCS_BUILD
    assert "python -m pytest tests/test_validate_mkdocs_nav.py" in DOCS_BUILD


def test_docs_dependencies_pin_compatible_mkdocstrings_versions():
    assert '"mkdocstrings[python]==1.0.7"' in PYPROJECT
    assert '"mkdocs-autorefs==1.4.4"' in PYPROJECT


def test_cleanup_rechecks_the_branch_tip_before_deletion():
    assert 'git rev-parse --verify "$remote_ref^{commit}"' in CLEANUP
    assert 'if [ "$branch_tip" != "$sha" ]; then' in CLEANUP
    assert 'git merge-base --is-ancestor "$branch_tip" "$main_ref"' in CLEANUP


def test_cleanup_handles_branches_disappearing_during_scan():
    assert "couldn.t find remote ref" in CLEANUP
    assert "HTTP 404" in CLEANUP
    assert "it was already deleted" in CLEANUP
