"""Regression tests for safe, release-aware documentation publishing."""

from pathlib import Path

WORKFLOW = (
    Path(__file__).parents[1] / ".github" / "workflows" / "docs-pages.yml"
).read_text(encoding="utf-8")


def test_latest_alias_tracks_published_pypi_version_not_source_version():
    assert "https://pypi.org/pypi/sneppx-alg/json" in WORKFLOW
    assert 'mike alias --push --update-aliases "$LATEST_PYPI_VERSION" latest' in WORKFLOW
    assert "mike deploy --push dev" in WORKFLOW
    assert 'mike deploy --push --update-aliases "$VERSION" latest' not in WORKFLOW


def test_stable_release_requires_published_non_prerelease_and_matching_tag():
    assert "types: [published]" in WORKFLOW
    assert "github.event.release.prerelease == false" in WORKFLOW
    assert 'if [ "$RELEASE_TAG" != "v$VERSION" ] && [ "$RELEASE_TAG" != "$VERSION" ]; then' in WORKFLOW


def test_root_sitemap_is_stable_and_compressed():
    assert 'cp "$LATEST_DOCS_VERSION/sitemap.xml" sitemap.xml' in WORKFLOW
    assert "gzip -n -c sitemap.xml > sitemap.xml.gz" in WORKFLOW
    assert "gzip -t sitemap.xml.gz" in WORKFLOW
    assert "sitemap.xml.gz" in WORKFLOW


def test_root_404_uses_the_live_stable_highlighter():
    assert "/sneppx-alg/latest/javascripts/git-browser-highlighter.js" in WORKFLOW
    assert 'cp "$RUNNER_TEMP/git-browser-highlighter.js" javascripts/git-browser-highlighter.js' in WORKFLOW
