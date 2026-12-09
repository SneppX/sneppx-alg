from pathlib import Path
import re

import yaml

from scripts.dedupe_social_metadata import deduplicate_social_metadata
from scripts.validate_docs_seo import validate_page_seo


ROOT = Path(__file__).resolve().parents[1]


def _nav_targets(value):
    if isinstance(value, dict):
        for child in value.values():
            yield from _nav_targets(child)
    elif isinstance(value, list):
        for child in value:
            yield from _nav_targets(child)
    elif isinstance(value, str):
        yield value


def test_site_description_is_search_snippet_length():
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    description = " ".join(config["site_description"].split())
    assert 80 <= len(description) <= 160


def test_site_uses_canonical_project_pages_url():
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert config["site_url"] == "https://sneppx.github.io/sneppx-alg/"


def test_properdocs_owns_social_metadata_without_duplicate_tags():
    override = (ROOT / "overrides/main.html").read_text(encoding="utf-8")
    assert not re.search(r'<meta\s+property=["\'](?:og:|twitter:)', override)
    assert '"@type": "SoftwareSourceCode"' in override
    assert '"@type": "WebSite"' in override
    assert '"@type": "TechArticle"' in override
    assert "page.canonical_url | tojson" in override


def test_crawling_metadata_points_to_root_sitemap_and_assistant_index():
    robots = (ROOT / "docs/robots.txt").read_text(encoding="utf-8")
    llms = (ROOT / "docs/llms.txt").read_text(encoding="utf-8")
    assert "https://sneppx.github.io/sneppx-alg/sitemap.xml" in robots
    assert "Python playground" in llms
    assert "Keyboard-first guide" in llms


def test_mkdocs_excludes_custom_404_and_warns_about_omitted_navigation_pages():
    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    assert "/404.md" in config["exclude_docs"].splitlines()
    assert config["validation"]["nav"]["omitted_files"] == "warn"
    targets = set(_nav_targets(config["nav"]))
    assert {"FORMATTING.md", "cookbook.md", "security/audits/2026-11-22.md"} <= targets
    assert "exclude_docs" not in config["theme"]


def test_social_metadata_deduper_keeps_last_declarations():
    html = (
        '<head><meta property="og:title" content="old">'
        '<meta name="twitter:title" content="old">'
        '<meta property="og:title" content="current">'
        '<meta property="twitter:title" content="current">'
        '<meta name="description" content="keep this">'
        "</head>"
    )
    cleaned, removed = deduplicate_social_metadata(html)

    assert removed == 2
    assert cleaned.count("og:title") == 1
    assert cleaned.count("twitter:title") == 1
    assert 'content="current"' in cleaned
    assert 'content="old"' not in cleaned
    assert 'name="description"' in cleaned


def test_social_metadata_deduper_is_idempotent():
    html = (
        '<head><meta property="og:title" content="one">'
        '<meta name="twitter:title" content="two"></head>'
    )
    cleaned, removed = deduplicate_social_metadata(html)
    second_pass, second_removed = deduplicate_social_metadata(cleaned)

    assert removed == 0
    assert second_removed == 0
    assert second_pass == cleaned


def _valid_seo_page(prefix):
    image = f"{prefix}assets/images/social/index.png"
    description = "Experimental native C/C++ machine-learning documentation."
    return (
        "<html><head>"
        "<title>SneppX-ALG</title>"
        f'<link rel="canonical" href="{prefix}">'
        f'<meta name="description" content="{description}">'
        '<meta property="og:title" content="SneppX-ALG">'
        f'<meta property="og:description" content="{description}">'
        f'<meta property="og:url" content="{prefix}">'
        f'<meta property="og:image" content="{image}">'
        '<meta name="twitter:card" content="summary_large_image">'
        '<meta name="twitter:title" content="SneppX-ALG">'
        f'<meta name="twitter:description" content="{description}">'
        f'<meta name="twitter:image" content="{image}">'
        "</head></html>"
    )


def test_docs_seo_validator_accepts_consistent_canonical_and_image(tmp_path):
    prefix = "https://sneppx.github.io/sneppx-alg/1.5.2/"
    image_root = tmp_path / "1.5.2"
    image = image_root / "assets/images/social/index.png"
    image.parent.mkdir(parents=True)
    image.touch()

    errors = validate_page_seo(
        _valid_seo_page(prefix),
        "1.5.2/index.html",
        prefix,
        image_root,
    )

    assert errors == []


def test_docs_seo_validator_rejects_canonical_mismatch(tmp_path):
    prefix = "https://sneppx.github.io/sneppx-alg/1.5.2/"
    image_root = tmp_path / "1.5.2"
    image = image_root / "assets/images/social/index.png"
    image.parent.mkdir(parents=True)
    image.touch()
    html = _valid_seo_page(prefix).replace(
        f'<meta property="og:url" content="{prefix}">',
        f'<meta property="og:url" content="{prefix}other/">',
    )

    errors = validate_page_seo(html, "1.5.2/index.html", prefix, image_root)

    assert any("canonical URL and og:url do not match" in error for error in errors)


def test_docs_seo_validator_skips_pages_without_social_metadata(tmp_path):
    html = "<html><head><title>Doxygen reference</title></head></html>"

    assert (
        validate_page_seo(
            html,
            "1.5.2/api/index.html",
            "https://sneppx.github.io/sneppx-alg/1.5.2/",
            tmp_path,
        )
        == []
    )


def test_docs_seo_validator_skips_404_document(tmp_path):
    html = (
        "<html><head>"
        '<meta property="og:image" content="https://example.com/404.png">'
        "</head></html>"
    )

    assert (
        validate_page_seo(
            html,
            "1.5.2/404.html",
            "https://sneppx.github.io/sneppx-alg/1.5.2/",
            tmp_path,
        )
        == []
    )
