from __future__ import annotations

import argparse
import re
from html import unescape
from pathlib import Path
from typing import Dict, List
from urllib.parse import unquote, urlsplit

SITE_URL = "https://sneppx.github.io/sneppx-alg/"
_META_TAG = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_LINK_TAG = re.compile(r"<link\b[^>]*>", re.IGNORECASE)
_TITLE_TAG = re.compile(r"<title\b[^>]*>(.*?)</title\s*>", re.IGNORECASE | re.DOTALL)
_ATTRIBUTE = re.compile(r"""([^\s=/>]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
_REQUIRED_SOCIAL_KEYS = (
    "og:title",
    "og:description",
    "og:url",
    "og:image",
    "twitter:card",
    "twitter:title",
    "twitter:description",
    "twitter:image",
)


def _attributes(tag: str) -> Dict[str, str]:
    attributes: Dict[str, str] = {}
    for match in _ATTRIBUTE.finditer(tag):
        value = next((part for part in match.groups()[1:] if part is not None), "")
        attributes[match.group(1).lower()] = unescape(value)
    return attributes


def _meta_values(html: str, key: str) -> List[str]:
    values = []
    for match in _META_TAG.finditer(html):
        attributes = _attributes(match.group(0))
        actual_key = (
            attributes.get("property") or attributes.get("name") or ""
        ).lower()
        if actual_key == key:
            values.append(attributes.get("content", "").strip())
    return values


def _canonical_values(html: str) -> List[str]:
    values = []
    for match in _LINK_TAG.finditer(html):
        attributes = _attributes(match.group(0))
        rel = attributes.get("rel", "").lower().split()
        if "canonical" in rel:
            values.append(attributes.get("href", "").strip())
    return values


def validate_page_seo(
    html: str,
    page_label: str,
    expected_prefix: str,
    image_root: Path,
) -> List[str]:
    """Validate canonical, description, and social metadata for one generated page."""
    if Path(page_label).name.lower() == "404.html":
        return []

    social_present = any(
        _meta_values(html, key)
        for key in ("og:title", "og:description", "og:url", "og:image", "twitter:card")
    )
    if not social_present:
        return []

    errors: List[str] = []
    values: Dict[str, str] = {}
    for key in _REQUIRED_SOCIAL_KEYS:
        matches = _meta_values(html, key)
        if len(matches) != 1:
            errors.append(f"{page_label}: expected one {key} tag, found {len(matches)}")
        elif not matches[0]:
            errors.append(f"{page_label}: {key} content is empty")
        else:
            values[key] = matches[0]

    descriptions = _meta_values(html, "description")
    if len(descriptions) != 1 or not descriptions[0]:
        errors.append(
            f"{page_label}: expected one non-empty meta description, "
            f"found {len(descriptions)}"
        )

    titles = [unescape(value).strip() for value in _TITLE_TAG.findall(html)]
    if len(titles) != 1 or not titles[0]:
        errors.append(
            f"{page_label}: expected one non-empty title element, found {len(titles)}"
        )

    canonical = _canonical_values(html)
    if len(canonical) != 1 or not canonical[0]:
        errors.append(
            f"{page_label}: expected one canonical link, found {len(canonical)}"
        )

    if len(canonical) == 1 and "og:url" in values:
        if canonical[0] != values["og:url"]:
            errors.append(f"{page_label}: canonical URL and og:url do not match")
        if not canonical[0].startswith(expected_prefix):
            errors.append(f"{page_label}: canonical URL is outside {expected_prefix}")

    if "og:title" in values and "twitter:title" in values:
        if values["og:title"] != values["twitter:title"]:
            errors.append(f"{page_label}: Open Graph and Twitter titles do not match")
    if "og:description" in values and "twitter:description" in values:
        if values["og:description"] != values["twitter:description"]:
            errors.append(
                f"{page_label}: Open Graph and Twitter descriptions do not match"
            )
    if "og:image" in values and "twitter:image" in values:
        if values["og:image"] != values["twitter:image"]:
            errors.append(f"{page_label}: Open Graph and Twitter images do not match")

    image_url = values.get("og:image")
    if image_url:
        parsed = urlsplit(image_url)
        if parsed.scheme != "https" or parsed.netloc != "sneppx.github.io":
            errors.append(
                f"{page_label}: social image must use the official HTTPS host"
            )
        else:
            expected_path = urlsplit(expected_prefix).path
            if not parsed.path.startswith(expected_path):
                errors.append(
                    f"{page_label}: social image URL is outside {expected_prefix}"
                )
            else:
                relative_path = unquote(parsed.path[len(expected_path) :])
                candidate = image_root / relative_path
                if (
                    not relative_path
                    or ".." in Path(relative_path).parts
                    or not candidate.is_file()
                ):
                    errors.append(
                        f"{page_label}: social image file does not exist: "
                        f"{relative_path}"
                    )

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate canonical URLs, descriptions, and social image metadata."
    )
    parser.add_argument(
        "stable_dir",
        type=Path,
        help="Latest stable documentation version directory.",
    )
    parser.add_argument("--root-page", type=Path, default=Path("index.html"))
    parser.add_argument("--root-alias", type=Path, default=Path("latest"))
    args = parser.parse_args()

    if not args.stable_dir.is_dir():
        parser.error(
            f"stable documentation directory does not exist: {args.stable_dir}"
        )
    if not args.root_page.is_file():
        parser.error(f"root documentation page does not exist: {args.root_page}")
    if not args.root_alias.is_dir():
        parser.error(f"stable documentation alias does not exist: {args.root_alias}")

    errors: List[str] = []
    validated_pages = 0
    stable_prefix = f"{SITE_URL}{args.stable_dir.name}/"
    for path in sorted(args.stable_dir.rglob("*.html")):
        with path.open("r", encoding="utf-8", newline="") as stream:
            html = stream.read()
        page_errors = validate_page_seo(
            html,
            path.as_posix(),
            stable_prefix,
            args.stable_dir,
        )
        if any(
            _meta_values(html, key) for key in ("og:title", "og:description", "og:url")
        ):
            validated_pages += 1
        errors.extend(page_errors)

    with args.root_page.open("r", encoding="utf-8", newline="") as stream:
        root_html = stream.read()
    root_prefix = f"{SITE_URL}{args.root_alias.name}/"
    root_errors = validate_page_seo(
        root_html,
        args.root_page.as_posix(),
        root_prefix,
        args.root_alias,
    )
    if root_errors:
        errors.extend(root_errors)
    else:
        validated_pages += 1

    if errors:
        for error in errors:
            print(error)
        return 1
    if validated_pages == 0:
        print("No documentation pages with social metadata were validated.")
        return 1

    print(
        f"Validated canonical URLs, descriptions, and social images "
        f"for {validated_pages} documentation pages."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
