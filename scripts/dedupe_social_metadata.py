from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_META_TAG = re.compile(r"<meta\b[^>]*>", re.IGNORECASE)
_ATTRIBUTE = re.compile(r"""([^\s=/>]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")


def _social_key(tag: str) -> Optional[str]:
    attributes: Dict[str, str] = {}
    for match in _ATTRIBUTE.finditer(tag):
        value = next((part for part in match.groups()[1:] if part is not None), "")
        attributes[match.group(1).lower()] = value
    key = (attributes.get("property") or attributes.get("name") or "").strip().lower()
    return key if key.startswith(("og:", "twitter:")) else None


def deduplicate_social_metadata(html: str) -> Tuple[str, int]:
    """Keep the last declaration for each Open Graph or Twitter metadata key."""
    tags = list(_META_TAG.finditer(html))
    last: Dict[str, int] = {}
    for index, match in enumerate(tags):
        key = _social_key(match.group(0))
        if key:
            last[key] = index

    chunks: List[str] = []
    cursor = 0
    removed = 0
    for index, match in enumerate(tags):
        chunks.append(html[cursor : match.start()])
        key = _social_key(match.group(0))
        if key and last[key] != index:
            removed += 1
        else:
            chunks.append(match.group(0))
        cursor = match.end()
    chunks.append(html[cursor:])
    return "".join(chunks), removed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Remove duplicate Open Graph and Twitter metadata from generated HTML."
    )
    parser.add_argument(
        "root",
        type=Path,
        help="Generated documentation version directory.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if duplicate metadata remains; do not modify files.",
    )
    args = parser.parse_args()

    if not args.root.is_dir():
        parser.error(f"not a directory: {args.root}")
    files = sorted(args.root.rglob("*.html"))
    if not files:
        parser.error(f"no HTML files found under: {args.root}")

    changed_files = 0
    removed_total = 0
    duplicates: List[Path] = []
    for path in files:
        with path.open("r", encoding="utf-8", newline="") as stream:
            original = stream.read()
        cleaned, removed = deduplicate_social_metadata(original)
        if not removed:
            continue
        if args.check:
            duplicates.append(path)
            continue
        with path.open("w", encoding="utf-8", newline="") as stream:
            stream.write(cleaned)
        changed_files += 1
        removed_total += removed

    if duplicates:
        for path in duplicates:
            print(f"duplicate social metadata: {path}")
        return 1

    mode = "checked" if args.check else "updated"
    print(
        f"{mode} {len(files)} HTML files; "
        f"changed {changed_files}; removed {removed_total} duplicate tags"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
