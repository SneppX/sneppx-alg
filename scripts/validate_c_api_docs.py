#!/usr/bin/env python3
"""Validate that curated C API docs reference real public native headers."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC_PATHS = (Path("docs/api/c.md"), Path("docs/api/index.md"))
HEADER_REFERENCE = re.compile(
    r"(?<![A-Za-z0-9_])((?:include/)?neural_core/"
    r"(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.h)"
)


def validate_document_text(text: str, root: Path, source: str) -> list[str]:
    errors: list[str] = []
    matches = list(HEADER_REFERENCE.finditer(text))
    if not matches:
        return [f"{source}: no native header references found"]

    include_root = (root / "include").resolve()
    for match in matches:
        reference = match.group(1)
        relative = (
            Path(reference)
            if reference.startswith("include/")
            else Path("include") / reference
        )
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(include_root)
        except ValueError:
            errors.append(f"{source}: header reference escapes include/: {reference}")
            continue
        if not candidate.is_file():
            errors.append(f"{source}: referenced header does not exist: {reference}")
    return errors


def validate_repository(root: Path = ROOT) -> list[str]:
    errors: list[str] = []
    for relative in DOC_PATHS:
        path = root / relative
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            errors.append(f"{relative}: cannot read document: {exc}")
            continue
        errors.extend(validate_document_text(content, root, str(relative)))

    doxyfile = root / "Doxyfile"
    try:
        doxy_config = doxyfile.read_text(encoding="utf-8")
    except OSError as exc:
        errors.append(f"Doxyfile: cannot read configuration: {exc}")
    else:
        if not re.search(r"^INPUT\s*=.*include/neural_core", doxy_config, re.MULTILINE):
            errors.append("Doxyfile: INPUT does not include include/neural_core")

    return errors


def main() -> int:
    errors = validate_repository()
    if errors:
        print("C API documentation validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print("C API documentation passed: all referenced native headers exist.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
