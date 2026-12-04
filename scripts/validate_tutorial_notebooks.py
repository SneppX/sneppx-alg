#!/usr/bin/env python3
"""Validate tutorial notebook JSON and links from the tutorial index."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


NOTEBOOK_LINK = re.compile(r"\[[^\]]+\]\((notebooks/[^)]+\.ipynb)\)")


def validate_tutorial_notebooks(root: Path) -> tuple[int, int]:
    index_path = root / "index.md"
    if not index_path.is_file():
        raise ValueError(f"Tutorial index does not exist: {index_path}")

    links = set(NOTEBOOK_LINK.findall(index_path.read_text(encoding="utf-8")))
    if not links:
        raise ValueError("No local tutorial notebook links were found")

    for link in links:
        relative = Path(link)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Unsafe notebook link in tutorial index: {link}")
        if not (root / relative).is_file():
            raise ValueError(f"Missing tutorial notebook: {root / relative}")

    notebook_paths = sorted((root / "notebooks").glob("*.ipynb"))
    if not notebook_paths:
        raise ValueError(f"No tutorial notebooks found under {root / 'notebooks'}")

    linked_names = {Path(link).name for link in links}
    notebook_names = {path.name for path in notebook_paths}
    if linked_names != notebook_names:
        missing = sorted(notebook_names - linked_names)
        unknown = sorted(linked_names - notebook_names)
        raise ValueError(
            f"Tutorial index/notebook mismatch; unlinked={missing}, missing={unknown}"
        )

    for path in notebook_paths:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        if notebook.get("nbformat") != 4 or not isinstance(notebook.get("cells"), list):
            raise ValueError(f"Invalid Jupyter notebook structure: {path}")
        for cell in notebook["cells"]:
            if cell.get("cell_type") not in {"markdown", "code", "raw"}:
                raise ValueError(f"Invalid cell type in {path}")
            if not isinstance(cell.get("source"), (str, list)):
                raise ValueError(f"Invalid cell source in {path}")

    return len(notebook_paths), len(links)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("docs/tutorials"))
    args = parser.parse_args()
    notebook_count, link_count = validate_tutorial_notebooks(args.root)
    print(f"Validated {notebook_count} tutorial notebooks and {link_count} index links.")


if __name__ == "__main__":
    main()
