#!/usr/bin/env python3
"""Enforce size budgets for generated documentation assets."""

from __future__ import annotations

import argparse
from pathlib import Path

MIB = 1024 * 1024
DOXYGEN_LIMIT = 60 * MIB
GIT_BROWSER_LIMIT = 12 * MIB
SITE_LIMIT = 120 * MIB


def directory_size(path: Path) -> int:
    if not path.is_dir():
        raise FileNotFoundError(f"Expected generated directory: {path}")
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def check_budget(path: Path, label: str, limit_bytes: int) -> int:
    size = directory_size(path)
    if size > limit_bytes:
        raise ValueError(
            f"{label} is {size / MIB:.1f} MiB; budget is {limit_bytes / MIB:.1f} MiB"
        )
    return size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site-dir", type=Path, default=Path("site"))
    args = parser.parse_args()

    budgets = (
        ("Doxygen HTML", Path("docs/api/doxygen/html"), DOXYGEN_LIMIT),
        ("Git-browser data", Path("docs/git-browser-data"), GIT_BROWSER_LIMIT),
        ("Built site", args.site_dir, SITE_LIMIT),
    )
    for label, path, limit in budgets:
        size = check_budget(path, label, limit)
        print(f"{label}: {size / MIB:.1f} MiB / {limit / MIB:.1f} MiB")


if __name__ == "__main__":
    main()
