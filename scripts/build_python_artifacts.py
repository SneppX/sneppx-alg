#!/usr/bin/env python3
"""Build Python distributions with the repository's single canonical LICENSE."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IGNORED = shutil.ignore_patterns(
    ".git",
    ".pytest_cache",
    "__pycache__",
    "*.egg-info",
    "build",
    "dist",
    ".venv",
    "venv",
    ".mypy_cache",
    ".ruff_cache",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "project", help="Project root relative to the repository, or '.'"
    )
    parser.add_argument("output", type=Path, help="Output directory")
    args = parser.parse_args()

    project = (ROOT / args.project).resolve()
    output = args.output.resolve()
    if ROOT not in project.parents and project != ROOT:
        parser.error("project must be inside the repository")
    canonical_license = ROOT / "LICENSE"
    if not canonical_license.is_file():
        parser.error("canonical repository LICENSE is missing")

    output.mkdir(parents=True, exist_ok=True)
    if project == ROOT:
        build_root = project
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--sdist",
                "--wheel",
                "--outdir",
                str(output),
                str(build_root),
            ],
            cwd=ROOT,
            check=False,
        ).returncode

    with tempfile.TemporaryDirectory(prefix="sneppx-package-") as temporary:
        build_root = Path(temporary) / project.name
        shutil.copytree(project, build_root, ignore=IGNORED)
        shutil.copy2(canonical_license, build_root / "LICENSE")
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "build",
                "--sdist",
                "--wheel",
                "--outdir",
                str(output),
                str(build_root),
            ],
            cwd=ROOT,
            check=False,
        ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
