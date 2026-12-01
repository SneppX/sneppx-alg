#!/usr/bin/env python3
"""Verify that LICENSE and COPYING are present in every wheel and sdist."""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

LICENSE_NAMES = ("LICENSE", "COPYING")


def validate_wheel(path: Path) -> list[str]:
    errors = []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
    for license_name in LICENSE_NAMES:
        suffix = f".dist-info/licenses/{license_name}"
        if not any(name.endswith(suffix) for name in names):
            errors.append(f"{path.name}: missing {suffix}")
    return errors


def validate_sdist(path: Path) -> list[str]:
    errors = []
    with tarfile.open(path, "r:gz") as archive:
        names = [member.name for member in archive.getmembers() if member.isfile()]
    for license_name in LICENSE_NAMES:
        roots = [
            name
            for name in names
            if len(PurePosixPath(name).parts) == 2
            and PurePosixPath(name).name == license_name
        ]
        if len(roots) != 1:
            errors.append(
                f"{path.name}: expected one top-level {license_name}, "
                f"found {len(roots)}"
            )
    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {Path(sys.argv[0]).name} DIST_DIR", file=sys.stderr)
        return 2

    dist_dir = Path(sys.argv[1])
    wheels = sorted(dist_dir.glob("*.whl"))
    wheels.extend(sorted((dist_dir / "from-sdist").glob("*.whl")))
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    if not wheels or not sdists:
        print(
            "Expected at least one wheel and one source distribution.",
            file=sys.stderr,
        )
        return 1

    errors = []
    for wheel in wheels:
        errors.extend(validate_wheel(wheel))
    for sdist in sdists:
        errors.extend(validate_sdist(sdist))

    if errors:
        print("Distribution license-file validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(
        f"Verified LICENSE and COPYING in {len(wheels)} wheel(s) "
        f"and {len(sdists)} sdist(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
