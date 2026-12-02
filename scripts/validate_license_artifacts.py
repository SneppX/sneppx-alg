#!/usr/bin/env python3
"""Verify distribution notices and safe, positive-only source manifests."""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

LICENSE_NAMES = ("LICENSE", "COPYING")
FORBIDDEN_MANIFEST_DIRECTIVES = {
    "exclude",
    "global-exclude",
    "recursive-exclude",
    "prune",
}
FORBIDDEN_SDIST_PARTS = {
    ".git",
    ".pytest_cache",
    "__pycache__",
    "build",
    "build_bench",
    "build_check",
    "build_py",
    "build_test",
    "target",
}


def validate_manifest_policy() -> list[str]:
    errors = []
    manifests = sorted(Path(".").rglob("MANIFEST.in"))
    if not manifests:
        return ["No MANIFEST.in found to validate."]

    for manifest in manifests:
        for line_number, line in enumerate(
            manifest.read_text(encoding="utf-8").splitlines(), start=1
        ):
            directive_line = line.partition("#")[0].strip()
            if not directive_line:
                continue
            directive = directive_line.split(maxsplit=1)[0].lower()
            if directive in FORBIDDEN_MANIFEST_DIRECTIVES:
                errors.append(
                    f"{manifest}:{line_number}: {directive} is forbidden; "
                    "use positive inclusion rules and keep generated files "
                    "outside the source tree."
                )
    return errors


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
        members = archive.getmembers()
        names = [member.name for member in members if member.isfile()]

    for member in members:
        forbidden = sorted(
            set(PurePosixPath(member.name).parts) & FORBIDDEN_SDIST_PARTS
        )
        if forbidden:
            errors.append(
                f"{path.name}: contains generated or VCS path {member.name!r} "
                f"(matched {', '.join(forbidden)})"
            )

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

    errors = validate_manifest_policy()
    for wheel in wheels:
        errors.extend(validate_wheel(wheel))
    for sdist in sdists:
        errors.extend(validate_sdist(sdist))

    if errors:
        print("Distribution and manifest validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(
        f"Verified LICENSE and COPYING in {len(wheels)} wheel(s) "
        f"and {len(sdists)} sdist(s); manifests use positive inclusion rules "
        "and sdists contain no generated build/VCS directories."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
