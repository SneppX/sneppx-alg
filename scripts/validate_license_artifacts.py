#!/usr/bin/env python3
"""Verify the single canonical license in Python distribution artifacts."""

from __future__ import annotations

import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

LICENSE_NAME = "LICENSE"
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
            manifest.read_text(encoding="utf-8").splitlines(), 1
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


def validate_wheel(path: Path, expected_license: bytes) -> list[str]:
    errors = []
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        license_paths = [
            name for name in names if name.endswith(".dist-info/licenses/LICENSE")
        ]
        if len(license_paths) != 1:
            errors.append(
                f"{path.name}: expected exactly one .dist-info/licenses/LICENSE, "
                f"found {len(license_paths)}"
            )
        elif archive.read(license_paths[0]) != expected_license:
            errors.append(
                f"{path.name}: packaged LICENSE differs from the repository's "
                "canonical LICENSE"
            )
        forbidden = [
            name
            for name in names
            if name.endswith(
                (
                    ".dist-info/licenses/COPYING",
                    ".dist-info/licenses/LICENSE-APACHE",
                    ".dist-info/licenses/LICENSE-DOCS",
                )
            )
        ]
        if forbidden:
            errors.append(
                f"{path.name}: contains obsolete duplicate license files: {forbidden}"
            )
    return errors


def validate_sdist(path: Path, expected_license: bytes) -> list[str]:
    errors = []
    with tarfile.open(path, "r:gz") as archive:
        members = archive.getmembers()
        files = [member for member in members if member.isfile()]
    for member in members:
        forbidden = sorted(
            set(PurePosixPath(member.name).parts) & FORBIDDEN_SDIST_PARTS
        )
        if forbidden:
            errors.append(
                f"{path.name}: contains generated or VCS path {member.name!r} "
                f"(matched {', '.join(forbidden)})"
            )
    roots = [
        member
        for member in files
        if len(PurePosixPath(member.name).parts) == 2
        and PurePosixPath(member.name).name == LICENSE_NAME
    ]
    if len(roots) != 1:
        errors.append(
            f"{path.name}: expected exactly one top-level LICENSE, found {len(roots)}"
        )
    elif roots[0].size != len(expected_license):
        errors.append(
            f"{path.name}: top-level LICENSE size differs from canonical LICENSE"
        )
    else:
        with tarfile.open(path, "r:gz") as archive:
            stream = archive.extractfile(roots[0])
            if stream is None or stream.read() != expected_license:
                errors.append(
                    f"{path.name}: top-level LICENSE differs from canonical LICENSE"
                )
    obsolete = [
        member.name
        for member in files
        if PurePosixPath(member.name).name
        in {"COPYING", "LICENSE-APACHE", "LICENSE-DOCS", "LICENSES.md"}
    ]
    if obsolete:
        errors.append(
            f"{path.name}: contains obsolete duplicate license files: {obsolete}"
        )
    return errors


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {Path(sys.argv[0]).name} DIST_DIR", file=sys.stderr)
        return 2
    dist_dir = Path(sys.argv[1])
    wheels = sorted(dist_dir.glob("*.whl")) + sorted(
        (dist_dir / "from-sdist").glob("*.whl")
    )
    sdists = sorted(dist_dir.glob("*.tar.gz"))
    if not wheels or not sdists:
        print(
            "Expected at least one wheel and one source distribution.",
            file=sys.stderr,
        )
        return 1
    expected_license = Path("LICENSE").read_bytes()
    errors = validate_manifest_policy()
    for wheel in wheels:
        errors.extend(validate_wheel(wheel, expected_license))
    for sdist in sdists:
        errors.extend(validate_sdist(sdist, expected_license))
    if errors:
        print("Distribution and manifest validation failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1
    print(
        f"Verified one canonical LICENSE in {len(wheels)} wheel(s) "
        f"and {len(sdists)} sdist(s)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
