#!/usr/bin/env python3
"""Keep every version string in sync with the one-line VERSION file.

VERSION holds the canonical SemVer form, for example ``1.5.3`` or
``2.0.0-alpha.1``. Python metadata needs the PEP 440 form (``2.0.0a1``), so
this script writes the right spelling into each file.

Usage:
    python scripts/sync_version.py                 show the current version
    python scripts/sync_version.py --check         exit 1 if any file disagrees
    python scripts/sync_version.py --pep440        print the PEP 440 form
    python scripts/sync_version.py --tag           print the git tag (v-prefixed)
    python scripts/sync_version.py set 2.0.0-alpha.1
    python scripts/sync_version.py bump patch|minor|major
    python scripts/sync_version.py pre alpha|beta|rc   next pre-release step
    python scripts/sync_version.py release         drop the pre-release suffix
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT / "VERSION"

STAGES = ("alpha", "beta", "rc")
PEP440_LABEL = {"alpha": "a", "beta": "b", "rc": "rc"}
SEMVER_RE = re.compile(
    r"^(\d+)\.(\d+)\.(\d+)(?:-(alpha|beta|rc)\.(\d+))?$"
)

TOML = r'(?m)^(version\s*=\s*")[^"]+(")'
CFF = r"(?m)^(version:\s*)[^\n]*()$"
CMAKE = r"(project\([^)]*?VERSION\s+)[0-9.]+()"
PYVER = r'(__version__\s*=\s*")[^"]+(")'
DOXYGEN = r"(?m)^(PROJECT_NUMBER\s*=\s*)[^\n]*()$"

# (path, pattern, spelling): pep440 for Python metadata, semver elsewhere,
# numeric for CMake (major.minor.patch only).
TARGETS = [
    ("pyproject.toml", TOML, "pep440"),
    ("bindings/python/pyproject.toml", TOML, "pep440"),
    ("bindings/python/SneppX_ALG/__init__.py", PYVER, "pep440"),
    ("bindings/python/SneppX_ALG/interface_bindings/__init__.py", PYVER, "pep440"),
    ("Cargo.toml", TOML, "semver"),
    ("CITATION.cff", CFF, "semver"),
    ("Doxyfile", DOXYGEN, "semver"),
    ("CMakeLists.txt", CMAKE, "numeric"),
]


def parse(version):
    """Return (major, minor, patch, stage|None, number|None)."""
    match = SEMVER_RE.match(version.strip())
    if not match:
        raise ValueError(
            f"Invalid version {version!r}. Use X.Y.Z or X.Y.Z-(alpha|beta|rc).N"
        )
    major, minor, patch, stage, number = match.groups()
    return (
        int(major),
        int(minor),
        int(patch),
        stage,
        int(number) if number else None,
    )


def fmt(major, minor, patch, stage=None, number=None):
    base = f"{major}.{minor}.{patch}"
    return f"{base}-{stage}.{number}" if stage else base


def to_pep440(version):
    major, minor, patch, stage, number = parse(version)
    base = f"{major}.{minor}.{patch}"
    return f"{base}{PEP440_LABEL[stage]}{number}" if stage else base


def to_numeric(version):
    major, minor, patch, _, _ = parse(version)
    return f"{major}.{minor}.{patch}"


def spell(version, kind):
    if kind == "pep440":
        return to_pep440(version)
    if kind == "numeric":
        return to_numeric(version)
    return version


def bump(version, part):
    major, minor, patch, stage, _ = parse(version)
    if stage:
        raise ValueError(
            f"{version} is a pre-release. Use 'pre <stage>' to advance it or "
            "'release' to finalize it."
        )
    if part == "major":
        return fmt(major + 1, 0, 0)
    if part == "minor":
        return fmt(major, minor + 1, 0)
    if part == "patch":
        return fmt(major, minor, patch + 1)
    raise ValueError(f"Unknown bump part: {part}")


def next_pre(version, stage):
    if stage not in STAGES:
        raise ValueError(f"Stage must be one of {', '.join(STAGES)}")
    major, minor, patch, cur_stage, number = parse(version)
    if cur_stage is None:
        raise ValueError(
            f"{version} is stable. Start a pre-release with "
            "'set X.Y.Z-alpha.1' (or bump first)."
        )
    if cur_stage == stage:
        return fmt(major, minor, patch, stage, number + 1)
    if STAGES.index(stage) > STAGES.index(cur_stage):
        return fmt(major, minor, patch, stage, 1)
    raise ValueError(f"Cannot move from {cur_stage} back to {stage}")


def release(version):
    major, minor, patch, _, _ = parse(version)
    return fmt(major, minor, patch)


def read_version():
    return VERSION_FILE.read_text(encoding="utf-8").strip()


def sync(version, check):
    parse(version)
    drift = 0
    for rel, pattern, kind in TARGETS:
        path = ROOT / rel
        if not path.exists():
            continue
        value = spell(version, kind)
        text = path.read_text(encoding="utf-8")
        new_text, count = re.subn(
            pattern, lambda m: m.group(1) + value + m.group(2), text, count=1
        )
        if count == 0:
            print(f"skipped  {rel} (no version field found)")
            continue
        if new_text == text:
            print(f"ok       {rel}")
            continue
        drift += 1
        if check:
            print(f"MISMATCH {rel} (expected {value})")
        else:
            path.write_text(new_text, encoding="utf-8")
            print(f"updated  {rel} -> {value}")
    return drift


def write_and_sync(new_version):
    current = read_version()
    print(f"Version: {current} -> {new_version}")
    VERSION_FILE.write_text(new_version + "\n", encoding="utf-8")
    sync(new_version, check=False)


def main(argv):
    current = read_version()
    if not argv:
        print(current)
        return 0
    cmd = argv[0]
    try:
        if cmd == "--check":
            drift = sync(current, check=True)
            if drift:
                print(f"{drift} file(s) disagree with VERSION ({current})")
                return 1
            print(f"All versions match {current}")
            return 0
        if cmd == "--pep440":
            print(to_pep440(current))
            return 0
        if cmd == "--tag":
            print(f"v{current}")
            return 0
        if cmd == "set" and len(argv) == 2:
            parse(argv[1])
            write_and_sync(argv[1])
        elif cmd == "bump" and len(argv) == 2:
            write_and_sync(bump(current, argv[1]))
        elif cmd == "pre" and len(argv) == 2:
            write_and_sync(next_pre(current, argv[1]))
        elif cmd == "release":
            write_and_sync(release(current))
        else:
            print(__doc__)
            return 2
    except ValueError as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
