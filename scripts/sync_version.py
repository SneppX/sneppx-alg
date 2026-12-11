#!/usr/bin/env python3
"""Keep every version string in sync with the one-line VERSION file.

Usage:
    python scripts/sync_version.py                 # show the current version
    python scripts/sync_version.py --check         # exit 1 if any file disagrees
    python scripts/sync_version.py patch           # bump x.y.Z
    python scripts/sync_version.py minor           # bump x.Y.0
    python scripts/sync_version.py major           # bump X.0.0
    python scripts/sync_version.py 1.5.3           # set an explicit version
    python scripts/sync_version.py 1.6.0rc1        # PEP 440 pre-release
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VERSION_FILE = ROOT / "VERSION"
VERSION_RE = re.compile(r"(\d+)\.(\d+)\.(\d+)((?:a|b|rc)\d+)?")

TOML = r'(?m)^(version\s*=\s*")[^"]+(")'
CFF = r"(?m)^(version:\s*)[^\n]*()$"
CMAKE = r"(project\([^)]*?VERSION\s+)[0-9.]+()"
PYVER = r'(__version__\s*=\s*")[^"]+(")'
DOXYGEN = r"(?m)^(PROJECT_NUMBER\s*=\s*)[^\n]*()$"

# (path, pattern, numeric_only): numeric_only writes just major.minor.patch.
TARGETS = [
    ("pyproject.toml", TOML, False),
    ("bindings/python/pyproject.toml", TOML, False),
    ("Cargo.toml", TOML, False),
    ("CITATION.cff", CFF, False),
    ("CMakeLists.txt", CMAKE, True),
    ("Doxyfile", DOXYGEN, False),
    ("bindings/python/SneppX_ALG/__init__.py", PYVER, False),
    ("bindings/python/SneppX_ALG/interface_bindings/__init__.py", PYVER, False),
]


def read_version() -> str:
    match = VERSION_RE.search(VERSION_FILE.read_text(encoding="utf-8"))
    if not match:
        raise ValueError("Could not parse a version from the VERSION file")
    return match.group(0)


def apply(path: Path, pattern: str, version: str, numeric_only: bool):
    """Return (changed, new_text) after replacing the first match."""
    text = path.read_text(encoding="utf-8")
    value = version
    if numeric_only:
        value = ".".join(VERSION_RE.match(version).groups()[:3])
    new_text, count = re.subn(
        pattern, lambda m: m.group(1) + value + m.group(2), text, count=1
    )
    return count > 0 and new_text != text, new_text


def sync(version: str, check: bool) -> int:
    drift = 0
    for rel, pattern, numeric_only in TARGETS:
        path = ROOT / rel
        if not path.exists():
            continue
        changed, new_text = apply(path, pattern, version, numeric_only)
        if not changed:
            print(f"ok       {rel}")
            continue
        drift += 1
        if check:
            print(f"MISMATCH {rel}")
        else:
            path.write_text(new_text, encoding="utf-8")
            print(f"updated  {rel} -> {version}")
    return drift


def bump(current: str, action: str) -> str:
    major, minor, patch = (int(x) for x in VERSION_RE.match(current).groups()[:3])
    if action == "major":
        return f"{major + 1}.0.0"
    if action == "minor":
        return f"{major}.{minor + 1}.0"
    if action == "patch":
        return f"{major}.{minor}.{patch + 1}"
    if VERSION_RE.fullmatch(action):
        return action
    raise ValueError(f"Unknown action: {action}")


def main() -> int:
    current = read_version()
    args = sys.argv[1:]
    if not args:
        print(current)
        return 0
    if args[0] == "--check":
        drift = sync(current, check=True)
        if drift:
            print(f"{drift} file(s) disagree with VERSION ({current})")
            return 1
        print(f"All versions match {current}")
        return 0
    try:
        new_version = bump(current, args[0])
    except ValueError as exc:
        print(exc)
        return 1
    print(f"Version: {current} -> {new_version}")
    VERSION_FILE.write_text(new_version + "\n", encoding="utf-8")
    sync(new_version, check=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
