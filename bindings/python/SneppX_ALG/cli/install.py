"""Detect how SneppX-ALG was installed and build the matching upgrade command."""

import json
import os
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

PACKAGE = "sneppx-alg"


def installed_version():
    try:
        return metadata.version(PACKAGE)
    except metadata.PackageNotFoundError:
        return None


def _editable():
    try:
        raw = metadata.distribution(PACKAGE).read_text("direct_url.json")
    except metadata.PackageNotFoundError:
        return False
    if not raw:
        return False
    try:
        data = json.loads(raw)
    except ValueError:
        return False
    return bool(data.get("dir_info", {}).get("editable"))


def _in_virtualenv():
    return sys.prefix != getattr(sys, "base_prefix", sys.prefix)


def detect_install_kind():
    """Return one of: editable, container, managed, pipx, uv-tool, pip."""
    if _editable():
        return "editable"
    if os.environ.get("SNEPPX_IN_CONTAINER") or Path("/.dockerenv").exists():
        return "container"
    parts = [p.lower() for p in Path(sys.prefix).parts]
    if "pipx" in parts and "venvs" in parts:
        return "pipx"
    if "uv" in parts and "tools" in parts:
        return "uv-tool"
    if not _in_virtualenv():
        marker = Path(sysconfig.get_path("stdlib")) / "EXTERNALLY-MANAGED"
        if marker.exists():
            return "managed"
    return "pip"


GUIDANCE = {
    "editable": "This is an editable (development) install. Update the checkout, then run: "
    "python -m pip install -e .",
    "container": "This looks like a container image. Rebuild the image with the new version "
    "instead of updating inside it.",
    "managed": "This Python is managed by your operating system. Install into a virtual "
    "environment or use pipx: pipx install sneppx-alg",
}


def upgrade_command(kind, version):
    spec = f"{PACKAGE}=={version}"
    if kind == "pipx":
        return ["pipx", "install", "--force", spec]
    if kind == "uv-tool":
        return ["uv", "tool", "install", "--force", spec]
    if kind == "pip":
        return [sys.executable, "-m", "pip", "install", "--upgrade", spec]
    return None
