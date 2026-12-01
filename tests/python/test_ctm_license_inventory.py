"""Regression tests for recursive license and dependency manifest discovery."""

import json
import subprocess
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_SCRIPT = REPOSITORY_ROOT / "ctm_tools" / "py" / "ctm_license_inventory.py"


def _write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(contents, encoding="utf-8")


def test_inventory_discovers_nested_manifests_and_license_files(tmp_path):
    _write(tmp_path / "pyproject.toml", "[project]\nname = 'root'\n")
    _write(
        tmp_path / "bindings/python/pyproject.toml",
        "[project]\nname = 'bindings'\n",
    )
    _write(tmp_path / "conda-forge-recipe/meta.yaml", "package:\n  name: sample\n")
    _write(tmp_path / "native/CMakeLists.txt", "project(sample)\n")
    _write(tmp_path / "third_party/sample/LICENSE", "MIT License\n")

    command = [
        sys.executable,
        str(INVENTORY_SCRIPT),
        str(tmp_path),
        "--format",
        "json",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout)

    assert report["manifests"] == [
        "bindings/python/pyproject.toml",
        "conda-forge-recipe/meta.yaml",
        "native/CMakeLists.txt",
        "pyproject.toml",
    ]
    assert report["license_files"] == ["third_party/sample/LICENSE"]
