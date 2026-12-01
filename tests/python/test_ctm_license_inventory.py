"""Regression tests for recursive license and dependency manifest discovery."""

import json
import subprocess
import sys
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
INVENTORY_SCRIPT = REPOSITORY_ROOT / "ctm_tools" / "py" / "ctm_license_inventory.py"


def test_inventory_discovers_nested_manifests_and_license_files(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        "[project]\nname = 'sample'\n", encoding="utf-8"
    )
    nested = tmp_path / "bindings" / "python"
    nested.mkdir(parents=True)
    (nested / "pyproject.toml").write_text(
        "[project]\nname = 'nested'\n", encoding="utf-8"
    )
    recipe = tmp_path / "conda-forge-recipe"
    recipe.mkdir()
    (recipe / "meta.yaml").write_text(
        "package:\n  name: sample\n", encoding="utf-8"
    )
    native = tmp_path / "native"
    native.mkdir()
    (native / "CMakeLists.txt").write_text(
        "project(sample)\n", encoding="utf-8"
    )
    third_party = tmp_path / "third_party" / "sample"
    third_party.mkdir(parents=True)
    (third_party / "LICENSE").write_text("MIT License\n", encoding="utf-8")

    completed = subprocess.run(
        [sys.executable, str(INVENTORY_SCRIPT), str(tmp_path), "--format", "json"],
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
