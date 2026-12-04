"""Tests for tutorial notebook structure and index references."""

import importlib.util
import json
from pathlib import Path

MODULE_PATH = Path(__file__).parents[1] / "scripts" / "validate_tutorial_notebooks.py"
SPEC = importlib.util.spec_from_file_location("validate_tutorial_notebooks", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_validate_tutorial_notebooks_checks_links_and_json(tmp_path):
    root = tmp_path / "tutorials"
    notebooks = root / "notebooks"
    notebooks.mkdir(parents=True)
    (root / "index.md").write_text(
        "[Example](notebooks/example.ipynb)\n", encoding="utf-8"
    )
    notebook = {
        "nbformat": 4,
        "cells": [
            {"cell_type": "markdown", "source": ["# Example\n"]},
            {"cell_type": "code", "source": ["print('ok')\n"]},
        ],
    }
    (notebooks / "example.ipynb").write_text(json.dumps(notebook), encoding="utf-8")
    assert MODULE.validate_tutorial_notebooks(root) == (1, 1)


def test_validate_tutorial_notebooks_rejects_unlinked_files(tmp_path):
    root = tmp_path / "tutorials"
    notebooks = root / "notebooks"
    notebooks.mkdir(parents=True)
    (root / "index.md").write_text("No notebook links here.\n", encoding="utf-8")
    (notebooks / "orphan.ipynb").write_text(
        json.dumps({"nbformat": 4, "cells": []}), encoding="utf-8"
    )
    try:
        MODULE.validate_tutorial_notebooks(root)
    except ValueError as error:
        assert "No local tutorial notebook links" in str(error)
    else:
        raise AssertionError("An unlinked notebook set must fail")
