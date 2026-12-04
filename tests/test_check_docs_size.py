"""Tests for documentation artifact size budgets."""

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).parents[1] / "scripts" / "check_docs_size.py"
SPEC = importlib.util.spec_from_file_location("check_docs_size", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_directory_size_counts_nested_files(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "a.txt").write_bytes(b"abc")
    (nested / "b.txt").write_bytes(b"12345")
    assert MODULE.directory_size(tmp_path) == 8


def test_check_budget_rejects_oversized_output(tmp_path):
    (tmp_path / "large.bin").write_bytes(b"x" * 11)
    try:
        MODULE.check_budget(tmp_path, "fixture", 10)
    except ValueError as error:
        assert "fixture" in str(error)
    else:
        raise AssertionError("Oversized documentation output must fail")
