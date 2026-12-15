"""Regression tests for scripts/validate_mkdocs_nav.py (issue #28)."""

from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "validate_mkdocs_nav.py"


def _load():
    spec = importlib.util.spec_from_file_location("validate_mkdocs_nav", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_current_nav_is_valid():
    mod = _load()
    # Should not raise / should return 0 when run as script; use function directly.
    import yaml

    config = yaml.safe_load((ROOT / "mkdocs.yml").read_text(encoding="utf-8"))
    errors = mod.validate_group(config["nav"], "nav", {})
    assert errors == []


def test_duplicate_sibling_label_detected(tmp_path: Path):
    mod = _load()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n", encoding="utf-8")
    (docs / "b.md").write_text("# B\n", encoding="utf-8")
    old_docs = mod.DOCS
    mod.DOCS = docs.resolve()
    try:
        errors = mod.validate_group(
            [{"Intro": "a.md"}, {"Intro": "b.md"}], "nav", {}
        )
    finally:
        mod.DOCS = old_docs
    assert any("duplicate sibling navigation label" in e for e in errors)


def test_duplicate_target_detected(tmp_path: Path):
    mod = _load()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n", encoding="utf-8")
    old_docs = mod.DOCS
    mod.DOCS = docs.resolve()
    try:
        errors = mod.validate_group(
            [{"One": "a.md"}, {"Two": "a.md"}], "nav", {}
        )
    finally:
        mod.DOCS = old_docs
    assert any("duplicate navigation target" in e for e in errors)


def test_missing_target_detected(tmp_path: Path):
    mod = _load()
    docs = tmp_path / "docs"
    docs.mkdir()
    old_docs = mod.DOCS
    mod.DOCS = docs.resolve()
    try:
        errors = mod.validate_group([{"Missing": "nope.md"}], "nav", {})
    finally:
        mod.DOCS = old_docs
    assert any("target does not exist" in e for e in errors)
