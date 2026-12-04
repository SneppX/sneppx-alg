"""Regression tests for native C API documentation references."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_c_api_docs import validate_document_text, validate_repository  # noqa: E402


def test_current_c_api_docs_reference_existing_headers() -> None:
    assert validate_repository(ROOT) == []


def test_rejects_missing_header_reference(tmp_path: Path) -> None:
    errors = validate_document_text(
        "`include/neural_core/kernel/not_a_real_header.h`",
        tmp_path,
        "test.md",
    )

    assert any("referenced header does not exist" in error for error in errors)


def test_rejects_header_path_escape(tmp_path: Path) -> None:
    errors = validate_document_text(
        "`include/neural_core/../../outside.h`",
        tmp_path,
        "test.md",
    )

    assert any("escapes include/" in error for error in errors)
