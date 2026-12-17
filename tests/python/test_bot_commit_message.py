"""Regression tests for the SneppX-bot commit-subject policy."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

VALIDATOR = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "validate_bot_commit_message.py"
)


def validate(subject: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VALIDATOR), subject],
        check=False,
        capture_output=True,
        text=True,
    )


def test_accepts_task_specific_conventional_subject() -> None:
    result = validate("style(format): apply repository formatters")
    assert result.returncode == 0
    assert "Validated bot commit subject" in result.stdout


def test_rejects_skip_ci_directive() -> None:
    result = validate("ci(report): publish CI health report [skip ci]")
    assert result.returncode == 1
    assert "must never suppress CI" in result.stderr


def test_rejects_subject_without_scope() -> None:
    result = validate("ci: update CI report")
    assert result.returncode == 1


def test_rejects_non_descriptive_subject() -> None:
    result = validate("ci(report): update")
    assert result.returncode == 1
