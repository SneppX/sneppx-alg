#!/usr/bin/env python3
"""Validate task-specific commit subjects used by SneppX-bot automation."""

from __future__ import annotations

import re
import sys

CONVENTIONAL_SUBJECT = re.compile(
    r"^(?:build|chore|ci|docs|feat|fix|perf|refactor|revert|style|test)"
    r"\([a-z0-9][a-z0-9._-]*\): [a-z][^\r\n]{9,100}$"
)
FORBIDDEN = re.compile(r"\[(?:skip|no)[ -]?ci\]", re.IGNORECASE)


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: validate_bot_commit_message.py <subject>", file=sys.stderr)
        return 2

    subject = sys.argv[1].strip()
    if FORBIDDEN.search(subject):
        print("Bot commit subjects must never suppress CI.", file=sys.stderr)
        return 1
    if not CONVENTIONAL_SUBJECT.fullmatch(subject):
        print(
            "Expected a task-specific subject: type(scope): descriptive summary",
            file=sys.stderr,
        )
        return 1

    print(f"Validated bot commit subject: {subject}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
