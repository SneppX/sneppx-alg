"""Tests for the static repository browser index and search parser."""

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).parents[1] / "scripts" / "build_git_browser_index.py"
SPEC = importlib.util.spec_from_file_location("git_browser_index", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_identifier_is_url_safe_and_deterministic():
    value = MODULE.identifier("feature/search-ui")
    assert value == MODULE.identifier("feature/search-ui")
    assert "/" not in value and "+" not in value and "=" not in value


def test_select_refs_indexes_only_requested_source_branches():
    available = [
        ("gh-pages", "page-sha"),
        ("main", "main-sha"),
        ("validation/docs", "validation-sha"),
    ]
    assert MODULE.select_refs(available, ["main"]) == [("main", "main-sha")]


def test_select_refs_rejects_missing_branch():
    try:
        MODULE.select_refs([("main", "main-sha")], ["release"])
    except SystemExit as error:
        assert "release" in str(error)
    else:
        raise AssertionError("Missing requested branch must fail")


def test_parse_search_lines_preserves_path_line_and_content():
    rows, truncated = MODULE.parse_search_lines(
        "src/model.py:17:def forward(self):\nsrc/model.py:18:    return x + 1\n"
    )
    assert rows == [
        {"path": "src/model.py", "line": 17, "text": "def forward(self):"},
        {"path": "src/model.py", "line": 18, "text": "    return x + 1"},
    ]
    assert truncated is False


def test_parse_search_lines_parses_git_grep_nul_records():
    output = (
        b"deadbeef:src/model.py\0"
        b"17\0def forward(self):\n"
        b"deadbeef:dir/a:b.py\0"
        b"2\0return x:1\n"
    )
    rows, truncated = MODULE.parse_search_lines(output, ref="deadbeef")
    assert rows == [
        {"path": "src/model.py", "line": 17, "text": "def forward(self):"},
        {"path": "dir/a:b.py", "line": 2, "text": "return x:1"},
    ]
    assert truncated is False


def test_parse_search_lines_enforces_line_limit():
    rows, truncated = MODULE.parse_search_lines(
        "a.py:1:first\na.py:2:second\na.py:3:third\n", max_lines=2
    )
    assert len(rows) == 2 and truncated is True


def test_parse_search_lines_enforces_byte_limit():
    rows, truncated = MODULE.parse_search_lines(
        "a.py:1:" + "x" * 100 + "\n", max_bytes=20
    )
    assert rows == [] and truncated is True


def test_search_index_forces_regex_and_nul_safe_mode(monkeypatch):
    captured = {}

    def fake_git(*args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return b"deadbeef:src/model.py\0" + b"1\0class Tensor:\n"

    monkeypatch.setattr(MODULE, "git", fake_git)
    rows, truncated = MODULE.search_index("deadbeef")
    assert captured["args"][:8] == (
        "grep", "-I", "-n", "-z", "-E", "-e", ".", "deadbeef"
    )
    assert captured["kwargs"]["binary"] is True
    assert rows[0]["path"] == "src/model.py"
    assert truncated is False
