"""Tests for scripts/ci_status_report.py."""

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci_status_report.py"
SPEC = importlib.util.spec_from_file_location("ci_status_report", SCRIPT)
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)

SHA = "a" * 40


def make_run(run_id, name, status="completed", conclusion="success"):
    """Build a workflow run record like the GitHub CLI prints."""
    return {
        "databaseId": run_id,
        "workflowName": name,
        "status": status,
        "conclusion": conclusion,
        "url": f"https://example.test/runs/{run_id}",
        "createdAt": f"2026-12-12T10:00:{run_id:02d}Z",
    }


def make_jobs(failed):
    """Build the jobs record for a run, with one failing step if requested."""
    steps = [{"name": "Set up", "status": "completed", "conclusion": "success"}]
    job = {"name": "build", "status": "completed", "conclusion": "success"}
    if failed:
        bad = {"name": "Run tests", "status": "completed"}
        bad["conclusion"] = "failure"
        steps.append(bad)
        job["conclusion"] = "failure"
    job["steps"] = steps
    return {"jobs": [job]}


class FakeGh:
    """Stand-in for the GitHub CLI that serves canned answers."""

    def __init__(self, runs, newest=SHA):
        self.runs = runs
        self.newest = newest

    def __call__(self, *args):
        if args[:2] == ("run", "list") and "--commit" in args:
            return json.dumps(self.runs)
        if args[:2] == ("run", "list"):
            return json.dumps([{"headSha": self.newest}])
        if args[:2] == ("run", "view") and "--json" in args:
            failed = args[2] == "2"
            return json.dumps(make_jobs(failed))
        if args[:2] == ("run", "view") and "--log-failed" in args:
            return (
                "build\tRun tests\t2026-12-12T07:00:00.1Z \x1b[31mFAILED\x1b[0m  \n"
                "build\tRun tests\t2026-12-12T07:00:00.2Z INFO - fine\n"
                "build\tRun tests\t2026-12-12T07:00:00.3Z WARNING - broken link\n"
                "build\tRun tests\t2026-12-12T07:00:00.4Z WARNING - broken link\n"
            )
        if args[:2] == ("run", "view"):
            return f"log of run {args[2]}\r\nline\twith tab   \n"
        if args[0] == "api":
            return "Add the thing\n\nLong body\n"
        return ""


def test_classify():
    assert report.classify(make_run(1, "A")) == "passing"
    assert report.classify(make_run(1, "A", conclusion="skipped")) == "passing"
    assert report.classify(make_run(1, "A", conclusion="failure")) == "failing"
    assert report.classify(make_run(1, "A", conclusion="cancelled")) == "failing"
    assert report.classify(make_run(1, "A", status="in_progress")) == "running"


def test_slugify_and_cell():
    assert report.slugify("Lint & Docs Checks") == "lint-docs-checks"
    assert report.slugify("!!!") == "workflow"
    assert report.cell("a|b\nc") == "a/b c"


def test_sanitize_log_cleans_text():
    raw = "\x1b[31mred\x1b[0m\tx  \r\n=======\n<<<<<<< head\nEND PRIVATE KEY\n\n\n"
    cleaned = report.sanitize_log(raw)
    assert "\x1b" not in cleaned and "\t" not in cleaned and "\r" not in cleaned
    assert cleaned.endswith("\n") and not cleaned.endswith("\n\n")
    assert all(line == line.rstrip() for line in cleaned.split("\n"))
    assert "\n =======\n" in cleaned and "\n <<<<<<< head\n" in cleaned
    assert "PRIVATE KEY" not in cleaned


def test_sanitize_log_empty_and_truncated():
    assert report.sanitize_log("  \n\n") == "(no log available)\n"
    long_text = "\n".join(f"line {i}" for i in range(1000))
    cleaned = report.sanitize_log(long_text, limit=200)
    assert cleaned.startswith("[Log shortened")
    assert cleaned.rstrip().endswith("line 999")
    assert len(cleaned) < 400


def test_key_lines_strip_prefixes_and_duplicates():
    text = "job\tstep\t2026-12-12T07:00:00.1Z \x1b[31mWARNING - x\x1b[0m\r\n"
    text += "job\tstep\t2026-12-12T07:00:00.2Z INFO - ok\n"
    text += "job\tstep\t2026-12-12T07:00:00.3Z WARNING - x\n"
    text += "job\tstep\t2026-12-12T07:00:00.4Z Aborted with 1 warnings\n"
    assert report.key_lines(text) == ["WARNING - x", "Aborted with 1 warnings"]
    assert report.key_lines("nothing here\n") == []


def test_overall_state():
    assert report.overall_state([]) == "pending"
    ok = {"state": "passing"}
    bad = {"state": "failing"}
    wait = {"state": "running"}
    assert report.overall_state([ok]) == "green"
    assert report.overall_state([ok, wait]) == "pending"
    assert report.overall_state([ok, wait, bad]) == "failing"


def test_main_writes_report_logs_and_comment(tmp_path, monkeypatch):
    runs = [
        make_run(1, "CI"),
        make_run(2, "Code Formatting Check", conclusion="failure"),
        make_run(3, "CI status report"),
        make_run(4, "CI", conclusion="failure"),
    ]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REPO", "owner/repo")
    monkeypatch.setenv("RUN_SHA", SHA)
    monkeypatch.setattr(report, "gh", FakeGh(runs))
    old_logs = tmp_path / "reports" / "ci-logs"
    old_logs.mkdir(parents=True)
    (old_logs / "stale.txt").write_text("old\n")
    assert report.main() == 0
    text = (tmp_path / "reports" / "ci-status.md").read_text()
    assert text.startswith("# CI workflow status\n\n")
    assert "- Overall: failing" in text and "- Message: Add the thing" in text
    failing = text.split("## Failing workflows")[1].split("## Passing workflows")[0]
    assert "Code Formatting Check" in failing and "build: Run tests" in failing
    assert "| CI |" in failing
    assert text.endswith("\n") and not text.endswith("\n\n")
    assert "\n\n\n" not in text
    logs = sorted(path.name for path in old_logs.glob("*.txt"))
    assert logs == ["ci.txt", "code-formatting-check.txt"]
    assert "log of run 4" in (old_logs / "ci.txt").read_text()
    comment = (tmp_path / "ci-status-comment.md").read_text()
    assert comment.startswith("<!-- ci-status:main -->\nOverall: failing")
    assert "### Failure: Code Formatting Check" in comment and "FAILED" in comment
    assert "Key lines:\n\n- FAILED\n- WARNING - broken link\n" in comment


def test_main_all_green_lists_none_under_failing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REPO", "owner/repo")
    monkeypatch.setenv("RUN_SHA", SHA)
    monkeypatch.setattr(report, "gh", FakeGh([make_run(1, "CI")]))
    assert report.main() == 0
    text = (tmp_path / "reports" / "ci-status.md").read_text()
    assert "- Overall: green" in text
    assert "## Failing workflows\n\nNone.\n" in text


def test_main_skips_when_a_newer_commit_exists(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REPO", "owner/repo")
    monkeypatch.setenv("RUN_SHA", SHA)
    monkeypatch.setattr(report, "gh", FakeGh([make_run(1, "CI")], newest="b" * 40))
    assert report.main() == 0
    assert not (tmp_path / "reports").exists()
