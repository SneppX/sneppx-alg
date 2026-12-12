"""Write a status report for every CI workflow run of the newest commit.

The report lists passing and failing workflows in two groups, saves a cleaned
log for each run, and builds the text of the status comment.
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SELF_NAME = "CI status report"
REPORT = Path("reports/ci-status.md")
LOG_DIR = Path("reports/ci-logs")
COMMENT = Path("ci-status-comment.md")
LOG_LIMIT = 300000
TAIL_LIMIT = 3000
MAX_TAILS = 5
PASSING_CONCLUSIONS = {"success", "skipped", "neutral"}
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
KEY_LINE = re.compile(r"\b(WARNING|ERROR|FAILED|Aborted)\b|##\[error\]")
TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\S+Z\s*")
MAX_KEY_LINES = 12


def gh(*args):
    """Run the GitHub CLI and return its output ("" on failure)."""
    command = ["gh", *args]
    result = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if result.returncode != 0:
        return ""
    return result.stdout


def classify(run):
    """Return passing, failing or running for one workflow run."""
    if run.get("status") != "completed":
        return "running"
    if run.get("conclusion") in PASSING_CONCLUSIONS:
        return "passing"
    return "failing"


def slugify(name):
    """Turn a workflow name into a safe file name."""
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "workflow"


def cell(text):
    """Escape text for a Markdown table cell."""
    return str(text).replace("|", "/").replace("\n", " ").strip()


def sanitize_log(text, limit=LOG_LIMIT):
    """Make a log safe to commit: no colors, tabs, CRs or trailing spaces."""
    text = ANSI.sub("", text).replace("\r", "")
    text = text.replace("PRIVATE KEY", "PRIVATE_KEY")
    lines = []
    for line in text.split("\n"):
        line = line.replace("\t", "    ").rstrip()
        if line.startswith(("<<<<<<< ", ">>>>>>> ")) or line == "=======":
            line = " " + line
        lines.append(line)
    body = "\n".join(lines).strip("\n")
    if not body:
        return "(no log available)\n"
    note = ""
    if len(body) > limit:
        body = body[-limit:]
        body = body[body.find("\n") + 1 :]
        note = f"[Log shortened to its last {limit} characters.]\n\n"
    return note + body + "\n"


def key_lines(text):
    """Return the warning and error lines of a log, without prefixes."""
    found = []
    for raw in ANSI.sub("", text).replace("\r", "").split("\n"):
        message = TIMESTAMP.sub("", raw.split("\t")[-1]).strip()
        if message and KEY_LINE.search(message) and message not in found:
            found.append(message[:300])
    return found[:MAX_KEY_LINES]


def is_bad(item):
    """Return True for a completed job or step that did not pass."""
    if item.get("status") != "completed":
        return False
    return item.get("conclusion") not in PASSING_CONCLUSIONS


def run_details(repo, run):
    """Return the job count plus the failed jobs and steps of a run."""
    args = ["run", "view", str(run["databaseId"]), "--repo", repo]
    data = json.loads(gh(*args, "--json", "jobs") or "{}")
    jobs = data.get("jobs", [])
    failed_jobs = []
    failed_steps = []
    for job in jobs:
        if not is_bad(job):
            continue
        failed_jobs.append(job["name"])
        for step in job.get("steps", []):
            if is_bad(step):
                failed_steps.append(f"{job['name']}: {step['name']}")
    return {
        "jobs": len(jobs),
        "failed_jobs": failed_jobs,
        "failed_steps": failed_steps,
    }


def overall_state(entries):
    """Return failing, pending or green for a list of entries."""
    states = {entry["state"] for entry in entries}
    if "failing" in states:
        return "failing"
    if "running" in states or not entries:
        return "pending"
    return "green"


def links(entry):
    """Return the run link and the log link for an entry."""
    run_link = f"[run]({entry['run']['url']})"
    log_link = f"[log](ci-logs/{entry['slug']}.txt)"
    return run_link, log_link


def failing_table(entries):
    """Return the Markdown lines for the failing workflows."""
    if not entries:
        return ["None.", ""]
    lines = ["| Workflow | Result | Failed jobs | Failed steps | Run | Log |"]
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for entry in entries:
        run = entry["run"]
        jobs = cell(", ".join(entry["details"]["failed_jobs"]) or "-")
        steps = cell("; ".join(entry["details"]["failed_steps"]) or "-")
        run_link, log_link = links(entry)
        name = cell(run["workflowName"])
        cells = [name, run["conclusion"], jobs, steps, run_link, log_link]
        lines.append("| " + " | ".join(cells) + " |")
    return lines + [""]


def passing_table(entries):
    """Return the Markdown lines for the passing workflows."""
    if not entries:
        return ["None.", ""]
    lines = ["| Workflow | Result | Jobs | Run | Log |"]
    lines.append("| --- | --- | --- | --- | --- |")
    for entry in entries:
        run = entry["run"]
        run_link, log_link = links(entry)
        name = cell(run["workflowName"])
        cells = [name, run["conclusion"], str(entry["details"]["jobs"])]
        lines.append("| " + " | ".join(cells + [run_link, log_link]) + " |")
    return lines + [""]


def build_report(sha, subject, entries, updated):
    """Return the Markdown report for one commit."""
    failing = [e for e in entries if e["state"] == "failing"]
    passing = [e for e in entries if e["state"] == "passing"]
    running = [e for e in entries if e["state"] == "running"]
    lines = ["# CI workflow status", ""]
    lines += [f"- Commit: `{sha}`", f"- Message: {cell(subject)}"]
    lines += [f"- Overall: {overall_state(entries)}", f"- Failing: {len(failing)}"]
    lines += [f"- Passing: {len(passing)}", f"- Still running: {len(running)}"]
    lines += [f"- Updated: {updated}", ""]
    lines += ["## Failing workflows", ""] + failing_table(failing)
    lines += ["## Passing workflows", ""] + passing_table(passing)
    if running:
        names = ", ".join(cell(e["run"]["workflowName"]) for e in running)
        lines += ["## Still running", "", names, ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def build_comment(sha, entries, updated, tails):
    """Return the text of the status comment, including failed log tails."""
    lines = ["<!-- ci-status:main -->", f"Overall: {overall_state(entries)}", ""]
    lines += [f"Commit: `{sha}`", f"Updated: {updated}", ""]
    lines += ["| Workflow | State | Run |", "| --- | --- | --- |"]
    for entry in entries:
        run = entry["run"]
        state = "running" if entry["state"] == "running" else run["conclusion"]
        lines.append(f"| {cell(run['workflowName'])} | {state} | {run['url']} |")
    for name, keys, tail in tails:
        lines += ["", f"### Failure: {cell(name)}", ""]
        if keys:
            lines += ["Key lines:", ""] + [f"- {key}" for key in keys] + [""]
        lines += ["```text", tail.rstrip(), "```"]
    return "\n".join(lines) + "\n"


def latest_runs(repo, sha):
    """Return the newest run of each workflow for a commit, without this one."""
    fields = "databaseId,workflowName,status,conclusion,url,createdAt"
    args = ["run", "list", "--repo", repo, "--commit", sha, "--limit", "100"]
    runs = json.loads(gh(*args, "--json", fields) or "[]")
    newest = {}
    for run in runs:
        name = run["workflowName"]
        if name == SELF_NAME:
            continue
        if name not in newest or run["createdAt"] > newest[name]["createdAt"]:
            newest[name] = run
    return sorted(newest.values(), key=lambda run: run["workflowName"])


def write_logs(entries, repo):
    """Replace the saved logs with the logs of the given runs."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    for old in LOG_DIR.glob("*.txt"):
        old.unlink()
    for entry in entries:
        run_id = str(entry["run"]["databaseId"])
        text = gh("run", "view", run_id, "--repo", repo, "--log")
        path = LOG_DIR / f"{entry['slug']}.txt"
        path.write_text(sanitize_log(text), encoding="utf-8", newline="\n")


def failure_tails(entries, repo):
    """Return the cleaned end of the failed-step log for failing runs."""
    tails = []
    for entry in [e for e in entries if e["state"] == "failing"][:MAX_TAILS]:
        run_id = str(entry["run"]["databaseId"])
        text = gh("run", "view", run_id, "--repo", repo, "--log-failed")
        tail = sanitize_log(text, TAIL_LIMIT).replace("```", "'``")
        tails.append((entry["run"]["workflowName"], key_lines(text), tail))
    return tails


def collect_entries(repo, sha):
    """Return one entry per workflow run of the commit."""
    entries = []
    for run in latest_runs(repo, sha):
        slug = slugify(run["workflowName"])
        details = run_details(repo, run)
        state = classify(run)
        entries.append({"run": run, "state": state, "details": details, "slug": slug})
    return entries


def main():
    """Build the report files for the commit named in the environment."""
    repo = os.environ["REPO"]
    sha = os.environ["RUN_SHA"]
    args = ["run", "list", "--repo", repo, "--branch", "main", "--event", "push"]
    newest = json.loads(gh(*args, "--limit", "1", "--json", "headSha") or "[]")
    if newest and newest[0]["headSha"] != sha:
        print("A newer commit has its own runs; leaving the report to them.")
        return 0
    entries = collect_entries(repo, sha)
    message = gh("api", f"repos/{repo}/commits/{sha}", "--jq", ".commit.message")
    subject = (message.splitlines() or [""])[0]
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    write_logs(entries, repo)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(sha, subject, entries, updated)
    REPORT.write_text(report, encoding="utf-8", newline="\n")
    tails = failure_tails(entries, repo)
    comment = build_comment(sha, entries, updated, tails)
    COMMENT.write_text(comment, encoding="utf-8", newline="\n")
    print(f"Overall: {overall_state(entries)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
