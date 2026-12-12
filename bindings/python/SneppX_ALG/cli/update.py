"""``sneppx-alg update``: check PyPI and upgrade in place."""

import json
import subprocess
import sys
import urllib.error
import urllib.request

from . import install, versioning

PYPI_URL = "https://pypi.org/pypi/sneppx-alg/json"
UP_TO_DATE = "Your SneppX-ALG is already up to date."
EXIT_OK, EXIT_FAIL, EXIT_UPDATE_AVAILABLE = 0, 1, 10


def fetch_latest(include_pre=False, timeout=10, opener=None):
    """Return the newest non-yanked version published on PyPI."""
    request = urllib.request.Request(
        PYPI_URL, headers={"Accept": "application/json", "User-Agent": "sneppx-alg-cli"}
    )
    open_url = opener or urllib.request.urlopen
    with open_url(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    best = None
    for version, files in data.get("releases", {}).items():
        if not files or all(f.get("yanked") for f in files):
            continue
        try:
            if not include_pre and versioning.is_prerelease(version):
                continue
            key = versioning.parse(version)
        except versioning.InvalidVersion:
            continue
        if best is None or key > best[0]:
            best = (key, version)
    if best is None:
        raise RuntimeError("no published releases found")
    return best[1]


def _run(command, runner):
    return runner(command, check=False).returncode


def _verify(expected, runner):
    code = "import importlib.metadata as m;print(m.version('sneppx-alg'))"
    result = runner(
        [sys.executable, "-c", code], check=False, capture_output=True, text=True
    )
    return result.returncode == 0 and result.stdout.strip() == expected


def _spawn_windows(command):
    helper = (
        "import subprocess,sys,time;time.sleep(2);"
        "sys.exit(subprocess.call(" + repr(command) + "))"
    )
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0
    )
    subprocess.Popen(
        [sys.executable, "-c", helper], creationflags=flags, close_fds=True
    )


def run(
    args, out=print, err=None, *, opener=None, runner=subprocess.run, platform=None
):
    err = err or (lambda m: print(m, file=sys.stderr))
    platform = platform or sys.platform
    current = install.installed_version()
    if current is None:
        err("SneppX-ALG is not installed as a package, so it cannot be updated.")
        return EXIT_FAIL
    try:
        if args.target_version:
            target = args.target_version
            versioning.parse(target)
        else:
            target = fetch_latest(include_pre=args.pre, opener=opener)
    except (urllib.error.URLError, OSError, ValueError, RuntimeError) as exc:
        err(f"Could not check for updates: {exc}")
        return EXIT_FAIL

    newer = versioning.compare(target, current) > 0
    if not args.target_version and not newer:
        return _report(args, out, current, target, "up-to-date", UP_TO_DATE, EXIT_OK)
    if args.target_version and versioning.compare(target, current) == 0:
        return _report(args, out, current, target, "up-to-date", UP_TO_DATE, EXIT_OK)

    if args.check:
        msg = f"A new version of SneppX-ALG is available: {current} -> {target}"
        return _report(
            args, out, current, target, "update-available", msg, EXIT_UPDATE_AVAILABLE
        )

    kind = install.detect_install_kind()
    command = install.upgrade_command(kind, target)
    if command is None:
        err(install.GUIDANCE[kind])
        return EXIT_FAIL
    shown = " ".join(command)
    if args.dry_run:
        return _report(
            args, out, current, target, "dry-run", f"Would run: {shown}", EXIT_OK
        )
    if not args.yes and sys.stdin.isatty():
        reply = input(f"Update SneppX-ALG {current} -> {target}? [y/N] ")
        if reply.strip().lower() not in ("y", "yes"):
            out("Update cancelled.")
            return EXIT_OK
    out(f"Updating SneppX-ALG {current} -> {target}")
    if platform == "win32" and kind == "pip":
        _spawn_windows(command)
        return _report(
            args,
            out,
            current,
            target,
            "started",
            "The update is running in the background. Reopen your terminal in a few seconds.",
            EXIT_OK,
        )
    if _run(command, runner) != 0:
        err("The upgrade command failed. Nothing was changed by SneppX-ALG itself.")
        return EXIT_FAIL
    if not _verify(target, runner):
        err("The upgrade finished but the new version could not be confirmed.")
        return EXIT_FAIL
    return _report(
        args,
        out,
        current,
        target,
        "updated",
        f"Updated SneppX-ALG {current} -> {target}",
        EXIT_OK,
    )


def _report(args, out, current, target, status, message, code):
    if args.json:
        out(json.dumps({"status": status, "current": current, "target": target}))
    else:
        out(message)
    return code
