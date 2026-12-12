import argparse
import importlib
import io
import json
import subprocess

import pytest

from SneppX_ALG.cli import install, update, versioning

cli_main = importlib.import_module("SneppX_ALG.cli.main")


def _ns(**kw):
    base = dict(
        check=False, pre=False, target_version=None, dry_run=False, yes=True, json=False
    )
    base.update(kw)
    return argparse.Namespace(**base)


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _opener(releases):
    body = json.dumps({"releases": releases}).encode()
    return lambda request, timeout=10: _Resp(body)


FILES = [{"yanked": False}]


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ("1.5.3", "1.5.2", 1),
        ("1.5.3", "1.5.3", 0),
        ("2.0.0rc1", "2.0.0", -1),
        ("2.0.0a1", "2.0.0b1", -1),
        ("2.0.0b1", "2.0.0rc1", -1),
        ("2.0.0", "1.9.9", 1),
        ("1.10.0", "1.9.0", 1),
        ("2.0.0.dev1", "2.0.0a1", -1),
        ("1.0", "1.0.0", 0),
        ("1.0.0.post1", "1.0.0", 1),
    ],
)
def test_compare(a, b, expected):
    assert versioning.compare(a, b) == expected


def test_prerelease_detection():
    assert versioning.is_prerelease("2.0.0rc1")
    assert not versioning.is_prerelease("1.5.3")
    with pytest.raises(versioning.InvalidVersion):
        versioning.parse("not-a-version")


def test_fetch_latest_ignores_prerelease_and_yanked():
    rel = {
        "1.5.2": FILES,
        "1.5.3": FILES,
        "2.0.0rc1": FILES,
        "1.6.0": [{"yanked": True}],
        "1.4.0": [],
    }
    assert update.fetch_latest(opener=_opener(rel)) == "1.5.3"
    assert update.fetch_latest(include_pre=True, opener=_opener(rel)) == "2.0.0rc1"


def test_up_to_date_message(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")
    lines = []
    code = update.run(_ns(), out=lines.append, opener=_opener({"1.5.3": FILES}))
    assert code == 0
    assert lines == ["Your SneppX-ALG is already up to date."]


def test_newer_installed_is_up_to_date(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "2.0.0rc1")
    lines = []
    assert update.run(_ns(), out=lines.append, opener=_opener({"1.5.3": FILES})) == 0
    assert lines == [update.UP_TO_DATE]


def test_check_reports_update(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")
    lines = []
    code = update.run(
        _ns(check=True),
        out=lines.append,
        opener=_opener({"1.5.3": FILES, "1.6.0": FILES}),
    )
    assert code == update.EXIT_UPDATE_AVAILABLE
    assert "1.5.3 -> 1.6.0" in lines[0]


def test_update_runs_pip_and_verifies(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")
    monkeypatch.setattr(install, "detect_install_kind", lambda: "pip")
    calls = []

    def runner(cmd, **kw):
        calls.append(cmd)
        out = "1.6.0\n" if "-c" in cmd else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out)

    lines = []
    code = update.run(
        _ns(),
        out=lines.append,
        opener=_opener({"1.5.3": FILES, "1.6.0": FILES}),
        runner=runner,
        platform="linux",
    )
    assert code == 0
    assert calls[0][1:] == ["-m", "pip", "install", "--upgrade", "sneppx-alg==1.6.0"]
    assert lines[-1] == "Updated SneppX-ALG 1.5.3 -> 1.6.0"


def test_failed_verification_is_not_reported_as_success(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")
    monkeypatch.setattr(install, "detect_install_kind", lambda: "pip")
    runner = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="1.5.3\n")
    errs = []
    code = update.run(
        _ns(),
        out=lambda m: None,
        err=errs.append,
        opener=_opener({"1.6.0": FILES}),
        runner=runner,
        platform="linux",
    )
    assert code == 1 and errs


@pytest.mark.parametrize("kind", ["editable", "container", "managed"])
def test_refuses_unsafe_install_kinds(monkeypatch, kind):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")
    monkeypatch.setattr(install, "detect_install_kind", lambda: kind)
    errs = []
    called = []
    code = update.run(
        _ns(),
        out=lambda m: None,
        err=errs.append,
        opener=_opener({"1.6.0": FILES}),
        runner=lambda *a, **k: called.append(a),
    )
    assert code == 1 and errs and not called


def test_dry_run_does_not_execute(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")
    monkeypatch.setattr(install, "detect_install_kind", lambda: "pipx")
    lines, called = [], []
    code = update.run(
        _ns(dry_run=True),
        out=lines.append,
        opener=_opener({"1.6.0": FILES}),
        runner=lambda *a, **k: called.append(a),
    )
    assert code == 0 and not called
    assert lines[0] == "Would run: pipx install --force sneppx-alg==1.6.0"


def test_network_failure_is_clean(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")

    def boom(request, timeout=10):
        raise OSError("offline")

    errs = []
    assert update.run(_ns(), out=print, err=errs.append, opener=boom) == 1
    assert "offline" in errs[0]


def test_json_output(monkeypatch):
    monkeypatch.setattr(install, "installed_version", lambda: "1.5.3")
    lines = []
    update.run(_ns(json=True), out=lines.append, opener=_opener({"1.5.3": FILES}))
    assert json.loads(lines[0])["status"] == "up-to-date"


def test_version_command_and_flag():
    lines = []
    assert cli_main.main(["version"], out=lines.append) == 0
    assert lines[0].startswith("SneppX-ALG ")
    lines = []
    assert cli_main.main(["--version"], out=lines.append) == 0
    assert lines[0].startswith("SneppX-ALG ")


def test_info_and_doctor_json():
    lines = []
    assert cli_main.main(["info", "--json"], out=lines.append) == 0
    assert json.loads(lines[0])["license"] == "MIT OR Apache-2.0"
    lines = []
    cli_main.main(["doctor", "--json"], out=lines.append)
    assert any(c["check"] == "python" for c in json.loads(lines[0]))


def test_upgrade_command_shapes():
    assert install.upgrade_command("uv-tool", "1.0.0") == [
        "uv",
        "tool",
        "install",
        "--force",
        "sneppx-alg==1.0.0",
    ]
    assert install.upgrade_command("editable", "1.0.0") is None
