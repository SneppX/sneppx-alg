"""Tests for scripts/sync_version.py (version scheme and spelling)."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "sync_version.py"
_spec = importlib.util.spec_from_file_location("sync_version", _PATH)
sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sv)


@pytest.mark.parametrize(
    "semver,pep440",
    [
        ("1.5.3", "1.5.3"),
        ("2.0.0-alpha.1", "2.0.0a1"),
        ("2.0.0-beta.2", "2.0.0b2"),
        ("2.0.0-rc.1", "2.0.0rc1"),
        ("10.20.30-rc.12", "10.20.30rc12"),
    ],
)
def test_pep440_spelling(semver, pep440):
    assert sv.to_pep440(semver) == pep440


@pytest.mark.parametrize(
    "bad",
    ["", "1.5", "v1.5.3", "1.5.3rc1", "1.5.3-rc1", "1.5.3-gamma.1", "1.5.3-rc.0x"],
)
def test_invalid_versions_rejected(bad):
    with pytest.raises(ValueError):
        sv.parse(bad)


def test_numeric_spelling_for_cmake():
    assert sv.to_numeric("2.0.0-beta.3") == "2.0.0"


def test_bump_stable():
    assert sv.bump("1.5.3", "patch") == "1.5.4"
    assert sv.bump("1.5.3", "minor") == "1.6.0"
    assert sv.bump("1.5.3", "major") == "2.0.0"


def test_bump_refuses_prerelease():
    with pytest.raises(ValueError):
        sv.bump("2.0.0-alpha.1", "patch")


def test_pre_progression():
    assert sv.next_pre("2.0.0-alpha.1", "alpha") == "2.0.0-alpha.2"
    assert sv.next_pre("2.0.0-alpha.3", "beta") == "2.0.0-beta.1"
    assert sv.next_pre("2.0.0-beta.2", "rc") == "2.0.0-rc.1"


def test_pre_refuses_backwards_and_stable():
    with pytest.raises(ValueError):
        sv.next_pre("2.0.0-rc.1", "beta")
    with pytest.raises(ValueError):
        sv.next_pre("1.5.3", "alpha")
    with pytest.raises(ValueError):
        sv.next_pre("2.0.0-alpha.1", "gamma")


def test_release_drops_suffix():
    assert sv.release("2.0.0-rc.2") == "2.0.0"
    assert sv.release("1.5.3") == "1.5.3"


def test_semver_precedence_matches_pep440_order():
    order = ["2.0.0-alpha.1", "2.0.0-alpha.2", "2.0.0-beta.1", "2.0.0-rc.1", "2.0.0"]
    packaging = pytest.importorskip("packaging.version")
    parsed = [packaging.Version(sv.to_pep440(v)) for v in order]
    assert parsed == sorted(parsed)
