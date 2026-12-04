"""Security regression tests for local credential storage."""

import argparse
import importlib
import os
import stat

import pytest

from SneppX_ALG.interface_bindings.api_key_store import ApiKeyStore

hub_cli = importlib.import_module("model_hub.cli.main")


class _FakeHubClient:
    def __init__(self):
        self.request = None

    def _request(self, method, path, data=None):
        self.request = (method, path, data)
        return {"access_token": "test-access-token"}


def test_hub_login_prompts_and_stores_token_privately(monkeypatch, tmp_path):
    cache_dir = tmp_path / "hub-cache"
    client = _FakeHubClient()
    monkeypatch.setenv("SNEPPX_HUB_CACHE", str(cache_dir))
    monkeypatch.setattr(hub_cli, "_ensure_client", lambda: client)
    monkeypatch.setattr(hub_cli.getpass, "getpass", lambda prompt: "prompted-password")

    hub_cli.cmd_login(argparse.Namespace(username="alice", password=None))

    assert client.request[2]["password"] == "prompted-password"
    token_path = cache_dir / "token"
    assert token_path.read_text(encoding="utf-8") == "test-access-token"
    if os.name != "nt":
        assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600


def test_hub_token_reader_hardens_legacy_token_permissions(monkeypatch, tmp_path):
    cache_dir = tmp_path / "hub-cache"
    cache_dir.mkdir()
    token_path = cache_dir / "token"
    token_path.write_text("legacy-token", encoding="utf-8")
    if os.name != "nt":
        token_path.chmod(0o644)
        cache_dir.chmod(0o755)
    monkeypatch.setenv("SNEPPX_HUB_CACHE", str(cache_dir))

    assert hub_cli._get_api_key() == "legacy-token"
    if os.name != "nt":
        assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(cache_dir.stat().st_mode) == 0o700


def test_hub_token_reader_rejects_symlink(monkeypatch, tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX symlink semantics are required for this test")
    cache_dir = tmp_path / "hub-cache"
    cache_dir.mkdir()
    target = tmp_path / "target"
    target.write_text("do-not-read", encoding="utf-8")
    (cache_dir / "token").symlink_to(target)
    monkeypatch.setenv("SNEPPX_HUB_CACHE", str(cache_dir))

    with pytest.raises(PermissionError, match="symlink"):
        hub_cli._get_api_key()
    assert target.read_text(encoding="utf-8") == "do-not-read"


def test_api_key_database_is_created_with_private_permissions(tmp_path):
    db_path = tmp_path / "private" / "api_keys.db"
    store = ApiKeyStore(str(db_path))
    try:
        assert db_path.exists()
        if os.name != "nt":
            assert stat.S_IMODE(db_path.stat().st_mode) == 0o600
            assert stat.S_IMODE(db_path.parent.stat().st_mode) == 0o700
    finally:
        store._get_conn().close()


def test_api_key_database_rejects_symlink(tmp_path):
    if os.name == "nt":
        pytest.skip("POSIX symlink semantics are required for this test")
    target = tmp_path / "target.db"
    target.write_text("do-not-overwrite", encoding="utf-8")
    link = tmp_path / "api_keys.db"
    link.symlink_to(target)

    with pytest.raises(PermissionError, match="symlink"):
        ApiKeyStore(str(link))
    assert target.read_text(encoding="utf-8") == "do-not-overwrite"


def test_api_key_store_supports_in_memory_database():
    store = ApiKeyStore(":memory:")
    try:
        assert store._get_conn().execute("SELECT 1").fetchone()[0] == 1
    finally:
        store._get_conn().close()
