"""Tests for optional and version-restricted storage dependencies."""

import builtins
import sys

import pytest

from model_hub.storage.backend import (
    LocalStorageBackend,
    S3StorageBackend,
    StorageConfig,
    _require_s3_python_support,
)


def test_s3_storage_rejects_python_39():
    with pytest.raises(RuntimeError, match=r"Python >=3\.10"):
        _require_s3_python_support((3, 9, 25))


@pytest.mark.skipif(
    sys.version_info < (3, 10),
    reason="S3 support requires Python 3.10 or newer",
)
def test_s3_storage_reports_missing_optional_extra(monkeypatch, tmp_path):
    original_import = builtins.__import__

    def import_without_s3_sdk(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "boto3" or name.startswith("botocore"):
            raise ImportError("S3 SDK intentionally unavailable")
        return original_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", import_without_s3_sdk)

    with pytest.raises(RuntimeError, match=r"sneppx-hub\[s3\]"):
        S3StorageBackend(StorageConfig(backend="s3", base_path=str(tmp_path)))


def test_local_storage_does_not_require_s3_sdk(tmp_path):
    backend = LocalStorageBackend(StorageConfig(base_path=str(tmp_path)))

    assert backend.backend_name == "local"
