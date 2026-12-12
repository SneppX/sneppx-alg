import importlib
import json

import numpy as np
import pytest

cli_main = importlib.import_module("SneppX_ALG.cli.main")


def _run(*argv):
    lines = []
    code = cli_main.main(list(argv), out=lines.append)
    return code, lines


@pytest.fixture
def ckpt(tmp_path):
    path = str(tmp_path / "a.sneppx")
    code, _ = _run(
        "ckpt",
        "create",
        path,
        "--shape",
        "3",
        "4",
        "--fill",
        "random",
        "--seed",
        "1",
        "--meta",
        "step=10",
        "--meta",
        "note=hello",
    )
    assert code == 0
    return path


def test_create_then_inspect(ckpt):
    code, lines = _run("ckpt", "inspect", ckpt, "--json")
    info = json.loads(lines[0])
    assert code == 0 and info["tensors"] == [
        {"index": 0, "shape": [3, 4], "dtype": "float32", "bytes": 48}
    ]
    assert (
        info["metadata_keys"] == ["note", "step"]
        and info["has_signature_record"] is False
    )


def test_inspect_text_output(ckpt):
    code, lines = _run("ckpt", "inspect", ckpt)
    assert code == 0 and any("float32" in line for line in lines)


def test_meta_round_trip(ckpt):
    code, lines = _run("ckpt", "meta", ckpt, "--json")
    assert json.loads(lines[0]) == {"note": "hello", "step": "10"}


def test_verify_structure(ckpt):
    code, lines = _run("ckpt", "verify", ckpt, "--json")
    result = json.loads(lines[0])
    assert code == 0 and result["ok"] and result["signature_verified"] is False


def test_verify_with_key_rejects_unsigned_file(ckpt):
    with pytest.raises(SystemExit):
        _run("ckpt", "verify", ckpt, "--public-key", "00" * 32)


def test_verify_rejects_bad_hex_missing_and_truncated(ckpt, tmp_path):
    with pytest.raises(SystemExit):
        _run("ckpt", "verify", ckpt, "--public-key", "zz")
    with pytest.raises(SystemExit):
        _run("ckpt", "verify", str(tmp_path / "missing.sneppx"))
    data = open(ckpt, "rb").read()
    broken = tmp_path / "broken.sneppx"
    broken.write_bytes(data[:-5])
    with pytest.raises(SystemExit):
        _run("ckpt", "verify", str(broken))
    garbage = tmp_path / "garbage.sneppx"
    garbage.write_bytes(b"not a checkpoint" * 20)
    with pytest.raises(SystemExit):
        _run("ckpt", "inspect", str(garbage))


def test_export_matches_created_values(ckpt, tmp_path):
    out_path = str(tmp_path / "t.npy")
    code, _ = _run("ckpt", "export", ckpt, "--output", out_path)
    expected = (np.random.default_rng(1).standard_normal((3, 4)) * 10).astype("float32")
    assert code == 0 and np.array_equal(np.load(out_path), expected)
    with pytest.raises(SystemExit):
        _run("ckpt", "export", ckpt, "--index", "5", "--output", out_path)


def test_diff_identical_and_different(ckpt, tmp_path):
    same = str(tmp_path / "same.sneppx")
    _run(
        "ckpt",
        "create",
        same,
        "--shape",
        "3",
        "4",
        "--fill",
        "random",
        "--seed",
        "1",
        "--meta",
        "step=10",
        "--meta",
        "note=hello",
    )
    code, lines = _run("ckpt", "diff", ckpt, same, "--json")
    assert code == 0 and json.loads(lines[0])["identical"] is True
    other = str(tmp_path / "other.sneppx")
    _run(
        "ckpt",
        "create",
        other,
        "--shape",
        "3",
        "4",
        "--fill",
        "random",
        "--seed",
        "2",
        "--meta",
        "step=11",
    )
    code, lines = _run("ckpt", "diff", ckpt, other, "--json")
    result = json.loads(lines[0])
    assert code == 1 and result["tensors"][0]["status"] == "values differ"
    assert "step" in result["metadata_changed"]


def test_diff_detects_layout_change(ckpt, tmp_path):
    other = str(tmp_path / "wide.sneppx")
    _run(
        "ckpt",
        "create",
        other,
        "--shape",
        "2",
        "6",
        "--meta",
        "step=10",
        "--meta",
        "note=hello",
    )
    code, lines = _run("ckpt", "diff", ckpt, other, "--json")
    assert (
        code == 1 and json.loads(lines[0])["tensors"][0]["status"] == "layout differs"
    )


@pytest.mark.parametrize(
    "dtype", ["float32", "float64", "float16", "int32", "int64", "uint8"]
)
def test_every_dtype_round_trips(tmp_path, dtype):
    path = str(tmp_path / f"{dtype}.sneppx")
    assert (
        _run(
            "ckpt", "create", path, "--shape", "5", "--dtype", dtype, "--fill", "ones"
        )[0]
        == 0
    )
    out_path = str(tmp_path / f"{dtype}.npy")
    assert _run("ckpt", "export", path, "--output", out_path)[0] == 0
    loaded = np.load(out_path)
    assert loaded.dtype == np.dtype(dtype) and loaded.tolist() == [1] * 5


def test_dtypes_and_create_validation(tmp_path):
    code, lines = _run("ckpt", "dtypes", "--json")
    assert code == 0 and {"code": 0, "dtype": "float32"} in json.loads(lines[0])
    with pytest.raises(SystemExit):
        _run(
            "ckpt",
            "create",
            str(tmp_path / "x"),
            "--shape",
            "2",
            "--dtype",
            "complex64",
        )
    with pytest.raises(SystemExit):
        _run("ckpt", "create", str(tmp_path / "x"), "--shape", "2", "--meta", "oops")
