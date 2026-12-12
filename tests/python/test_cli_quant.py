import importlib
import json

import numpy as np
import pytest

cli_main = importlib.import_module("SneppX_ALG.cli.main")

STORABLE = ["int8_sym", "int8_asym", "int8_channel", "int4_sym"]


def _run(*argv):
    lines = []
    code = cli_main.main(list(argv), out=lines.append)
    return code, lines


def _error(scheme, *extra):
    code, lines = _run("quant", "error", scheme, "--json", *extra)
    assert code == 0
    return json.loads(lines[0])


def test_list_marks_storable_schemes():
    code, lines = _run("quant", "list", "--json")
    rows = {r["name"]: r for r in json.loads(lines[0])}
    assert code == 0 and {n for n, r in rows.items() if r["storable"]} == set(STORABLE)


@pytest.mark.parametrize(
    "scheme", ["int8_sym", "int8_asym", "int8_channel", "int4_sym", "gptq4", "gptq8"]
)
def test_error_runs_for_every_scheme(scheme):
    result = _error(scheme, "--shape", "16", "32")
    assert result["snr_db"] > 5 and result["compression_ratio"] > 1.5


def test_more_bits_means_less_error():
    shape = ("--shape", "32", "64")
    assert (
        _error("int8_sym", *shape)["snr_db"] > _error("int4_sym", *shape)["snr_db"] + 15
    )
    assert _error("gptq8", *shape)["snr_db"] > _error("gptq4", *shape)["snr_db"]


def test_int8_sym_snr_is_high_on_normal_data():
    assert _error("int8_sym", "--shape", "64", "128")["snr_db"] > 35


def test_per_channel_beats_per_tensor_on_row_scaled_weights():
    shape = ("--shape", "6", "64", "--dist", "rowscaled")
    assert _error("int8_channel", *shape)["mse"] < _error("int8_sym", *shape)["mse"]


def test_asymmetric_handles_positive_only_data():
    shape = ("--shape", "32", "32", "--dist", "positive")
    assert _error("int8_asym", *shape)["snr_db"] > 35


def test_seed_is_reproducible_and_changes_with_seed():
    assert _error("int8_sym", "--seed", "3") == _error("int8_sym", "--seed", "3")
    assert _error("int8_sym", "--seed", "3") != _error("int8_sym", "--seed", "4")


def test_compare_is_sorted_best_first_and_skips_unsupported():
    code, lines = _run("quant", "compare", "--shape", "9", "9", "--json")
    rows = json.loads(lines[0])
    skipped = [r for r in rows if "skipped" in r]
    assert code == 0 and [r["scheme"] for r in skipped] == ["int4_sym"]
    snrs = [r["snr_db"] for r in rows if "snr_db" in r]
    assert snrs == sorted(snrs, reverse=True)


@pytest.mark.parametrize("scheme", STORABLE)
def test_apply_then_restore_round_trip(tmp_path, scheme):
    source = np.random.default_rng(5).standard_normal((8, 16)).astype(np.float32)
    src, packed, back = tmp_path / "w.npy", tmp_path / "w.npz", tmp_path / "back.npy"
    np.save(src, source)
    code, lines = _run(
        "quant", "apply", scheme, str(src), "--output", str(packed), "--json"
    )
    applied = json.loads(lines[0])
    assert code == 0 and applied["compression_ratio"] > 1.5
    assert _run("quant", "restore", str(packed), "--output", str(back))[0] == 0
    restored = np.load(back)
    assert restored.shape == source.shape and restored.dtype == np.float32
    mse = float(np.mean((restored - source) ** 2))
    assert mse == pytest.approx(applied["mse"], rel=1e-4)


def test_errors_exit_cleanly(tmp_path):
    odd = tmp_path / "odd.npy"
    np.save(odd, np.ones((3, 3), dtype=np.float32))
    text = tmp_path / "bad.npz"
    text.write_bytes(b"not a npz")
    for argv in (
        ("quant", "error", "nope"),
        ("quant", "error", "int8_sym", "--shape", "0", "4"),
        ("quant", "error", "int4_sym", "--shape", "3", "3"),
        ("quant", "error", "int8_channel", "--shape", "8"),
        ("quant", "apply", "gptq4", str(odd), "--output", str(tmp_path / "x.npz")),
        ("quant", "apply", "int4_sym", str(odd), "--output", str(tmp_path / "x.npz")),
        (
            "quant",
            "apply",
            "int8_sym",
            str(tmp_path / "missing.npy"),
            "--output",
            str(tmp_path / "x.npz"),
        ),
        ("quant", "restore", str(text), "--output", str(tmp_path / "x.npy")),
    ):
        with pytest.raises(SystemExit):
            _run(*argv)


def test_text_output():
    code, lines = _run("quant", "error", "int8_sym", "--shape", "8", "8")
    assert code == 0 and "dB" in lines[0]
