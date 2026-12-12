import importlib
import json

import numpy as np
import pytest

cli_main = importlib.import_module("SneppX_ALG.cli.main")


def _run(*argv):
    lines = []
    code = cli_main.main(list(argv), out=lines.append)
    return code, lines


def test_init_list_covers_every_public_initializer():
    from SneppX_ALG.interface_bindings import init as init_mod
    from SneppX_ALG.cli.groups.init_cmds import INITIALIZERS

    public = {n for n in init_mod.__all__ if n.endswith("_") and not n.startswith("_")}
    assert public == set(INITIALIZERS)
    code, lines = _run("init", "list", "--json")
    assert code == 0 and len(json.loads(lines[0])) == len(INITIALIZERS)


@pytest.mark.parametrize(
    "name",
    [
        "zeros",
        "ones",
        "constant",
        "uniform",
        "normal",
        "xavier_uniform",
        "xavier_normal",
        "kaiming_uniform",
        "kaiming_normal",
        "orthogonal",
        "eye",
    ],
)
def test_init_describe_and_sample_every_initializer(name):
    code, lines = _run("init", "describe", name, "--json")
    assert code == 0 and json.loads(lines[0])["name"] == name + "_"
    code, lines = _run(
        "init", "sample", name, "--shape", "8", "8", "--seed", "1", "--json"
    )
    assert code == 0
    assert json.loads(lines[0])["shape"] == [8, 8]


def test_xavier_uniform_matches_theory():
    code, lines = _run(
        "init",
        "sample",
        "xavier_uniform",
        "--shape",
        "200",
        "300",
        "--seed",
        "0",
        "--json",
    )
    stats = json.loads(lines[0])
    bound = (6.0 / 500) ** 0.5
    assert abs(stats["max"]) <= bound + 1e-6 and abs(stats["min"]) <= bound + 1e-6
    assert abs(stats["mean"]) < 0.01


def test_seed_is_reproducible():
    a = _run("init", "sample", "normal", "--shape", "4", "4", "--seed", "7", "--json")[
        1
    ][0]
    b = _run("init", "sample", "normal", "--shape", "4", "4", "--seed", "7", "--json")[
        1
    ][0]
    assert a == b


def test_eye_and_constant_values():
    code, lines = _run("init", "sample", "eye", "--shape", "3", "3", "--show", "--json")
    assert json.loads(lines[0])["values"] == np.eye(3).tolist()
    code, lines = _run(
        "init", "sample", "constant", "--shape", "2", "--value", "2.5", "--json"
    )
    assert json.loads(lines[0])["mean"] == 2.5


def test_gain_and_fan():
    code, lines = _run("init", "gain", "relu", "--json")
    assert abs(json.loads(lines[0])["gain"] - 2**0.5) < 1e-9
    code, lines = _run("init", "fan", "--shape", "16", "3", "5", "5", "--json")
    assert json.loads(lines[0]) == {
        "shape": [16, 3, 5, 5],
        "fan_in": 75,
        "fan_out": 400,
    }


def test_unknown_initializer_and_bad_eye_shape_exit_cleanly():
    with pytest.raises(SystemExit):
        _run("init", "describe", "nope")
    with pytest.raises(SystemExit):
        _run("init", "sample", "eye", "--shape", "3")


def test_init_without_subcommand_prints_help(capsys):
    code, _ = _run("init")
    assert code == 0 and "describe" in capsys.readouterr().out
