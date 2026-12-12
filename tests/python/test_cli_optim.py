import importlib
import json

import pytest

cli_main = importlib.import_module("SneppX_ALG.cli.main")

NAMES = [
    "sgd",
    "nesterov_sgd",
    "adam",
    "adamw",
    "nadam",
    "adamax",
    "rmsprop",
    "adagrad",
    "adadelta",
    "rprop",
    "asgd",
]


def _run(*argv):
    lines = []
    code = cli_main.main(list(argv), out=lines.append)
    return code, lines


def _losses(*argv):
    code, lines = _run("optim", "run", *argv, "--json")
    assert code == 0
    return json.loads(lines[0])["loss"]


def test_list_covers_every_optimizer():
    from SneppX_ALG.cli.groups.optim_cmds import OPTIMIZERS

    code, lines = _run("optim", "list", "--json")
    assert code == 0 and len(json.loads(lines[0])) == len(OPTIMIZERS) == len(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_describe_every_optimizer(name):
    code, lines = _run("optim", "describe", name, "--json")
    assert code == 0 and json.loads(lines[0])["name"] == name


@pytest.mark.parametrize("name", NAMES)
def test_every_optimizer_reduces_a_quadratic(name):
    losses = _losses(name, "--objective", "quadratic", "--steps", "200", "--lr", "0.1")
    assert losses[-1] < losses[0]


def test_sgd_matches_closed_form():
    losses = _losses("sgd", "--objective", "quadratic", "--steps", "10", "--lr", "0.1")
    expected = 0.5 * (3.0**2 + 2.0**2) * (0.9**10) ** 2
    assert losses[-1] == pytest.approx(expected, rel=1e-9)


def test_sgd_momentum_and_set_option():
    plain = _losses("sgd", "--steps", "30", "--lr", "0.05")
    momentum = _losses("sgd", "--steps", "30", "--lr", "0.05", "--set", "momentum=0.9")
    assert momentum[-1] != plain[-1]


def test_adam_converges_on_ellipse():
    losses = _losses("adam", "--objective", "ellipse", "--steps", "500", "--lr", "0.1")
    assert losses[-1] < 0.01 * losses[0]


def test_rosenbrock_improves_with_adam():
    losses = _losses(
        "adam", "--objective", "rosenbrock", "--steps", "2000", "--lr", "0.02"
    )
    assert losses[-1] < losses[0]


def test_compare_orders_by_final_loss():
    code, lines = _run(
        "optim",
        "compare",
        "sgd",
        "adam",
        "--objective",
        "quadratic",
        "--steps",
        "50",
        "--lr",
        "0.1",
        "--json",
    )
    rows = json.loads(lines[0])
    assert code == 0 and rows[0]["final"] <= rows[1]["final"]


def test_tuple_setting_for_betas():
    code, lines = _run(
        "optim", "run", "adam", "--steps", "5", "--set", "betas=0.8,0.9", "--json"
    )
    assert code == 0 and len(json.loads(lines[0])["loss"]) == 6


def test_text_output_and_errors(capsys):
    code, lines = _run("optim", "run", "sgd", "--steps", "20", "--every", "10")
    assert code == 0 and len(lines) == 3
    for argv in (
        ("optim", "describe", "nope"),
        ("optim", "run", "sgd", "--set", "oops"),
        ("optim", "run", "sgd", "--set", "bogus=1"),
        ("optim", "run", "sgd", "--objective", "rosenbrock", "--start", "1", "2", "3"),
    ):
        with pytest.raises(SystemExit):
            _run(*argv)
