import importlib
import json
import math

import pytest

cli_main = importlib.import_module("SneppX_ALG.cli.main")


def _run(*argv):
    lines = []
    code = cli_main.main(list(argv), out=lines.append)
    return code, lines


def _curve(name, *extra, steps="100", lr="0.1"):
    code, lines = _run(
        "sched", "curve", name, "--lr", lr, "--steps", steps, "--json", *extra
    )
    assert code == 0
    return json.loads(lines[0])["lr"]


def test_list_matches_scheduler_factory():
    from SneppX_ALG.cli.groups.sched_cmds import SCHEDULERS

    code, lines = _run("sched", "list", "--json")
    assert code == 0 and len(json.loads(lines[0])) == len(SCHEDULERS)


@pytest.mark.parametrize(
    "name",
    [
        "step",
        "exponential",
        "cosine",
        "cosine_warm_restarts",
        "warmup_constant",
        "linear_warmup_cosine",
        "polynomial",
        "onecycle",
        "reduce_on_plateau",
        "tri_stage",
        "cosine_warmup",
    ],
)
def test_describe_every_scheduler(name):
    code, lines = _run("sched", "describe", name, "--json")
    assert code == 0 and json.loads(lines[0])["name"] == name


def test_step_curve():
    lrs = _curve("step", "--set", "step_size=10", "--set", "gamma=0.5")
    assert (
        lrs[0] == pytest.approx(0.1)
        and lrs[10] == pytest.approx(0.05)
        and lrs[25] == pytest.approx(0.025)
    )


def test_exponential_curve():
    lrs = _curve("exponential", "--set", "gamma=0.9", steps="10")
    assert lrs[5] == pytest.approx(0.1 * 0.9**5)


def test_cosine_curve_midpoint_and_end():
    lrs = _curve("cosine", "--set", "T_max=100", steps="101")
    assert lrs[50] == pytest.approx(0.05) and lrs[100] == pytest.approx(0.0, abs=1e-12)


def test_linear_warmup_cosine_warms_up_then_decays():
    lrs = _curve(
        "linear_warmup_cosine", "--set", "total_steps=100", "--set", "warmup_steps=10"
    )
    assert lrs[0] == pytest.approx(0.01) and lrs[9] == pytest.approx(0.1)
    assert lrs[10] == pytest.approx(0.1) and lrs[-1] < lrs[10]


def test_onecycle_starts_low_peaks_and_ends_low():
    lrs = _curve("onecycle", "--set", "max_lr=1.0", "--set", "total_steps=100")
    assert lrs[0] == pytest.approx(1.0 / 25) and max(lrs) <= 1.0 + 1e-9
    assert lrs[-1] < lrs[30]


def test_polynomial_reaches_end_value():
    lrs = _curve(
        "polynomial", "--set", "total_steps=50", "--set", "power=1", steps="51"
    )
    assert lrs[50] == pytest.approx(0.0, abs=1e-12) and lrs[25] == pytest.approx(0.05)


def test_warmup_constant_and_tri_stage():
    lrs = _curve("warmup_constant", "--set", "warmup_steps=5", steps="10")
    assert lrs[4] == pytest.approx(0.1) and lrs[9] == pytest.approx(0.1)
    lrs = _curve("tri_stage", "--set", "total_steps=100", steps="100")
    assert lrs[50] == pytest.approx(0.1) and lrs[-1] < 0.01


def test_warm_restarts_returns_to_peak():
    lrs = _curve("cosine_warm_restarts", "--set", "T_0=10", steps="25")
    assert lrs[10] == pytest.approx(0.1) and lrs[20] == pytest.approx(0.1)


def test_plateau_reduces_after_patience():
    code, lines = _run(
        "sched",
        "curve",
        "reduce_on_plateau",
        "--lr",
        "0.1",
        "--set",
        "patience=2",
        "--set",
        "factor=0.5",
        "--metrics",
        "1",
        "1",
        "1",
        "1",
        "1",
        "1",
        "--json",
    )
    lrs = json.loads(lines[0])["lr"]
    assert lrs[0] == pytest.approx(0.1) and lrs[-1] == pytest.approx(0.05)


def test_errors_exit_cleanly():
    for argv in (
        ("sched", "describe", "nope"),
        ("sched", "curve", "step", "--lr", "0.1"),
        ("sched", "curve", "reduce_on_plateau"),
        ("sched", "curve", "step", "--set", "oops"),
    ):
        with pytest.raises(SystemExit):
            _run(*argv)


def test_text_curve_and_plot_output():
    code, lines = _run(
        "sched",
        "curve",
        "cosine",
        "--set",
        "T_max=10",
        "--steps",
        "11",
        "--every",
        "5",
        "--plot",
    )
    assert code == 0 and len(lines) == 3 and "#" in lines[0]
