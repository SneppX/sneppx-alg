"""``sneppx-alg init``: inspect and sample the parameter initializers."""

import argparse
import inspect
import json

import numpy as np

NAME = "init"
HELP = "parameter initializers (list, describe, sample, gain, fan)"

INITIALIZERS = {
    "zeros_": ("Fill with 0.", "w = 0"),
    "ones_": ("Fill with 1.", "w = 1"),
    "constant_": ("Fill with a constant value.", "w = val"),
    "eye_": ("Identity matrix (2-D tensors only).", "w[i, j] = 1 if i == j else 0"),
    "uniform_": ("Uniform random values in [a, b).", "w ~ U(a, b)"),
    "normal_": ("Normal random values.", "w ~ N(mean, std^2)"),
    "xavier_uniform_": (
        "Glorot uniform; keeps activation variance steady for tanh or linear layers.",
        "w ~ U(-g*sqrt(6/(fan_in+fan_out)), +g*sqrt(6/(fan_in+fan_out)))",
    ),
    "xavier_normal_": (
        "Glorot normal.",
        "w ~ N(0, (g*sqrt(2/(fan_in+fan_out)))^2)",
    ),
    "kaiming_uniform_": (
        "He uniform; suited to ReLU-family layers.",
        "w ~ U(-b, b), b = gain*sqrt(3/fan)",
    ),
    "kaiming_normal_": (
        "He normal; suited to ReLU-family layers.",
        "w ~ N(0, (gain/sqrt(fan))^2)",
    ),
    "orthogonal_": (
        "Orthogonal matrix from a QR decomposition, scaled by gain.",
        "w = gain * Q, where Q R = random normal matrix",
    ),
}

_NEEDS = {
    "constant_": ("val",),
}


def _module():
    from SneppX_ALG.interface_bindings import init

    return init


def _name(raw):
    name = raw if raw.endswith("_") else raw + "_"
    if name not in INITIALIZERS:
        raise SystemExit(
            f"unknown initializer {raw!r}; run 'sneppx-alg init list' to see the options"
        )
    return name


def _shape(values):
    shape = tuple(int(v) for v in values)
    if any(v < 0 for v in shape):
        raise SystemExit("shape values must be non-negative")
    return shape


def cmd_list(args, out):
    if args.json:
        out(json.dumps([{"name": n, "summary": d[0]} for n, d in INITIALIZERS.items()]))
    else:
        width = max(len(n) for n in INITIALIZERS)
        for name, (summary, _) in INITIALIZERS.items():
            out(f"{name.ljust(width)}  {summary}")
    return 0


def cmd_describe(args, out):
    name = _name(args.name)
    func = getattr(_module(), name)
    summary, formula = INITIALIZERS[name]
    info = {
        "name": name,
        "summary": summary,
        "formula": formula,
        "signature": f"{name}{inspect.signature(func)}",
    }
    if args.json:
        out(json.dumps(info))
    else:
        out(f"{name}: {summary}")
        out(f"Formula:   {formula}")
        out(f"Signature: {info['signature']}")
        out(f"Example:   sneppx-alg init sample {name.rstrip('_')} --shape 64 128")
    return 0


def cmd_sample(args, out):
    mod = _module()
    from SneppX_ALG.interface_bindings.tensor import Tensor

    name = _name(args.name)
    shape = _shape(args.shape)
    if args.seed is not None:
        np.random.seed(args.seed)
    tensor = Tensor(np.zeros(shape, dtype=np.float32))
    func = getattr(mod, name)
    kwargs = {}
    if args.gain is not None and name in (
        "xavier_uniform_",
        "xavier_normal_",
        "orthogonal_",
    ):
        kwargs["gain"] = args.gain
    if name == "constant_":
        kwargs["val"] = args.value if args.value is not None else 0.0
    if name in ("uniform_",):
        kwargs.update(a=args.low, b=args.high)
    if name == "normal_":
        kwargs.update(mean=args.mean, std=args.std)
    if name.startswith("kaiming"):
        kwargs.update(mode=args.mode, nonlinearity=args.nonlinearity)
    try:
        func(tensor, **kwargs)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}")
    data = np.asarray(tensor.data, dtype=np.float64)
    stats = {
        "initializer": name,
        "shape": list(shape),
        "mean": float(data.mean()) if data.size else 0.0,
        "std": float(data.std()) if data.size else 0.0,
        "min": float(data.min()) if data.size else 0.0,
        "max": float(data.max()) if data.size else 0.0,
    }
    if args.show:
        stats["values"] = data.round(6).tolist()
    if args.json:
        out(json.dumps(stats))
    else:
        for key in ("initializer", "shape", "mean", "std", "min", "max"):
            value = stats[key]
            out(
                f"{key}: {value:.6g}" if isinstance(value, float) else f"{key}: {value}"
            )
        if args.show:
            out(str(data.round(4)))
    return 0


def cmd_gain(args, out):
    gain = _module().calculate_gain(args.nonlinearity, args.param)
    if args.json:
        out(json.dumps({"nonlinearity": args.nonlinearity, "gain": gain}))
    else:
        out(f"{gain:.6g}")
    return 0


def cmd_fan(args, out):
    fan_in, fan_out = _module()._calculate_fan_in_and_fan_out(_shape(args.shape))
    if args.json:
        out(
            json.dumps(
                {
                    "shape": list(_shape(args.shape)),
                    "fan_in": fan_in,
                    "fan_out": fan_out,
                }
            )
        )
    else:
        out(f"fan_in: {fan_in}")
        out(f"fan_out: {fan_out}")
    return 0


def register(subparsers):
    group = subparsers.add_parser(NAME, help=HELP, description=HELP)
    sub = group.add_subparsers(dest="init_command", metavar="<subcommand>")
    group.set_defaults(func=lambda args, out: (group.print_help(), 0)[1])

    p = sub.add_parser("list", help="list the available initializers")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("describe", help="explain one initializer")
    p.add_argument("name", help="for example xavier_uniform")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("sample", help="initialize a tensor and show its statistics")
    p.add_argument("name", help="for example kaiming_normal")
    p.add_argument(
        "--shape", nargs="+", required=True, metavar="N", help="tensor shape"
    )
    p.add_argument("--seed", type=int, help="seed for reproducible output")
    p.add_argument("--gain", type=float, help="gain for xavier and orthogonal")
    p.add_argument("--value", type=float, help="value for constant")
    p.add_argument("--low", type=float, default=0.0, help="lower bound for uniform")
    p.add_argument("--high", type=float, default=1.0, help="upper bound for uniform")
    p.add_argument("--mean", type=float, default=0.0, help="mean for normal")
    p.add_argument("--std", type=float, default=1.0, help="std for normal")
    p.add_argument("--mode", choices=("fan_in", "fan_out"), default="fan_in")
    p.add_argument("--nonlinearity", default="leaky_relu", help="for kaiming")
    p.add_argument("--show", action="store_true", help="also print the values")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("gain", help="recommended gain for a nonlinearity")
    p.add_argument("nonlinearity", help="relu, tanh, sigmoid, leaky_relu, selu, linear")
    p.add_argument("--param", type=float, help="negative slope for leaky_relu")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_gain)

    p = sub.add_parser("fan", help="fan-in and fan-out of a shape")
    p.add_argument(
        "--shape", nargs="+", required=True, metavar="N", help="tensor shape"
    )
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_fan)
