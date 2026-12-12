"""``sneppx-alg optim``: run and compare optimizers on small test functions."""

import inspect
import json

import numpy as np

NAME = "optim"
HELP = "optimizers (list, describe, run, compare)"

OPTIMIZERS = {
    "sgd": (
        "SGD",
        "Stochastic gradient descent with optional momentum, dampening and Nesterov.",
    ),
    "nesterov_sgd": (
        "NesterovSGD",
        "SGD with Nesterov momentum (momentum 0.9 by default).",
    ),
    "adam": ("Adam", "Adaptive moments with bias correction."),
    "adamw": ("AdamW", "Adam with decoupled weight decay."),
    "nadam": ("NAdam", "Adam with Nesterov momentum."),
    "adamax": ("Adamax", "Adam variant based on the infinity norm."),
    "rmsprop": (
        "RMSprop",
        "Divides the gradient by a running average of its magnitude.",
    ),
    "adagrad": (
        "Adagrad",
        "Per-parameter rates that shrink with accumulated squared gradients.",
    ),
    "adadelta": (
        "Adadelta",
        "Adagrad variant with a decaying window and no manual rate tuning.",
    ),
    "rprop": (
        "Rprop",
        "Resilient backpropagation: adapts a step size per parameter from gradient signs.",
    ),
    "asgd": ("ASGD", "Averaged stochastic gradient descent."),
}


def _quadratic(x):
    return 0.5 * float(np.sum(x**2)), x.copy()


def _ellipse(x):
    scale = (
        np.array([1.0, 25.0])[: x.size]
        if x.size <= 2
        else np.linspace(1.0, 25.0, x.size)
    )
    return 0.5 * float(np.sum(scale * x**2)), scale * x


def _rosenbrock(x):
    a, b = x[0], x[1]
    value = (1 - a) ** 2 + 100.0 * (b - a**2) ** 2
    grad = np.array([-2 * (1 - a) - 400.0 * a * (b - a**2), 200.0 * (b - a**2)])
    return float(value), grad


OBJECTIVES = {
    "quadratic": (_quadratic, [3.0, -2.0], "0.5 * sum(x^2); minimum 0 at the origin"),
    "ellipse": (
        _ellipse,
        [3.0, -2.0],
        "0.5 * (x0^2 + 25 * x1^2); an ill-conditioned bowl",
    ),
    "rosenbrock": (
        _rosenbrock,
        [-1.2, 1.0],
        "(1 - x)^2 + 100 (y - x^2)^2; minimum 0 at (1, 1)",
    ),
}


class _Grad:
    def __init__(self, data):
        self.data = data

    def fill_(self, value):
        self.data = np.full_like(self.data, value)


class _Param:
    def __init__(self, data):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = _Grad(np.zeros_like(self.data))


def _module():
    from SneppX_ALG.interface_bindings import optim

    return optim


def _class(name):
    if name not in OPTIMIZERS:
        raise SystemExit(
            f"unknown optimizer {name!r}; run 'sneppx-alg optim list' to see the options"
        )
    return getattr(_module(), OPTIMIZERS[name][0])


def _value(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    if "," in text:
        return tuple(_value(part) for part in text.split(","))
    return text


def _settings(pairs):
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = _value(value.strip())
    return out


def _objective(name):
    if name not in OBJECTIVES:
        raise SystemExit(
            f"unknown objective {name!r}; choose from {', '.join(OBJECTIVES)}"
        )
    return OBJECTIVES[name]


def _run(name, objective, steps, lr, settings, start):
    func, default_start, _ = _objective(objective)
    point = np.array(start if start else default_start, dtype=np.float64)
    if objective == "rosenbrock" and point.size != 2:
        raise SystemExit("rosenbrock needs exactly two start values")
    param = _Param(point)
    kwargs = dict(settings)
    if lr is not None:
        kwargs["lr"] = lr
    try:
        optimizer = _class(name)([param], **kwargs)
    except TypeError as exc:
        raise SystemExit(
            f"error: {exc}. Run 'sneppx-alg optim describe {name}' for the parameters."
        )
    history = []
    for step in range(steps + 1):
        value, grad = func(param.data)
        history.append((step, value, param.data.copy()))
        if step == steps:
            break
        param.grad = _Grad(grad)
        optimizer.step()
    return history


def cmd_list(args, out):
    if args.json:
        out(
            json.dumps(
                [
                    {"name": n, "class": v[0], "summary": v[1]}
                    for n, v in OPTIMIZERS.items()
                ]
            )
        )
    else:
        width = max(len(n) for n in OPTIMIZERS)
        for name, (_, summary) in OPTIMIZERS.items():
            out(f"{name.ljust(width)}  {summary}")
    return 0


def cmd_describe(args, out):
    cls = _class(args.name)
    params = []
    for pname, p in list(inspect.signature(cls.__init__).parameters.items())[2:]:
        params.append(
            {
                "name": pname,
                "default": None if p.default is inspect.Parameter.empty else p.default,
            }
        )
    info = {
        "name": args.name,
        "class": OPTIMIZERS[args.name][0],
        "summary": OPTIMIZERS[args.name][1],
        "parameters": params,
    }
    if args.json:
        out(json.dumps(info, default=list))
    else:
        out(f"{args.name} ({info['class']}): {info['summary']}")
        out("Parameters (use --set name=value; lists use commas, e.g. betas=0.9,0.99):")
        for p in params:
            out(f"  {p['name']}: default {p['default']}")
        out(
            f"Example: sneppx-alg optim run {args.name} --objective rosenbrock --steps 200 --lr 0.001"
        )
    return 0


def cmd_run(args, out):
    history = _run(
        args.name, args.objective, args.steps, args.lr, _settings(args.set), args.start
    )
    every = max(1, args.every)
    if args.json:
        out(
            json.dumps(
                {
                    "optimizer": args.name,
                    "objective": args.objective,
                    "loss": [h[1] for h in history],
                    "final_point": history[-1][2].tolist(),
                }
            )
        )
        return 0
    for step, value, point in history:
        if step % every == 0 or step == len(history) - 1:
            out(f"{step:>6}  loss {value:.8g}  x {np.array2string(point, precision=5)}")
    return 0


def cmd_compare(args, out):
    results = []
    for name in args.names:
        history = _run(name, args.objective, args.steps, args.lr, {}, args.start)
        results.append(
            {"optimizer": name, "initial": history[0][1], "final": history[-1][1]}
        )
    results.sort(key=lambda r: r["final"])
    if args.json:
        out(json.dumps(results))
    else:
        out(
            f"objective: {args.objective}, steps: {args.steps}, lr: {args.lr if args.lr is not None else 'default'}"
        )
        for r in results:
            out(f"{r['optimizer']:<14} final loss {r['final']:.6g}")
    return 0


def register(subparsers):
    group = subparsers.add_parser(NAME, help=HELP, description=HELP)
    sub = group.add_subparsers(dest="optim_command", metavar="<subcommand>")
    group.set_defaults(func=lambda args, out: (group.print_help(), 0)[1])

    p = sub.add_parser("list", help="list the available optimizers")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("describe", help="show an optimizer and its parameters")
    p.add_argument("name", help="for example adam")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("run", help="minimize a test function and print the loss")
    p.add_argument("name", help="for example adam")
    p.add_argument("--objective", default="quadratic", choices=sorted(OBJECTIVES))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument(
        "--lr", type=float, help="learning rate (default: the optimizer default)"
    )
    p.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="optimizer parameter, repeatable",
    )
    p.add_argument("--start", type=float, nargs="+", help="starting point")
    p.add_argument("--every", type=int, default=10, help="print every Nth step")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("compare", help="run several optimizers on one test function")
    p.add_argument("names", nargs="+", help="optimizers to compare")
    p.add_argument("--objective", default="quadratic", choices=sorted(OBJECTIVES))
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--lr", type=float, help="learning rate used for every optimizer")
    p.add_argument("--start", type=float, nargs="+", help="starting point")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_compare)
