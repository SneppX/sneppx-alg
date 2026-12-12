"""``sneppx-alg sched``: inspect learning-rate schedulers and print their curves."""

import inspect
import json

NAME = "sched"
HELP = "learning-rate schedulers (list, describe, curve)"

SCHEDULERS = {
    "step": (
        "StepLR",
        "Multiply the rate by gamma every step_size epochs.",
        "lr * gamma^(epoch // step_size)",
    ),
    "exponential": (
        "ExponentialLR",
        "Multiply the rate by gamma every epoch.",
        "lr * gamma^epoch",
    ),
    "cosine": (
        "CosineAnnealingLR",
        "Cosine decay from lr to eta_min over T_max epochs.",
        "eta_min + (lr - eta_min) * (1 + cos(pi * t / T_max)) / 2",
    ),
    "cosine_warm_restarts": (
        "CosineAnnealingWarmRestarts",
        "Cosine decay that restarts every T_0 epochs (SGDR).",
        "cosine over a cycle of length T_i; T_i grows by T_mult",
    ),
    "warmup_constant": (
        "ConstantLRWithWarmup",
        "Linear warmup, then a constant rate.",
        "lr * (t + 1) / warmup_steps, then lr",
    ),
    "linear_warmup_cosine": (
        "LinearWarmupCosineDecay",
        "Linear warmup, then cosine decay to min_lr.",
        "warmup, then min_lr + (lr - min_lr) * (1 + cos(pi * progress)) / 2",
    ),
    "polynomial": (
        "PolynomialLR",
        "Polynomial decay to lr_end.",
        "(lr - lr_end) * (1 - t / total_steps)^power + lr_end",
    ),
    "onecycle": (
        "OneCycleLR",
        "Warm up to max_lr, then anneal (1cycle policy).",
        "max_lr / div_factor rising to max_lr, then cos or linear anneal",
    ),
    "reduce_on_plateau": (
        "ReduceLROnPlateau",
        "Cut the rate when a metric stops improving. Needs --metrics.",
        "lr * factor after patience epochs without improvement",
    ),
    "tri_stage": (
        "TriStageLR",
        "Warmup, constant, then linear decay.",
        "warmup, hold at lr, then lr * (1 - progress)",
    ),
    "cosine_warmup": (
        "CosineAnnealingWithWarmup",
        "Linear warmup, then cosine decay to eta_min.",
        "warmup, then eta_min + (lr - eta_min) * (1 + cos(pi * progress)) / 2",
    ),
}


class _Optimizer:
    def __init__(self, lr):
        self.lr = lr
        self.param_groups = [{"lr": lr}]


def _module():
    from SneppX_ALG.interface_bindings import schedulers

    return schedulers


def _class(name):
    if name not in SCHEDULERS:
        raise SystemExit(
            f"unknown scheduler {name!r}; run 'sneppx-alg sched list' to see the options"
        )
    return getattr(_module(), SCHEDULERS[name][0])


def _value(text):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    return text


def _settings(pairs):
    out = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = _value(value.strip())
    return out


def _curve(name, lr, steps, settings, metrics):
    cls = _class(name)
    optimizer = _Optimizer(lr)
    try:
        scheduler = cls(optimizer, **settings)
    except TypeError as exc:
        raise SystemExit(
            f"error: {exc}. Run 'sneppx-alg sched describe {name}' for the parameters."
        )
    values = [optimizer.lr]
    plateau = name == "reduce_on_plateau"
    if plateau and not metrics:
        raise SystemExit("reduce_on_plateau needs --metrics with one value per epoch")
    count = len(metrics) if plateau else steps
    for index in range(1, count):
        if plateau:
            scheduler.step(metrics[index])
        else:
            scheduler.step()
        values.append(optimizer.lr)
    return values


def cmd_list(args, out):
    if args.json:
        out(
            json.dumps(
                [
                    {"name": n, "class": v[0], "summary": v[1]}
                    for n, v in SCHEDULERS.items()
                ]
            )
        )
    else:
        width = max(len(n) for n in SCHEDULERS)
        for name, (_, summary, _) in SCHEDULERS.items():
            out(f"{name.ljust(width)}  {summary}")
    return 0


def cmd_describe(args, out):
    cls = _class(args.name)
    _, summary, formula = SCHEDULERS[args.name]
    params = []
    for pname, p in list(inspect.signature(cls.__init__).parameters.items())[2:]:
        if pname == "last_epoch":
            continue
        params.append(
            {
                "name": pname,
                "required": p.default is inspect.Parameter.empty,
                "default": None if p.default is inspect.Parameter.empty else p.default,
            }
        )
    info = {
        "name": args.name,
        "class": SCHEDULERS[args.name][0],
        "summary": summary,
        "formula": formula,
        "parameters": params,
    }
    if args.json:
        out(json.dumps(info))
    else:
        out(f"{args.name} ({info['class']}): {summary}")
        out(f"Formula: {formula}")
        out("Parameters (use --set name=value):")
        for p in params:
            note = "required" if p["required"] else f"default {p['default']}"
            out(f"  {p['name']}: {note}")
        required = " ".join(f"--set {p['name']}=..." for p in params if p["required"])
        out(
            f"Example: sneppx-alg sched curve {args.name} --lr 0.001 --steps 100 {required}".rstrip()
        )
    return 0


def cmd_curve(args, out):
    values = _curve(args.name, args.lr, args.steps, _settings(args.set), args.metrics)
    every = max(1, args.every)
    rows = [
        (i, v) for i, v in enumerate(values) if i % every == 0 or i == len(values) - 1
    ]
    if args.json:
        out(
            json.dumps(
                {
                    "name": args.name,
                    "base_lr": args.lr,
                    "epochs": len(values),
                    "lr": values,
                }
            )
        )
        return 0
    peak = max(values) or 1.0
    for epoch, value in rows:
        line = f"{epoch:>6}  {value:.8g}"
        if args.plot:
            line += "  " + "#" * int(round(40 * value / peak))
        out(line)
    return 0


def register(subparsers):
    group = subparsers.add_parser(NAME, help=HELP, description=HELP)
    sub = group.add_subparsers(dest="sched_command", metavar="<subcommand>")
    group.set_defaults(func=lambda args, out: (group.print_help(), 0)[1])

    p = sub.add_parser("list", help="list the available schedulers")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("describe", help="explain one scheduler and its parameters")
    p.add_argument("name", help="for example cosine")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_describe)

    p = sub.add_parser("curve", help="print the learning rate for each epoch")
    p.add_argument("name", help="for example linear_warmup_cosine")
    p.add_argument("--lr", type=float, default=1e-3, help="base learning rate")
    p.add_argument(
        "--steps", type=int, default=100, help="number of epochs to simulate"
    )
    p.add_argument(
        "--set",
        action="append",
        metavar="KEY=VALUE",
        help="scheduler parameter, repeatable",
    )
    p.add_argument(
        "--metrics", type=float, nargs="+", help="metric per epoch (reduce_on_plateau)"
    )
    p.add_argument("--every", type=int, default=1, help="print every Nth epoch")
    p.add_argument("--plot", action="store_true", help="draw a bar for each value")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_curve)
