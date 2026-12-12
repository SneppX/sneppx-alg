"""Entry point for ``sneppx-alg`` / ``sneppx``."""

import argparse
import importlib
import json
import platform
import shutil
import sys

from . import install, update
from .groups import GROUPS

COMMANDS = ("version", "update", "doctor", "info")
LEGACY = {
    "train": "sneppx-train",
    "serve": "sneppx-serve",
    "experiment": "sneppx-experiment",
    "eval": "sneppx-eval",
    "quantize": "sneppx-quantize",
    "rlhf": "sneppx-rlhf",
    "onnx": "sneppx-onnx",
}


def _build_parser():
    parser = argparse.ArgumentParser(
        prog="sneppx-alg",
        description="SneppX-ALG command-line interface.",
    )
    parser.add_argument(
        "-V",
        "--version",
        dest="show_version",
        action="store_true",
        help="print the version and exit",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("version", help="show version information")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.add_argument(
        "--check", action="store_true", help="also check PyPI for a newer release"
    )

    p = sub.add_parser("update", help="update SneppX-ALG to the latest release")
    p.add_argument(
        "--check", action="store_true", help="only report; exit 10 if an update exists"
    )
    p.add_argument(
        "--pre", action="store_true", help="include alpha, beta and rc releases"
    )
    p.add_argument(
        "--version",
        dest="target_version",
        metavar="VERSION",
        help="install this exact version",
    )
    p.add_argument(
        "--dry-run", action="store_true", help="show the command without running it"
    )
    p.add_argument(
        "-y", "--yes", action="store_true", help="do not ask for confirmation"
    )
    p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("doctor", help="check the installation")
    p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("info", help="show installation details")
    p.add_argument("--json", action="store_true", help="machine-readable output")

    for module in GROUPS:
        module.register(sub)

    for name, tool in LEGACY.items():
        sub.add_parser(
            name,
            help=f"run {tool} (pass its arguments after the command)",
            add_help=False,
        )
    return parser


def _version_info():
    return {
        "sneppx_alg": install.installed_version() or "unknown",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "install_method": install.detect_install_kind(),
    }


def _cmd_version(args, out):
    info = _version_info()
    if args.json:
        out(json.dumps(info))
    else:
        out(f"SneppX-ALG {info['sneppx_alg']}")
        out(f"Python {info['python']} on {info['platform']}")
        out(f"Install method: {info['install_method']}")
    if args.check:
        ns = argparse.Namespace(
            check=True,
            pre=False,
            target_version=None,
            dry_run=False,
            yes=True,
            json=False,
        )
        return update.run(ns, out=out)
    return 0


def _doctor_checks():
    checks = []
    py_ok = sys.version_info >= (3, 9)
    checks.append(("python", py_ok, platform.python_version()))
    for module in ("numpy", "yaml", "cryptography"):
        try:
            mod = importlib.import_module(module)
            checks.append((module, True, getattr(mod, "__version__", "ok")))
        except ImportError:
            checks.append((module, False, "not installed"))
    try:
        importlib.import_module("SneppX_ALG")
        checks.append(("SneppX_ALG import", True, "ok"))
    except Exception as exc:
        checks.append(("SneppX_ALG import", False, str(exc)))
    for script in ("sneppx-alg", "sneppx"):
        path = shutil.which(script)
        checks.append((f"{script} on PATH", path is not None, path or "not found"))
    return checks


def _cmd_doctor(args, out):
    checks = _doctor_checks()
    failed = [c for c in checks if not c[1]]
    if args.json:
        out(json.dumps([{"check": n, "ok": ok, "detail": d} for n, ok, d in checks]))
    else:
        for name, ok, detail in checks:
            out(f"[{'ok' if ok else 'FAIL'}] {name}: {detail}")
    return 1 if failed else 0


def _cmd_info(args, out):
    info = _version_info()
    info["homepage"] = "https://sneppx.github.io/sneppx-alg/"
    info["repository"] = "https://github.com/SneppX/sneppx-alg"
    info["license"] = "MIT OR Apache-2.0"
    if args.json:
        out(json.dumps(info))
    else:
        for key, value in info.items():
            out(f"{key.replace('_', ' ').title()}: {value}")
    return 0


def _run_legacy(name, rest):
    module = {
        "train": "train_cli",
        "serve": "serve_cli",
        "experiment": "experiment_cli",
        "eval": "eval_cli",
        "quantize": "quantize_cli",
        "rlhf": "rlhf_cli",
        "onnx": "onnx_cli",
    }[name]
    mod = importlib.import_module(f"SneppX_ALG.interface_bindings.{module}")
    result = mod.main(rest)
    return result if isinstance(result, int) else 0


def main(argv=None, out=print):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in LEGACY:
        return _run_legacy(argv[0], argv[1:])
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        if args.show_version:
            out(f"SneppX-ALG {install.installed_version() or 'unknown'}")
            return 0
        parser.print_help()
        return 0
    handler = getattr(args, "func", None)
    if handler is not None:
        return handler(args, out)
    if args.command == "version":
        return _cmd_version(args, out)
    if args.command == "update":
        return update.run(args, out=out)
    if args.command == "doctor":
        return _cmd_doctor(args, out)
    return _cmd_info(args, out)
