"""``sneppx-alg quant``: measure and apply weight quantization."""

import json

import numpy as np

NAME = "quant"
HELP = "weight quantization (list, error, compare, apply, restore)"

SCHEMES = {
    "int8_sym": ("Symmetric INT8, one scale for the whole tensor.", 8, True),
    "int8_asym": (
        "Asymmetric INT8 (uint8 with a zero point), one scale for the whole tensor.",
        8,
        True,
    ),
    "int8_channel": (
        "Symmetric INT8 with one scale per row (output channel).",
        8,
        True,
    ),
    "int4_sym": (
        "Symmetric INT4, two values packed per byte. Needs an even element count.",
        4,
        True,
    ),
    "gptq4": (
        "GPTQ-style 4-bit with error compensation (simulated, not packed).",
        4,
        False,
    ),
    "gptq8": (
        "GPTQ-style 8-bit with error compensation (simulated, not packed).",
        8,
        False,
    ),
}
STORABLE = ("int8_sym", "int8_asym", "int8_channel", "int4_sym")
DISTRIBUTIONS = ("normal", "uniform", "positive", "outliers", "rowscaled")


def _quant():
    from SneppX_ALG.interface_bindings import quantization

    return quantization


def _tensor(array):
    from SneppX_ALG.interface_bindings.tensor import Tensor

    return Tensor.from_numpy(np.ascontiguousarray(array, dtype=np.float32))


def _scheme(name):
    if name not in SCHEMES:
        raise SystemExit(
            f"unknown scheme {name!r}; run 'sneppx-alg quant list' to see the options"
        )
    return name


def _shape(values):
    shape = tuple(int(v) for v in values)
    if not shape or any(v <= 0 for v in shape):
        raise SystemExit("error: shape values must be positive")
    return shape


def _sample(shape, dist, seed):
    rng = np.random.default_rng(seed)
    if dist == "normal":
        return rng.standard_normal(shape)
    if dist == "uniform":
        return rng.uniform(-1.0, 1.0, shape)
    if dist == "positive":
        return rng.uniform(0.0, 1.0, shape)
    if dist == "outliers":
        data = rng.standard_normal(shape)
        mask = rng.random(shape) < 0.01
        return np.where(mask, data * 20.0, data)
    scale = 10.0 ** np.arange(shape[0], dtype=np.float64).reshape(
        (-1,) + (1,) * (len(shape) - 1)
    )
    return rng.standard_normal(shape) * np.minimum(scale, 1000.0)


def _matrix(array, scheme):
    if scheme in ("int8_channel", "gptq4", "gptq8") and array.ndim != 2:
        raise SystemExit(f"error: {scheme} needs a 2-D array, got {array.ndim}-D")
    return array


def _run(scheme, array, group_size=128):
    """Quantize ``array`` and return (reconstruction, stored_bytes, payload)."""
    mod = _quant()
    array = np.asarray(array, dtype=np.float32)
    _matrix(array, scheme)
    tensor = _tensor(array)
    n = array.size
    if scheme == "int8_sym":
        q, scale = mod.quantize_int8_sym(tensor)
        recon = mod.dequantize_int8_sym(q, scale).data
        payload = {"q": q.data, "scale": np.array([scale], dtype=np.float32)}
        return recon, n + 4, payload
    if scheme == "int8_asym":
        q, scale, zp = mod.quantize_int8_asym(tensor)
        recon = mod.dequantize_int8_asym(q, scale, zp).data
        payload = {
            "q": q.data,
            "scale": np.array([scale], dtype=np.float32),
            "zero_point": np.array([zp]),
        }
        return recon, n + 5, payload
    if scheme == "int8_channel":
        q, scales = mod.quantize_int8_channel(tensor, dim=0)
        recon = mod.dequantize_int8_channel(q, scales).data
        payload = {
            "q": q.data,
            "scale": np.asarray(scales.data, dtype=np.float32).reshape(-1),
        }
        return recon, n + 4 * array.shape[0], payload
    if scheme == "int4_sym":
        if n % 2:
            raise SystemExit(
                "error: int4_sym packs two values per byte, so the element count must be even"
            )
        q, scale = mod.quantize_int4_sym(tensor)
        recon = mod.dequantize_int4_sym(q, scale, n).data.reshape(array.shape)
        payload = {"q": q.data, "scale": np.array([scale], dtype=np.float32)}
        return recon, n // 2 + 4, payload
    bits = SCHEMES[scheme][1]
    qw, scales, _ = mod.gptq_quantize(tensor, group_size=group_size, bits=bits)
    groups = scales.data.size
    return qw.data, (n * bits + 7) // 8 + 4 * groups, {}


def _metrics(original, recon, stored_bytes):
    original = np.asarray(original, dtype=np.float64).ravel()
    recon = np.asarray(recon, dtype=np.float64).ravel()
    err = original - recon
    mse = float(np.mean(err**2))
    signal = float(np.mean(original**2))
    snr = float(10 * np.log10(signal / mse)) if mse > 0 and signal > 0 else float("inf")
    return {
        "mse": mse,
        "mae": float(np.mean(np.abs(err))),
        "max_abs_error": float(np.max(np.abs(err))),
        "snr_db": snr,
        "compression_ratio": float(original.size * 4 / stored_bytes),
    }


def cmd_list(args, out):
    if args.json:
        out(
            json.dumps(
                [
                    {
                        "name": n,
                        "bits": v[1],
                        "summary": v[0],
                        "storable": n in STORABLE,
                    }
                    for n, v in SCHEMES.items()
                ]
            )
        )
    else:
        width = max(len(n) for n in SCHEMES)
        for name, (summary, _, _) in SCHEMES.items():
            out(f"{name.ljust(width)}  {summary}")
    return 0


def _print_metrics(out, label, metrics):
    snr = "inf" if metrics["snr_db"] == float("inf") else f"{metrics['snr_db']:.2f} dB"
    out(
        f"{label}: mse {metrics['mse']:.4g}, max error {metrics['max_abs_error']:.4g}, snr {snr}, {metrics['compression_ratio']:.2f}x smaller"
    )


def cmd_error(args, out):
    scheme = _scheme(args.scheme)
    data = _sample(_shape(args.shape), args.dist, args.seed)
    recon, stored, _ = _run(scheme, data, args.group_size)
    metrics = _metrics(data, recon, stored)
    metrics.update(scheme=scheme, shape=list(data.shape), distribution=args.dist)
    if args.json:
        out(json.dumps(metrics))
    else:
        _print_metrics(out, f"{scheme} on {args.dist} {data.shape}", metrics)
    return 0


def cmd_compare(args, out):
    data = _sample(_shape(args.shape), args.dist, args.seed)
    rows = []
    for scheme in args.schemes or list(SCHEMES):
        _scheme(scheme)
        try:
            recon, stored, _ = _run(scheme, data, args.group_size)
        except SystemExit as exc:
            rows.append({"scheme": scheme, "skipped": str(exc)})
            continue
        row = _metrics(data, recon, stored)
        row["scheme"] = scheme
        rows.append(row)
    rows.sort(key=lambda r: -r.get("snr_db", -1e9))
    if args.json:
        out(json.dumps(rows))
    else:
        out(f"distribution: {args.dist}, shape: {tuple(data.shape)}")
        for row in rows:
            if "skipped" in row:
                out(f"{row['scheme']:<14} skipped: {row['skipped']}")
            else:
                _print_metrics(out, f"{row['scheme']:<14}", row)
    return 0


def _load_npy(path):
    try:
        array = np.load(path, allow_pickle=False)
    except FileNotFoundError:
        raise SystemExit(f"error: file not found: {path}")
    except (ValueError, OSError) as exc:
        raise SystemExit(f"error: cannot read {path}: {exc}")
    if not np.issubdtype(array.dtype, np.number):
        raise SystemExit("error: the input array must be numeric")
    return array


def cmd_apply(args, out):
    scheme = _scheme(args.scheme)
    if scheme not in STORABLE:
        raise SystemExit(
            f"error: {scheme} is simulated only; choose one of {', '.join(STORABLE)}"
        )
    array = _load_npy(args.input).astype(np.float32)
    recon, stored, payload = _run(scheme, array)
    metrics = _metrics(array, recon, stored)
    np.savez(
        args.output, scheme=np.array(scheme), shape=np.array(array.shape), **payload
    )
    metrics.update(scheme=scheme, output=args.output)
    if args.json:
        out(json.dumps(metrics))
    else:
        _print_metrics(out, f"saved {args.output} ({scheme})", metrics)
    return 0


def cmd_restore(args, out):
    mod = _quant()
    try:
        data = np.load(args.input, allow_pickle=False)
        scheme = str(data["scheme"])
        shape = tuple(int(v) for v in data["shape"])
        q, scale = data["q"], data["scale"]
    except FileNotFoundError:
        raise SystemExit(f"error: file not found: {args.input}")
    except (KeyError, ValueError, OSError) as exc:
        raise SystemExit(
            f"error: {args.input} is not a quantized file written by 'quant apply': {exc}"
        )
    if scheme not in STORABLE:
        raise SystemExit(f"error: unknown scheme {scheme!r} in file")
    qt = _tensor(np.zeros(1))
    qt.data = q
    n = int(np.prod(shape))
    if scheme == "int8_sym":
        recon = mod.dequantize_int8_sym(qt, float(scale[0])).data
    elif scheme == "int8_asym":
        recon = mod.dequantize_int8_asym(
            qt, float(scale[0]), int(data["zero_point"][0])
        ).data
    elif scheme == "int8_channel":
        st = _tensor(np.zeros(1))
        st.data = scale
        recon = mod.dequantize_int8_channel(qt, st).data
    else:
        recon = mod.dequantize_int4_sym(qt, float(scale[0]), n).data
    recon = np.asarray(recon, dtype=np.float32).reshape(shape)
    np.save(args.output, recon)
    out(
        json.dumps({"restored": args.output, "shape": list(shape), "scheme": scheme})
        if args.json
        else f"restored {args.output} {shape}"
    )
    return 0


def register(subparsers):
    group = subparsers.add_parser(NAME, help=HELP, description=HELP)
    sub = group.add_subparsers(dest="quant_command", metavar="<subcommand>")
    group.set_defaults(func=lambda args, out: (group.print_help(), 0)[1])

    def common(p):
        p.add_argument(
            "--shape",
            nargs="+",
            default=["64", "128"],
            metavar="N",
            help="test matrix shape",
        )
        p.add_argument(
            "--dist",
            choices=DISTRIBUTIONS,
            default="normal",
            help="how the test values are drawn",
        )
        p.add_argument("--seed", type=int, default=0)
        p.add_argument(
            "--group-size", type=int, default=128, help="column group size for gptq"
        )
        p.add_argument("--json", action="store_true", help="machine-readable output")

    p = sub.add_parser("list", help="list the quantization schemes")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("error", help="quantize random weights and report the error")
    p.add_argument("scheme", help="for example int8_sym")
    common(p)
    p.set_defaults(func=cmd_error)

    p = sub.add_parser(
        "compare", help="compare schemes on the same weights, best first"
    )
    p.add_argument("schemes", nargs="*", help="schemes to compare (default: all)")
    common(p)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser(
        "apply", help="quantize a .npy array and save the result as .npz"
    )
    p.add_argument("scheme", help="int8_sym, int8_asym, int8_channel or int4_sym")
    p.add_argument("input", help="input .npy file")
    p.add_argument("--output", required=True, help="output .npz file")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser(
        "restore", help="reconstruct a float .npy from a file written by apply"
    )
    p.add_argument("input", help="input .npz file")
    p.add_argument("--output", required=True, help="output .npy file")
    p.add_argument("--json", action="store_true", help="machine-readable output")
    p.set_defaults(func=cmd_restore)
