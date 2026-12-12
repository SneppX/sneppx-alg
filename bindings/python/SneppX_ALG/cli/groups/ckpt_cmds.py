"""``sneppx-alg ckpt``: inspect, verify, create, export and compare checkpoint files."""

import json

import numpy as np

NAME = "ckpt"
HELP = "checkpoint files (inspect, meta, verify, create, export, diff, dtypes)"


def _module():
    from SneppX_ALG.interface_bindings import checkpoint

    return checkpoint


def _dtype_name(code):
    mod = _module()
    dtype = mod._DTYPE_CODE_TO_NP.get(code)
    return np.dtype(dtype).name if dtype is not None else f"unknown({code})"


def _open(path, public_key=None):
    mod = _module()
    key = None
    if public_key:
        try:
            key = bytes.fromhex(public_key)
        except ValueError:
            raise SystemExit("--public-key must be a hexadecimal string")
    try:
        return mod.CheckpointReader(path, trusted_public_key=key)
    except FileNotFoundError:
        raise SystemExit(f"error: file not found: {path}")
    except (ValueError, OSError) as exc:
        raise SystemExit(f"error: {exc}")


def _array(reader, index):
    mod = _module()
    if index < 0 or index >= len(reader.records):
        raise SystemExit(
            f"error: tensor index {index} is out of range (0..{len(reader.records) - 1})"
        )
    rec = reader.records[index]
    np_dtype = mod._DTYPE_CODE_TO_NP.get(rec.dtype)
    if np_dtype is None:
        raise SystemExit(
            f"error: tensor {index} has an unsupported dtype code {rec.dtype}"
        )
    data = reader.read_tensor(index)
    expected = int(np.prod(rec.shape, dtype=np.int64)) * np.dtype(np_dtype).itemsize
    if expected != len(data):
        raise SystemExit(
            f"error: tensor {index} holds {len(data)} bytes but its shape needs {expected}"
        )
    return np.frombuffer(data, dtype=np_dtype).reshape(rec.shape)


def _describe(reader):
    meta = reader.read_metadata()
    tensors = []
    for i, rec in enumerate(reader.records):
        tensors.append(
            {
                "index": i,
                "shape": list(rec.shape),
                "dtype": _dtype_name(rec.dtype),
                "bytes": rec.data_size,
            }
        )
    return {
        "path": reader.path,
        "format_version": reader.header.version,
        "file_bytes": reader.header.total_size,
        "tensors": tensors,
        "metadata_keys": sorted(k for k in meta if not k.startswith("_")),
        "has_signature_record": isinstance(meta.get("_integrity"), dict),
    }


def cmd_inspect(args, out):
    reader = _open(args.path)
    try:
        info = _describe(reader)
    finally:
        reader.close()
    if args.json:
        out(json.dumps(info))
        return 0
    out(f"file: {info['path']}")
    out(f"format version: {info['format_version']}, size: {info['file_bytes']} bytes")
    out(f"tensors: {len(info['tensors'])}")
    for t in info["tensors"]:
        out(
            f"  [{t['index']}] {t['dtype']} shape {tuple(t['shape'])} ({t['bytes']} bytes)"
        )
    out("metadata keys: " + (", ".join(info["metadata_keys"]) or "none"))
    out(
        "signature record: " + ("present" if info["has_signature_record"] else "absent")
    )
    return 0


def cmd_meta(args, out):
    reader = _open(args.path)
    try:
        meta = reader.read_metadata()
    finally:
        reader.close()
    out(json.dumps(meta, indent=None if args.json else 2, sort_keys=True))
    return 0


def cmd_verify(args, out):
    reader = _open(args.path, args.public_key)
    try:
        signed = isinstance(reader.read_metadata().get("_integrity"), dict)
        verified = reader.verified
    finally:
        reader.close()
    if verified:
        message = "OK: structure is valid and the signature was verified"
    elif signed:
        message = "OK: structure is valid; a signature record exists but no --public-key was given, so it was not checked"
    else:
        message = "OK: structure is valid (the file has no signature record)"
    out(
        json.dumps({"ok": True, "signature_verified": verified, "message": message})
        if args.json
        else message
    )
    return 0


def cmd_create(args, out):
    mod = _module()
    if args.dtype not in ("float32", "float64", "float16", "int32", "int64", "uint8"):
        raise SystemExit("error: unsupported dtype")
    shape = tuple(int(v) for v in args.shape)
    if any(v < 0 for v in shape) or len(shape) > 8:
        raise SystemExit("error: shape must have at most 8 non-negative dimensions")
    rng = np.random.default_rng(args.seed)
    if args.fill == "zeros":
        array = np.zeros(shape, dtype=args.dtype)
    elif args.fill == "ones":
        array = np.ones(shape, dtype=args.dtype)
    else:
        array = (rng.standard_normal(shape) * 10).astype(args.dtype)
    meta = {}
    for pair in args.meta or []:
        if "=" not in pair:
            raise SystemExit(f"error: --meta expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        meta[key] = value
    writer = mod.CheckpointWriter(args.path)
    writer.write_tensor(
        array.tobytes(), shape=shape, dtype=mod._NP_TO_DTYPE_CODE[array.dtype.type]
    )
    writer.write_metadata(meta)
    writer.close()
    out(
        json.dumps({"created": args.path, "shape": list(shape), "dtype": args.dtype})
        if args.json
        else f"created {args.path}"
    )
    return 0


def cmd_export(args, out):
    reader = _open(args.path)
    try:
        array = _array(reader, args.index)
    finally:
        reader.close()
    np.save(args.output, array)
    out(
        json.dumps({"saved": args.output, "shape": list(array.shape)})
        if args.json
        else f"saved tensor {args.index} to {args.output}"
    )
    return 0


def cmd_diff(args, out):
    first, second = _open(args.first), _open(args.second)
    try:
        rows = []
        count = max(len(first.records), len(second.records))
        for i in range(count):
            if i >= len(first.records) or i >= len(second.records):
                rows.append(
                    {
                        "index": i,
                        "status": "only in "
                        + ("second" if i >= len(first.records) else "first"),
                    }
                )
                continue
            a, b = _array(first, i), _array(second, i)
            if a.shape != b.shape or a.dtype != b.dtype:
                rows.append(
                    {
                        "index": i,
                        "status": "layout differs",
                        "first": f"{a.dtype} {a.shape}",
                        "second": f"{b.dtype} {b.shape}",
                    }
                )
            else:
                diff = (
                    float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))
                    if a.size
                    else 0.0
                )
                rows.append(
                    {
                        "index": i,
                        "status": "identical" if diff == 0.0 else "values differ",
                        "max_abs_diff": diff,
                    }
                )
        meta_a, meta_b = first.read_metadata(), second.read_metadata()
    finally:
        first.close()
        second.close()
    changed = sorted(
        k
        for k in set(meta_a) | set(meta_b)
        if not k.startswith("_") and meta_a.get(k) != meta_b.get(k)
    )
    same = all(r["status"] == "identical" for r in rows) and not changed
    if args.json:
        out(
            json.dumps(
                {"identical": same, "tensors": rows, "metadata_changed": changed}
            )
        )
    else:
        for r in rows:
            extra = (
                f" (max abs diff {r['max_abs_diff']:.6g})"
                if "max_abs_diff" in r and r["max_abs_diff"]
                else ""
            )
            out(f"tensor {r['index']}: {r['status']}{extra}")
        out("metadata changed: " + (", ".join(changed) or "none"))
    return 0 if same else 1


def cmd_dtypes(args, out):
    mod = _module()
    items = [
        {"code": c, "dtype": np.dtype(t).name}
        for c, t in sorted(mod._DTYPE_CODE_TO_NP.items())
    ]
    if args.json:
        out(json.dumps(items))
    else:
        for item in items:
            out(f"{item['code']}  {item['dtype']}")
    return 0


def register(subparsers):
    group = subparsers.add_parser(NAME, help=HELP, description=HELP)
    sub = group.add_subparsers(dest="ckpt_command", metavar="<subcommand>")
    group.set_defaults(func=lambda args, out: (group.print_help(), 0)[1])

    def add(name, help_text, func, *positional):
        p = sub.add_parser(name, help=help_text)
        for arg in positional:
            p.add_argument(arg)
        p.add_argument("--json", action="store_true", help="machine-readable output")
        p.set_defaults(func=func)
        return p

    add("inspect", "show the layout of a checkpoint", cmd_inspect, "path")
    add("meta", "print the checkpoint metadata", cmd_meta, "path")
    p = add(
        "verify",
        "check a checkpoint's structure and, with a key, its signature",
        cmd_verify,
        "path",
    )
    p.add_argument("--public-key", help="trusted Ed25519 public key as hex")
    p = add("create", "write a small checkpoint with one tensor", cmd_create, "path")
    p.add_argument("--shape", nargs="+", required=True, metavar="N")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--fill", choices=("zeros", "ones", "random"), default="zeros")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--meta", action="append", metavar="KEY=VALUE")
    p = add("export", "save one tensor as a .npy file", cmd_export, "path")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--output", required=True, help="output .npy path")
    add(
        "diff",
        "compare two checkpoints (exit code 1 if they differ)",
        cmd_diff,
        "first",
        "second",
    )
    add("dtypes", "list the supported tensor dtypes", cmd_dtypes)
