"""Packaging metadata guard for the dual pyproject layout (issue #69)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import tomllib


ROOT = Path(__file__).resolve().parents[2]
ROOT_PROJECT = ROOT / "pyproject.toml"
BINDINGS_PROJECT = ROOT / "bindings" / "python" / "pyproject.toml"
VALIDATOR = ROOT / "scripts" / "validate_python_packaging.py"


def _load(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def test_shared_metadata_fields_are_synchronized():
    root = _load(ROOT_PROJECT)["project"]
    bindings = _load(BINDINGS_PROJECT)["project"]
    for field in (
        "name",
        "version",
        "requires-python",
        "description",
        "readme",
        "license",
        "authors",
        "keywords",
        "classifiers",
        "dependencies",
        "urls",
        "optional-dependencies",
    ):
        assert root[field] == bindings[field], field
    # Root may add extra console scripts (e.g. CTM) but must keep bindings scripts.
    assert bindings["scripts"].items() <= root["scripts"].items()


def test_validator_reports_actionable_dependency_mismatch(tmp_path: Path):
    root = _load(ROOT_PROJECT)
    bindings = _load(BINDINGS_PROJECT)
    bindings["project"]["dependencies"] = ["numpy>=9999.0.0"]
    (tmp_path / "pyproject.toml").write_text(
        __import__("tomli_w").dumps(root) if False else "", encoding="utf-8"
    )

    # Build a tiny sandbox with the validator's expected layout.
    sandbox = tmp_path / "repo"
    (sandbox / "bindings" / "python" / "SneppX_ALG").mkdir(parents=True)
    (sandbox / "scripts").mkdir(parents=True)
    (sandbox / "bindings" / "python" / "SneppX_ALG" / "__init__.py").write_text(
        "", encoding="utf-8"
    )

    # Write modified configs.
    def dump(obj: dict) -> str:
        # Minimal TOML writer for this test's simple structures.
        # Use tomllib-inverse via json-like manual formatting for known fields.
        import json

        # Fall back to a simple serializer for the structures we mutate.
        lines = []

        def emit_table(prefix, table):
            scalars = {k: v for k, v in table.items() if not isinstance(v, dict)}
            tables = {k: v for k, v in table.items() if isinstance(v, dict)}
            if prefix:
                # Only emit header when there are scalar values or it's a leaf table.
                if scalars or not tables:
                    lines.append(f"[{prefix}]")
            for k, v in scalars.items():
                if isinstance(v, str):
                    lines.append(f"{k} = {json.dumps(v)}")
                elif isinstance(v, bool):
                    lines.append(f"{k} = {'true' if v else 'false'}")
                elif isinstance(v, list):
                    lines.append(f"{k} = {json.dumps(v)}")
                elif isinstance(v, dict):
                    # inline table
                    items = ", ".join(
                        f"{json.dumps(kk)} = {json.dumps(vv)}" for kk, vv in v.items()
                    )
                    lines.append(f"{k} = {{ {items} }}")
                else:
                    lines.append(f"{k} = {json.dumps(v)}")
            for k, v in tables.items():
                child = f"{prefix}.{k}" if prefix else k
                # detect array-like tables? no
                # handle dotted keys in nested dicts (e.g. tool.setuptools...)
                emit_table(child, v)

        emit_table("", obj)
        return "\n".join(lines) + "\n"

    # Copy real files then diverge one shared dependency in the bindings copy.
    root_text = ROOT_PROJECT.read_text(encoding="utf-8")
    bind_text = BINDINGS_PROJECT.read_text(encoding="utf-8").replace(
        '"numpy>=1.21.0"',
        '"numpy>=9999.0.0"',
        1,
    )
    assert bind_text != BINDINGS_PROJECT.read_text(
        encoding="utf-8"
    ), "test setup must diverge bindings metadata"

    (sandbox / "pyproject.toml").write_text(root_text, encoding="utf-8")
    (sandbox / "bindings" / "python" / "pyproject.toml").write_text(
        bind_text, encoding="utf-8"
    )
    (sandbox / "scripts" / "validate_python_packaging.py").write_text(
        VALIDATOR.read_text(encoding="utf-8"), encoding="utf-8"
    )

    proc = subprocess.run(
        [sys.executable, str(sandbox / "scripts" / "validate_python_packaging.py")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    out = proc.stderr + proc.stdout
    assert "project.dependencies differs" in out
    assert "bindings/python/pyproject.toml" in out
