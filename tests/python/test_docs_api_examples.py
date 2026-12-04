"""Smoke tests for the import paths used by the curated Python API guide."""

from __future__ import annotations


def test_documented_top_level_api_imports() -> None:
    from SneppX_ALG import (
        AdamW,
        Linear,
        Model,
        Optimizer,
        Sequential,
        Tensor,
        Trainer,
    )

    assert all(
        value is not None
        for value in (AdamW, Linear, Model, Optimizer, Sequential, Tensor, Trainer)
    )


def test_documented_algorithm_and_utility_imports() -> None:
    from SneppX_ALG import agents, observability, rag, speculative, structured_output
    from SneppX_ALG.interface_bindings import HSSModel, SERModel
    from SneppX_ALG.interface_bindings.checkpoint import (
        CheckpointReader,
        CheckpointWriter,
    )
    from SneppX_ALG.interface_bindings.profiler import Profiler, timeit
    from SneppX_ALG.interface_bindings.quantization import QuantMode, QuantizedLinear

    assert all(
        value is not None
        for value in (
            agents,
            observability,
            rag,
            speculative,
            structured_output,
            HSSModel,
            SERModel,
            CheckpointReader,
            CheckpointWriter,
            Profiler,
            timeit,
            QuantMode,
            QuantizedLinear,
        )
    )


def test_source_install_instructions_use_the_repository_build_root() -> None:
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    index = (root / "docs" / "index.md").read_text(encoding="utf-8")
    api = (root / "docs" / "api" / "python.md").read_text(encoding="utf-8")

    where = (
        pyproject.get("tool", {})
        .get("setuptools", {})
        .get("packages", {})
        .get("find", {})
        .get("where", [])
    )
    assert "bindings/python" in where
    assert "python -m pip install ." in index
    assert "python -m pip install ." in api
    assert "python -m pip install ./bindings/python" not in index


def test_documented_tensor_and_layer_examples() -> None:
    import numpy as np
    from SneppX_ALG import Linear, Sequential, Tensor

    tensor = Tensor(np.array([[1, 2], [3, 4]], dtype=np.float32))
    assert Tensor.ones((2, 2)).shape == (2, 2)
    assert Tensor.zeros((4, 8)).shape == (4, 8)
    assert Tensor.randn((4, 8)).shape == (4, 8)
    assert Tensor(np.array(3.0, dtype=np.float32)).item() == 3.0

    model = Sequential(Linear(8, 16), Linear(16, 8))
    output = model(Tensor(np.ones((4, 8), dtype=np.float32)))
    assert output.shape == (4, 8)
    assert tensor.shape == (2, 2)


def test_documented_numpy_algorithm_helpers() -> None:
    import numpy as np
    from SneppX_ALG.interface_bindings.algo_arc import ARCAdversarialTrainGraph
    from SneppX_ALG.interface_bindings.algo_fm import FMController, FMSyncNCCL
    from SneppX_ALG.interface_bindings.algo_hss import HSSModel
    from SneppX_ALG.interface_bindings.algo_npe import NPECompiler, NPEVM
    from SneppX_ALG.interface_bindings.algo_ser import SERModel

    values = np.random.rand(2, 4).astype(np.float32)
    hss = HSSModel(d_model=4, n_layers=2)
    ser = SERModel(n_layers=2, n_experts=4, d_model=4, k=2)
    assert hss.forward(values).shape == values.shape
    assert ser.forward(values).shape == values.shape

    builder = ARCAdversarialTrainGraph(attack_epsilon=0.1)
    clean, adversarial = builder.build([np.eye(4, dtype=np.float32)], values)
    assert clean.shape == adversarial.shape == values.shape

    compiler = NPECompiler()
    program = compiler.compile([{"type": "add", "args": ["a", "b"], "dest": "sum"}])
    registers = NPEVM().execute(
        compiler.jit_optimize(program),
        {"a": np.array([1, 2]), "b": np.array([3, 4])},
    )
    assert np.array_equal(registers["sum"], np.array([4, 6]))

    memory = FMController(memory_size=16, key_size=4)
    memory.write("key", values)
    assert np.array_equal(memory.read("key"), values)
    assert np.array_equal(FMSyncNCCL().sync(values), values)


def test_documented_checkpoint_profiler_and_quantization_examples(tmp_path) -> None:
    import numpy as np
    from SneppX_ALG import Linear, Tensor
    from SneppX_ALG.interface_bindings.checkpoint import (
        CheckpointReader,
        CheckpointWriter,
    )
    from SneppX_ALG.interface_bindings.profiler import Profiler, get_profiler, timeit
    from SneppX_ALG.interface_bindings.quantization import QuantMode, QuantizedLinear

    checkpoint_path = tmp_path / "checkpoint.bin"
    values = np.array([1.0, 2.0], dtype=np.float32)
    writer = CheckpointWriter(str(checkpoint_path))
    writer.write_tensor(values.tobytes(), shape=values.shape, dtype=0)
    writer.write_metadata({"step": 1000})
    writer.close()

    reader = CheckpointReader(str(checkpoint_path))
    restored = np.frombuffer(reader.read_tensor(0), dtype=np.float32).copy()
    metadata = reader.read_metadata()
    reader.close()
    assert np.array_equal(restored, values)
    assert metadata["step"] == 1000

    profiler = Profiler()
    profiler.record("forward", 0.001)
    assert profiler.get("forward").num_calls == 1
    get_profiler().reset()

    @timeit("docs-example")
    def measured():
        return 1

    assert measured() == 1
    assert get_profiler().get("docs-example").num_calls == 1

    float_layer = Linear(4, 3)
    quantized = QuantizedLinear.from_float(float_layer, mode=QuantMode.INT8_SYM)
    output = quantized.forward(Tensor(np.ones((2, 4), dtype=np.float32)))
    assert output.shape == (2, 3)
