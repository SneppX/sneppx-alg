---
description: "Reference for the SneppX-ALG Python API, including NumPy-backed Tensor, neural-network modules, and optional native backend notes."
---

# Python API Reference

This reference describes the public Python API. The package currently uses a
NumPy-backed implementation for much of the public `Tensor` / `nn` surface;
the optional compiled C backend is exposed through separate bridge APIs and
selected wrappers where native implementations are available. Backend coverage
is not uniform, so consult each component's status before assuming native
execution or production readiness.

> **Security note (S0 — Post-Quantum Crypto).** The PQC implementations are
> experimental and are not yet fully interoperable with the finalized FIPS
> standards. The official ACVP report in [`docs/pqc_kat.md`](../pqc_kat.md)
> records SHA3-256 agreement, ML-KEM key-generation checks, and the current
> ML-DSA / SLH-DSA signature-format gaps. Do not treat these implementations as
> production-certified or use them as the sole protection for sensitive data.
> Release/update signing currently uses Ed25519, not ML-DSA.

## Installation

From the repository root, install the Python package and its runtime dependencies:

```bash
python -m pip install .
```

Then import the symbols you need explicitly:

```python
from SneppX_ALG import Tensor, Linear, Sequential, Model, Optimizer, Trainer
```

The package includes Python implementations; a compiled native extension is
optional and is not built by this installation command. The public Tensor is
NumPy-backed by default, and native tensor access is explicit and CPU-only.

## Package Structure

```
SneppX_ALG/
  __init__.py                   # Re-exports public classes and modules
  interface_bindings/
    __init__.py                  # Public Python imports
    tensor.py                    # NumPy-backed Tensor and explicit native bridge
    nn.py                        # Linear, Sequential and neural-network modules
    train.py                     # TrainConfig and pure-Python Trainer
    optim.py                     # Optimizer implementations (SGD, AdamW, etc.)
    data.py                      # Data pipeline (TextDataset, BPE)
    algo_arc.py                  # Experimental ARC NumPy helpers
    algo_npe.py                  # NPE compiler and NumPy VM
    algo_fm.py                   # In-memory FM helpers and sync callback
    algo_hss.py                  # Experimental NumPy HSS helper
    algo_ser.py                  # Experimental NumPy SER helper
    checkpoint.py                # Binary checkpoint reader and writer
    profiler.py                  # Profiler, Timer and timeit decorator
    model_zoo.py                 # Local model metadata and configuration helpers
    quantization.py              # QuantMode and QuantizedLinear
```

## Core Types

### Tensor

```python
import numpy as np
from SneppX_ALG import Tensor

a = Tensor(np.array([[1, 2], [3, 4]], dtype=np.float32))
b = Tensor.ones((2, 2))
t = Tensor.randn((4, 8))
arr = t.numpy()  # -> np.ndarray
scalar = Tensor(np.array(3.0, dtype=np.float32)).item()
t2 = Tensor.zeros((4, 8))
t3 = Tensor.ones((4, 8))
t4 = Tensor.randn((4, 8))
t5 = Tensor.from_numpy(np.array([[5, 6]], dtype=np.float32))

# Operator overloads
c = a + b
c = a - b
c = a * b
c = a / b
c = a @ b
c = -a
```

### Explicit Native Tensor Bridge

The public `Tensor` class remains NumPy-backed by default. The compiled C
`_Tensor` engine is available through an explicit, CPU-only conversion bridge;
ordinary Python tensor operators do not automatically dispatch to the C engine.

```python
import numpy as np
from SneppX_ALG import Tensor

tensor = Tensor(np.array([[1, 2], [3, 4]], dtype=np.float32))
native = tensor.to_native()                 # copy into the compiled C engine
restored = Tensor.from_native(native)       # copy back to public Tensor
```

The bridge maps all 13 public dtypes. BFLOAT16 and FLOAT8 use raw `uint16` and
`uint8` storage because NumPy does not provide portable scalar dtypes for those
formats. The bridge preserves the dtype label, but does not decode or encode
their numeric formats.

Conversions copy tensor data. They do not transfer Python autograd history,
gradients, or device placement. Call `tensor.detach().to_native()` when the
source participates in an autograd graph. `Tensor.from_native` currently
supports CPU tensors only; requesting another device raises
`NotImplementedError`. A returned tensor can optionally start a new gradient
leaf with `requires_grad=True`, but the native computation graph is not
imported.

The compiled extension is optional. Check
`SneppX_ALG.interface_bindings.c_tensor_bridge.available()` before depending
on native conversion in an application.

#### Explicit native operations

The public tensor API also exposes opt-in `native_add()` and `native_matmul()`
methods. These copy matching CPU tensors into the C engine, execute the native
operation, and copy the result back. Both inputs must use the same dtype and
must not carry autograd history. The result is a new, non-gradient tensor. The same explicit bridge also exposes
`native_sub()`, `native_mul()`, `native_div()`, `native_pow()`, `native_relu()`,
`native_sigmoid()`, `native_tanh()`, `native_softmax(dim)`, `native_sum(dim)`,
and `native_mean(dim)`, `native_var(dim)`, `native_std(dim)`, `native_cumsum(dim)`, and `native_cumprod(dim)`. Variance and standard deviation retain the reduced axis as a size-one dimension; cumulative operations preserve the input shape.
Ordinary `+` and `@` operators remain on the existing Python/NumPy path; this
does not silently change application behavior or autograd semantics.

```python
sum_tensor = left.native_add(right)
product = matrix.native_matmul(weights)
```

### Model and layer composition

The current pure-Python `Model` compatibility wrapper returns its input unchanged; it is not a general neural-network container. Compose actual layers with `Sequential` and `Linear` instead.

```python
import numpy as np
from SneppX_ALG import Tensor, Linear, Sequential

model = Sequential(Linear(8, 32), Linear(32, 8))
input_tensor = Tensor(np.random.randn(1, 4, 8).astype(np.float32))
out = model(input_tensor)
model.train()
model.eval()
```

## Algorithm Wrappers

### ARC

The Python ARC helpers are experimental NumPy utilities. The fallback adversarial graph applies random perturbations and a simple linear stack; it is not a certified defense.

```python
import numpy as np
from SneppX_ALG.interface_bindings.algo_arc import ARCAdversarialTrainGraph

x_clean = np.random.rand(2, 4).astype(np.float32)
weights = [np.eye(4, dtype=np.float32)]
builder = ARCAdversarialTrainGraph(attack_epsilon=0.1)
clean_out, adv_out = builder.build(weights, x_clean)
```

### NPE + JIT

```python
import numpy as np
from SneppX_ALG.interface_bindings.algo_npe import NPECompiler, NPEVM

compiler = NPECompiler()
program = compiler.compile(
    [{"type": "add", "args": ["left", "right"], "dest": "sum"}]
)
optimized = compiler.jit_optimize(program)

vm = NPEVM()
registers = vm.execute(
    optimized,
    {
        "left": np.array([1.0, 2.0], dtype=np.float32),
        "right": np.array([3.0, 4.0], dtype=np.float32),
    },
)
result = registers["sum"]
```

### FM + NCCL

The current Python fallback is an in-memory key/value store. `FMSyncNCCL` copies the local array and invokes an optional callback; it does not perform a distributed NCCL collective in this fallback.

```python
import numpy as np
from SneppX_ALG.interface_bindings.algo_fm import FMController, FMSyncNCCL

memory = FMController(memory_size=1024, key_size=64)
vector = np.array([0.1, 0.2, 0.3], dtype=np.float32)
memory.write("embedding-1", vector)
retrieved = memory.read("embedding-1")

sync = FMSyncNCCL()
synced = sync.sync(vector, callback=lambda data: data)
```

### SER

The lightweight NumPy `SERModel` helper currently returns its input unchanged; it is an API scaffold, not a complete mixture-of-experts implementation.

```python
import numpy as np
from SneppX_ALG.interface_bindings.algo_ser import SERModel

ser = SERModel(n_layers=2, n_experts=8, d_model=32, k=2)
input_array = np.random.randn(4, 32).astype(np.float32)
output = ser.forward(input_array)
```

### HSS

The lightweight NumPy `HSSModel` helper currently returns its input unchanged; it is an API scaffold, not a complete state-space implementation.

```python
import numpy as np
from SneppX_ALG.interface_bindings.algo_hss import HSSModel

hss = HSSModel(d_model=16, n_layers=2)
input_array = np.random.randn(4, 8, 16).astype(np.float32)
output = hss.forward(input_array)
```

## Training

The current Python `Trainer` computes a forward pass and MSE backward pass but does not own or step an optimizer. Apply an optimizer explicitly after `train_step`. The `use_cuda_optimizer` compatibility flag does not turn this Python trainer into a CUDA trainer.

```python
import numpy as np
from SneppX_ALG import Tensor, Linear, Sequential, Trainer
from SneppX_ALG.interface_bindings.train import TrainConfig
from SneppX_ALG.interface_bindings.optim import AdamW

model = Sequential(Linear(8, 32), Linear(32, 8))
config = TrainConfig()
config.learning_rate = 0.001
trainer = Trainer(model, config)
optimizer = AdamW(model.parameters(), lr=config.learning_rate)

input_data = Tensor(np.random.randn(4, 8).astype(np.float32))
target_data = Tensor(np.random.randn(4, 8).astype(np.float32))
loss = trainer.train_step(input_data, target_data)
optimizer.step()
optimizer.zero_grad()
```

## Utilities

### Optimizer

```python
from SneppX_ALG import Linear
from SneppX_ALG.interface_bindings.optim import AdamW

layer = Linear(8, 16)
optimizer = AdamW(layer.parameters(), lr=0.001, weight_decay=0.01)
optimizer.step()
optimizer.zero_grad()
```

### Sequential / Linear

```python
import numpy as np
from SneppX_ALG import Tensor, Sequential, Linear

net = Sequential(
    Linear(8, 32),
    Linear(32, 16),
)
out = net(Tensor(np.random.randn(4, 8).astype(np.float32)))
```

### Checkpoint

```python
import numpy as np
from SneppX_ALG.interface_bindings.checkpoint import CheckpointWriter, CheckpointReader

values = np.array([1.0, 2.0], dtype=np.float32)
writer = CheckpointWriter("checkpoint.bin")
writer.write_tensor(values.tobytes(), shape=values.shape, dtype=0)
writer.write_metadata({"step": 1000})
writer.close()

reader = CheckpointReader("checkpoint.bin")
restored = np.frombuffer(reader.read_tensor(0), dtype=np.float32).copy()
metadata = reader.read_metadata()
reader.close()
```

### Profiler

```python
from SneppX_ALG.interface_bindings.profiler import Profiler, get_profiler, timeit

profiler = Profiler()
profiler.record("forward", 0.001)
profiler.print_summary()

@timeit("my_func")
def my_func():
    return 1

my_func()
global_entry = get_profiler().get("my_func")
```

### Quantization

```python
import numpy as np
from SneppX_ALG import Linear, Tensor
from SneppX_ALG.interface_bindings.quantization import QuantMode, QuantizedLinear

float_layer = Linear(64, 128)
quantized_layer = QuantizedLinear.from_float(float_layer, mode=QuantMode.INT8_SYM)
data = Tensor(np.random.randn(4, 64).astype(np.float32))
q_out = quantized_layer.forward(data)
```

### Model Zoo

The metadata-level `from_pretrained()` helper resolves a known model ID to a local configuration/architecture description. It does not download weights or contact Hugging Face. Loading weights from an existing local Hugging Face snapshot is a separate operation in `hf_integration`.

```python
from SneppX_ALG.interface_bindings.model_zoo import (
    get_model_config,
    get_model_config_obj,
    from_pretrained,
    extend_context,
)

config = get_model_config("llama2", "7B")
config_object = get_model_config_obj("llama2", "7B")
extended_config = extend_context(config, target_len=131072)

# Local metadata/config lookup only; this does not download model weights.
model_metadata = from_pretrained("meta-llama/Llama-2-7b-hf")
```

## Autograd & Higher-Order AD

The `SneppX_ALG.interface_bindings.autograd_ops` module provides a tape-based
autograd engine with support for first- and higher-order derivatives via
`create_graph=True` on `Tensor.backward()`.

```python
from SneppX_ALG.interface_bindings import autograd_ops as ops
from SneppX_ALG import Tensor
import numpy as np

x = Tensor(np.random.randn(4, 4).astype(np.float32))
x.requires_grad_(True)

# First-order backward (default)
out = ops.Relu.apply(x)
out.backward()                      # grad w.r.t. x, no graph retained

# Higher-order backward (create_graph retains the graph)
out.backward(create_graph=True)     # grad w.r.t. x, graph retained for 2nd order
x.grad.backward(create_graph=True)  # second-order gradient
```

### create_graph support

Most element-wise, shape, normalization, and loss ops support `create_graph=True`
in their `backward()` method, enabling second-order and higher derivatives:

**Supported with graph-connected gradients:** Add, Sub, Mul, Div, MatMul,
Pow, Neg, Relu, Sigmoid, Tanh, Gelu, Swish, Softplus, Softsign, Hardswish,
Hardtanh, Mish, SELU, Hardsigmoid, Abs, Sqrt, Exp, Log, SmoothL1Loss, HuberLoss,
BCELoss, BCEWithLogitsLoss, CrossEntropyLoss, NLLLoss, KLDivLoss, LayerNorm,
RMSNorm, DropoutFn, LinearFn, Sqrt, Reciprocal, Clamp, Remainder, Sign, Log1p,
Expm1, Trace, Diagonal, Square, Reshape, Transpose, Permute, Expand, Squeeze,
Unsqueeze, GetItem, Stack, Cat, Mean, Sum, Prod, MinDim, MaxDim, LogSumExp,
GLU, PReluFn, LogSigmoidFn, Softmax, LogSoftmax, SparseMM, SparseAddMM,
SparseSum, SparseSoftmax, SparseConv2d.

**Graph-connected but falls back to NumPy for complex indexing:** Conv1d, Conv2d,
Conv3d, ConvTranspose2d, ConvTranspose3d, MaxPool2d, AdaptiveAvgPoolFn,
AdaptiveMaxPoolFn, MaxUnpoolFn, UpsampleNearestFn, UpsampleBilinearFn,
UpsampleLinearNdFn, UnfoldFn, FoldFn, PadNdFn, EmbeddingFn, EmbeddingBagFn,
BilinearFn, FocalLoss.

For ops without graph-connected backward, calling `backward(create_graph=True)`
produces a NumPy-computed gradient wrapped as a Tensor — first-order values are
correct, but second-order AD will not propagate through that op.

### Sparse autograd

Sparse tensor operations (`SparseMM`, `SparseAddMM`, `SparseSum`, `SparseSoftmax`,
`SparseConv2d`) support `create_graph=True` with graph-connected gradient routing
via scatter-matrix multiplication, enabling second-order AD through sparse
networks.

## Running Tests

The full Python suite uses `pytest` and runs against the same code paths exercised
by the C-backed and NumPy-fallback engines:

```powershell
$env:PYTHONPATH = "bindings/python"
python -m pytest tests/python -q
```

Cryptographic regression and interoperability tests are available. The
self-generated regression suite is distinct from the official ACVP sample
vectors; neither test suite constitutes a FIPS validation certificate. The
official-vector harness currently reports incomplete ML-DSA / SLH-DSA
interoperability. See [the PQC KAT report](../pqc_kat.md) before relying on
these experimental algorithms.

```powershell
$env:PYTHONPATH = "bindings/python"
python -m pytest tests/python/test_crypto_kat.py -q
python -m pytest tests/python/test_acvp_sha3.py tests/python/test_acvp_mlkem.py tests/python/test_acvp_mldsa.py tests/python/test_acvp_slhdsa.py -q
```

## Extended utilities

The package also exposes NumPy-backed utility modules at the top level:
`sampling`, `regularization`, `callbacks`, `linalg`, `signal`, `graph`,
`stats`, `structured_output`, `rag`, `agents`, `observability`, and
`speculative`.

Import these namespaces explicitly:

```python
from SneppX_ALG import agents, rag, structured_output, observability, speculative
```
