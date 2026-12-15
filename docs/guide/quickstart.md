---
description: "Build SneppX-ALG from source, install its Python bindings, and run a single-process tensor example with documented limitations."
---

# Quick Start

Build SneppX-ALG from source, install the Python bindings, and run a small
single-process example. This guide demonstrates the basic CPU path; optional
native and accelerator components require their own build and validation.

## 1. Build the core

```bash
git clone https://github.com/SneppX/sneppx-alg.git
cd sneppx-alg
cmake --preset release
cmake --build build --config Release -j$(nproc)
cd build && ctest --output-on-failure
```

On Windows, use the Ninja generator (per the project note) or VS 2022:

```powershell
git clone https://github.com/SneppX/sneppx-alg.git; cd sneppx-alg
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```

> Each pipeline component has a self-test binary: `test_hss`, `test_ser`,
> `test_arc`, `test_npe`, `test_fm`. Run one to confirm the build.

## 2. Install the Python bindings

```bash
cd ..
export PYTHONPATH="$PWD/bindings/python"
pip install -e bindings/python
python -c "from SneppX_ALG import Tensor, Linear, AdamW, Trainer; print('ok')"
```

The bindings fall back to a pure-NumPy engine when no native `_SNEPPX_c`
extension is present, so imports succeed on any Python 3.9+ machine.

## 3. Run your first tensor op

```python
import numpy as np
from SneppX_ALG import Tensor

a = Tensor(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))
b = Tensor(np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32))

# Matrix multiply + activation: (2, 3) @ (3, 2) -> (2, 2)
y = (a @ b) + (a @ b).gelu()
print(y.shape)   # (2, 2)
print(y.numpy())
```

## 4. Train a tiny classifier end-to-end

```python
import numpy as np
from SneppX_ALG import F, Tensor, Linear, AdamW

np.random.seed(0)

# 2-class synthetic batch
X = Tensor(np.random.randn(64, 16).astype(np.float32))
y = Tensor(np.random.randint(0, 2, size=(64,)).astype(np.int64))

model = Linear(16, 2)
opt = AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)

for step in range(200):
    logits = model(X)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    opt.step()
    opt.zero_grad()
    if step % 50 == 0:
        print(f"step {step:3d}  loss={float(np.asarray(loss.data).reshape(-1)[0]):.4f}")
```

This example uses the Python tensor/autograd path. Other repository components
have different maturity levels; see the
[project scope and limitations](../why-sneppx-alg.md).

## 5. Serve a model (reference API)

```bash
sneppx-serve --host 127.0.0.1 --port 8000 \
    --model-config model_config.json --model-id demo
```

```python
from SneppX_ALG.interface_bindings.serving_client import ServingClient

client = ServingClient("http://127.0.0.1:8000", api_key="your-api-key")
version, output = client.generate(model="demo", inputs={"prompt": "Hello"})
print(version, output)
```

The Python server requires explicit authentication configuration for
non-loopback binds; see the [serving guide](serving.md) for the full CLI
and security notes. The native C HTTP endpoints are a reference scaffold and do
not load model weights.

## 6. Distributed support status

The current Python backend does not provide validated multi-rank training.
Multi-rank process groups, collectives, DDP synchronization, FSDP/ZeRO training,
and multi-node execution fail closed. The `DistributedSampler` can partition
dataset indices locally, but it does not communicate between processes.

See the [distributed support matrix](../distributed-guide.md) before using any
distributed API. Written tutorials and notebooks are available under
`docs/tutorials/`; each page describes its current prerequisites and limits.
