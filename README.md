<p align="center">
  <img src="https://raw.githubusercontent.com/SneppX/Brandings/main/assets/logos/raster/sneppx-black-transparent.png#gh-light-mode-only" alt="SneppX logo" width="112">
  <img src="https://raw.githubusercontent.com/SneppX/Brandings/main/assets/logos/raster/sneppx-white-transparent.png#gh-dark-mode-only" alt="SneppX logo" width="112">
</p>

# SneppX-ALG

[![PyPI version](https://img.shields.io/pypi/v/sneppx-alg)](https://pypi.org/project/sneppx-alg/)
[![Python versions](https://img.shields.io/pypi/pyversions/sneppx-alg)](https://pypi.org/project/sneppx-alg/)
[![CI](https://github.com/SneppX/sneppx-alg/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/SneppX/sneppx-alg/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSES.md)

**A machine-learning framework you can read end to end: a native C/C++ core,
Python tensor and autograd APIs, and interactive docs that show how each piece
works.**

SneppX-ALG is an experimental open-source machine-learning framework with a
native C/C++ codebase and Python APIs for tensor operations, automatic
differentiation, and neural-network components. It is built for developers who
want to study, extend, and test a native machine-learning stack without
assuming full compatibility with a mature framework.

**Maturity: Alpha.** API coverage and validation vary by component and backend.
SneppX-ALG is not a drop-in replacement for PyTorch or TensorFlow and should
not be treated as a production security product.

## Install

```bash
python -m pip install sneppx-alg
```

For a source checkout, install the canonical Python distribution:

```bash
python -m pip install ./bindings/python
```

The latest release on PyPI is 1.5.3. See the
[release notes](https://github.com/SneppX/sneppx-alg/releases/tag/v1.5.3) for
what changed.

## Quick example

Build a tiny computation, run the backward pass, and read the gradients:

```python
import numpy as np
from SneppX_ALG import Tensor

x = Tensor(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), requires_grad=True)
w = Tensor(np.array([[1.0], [0.5]], dtype=np.float32), requires_grad=True)

loss = (x @ w).relu().sum()   # forward pass
loss.backward()               # reverse-mode autodiff

print(loss.item())            # 7.0
print(w.grad.numpy().ravel()) # [4. 6.]
```

The [Getting started guide](https://sneppx.github.io/sneppx-alg/latest/getting-started/)
covers modules, losses, optimizers, and a full training loop.

## See how it works

The documentation includes interactive tools that run in your browser:

- [Autograd visualizer](https://sneppx.github.io/sneppx-alg/latest/autograd-visualizer/): type an expression and watch reverse-mode differentiation step through the graph.
- [Matrix multiplication visualizer](https://sneppx.github.io/sneppx-alg/latest/matmul-visualizer/) and [Conv2d visualizer](https://sneppx.github.io/sneppx-alg/latest/conv-visualizer/): hover any output to see exactly what produced it.
- [Optimizer race](https://sneppx.github.io/sneppx-alg/latest/optimizer-race/) and [Loss gallery](https://sneppx.github.io/sneppx-alg/latest/loss-gallery/): compare SGD, Adam, AdamW, and NAdam, and the gradients of common losses.
- [Python playground](https://sneppx.github.io/sneppx-alg/latest/playground/): run SneppX-ALG Python code in the browser with no install.

## What is in the repository?

- **Tensor and autograd APIs:** Python tensor operations, reverse-mode
  differentiation, neural-network modules, losses, and optimizers. Feature
  coverage and numerical behavior are still being validated.
- **Native implementation:** C11/C++20 core libraries with optional native
  extensions and accelerator build options. A normal Python installation can
  use the NumPy-backed implementation.
- **Model and quantization utilities:** architecture configuration, conversion,
  and quantization tools. End-to-end pretrained-weight loading and some
  quantization/backend paths remain incomplete or experimental.
- **Repository tooling:** dependency-light codebase telemetry tools for
  scanning source files, measuring code, and checking documentation.
- **Security research components:** experimental cryptographic, memory,
  network, and verification code. These components are not independently
  audited or certified; post-quantum implementations are not fully
  interoperable with the finalized standards.

### Distributed training status

The Python distributed package currently supports single-process execution and
local dataset-index partitioning. Multi-rank process groups, collectives,
FSDP/ZeRO training, and multi-node execution are not validated as end-to-end
features. Unsupported multi-rank paths fail explicitly rather than silently
training with unsynchronized gradients. See the
[distributed support matrix](https://sneppx.github.io/sneppx-alg/latest/distributed-guide/).

## Build from source

Requirements include CMake 3.16+, a C11/C++20 toolchain, and Python for the
bindings.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

CUDA and other optional backends are not required for a basic CPU build. See
the [build guide](https://sneppx.github.io/sneppx-alg/latest/build/).

## Documentation

- [Documentation home](https://sneppx.github.io/sneppx-alg/)
- [Getting started](https://sneppx.github.io/sneppx-alg/latest/getting-started/)
- [Python API](https://sneppx.github.io/sneppx-alg/latest/api/python/)
- [Architecture and implementation status](https://sneppx.github.io/sneppx-alg/latest/ARCHITECTURE/)
- [Security limitations](https://sneppx.github.io/sneppx-alg/latest/security_layers/)
- [Framework roadmap](https://sneppx.github.io/sneppx-alg/latest/roadmap/tensorflow-pytorch-parity/)
- [Development guide](https://sneppx.github.io/sneppx-alg/latest/DEVELOPMENT/)

## Codebase telemetry

The repository includes a dependency-free CTM CLI:

```bash
sneppx-ctm .
sneppx-ctm . --format json --output ctm-report.json
```

See the [CTM documentation](https://sneppx.github.io/sneppx-alg/latest/ctm_tools/).

## Security

Security-related code has different implementation and validation levels.
Do not rely on experimental components as security boundaries or for
compliance requirements. Review the security documentation and tests before
using these components.

To report a suspected vulnerability, follow [SECURITY.md](https://github.com/SneppX/sneppx-alg/blob/main/SECURITY.md) and use
private disclosure.

## Repository automation identity

<p>
  <a href="https://github.com/apps/sneppx-bot">
    <img src="https://avatars.githubusercontent.com/u/326074188?v=4" alt="SneppX-bot avatar" width="72" align="left">
  </a>
  <strong><a href="https://sneppx.github.io/sneppx-alg/latest/automation/sneppx-bot-profile/">SneppX-bot</a></strong><br>
  Official SneppX GitHub App · SneppX organization identity<br>
  Formatting, documentation publishing, CI reporting, and repository maintenance.<br>
  <a href="https://github.com/apps/sneppx-bot">Open GitHub App</a> · <a href="https://sneppx.github.io/sneppx-alg/latest/automation/sneppx-bot-profile/">Animated profile card</a>
  <br clear="left">
</p>

View the [animated SneppX-bot profile card](https://sneppx.github.io/sneppx-alg/latest/automation/sneppx-bot-profile/) or read the [automation policy](docs/automation/sneppx-bot.md) for responsibilities, permissions, and enforcement boundaries.

## Contributing

Bug reports, feature requests, and contributions are welcome. Read
[CONTRIBUTING.md](https://github.com/SneppX/sneppx-alg/blob/main/CONTRIBUTING.md) and the [development guide](https://sneppx.github.io/sneppx-alg/latest/DEVELOPMENT/)
before making changes.

- [Issues](https://github.com/SneppX/sneppx-alg/issues)
- [Discussions](https://github.com/SneppX/sneppx-alg/discussions)
- [Pull requests](https://github.com/SneppX/sneppx-alg/pulls)

## License

**Software:** recipients may choose either the [MIT License](LICENSE) or the
[Apache License, Version 2.0](LICENSE-APACHE). These are alternatives (MIT OR
Apache-2.0), not cumulative requirements.

**Documentation:** eligible project-authored prose, tutorials, and explanatory
diagrams are licensed separately under [CC BY 4.0](LICENSE-DOCS). Executable
examples, source code, code snippets, API comments, third-party excerpts,
datasets, and assets retain their separately stated terms.

Read [LICENSES.md](LICENSES.md) and the
[licensing policy](https://sneppx.github.io/sneppx-alg/latest/legal/licensing/)
for the exact scope, exclusions, attribution rules, and contributor-rights
conditions. Existing MIT grants remain valid. Third-party components are not
relicensed by these project notices. Project logos, social-preview artwork, and
other brand assets are excluded unless a file-level notice expressly grants
reuse rights.
