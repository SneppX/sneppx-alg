# SNEPPX Model Hub

SNEPPX Model Hub is an experimental Python component for model metadata, registry access, model-file management, and format conversion.

**Project maturity: Alpha.** The package provides client and registry code; it does not include a hosted managed service. A working deployment requires an API endpoint and configured storage backend.

## Install

From this directory:

```bash
python -m pip install .
```

The optional dependency groups enable serving, CLI, Hugging Face, and PyTorch integrations. Install only the extras required by your deployment.

### CPU-only PyTorch

The `torch` extra is deliberately separate from `full`. On Linux or Windows, install the CPU wheel from the official PyTorch CPU index if you do not want the CUDA runtime dependency stack:

```bash
python -m pip install ".[full]"
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.0.0"
```

On macOS, install PyTorch using the standard platform instructions from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Do not install the Model Hub's `[torch]` extra if you specifically want to avoid the default PyPI CUDA dependency resolution on Linux.

The Model Hub does not bundle PyTorch or NVIDIA libraries in its own wheel. The optional GPU dependency set remains subject to NVIDIA's separate license agreements; see the [dependency license audit](../docs/legal/dependency-audit.md) before redistributing a GPU environment.

## CLI

```bash
sneppx-hub --help
```

The CLI uses `SNEPPX_HUB_URL` and `SNEPPX_HUB_API_KEY` for API configuration. See the source documentation and examples before exposing a service to untrusted clients.

## License

The package is distributed under the MIT License. Both `LICENSE` and `COPYING` are included in the source and wheel distributions.
