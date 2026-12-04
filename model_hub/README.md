# SNEPPX Model Hub

SNEPPX Model Hub is an experimental Python component for model metadata, registry access, model-file management, and format conversion.

**Project maturity: Alpha.** The package provides client and registry code; it does not include a hosted managed service. A working deployment requires an API endpoint and configured storage backend.

## Install

From this directory:

```bash
python -m pip install .
```

The optional dependency groups enable serving, CLI, Hugging Face, and PyTorch integrations. Install only the extras required by your deployment.

S3/MinIO storage is provided by the separate `s3` extra and requires Python 3.10 or newer:

```bash
python -m pip install ".[s3]"
```

Python 3.9 remains supported for the base package and local storage. The S3 backend rejects Python 3.9 because the AWS SDK's supported dependency range there resolves to vulnerable urllib3 1.x releases.

### CPU-only PyTorch

The `torch` extra is optional and may resolve NVIDIA CUDA packages on platforms where the selected PyTorch wheel includes them. If you do not need CUDA, install the Model Hub base package without `[torch]`, then use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) and select the CPU compute platform for your operating system. The audited GPU dependency set includes NVIDIA SDK/EULA components; some terms require acceptance by an adult of legal age and restrict redistribution. Review the exact package license files and applicable agreements before installing or distributing the GPU environment.

Verify the installed build before using it:

```bash
python -c "import torch; assert torch.version.cuda is None; print(torch.__version__)"
```

Do not assume that the Model Hub's `torch` extra is CPU-only. The exact PyTorch wheel and its transitive components are selected by the configured package index and platform.

## CLI

```bash
sneppx-hub --help
```

The CLI uses `SNEPPX_HUB_URL` and `SNEPPX_HUB_API_KEY` for API configuration. Authenticate interactively with `sneppx-hub login USERNAME`; it prompts for the password without placing it in shell history or process arguments. Cached tokens are stored with owner-only permissions on POSIX systems. Avoid the legacy positional password argument. **Uploads currently default to public visibility**; pass `--visibility private` when model files must not be public. Review the source documentation before exposing a service to untrusted clients.

## License

The package software is offered under MIT OR Apache-2.0. Recipients may choose either license. Both license texts are included in the source and wheel distributions. Third-party dependencies and optional SDK/EULA components retain their own terms. See the repository's LICENSE and licensing policy for scope and exclusions.
