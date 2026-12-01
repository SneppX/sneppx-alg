---
description: "Direct dependency and third-party license inventory for SneppX-ALG; not a resolved transitive SBOM."
---

# Dependency and third-party license inventory

**Audit date:** 2026-12-01  
**Scope:** dependency declarations in the repository's current Python, Rust, CMake, and Conda build manifests.  
**Status:** direct-dependency review only; **not** a complete resolved SBOM or legal compatibility certification.

## Manifest coverage

The recursive repository inventory identifies:

- Root `pyproject.toml` and `bindings/python/pyproject.toml` for the main Python distribution and development workspace
- `model_hub/pyproject.toml` for the independently packaged Model Hub component
- Root `Cargo.toml`, `lib/rust/Cargo.toml`, and `net/distributed/Cargo.toml` for the Rust workspace
- Root and nested `CMakeLists.txt` files for native and test builds
- `conda-forge-recipe/meta.yaml`, which is a reference recipe template rather than a published feedstock

The repository has no committed `Cargo.lock`, `uv.lock`, `poetry.lock`, `Pipfile.lock`, `go.mod`, `go.sum`, `package.json`, or C# project file. The declared version ranges therefore do not identify the exact resolved transitive dependency graph. No committed `vendor`, `third_party`, or `external` source tree was found in the audited snapshot.

## Python runtime dependencies

The root and standalone bindings manifests declare the same core runtime dependencies.

| Dependency | Declared constraint | Upstream license identified in this review | Notes |
|---|---:|---|---|
| NumPy | `>=1.21.0` | [BSD-3-Clause](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | Runtime numerical dependency |
| PyYAML | `>=5.1` | [MIT](https://github.com/yaml/pyyaml/blob/main/LICENSE) | YAML parsing |
| cryptography | `>=40.0.0` | [Apache-2.0 OR BSD-3-Clause](https://github.com/pyca/cryptography/blob/main/LICENSE) | Cryptographic primitives |

Optional root/bindings groups include [pytest (MIT)](https://github.com/pytest-dev/pytest/blob/main/LICENSE), [SciPy (BSD-3-Clause)](https://github.com/scipy/scipy/blob/main/LICENSE.txt), and [Hugging Face Hub (Apache-2.0)](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE), plus Uvicorn and a documentation toolchain. Uvicorn and the individual documentation plugins still require version-specific confirmation before a final transitive compatibility statement.

The documentation extra includes MkDocs, Material for MkDocs, mkdocstrings, autorefs, gen-files, section-index, literate-nav, mike, an RSS plugin, and a third-party theme package. Those optional tools are build-time documentation dependencies, not runtime dependencies of the published tensor package. Their exact selected versions and license notices have not all been independently verified in this audit.

## Model Hub dependencies

| Dependency | Declared constraint | Upstream license identified in this review | Notes |
|---|---:|---|---|
| NumPy | `>=1.21` | BSD-3-Clause | Numerical and conversion support |
| Pydantic | `>=2.0` | [MIT](https://github.com/pydantic/pydantic/blob/main/LICENSE) | Data models and validation |
| Boto3 | `>=1.28` | [Apache-2.0](https://github.com/boto/boto3/blob/develop/LICENSE) | Optional cloud-storage integrations |

Optional groups include [FastAPI (MIT)](https://github.com/fastapi/fastapi/blob/master/LICENSE), Uvicorn, [Click (BSD-3-Clause)](https://github.com/pallets/click/blob/main/LICENSE.txt), [Requests (Apache-2.0)](https://github.com/psf/requests/blob/main/LICENSE), [Rich (MIT)](https://github.com/Textualize/rich/blob/main/LICENSE), Hugging Face Hub, and PyTorch. Uvicorn, Hugging Face Hub, and PyTorch must be checked against the exact resolved versions before a release-level SBOM is approved.

## Rust dependencies

The workspace and crate manifests declare MIT for the project crates. The distributed crate declares:

| Crate | Version constraint | Upstream license identified in this review |
|---|---:|---|
| Tokio | `1` | [MIT](https://github.com/tokio-rs/tokio/blob/master/LICENSE) |
| libc | `0.2` | [MIT OR Apache-2.0](https://github.com/rust-lang/libc) |
| rand | `0.10` | [MIT OR Apache-2.0](https://github.com/rust-random/rand) |
| serde | `1` | [MIT OR Apache-2.0](https://github.com/serde-rs/serde) |
| serde_json | `1` | [MIT OR Apache-2.0](https://github.com/serde-rs/json) |
| bincode | `1` | Requires confirmation against the exact resolved release |

There is no committed Cargo lockfile, so transitive crate versions and the exact license set cannot be established from the current repository snapshot.

## Native and build dependencies

| Component | Declared source/version | License / distribution status |
|---|---|---|
| pybind11 | CMake FetchContent, v2.12.0 | [BSD-3-Clause](https://github.com/pybind/pybind11/blob/master/LICENSE) |
| GoogleTest | CMake FetchContent, v1.14.0 | [BSD-3-Clause](https://github.com/google/googletest/blob/main/LICENSE) |
| CUDAToolkit | Optional CUDA build, 12.0 or newer | External NVIDIA toolchain; not vendored by this repository. Review NVIDIA redistribution terms for any binary that bundles CUDA components. |
| NCCL | Optional distributed/GPU integration | External dependency; exact version and license were not pinned in the audited manifests. |
| Setuptools, wheel, pip, CMake, and Ninja | Python/native build tools | Build-host tools, not shipped as part of the Python packages; exact versions are controlled by the build environment. |
| Doxygen and Graphviz | Documentation workflow tools | Build-host tools, not shipped as part of the Python packages; their exact installed versions are workflow-managed. |
| C/C++ platform libraries | System toolchain / operating system | Not vendored by this repository. |

The CMake configuration fetches pybind11 and GoogleTest at explicit tags. CUDA and NCCL are optional external toolchains and must not be treated as bundled project source.

## Conda recipe status

`conda-forge-recipe/meta.yaml` is explicitly a reference template, not a published feedstock. It contains a placeholder source hash and a version value that must be reconciled before release. It is therefore not a reproducible lock of the dependencies used by a published Conda package.

## Unresolved licensing and reproducibility gaps

1. No lockfile pins the Python or Rust transitive dependency graph.
2. The Go security source has no Go module manifest; the C# bridge has no project or NuGet manifest. Their current source imports do not provide a reproducible third-party dependency inventory.
3. The documentation extra includes several plugins and a theme whose exact selected-version license metadata still needs verification.
4. The license for the exact resolved bincode release, and the exact optional Uvicorn, Hugging Face Hub, and PyTorch releases, must be checked during dependency resolution.
5. CUDA Toolkit and NCCL are external components; any redistributable binary that includes their libraries needs a separate NVIDIA terms and notice review.
6. The current source inventory is not a transitive dependency resolver and does not produce a complete SPDX or CycloneDX SBOM.

## Assessment

The direct core runtime dependencies reviewed here use permissive MIT, BSD, or Apache-family licenses. That is encouraging for the proposed MIT OR Apache-2.0 direction, but it is **not enough to certify the complete project or every optional build**. Exact versions, transitive dependencies, optional documentation packages, CUDA/NCCL distribution conditions, and contributor rights must be resolved before the project claims complete license compatibility.

## Next actions

- Generate and retain reproducible dependency resolution data for release builds.
- Generate an SPDX or CycloneDX SBOM from the resolved Python and Rust dependency graphs in CI.
- Verify all optional documentation and accelerator dependencies against the exact selected versions.
- Preserve upstream license and notice files in any future vendored or bundled dependency.
- Re-run this inventory whenever package manifests, CMake FetchContent declarations, Conda recipes, or release build inputs change.
