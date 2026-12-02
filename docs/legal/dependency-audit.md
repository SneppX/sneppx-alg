# SneppX-ALG dependency audit

This is a technical inventory and license-review record, not a legal opinion or an automatic compatibility certification.

## Evidence snapshot

- **Snapshot date:** 2026-12-02
- **Source commit:** `46f4449a7f86c6882dd8e1d4ecc79be9c4eb8332`
- **GitHub Actions run:** `46861699426`
- **Validation:** all eight workflows associated with the snapshot passed.

The Python inventory ran on Ubuntu with CPython 3.11. The workflow resolves each declared optional-extra set, writes a frozen requirements file, generates a CycloneDX SBOM from the installed environment, runs pip-audit, and captures package license and notice text with pip-licenses.

| Distribution root | Resolved distributions | CycloneDX components | License rows | Unknown license metadata | Known vulnerabilities |
|---|---:|---:|---:|---:|---:|
| Repository root | 80 | 81 | 81 | 0 | 0 |
| Standalone Python bindings | 80 | 81 | 81 | 0 | 0 |
| Model Hub with `full,torch` extras | 72 | 73 | 73 | 1 | 0 |

The root and standalone bindings resolved to the same dependency set. The package counts include three Python environment/build tools (`pip`, `setuptools`, and `wheel`); the extra CycloneDX component in each report is the first-party distribution itself. The Model Hub report's one unresolved license-metadata record is `cuda-toolkit 13.2.2`. PyPI identifies this as an NVIDIA-owned meta-package that contains no software itself and installs other CUDA packages; the PyPI record does not expose a license field. The governing NVIDIA CUDA Toolkit 13.2 EULA has been identified, but this does not complete component-by-component redistribution review.

The full SBOM/license inventory is a Linux/Python 3.11 snapshot. A separate pip dry-run resolver matrix has been added for all three distribution roots (repository root, standalone bindings, Model Hub), Windows/macOS/Linux, and Python 3.9/3.11. It records platform-specific resolution plans without installing the full dependency sets. These matrix results are pending CI and must be reviewed before claiming cross-platform resolution coverage.

## Rust inventory

The workflow generates separate CycloneDX 1.6 files for both Rust workspace packages and retains the generated `Cargo.lock` and Cargo metadata in the same CI artifact.

- `neural-core-algo`: MIT; no external dependency components.
- `neural-core-distributed`: 32 dependency components; all 32 expose license expressions. The observed expressions are predominantly MIT OR Apache-2.0, with MIT, Apache-2.0 OR MIT, Unlicense OR MIT, and one expression that also includes Unicode-3.0.

No Rust dependency component in this snapshot lacked license metadata.

## Optional Python license conditions

The root and bindings reports include all declared extras, not just the core runtime set.

- `CairoSVG 2.9.1` is LGPL-3.0-or-later and arrives through the documentation/imaging extra. It is optional documentation tooling, not part of the base runtime package.
- `SciPy 1.17.1` is BSD-3-Clause; its distribution license text also carries a notice for bundled `libquadmath` under LGPL-2.1-or-later. SciPy is in the development extra, not the base runtime dependency set.
- `python-dateutil` reports a generic “Dual License” field, but its bundled license text and classifiers identify Apache-2.0 and BSD-3-Clause. It is not an unresolved license record.

These upstream terms remain attached to those dependencies. Do not copy or bundle their code or binary assets as if they were covered by SneppX-ALG's MIT license.

## Model Hub PyTorch extra

The Model Hub's `torch` extra is separate from its `full` extra. Installing the audited `full,torch` set resolved PyTorch 2.15.0 and 15 NVIDIA-branded CUDA components with proprietary NVIDIA license terms:

- `nvidia-cublas`
- `nvidia-cuda-cccl`
- `nvidia-cuda-cupti`
- `nvidia-cuda-nvrtc`
- `nvidia-cuda-runtime`
- `nvidia-cudnn-cu13`
- `nvidia-cufft`
- `nvidia-cufile`
- `nvidia-cusolver`
- `nvidia-cusparse`
- `nvidia-cusparselt-cu13`
- `nvidia-nccl-cu13`
- `nvidia-nvjitlink`
- `nvidia-nvshmem-cu13`
- `nvidia-nvtx`

The additional `cuda-toolkit 13.2.2` distribution exposes no license metadata or license text in the captured report. PyPI describes it as an NVIDIA-owned meta-package with no software of its own that installs CUDA components. The official [CUDA Toolkit 13.2 EULA](https://docs.nvidia.com/cuda/archive/13.2.0/eula/index.html) governs the toolkit, but does not provide an SPDX expression for this meta-package.

### Package-specific NVIDIA license review

The CUDA Toolkit EULA permits use of the SDK to develop and test applications released under OSI-approved licenses, but its redistribution grant is limited to the files enumerated in Attachment A and is subject to additional conditions. Attachment A names specific CUDA Runtime, cuFFT, cuBLAS, cuSPARSE, cuSOLVER, cuRAND, NPP, nvJPEG, NVRTC/NVVM, JIT-linking, CUPTI, NVTX, cuFile and related files. It is not a blanket redistribution grant for every NVIDIA Python wheel or every library installed by the `torch` extra.

Several components in the resolved set have separate license agreements and must not be treated as covered automatically by the CUDA Toolkit Attachment A:

- **cuDNN:** NVIDIA publishes a separate cuDNN SDK license agreement. Distribution is limited to portions and conditions identified by that agreement; the CUDA Toolkit list alone is insufficient.
- **NCCL:** NVIDIA publishes a separate NCCL Software License Agreement and a separate BSD license for the open-sourced portion. The existence of the BSD notice does not make the entire NCCL binary wheel BSD-licensed.
- **NVSHMEM:** NVIDIA publishes a separate NVSHMEM Software License Agreement. Its terms govern NVSHMEM, including its own distribution grant and third-party notices.
- **CCCL:** the current PyPI project `nvidia-cuda-cccl` reports `LicenseRef-NVIDIA-Proprietary`. The archived, deprecated `nvidia-cuda-cccl-cu13` project reports Apache-2.0; that metadata must not be carried over to the differently named current package.
- **Other current NVIDIA runtime wheels:** current PyPI records for packages such as `nvidia-cublas` and `nvidia-cusparse` report `LicenseRef-NVIDIA-Proprietary`. Historical `*-cu13` placeholder packages may have different metadata and are not authoritative for the renamed current packages.

Primary references checked on 2026-12-02:
- [CUDA Toolkit 13.2 EULA](https://docs.nvidia.com/cuda/archive/13.2.0/eula/index.html)
- [cuDNN Software License Agreement](https://docs.nvidia.com/cudnn/reference/eula/)
- [NCCL Software License Agreement](https://docs.nvidia.com/deeplearning/nccl/sla/index.html) and [NCCL BSD License](https://docs.nvidia.com/deeplearning/nccl/bsd/index.html)
- [NVSHMEM Software License Agreement](https://docs.nvidia.com/nvshmem/archives/nvshmem-241/pdf/NVSHMEM-SLA.pdf)
- [Current nvidia-cuda-cccl PyPI metadata](https://pypi.org/project/nvidia-cuda-cccl/), [deprecated nvidia-cuda-cccl-cu13 metadata](https://pypi.org/project/nvidia-cuda-cccl-cu13/), [nvidia-cublas metadata](https://pypi.org/project/nvidia-cublas/), and [nvidia-cusparse metadata](https://pypi.org/project/nvidia-cusparse/).

This source review identifies the relevant governing agreements and several proprietary metadata declarations; it does not complete a package-by-package mapping of each exact resolved wheel version, its embedded notices, and the files it contains. That mapping remains a release blocker for any redistributed GPU environment. The PyTorch extra is optional; the project itself does not relicense these components. Do not advertise the combined GPU environment as MIT-only or entirely open source, and do not redistribute NVIDIA components without completing that mapping. A CPU-only PyTorch installation path should be documented separately if the project wants to avoid these NVIDIA packages by default.

## Native and Conda build inputs

The current CMake configuration fetches these exact versions when suitable system packages are unavailable:

| Dependency | Version | Upstream license | Role |
|---|---:|---|---|
| pybind11 | 2.12.0 | BSD-3-Clause | Native Python binding build dependency |
| GoogleTest | 1.14.0 | BSD-3-Clause | Test-only dependency |

These are build/test inputs, not runtime dependencies of the Python package. Their upstream notices must remain with any distribution that bundles them.

`conda-forge-recipe/meta.yaml` is explicitly a reference template, not a published Conda feedstock. It is not a reproducible or build-ready recipe: the source hash is an unresolved `{{ sha256 }}` template variable, its declared version is stale relative to the current project package version, build/host requirements are not pinned to a resolved environment, and CUDA is forced on through recipe settings. It is not represented by the Python or Cargo SBOMs. Keep this path blocked; do not publish or build it until a real feedstock pins a real source archive hash, validates supported platform variants, and records resolved build/host/run dependencies.

## Setuptools advisory and source-manifest mitigation

An initial environment scan found the runner's bootstrap `setuptools 79.0.1`, which was affected by two advisories. The audit workflow now upgrades `pip`, `setuptools`, and `wheel` before resolving the project; the verified Python 3.11 environment used `setuptools 84.2.1` and reported no known Python vulnerabilities.

The project still supports Python 3.9. Setuptools 84.1.0 and later require Python 3.10 or newer, so raising the build-system minimum unconditionally would break Python 3.9 source builds. The PYSEC advisory's vulnerable path involves manifest exclusion/prune directives; the repository's `MANIFEST.in` now uses positive inclusion rules only, and the distribution validator rejects `exclude`, `global-exclude`, `recursive-exclude`, and `prune` directives. The separate Windows advisory involves the deprecated `setup_requires` path; no `setup_requires` declaration is present. This is a mitigation of the affected project paths, not a blanket claim that every older setuptools release is safe.

## Artifact review requirements

Artifacts are retained for 30 days. Download and review all artifacts from the same workflow run together; do not compare reports from different runs as if they represented one dependency resolution.

A successful workflow means resolution and report generation completed. It does not mean every license is compatible or approved. For each artifact:

1. Review all unknown or ambiguous license fields and verify upstream license texts and required notices.
2. Review bundled assets, model weights, copied source, examples, and generated files separately.
3. Review optional LGPL and proprietary components before bundling or redistributing them.
4. Keep the Python, Rust, CMake, and Conda inventories distinct; one package manager's SBOM does not cover another's build inputs.
5. Record each accepted exception and its evidence before distribution.

The current inventory is substantially more complete than the original source-path scanner, but cross-platform Python resolution and the Conda recipe remain open. MIT remains the project's declared license. No Apache-2.0 or CC BY 4.0 relicensing is authorized by these reports.
