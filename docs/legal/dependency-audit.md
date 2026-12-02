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

The Python scan is a Linux/Python 3.11 snapshot. It does not yet establish that Windows, macOS, or Python 3.9 resolve identical platform-specific dependency sets.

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

The Model Hub's `torch` extra is separate from its `full` extra. Installing the audited `full,torch` set resolved PyTorch 2.15.0 and 15 NVIDIA-branded GPU components. The captured Python license inventory is not sufficient to establish one uniform license for every exact wheel: source-repository licenses, SDK EULAs, and wheel-level distribution terms must be checked independently. Treat every NVIDIA-branded wheel as restricted pending that exact-artifact review; do not assume it is covered by SneppX-ALG's MIT license:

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

The additional `cuda-toolkit 13.2.2` distribution exposes no license metadata or license text in the captured report. This is an unresolved package-metadata field, not proof that the underlying toolkit is unlicensed. The official [CUDA Toolkit 13.2 EULA](https://docs.nvidia.com/cuda/archive/13.2.0/eula/index.html) applies to the toolkit; its Attachment A identifies specific redistributable files and conditions, rather than granting blanket redistribution of every CUDA-related wheel. The [cuDNN SDK supplement](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) limits ordinary SDK redistribution to specified runtime `.so` and `.dll` files, subject to the agreement. The [NCCL source repository](https://github.com/NVIDIA/nccl) publishes BSD-licensed source, while NVIDIA's separately distributed NCCL SDK also has an [SDK license agreement](https://docs.nvidia.com/deeplearning/nccl/sla/index.html). The [NVSHMEM source repository](https://github.com/NVIDIA/nvshmem) publishes Apache-2.0 source, while NVIDIA's SDK distribution has its own [software license agreement](https://docs.nvidia.com/nvshmem/archives/nvshmem-241/pdf/NVSHMEM-SLA.pdf). These distinctions mean the exact wheel payloads and their notices must be mapped to the governing terms before redistribution; do not infer wheel rights from a source repository license. The PyTorch extra is optional and is not bundled into SneppX-ALG's own wheel by this audit. Do not advertise the combined GPU environment as MIT-only or entirely open source. The Model Hub README now documents a CPU-only installation route using the official PyTorch selector and a runtime check that `torch.version.cuda` is `None`; this route deliberately avoids claiming that the generic `torch` extra is CPU-only.

## Native and Conda build inputs

The current CMake configuration fetches these exact versions when suitable system packages are unavailable:

| Dependency | Version | Upstream license | Role |
|---|---:|---|---|
| pybind11 | 2.12.0 | BSD-3-Clause | Native Python binding build dependency |
| GoogleTest | 1.14.0 | BSD-3-Clause | Test-only dependency |

These are build/test inputs, not runtime dependencies of the Python package. Their upstream notices must remain with any distribution that bundles them.

`conda-forge-recipe/meta.yaml` is explicitly a recipe template, not a published Conda feedstock. It is not ready to publish or build as a reproducible feedstock: the source hash is an unresolved `{{ sha256 }}` template variable, the build/host requirements are not pinned to a resolved environment, and CUDA is forced on through recipe settings. It is not represented by the Python or Cargo SBOMs. Keep the Conda path blocked until a real feedstock pins the source archive hash, supported variants, and resolved build/host/run dependencies.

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
