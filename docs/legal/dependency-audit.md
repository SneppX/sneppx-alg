# SneppX-ALG dependency audit

This is a technical inventory and license-review record, not a legal opinion or an automatic compatibility certification.

## Evidence snapshot

- **Snapshot date:** 2026-12-03
- **Source commit:** `44196d19d4af5659a9f41bdf6aa930c6b2a5c0ce`
- **GitHub Actions run:** `47144282217` (`Dependency SBOM and license inventory`, attempt 2)
- **Validation:** all 22 jobs in the SBOM workflow and all eight repository workflows associated with this `main` commit completed successfully.

The Python inventory ran on Ubuntu with CPython 3.11. The workflow resolves each declared optional-extra set, writes a frozen requirements file, generates a CycloneDX SBOM from the installed environment, runs pip-audit, and captures package license and notice text with pip-licenses.

## Latest cross-platform workflow validation

The most recent complete dependency-audit run for the repository, `47284613792` (attempt 1), validated source commit `3c3fc8dc6a4d29f1b6e64713cca2d71d765e0a22`. All **22 of 22 jobs** succeeded: 18 Python core-compatibility matrix jobs, three Python dependency inventories, and one Rust workspace SBOM job. The matrix covered Ubuntu 24.04, Windows 2022, and macOS 15; CPython 3.9 and 3.12; and the repository root, standalone Python bindings, and Model Hub. The run produced 22 workflow artifacts, including platform-specific dependency/license reports. The root, bindings, Model Hub, and Rust inventory artifacts are IDs `15817133617`, `15816682143`, `15817376708`, and `15816547544`, respectively. All nine other push-triggered repository workflows for that same source commit also succeeded. The successful run verifies the configured core-dependency matrix and artifact generation; it does not imply that optional extras were installed on every platform or that every third-party license is approved.

| Distribution root | Resolved distributions | CycloneDX components | License rows | Unknown license metadata | Known vulnerabilities |
|---|---:|---:|---:|---:|---:|
| Repository root | 80 | 81 | 81 | 0 | 0 |
| Standalone Python bindings | 80 | 81 | 81 | 0 | 0 |
| Model Hub with `full,torch,s3` extras | 72 | 73 | 73 | 1 | 0 |

The root and standalone bindings resolved to the same dependency set. The package counts include three Python environment/build tools (`pip`, `setuptools`, and `wheel`); the extra CycloneDX component in each report is the first-party distribution itself. The Model Hub report's one unresolved license-metadata record is `cuda-toolkit 13.2.2`. PyPI identifies this as an NVIDIA-owned meta-package that contains no software itself and installs other CUDA packages; the PyPI record does not expose a license field. The governing NVIDIA CUDA Toolkit 13.2 EULA has been identified, but this does not complete component-by-component redistribution review.

The SBOM and full-extra inventory is a Linux/Python 3.11 snapshot. Platform-specific core dependency resolution is covered separately by the matrix below; it does not imply that optional extras resolve identically on every operating system.

## Cross-platform core dependency follow-up

The workflow includes a 3-operating-system × 2-Python-version × 3-distribution-root matrix: Ubuntu 24.04, Windows 2022, and macOS 15; CPython 3.9 and 3.12; repository root, standalone bindings, and Model Hub. Each of the 18 matrix jobs resolves and installs the package's core dependencies, runs `pip check` and `pip-audit`, and captures a platform-specific license inventory. All 18 matrix jobs passed in workflow run `47144282217` (attempt 2) on `main` commit `44196d19d4af5659a9f41bdf6aa930c6b2a5c0ce`; the latest full SBOM workflow, run `47284613792` attempt 1 on source commit `3c3fc8dc6a4d29f1b6e64713cca2d71d765e0a22`, independently passed the same 18-job matrix. The matrix does not install optional extras such as docs/imaging or PyTorch; those remain separately inventoried in the Linux/Python 3.11 full-extra audit above. The workflow uses `pip-audit 2.9.0` on Python 3.9 and `2.10.1` on Python 3.12 because `2.10.0` raised the minimum supported Python version to 3.10. The audit runs against the frozen resolved requirements with dependency expansion disabled because the environment has already been fully resolved; the job fails if the tool does not produce a valid JSON report or reports known vulnerabilities.

## Rust inventory

The workflow generates separate CycloneDX 1.6 files for both Rust workspace packages and retains the generated `Cargo.lock` and Cargo metadata in the same CI artifact.

- `neural-core-algo`: MIT; no external dependency components.
- `neural-core-distributed`: 32 dependency components; all 32 expose license expressions. The observed expressions are predominantly MIT OR Apache-2.0, with MIT, Apache-2.0 OR MIT, Unlicense OR MIT, and one expression that also includes Unicode-3.0.

No Rust dependency component in this snapshot lacked license metadata.

## Optional Python license conditions

The root and bindings reports include all declared extras, not just the core runtime set.

- `CairoSVG 2.9.1` is LGPL-3.0-or-later and arrives through the documentation/imaging extra. It is optional documentation tooling, not part of the base runtime package.
- `SciPy 1.17.1` is BSD-3-Clause; its generic distribution license text lists `libquadmath` under LGPL-2.1-or-later as a library that may be bundled depending on the build. The license file alone does not prove that this exact wheel contains `libquadmath`; inspect the wheel contents before redistributing it. SciPy is in the development extra, not the base runtime dependency set.
- `python-dateutil` reports a generic “Dual License” field, but its bundled license text and classifiers identify Apache-2.0 and BSD-3-Clause. It is not an unresolved license record.

These upstream terms remain attached to those dependencies. The current project wheel/sdist manifests declare these packages as separate dependencies; they do not vendor or bundle CairoSVG, SciPy, or their libraries. The root `MANIFEST.in` includes project source, documentation, and test Python files, not installed dependency wheels. Do not copy or bundle their code or binary assets as if they were covered by SneppX-ALG's MIT license. Reassess this if a future installer, Conda package, container, or binary bundle vendors dependencies.

## Model Hub PyTorch extra

The Model Hub's `torch` extra is separate from its `full` extra. Installing the audited `full,torch,s3` set resolved PyTorch 2.15.0 and 15 NVIDIA-branded GPU distributions. The exact versions and license-file contents below were read from the `python-licenses.json` file in GitHub Actions run `46861699426`, artifact `dependency-audit-python-model-hub` (artifact ID `15594366851`). The same inventory records PyTorch 2.15.0 with a multi-license expression (`Apache-2.0`, `Apache-2.0 WITH LLVM-exception`, `BSD-2-Clause`, `BSD-3-Clause`, `BSL-1.0`, `ISC`, `MIT`, and `Zlib`) and a bundled third-party notice file. Triton 3.9.0 is MIT; `cuda-bindings` 13.5.0 and `cuda-pathfinder` 1.9.1 are Apache-2.0. These CUDA-related Python packages are not all under one license; preserve each distribution's own license and notice files.

**Twelve distributions include NVIDIA EULA/SDK terms in their captured license files:**

| Distribution | Resolved version | Captured license evidence |
|---|---:|---|
| `nvidia-cublas` | 13.4.1.3 | NVIDIA End User License Agreement |
| `nvidia-cuda-cupti` | 13.2.86 | NVIDIA End User License Agreement |
| `nvidia-cuda-nvrtc` | 13.2.86 | NVIDIA End User License Agreement |
| `nvidia-cuda-runtime` | 13.2.86 | NVIDIA End User License Agreement |
| `nvidia-cudnn-cu13` | 9.26.0.51 | NVIDIA Software Development Kit license agreement |
| `nvidia-cufft` | 12.2.0.57 | NVIDIA End User License Agreement |
| `nvidia-cufile` | 1.17.1.22 | NVIDIA End User License Agreement |
| `nvidia-cusolver` | 12.2.0.11 | NVIDIA End User License Agreement |
| `nvidia-cusparse` | 12.7.10.12 | NVIDIA End User License Agreement |
| `nvidia-cusparselt-cu13` | 0.8.1 | NVIDIA Software Development Kit license agreement; metadata says `NVIDIA Proprietary Software` |
| `nvidia-nvjitlink` | 13.5.37 | NVIDIA End User License Agreement |
| `nvidia-nvshmem-cu13` | 3.7.2 | NVIDIA End User License Agreement |

These agreements restrict use and redistribution to the specific rights and distributable portions described in each agreement. The captured SDK agreement text states that it may only be accepted by an adult of legal age of majority in the country of use. Do not accept, bundle, or redistribute these SDK components on the assumption that the SneppX-ALG MIT license covers them. The CUDA Toolkit 13.2 EULA's Attachment A similarly identifies specific redistributable files and conditions; it is not a blanket redistribution grant for every CUDA-related wheel. The [cuDNN SDK supplement](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) has its own runtime redistribution restrictions.

**Three additional distributions have open-source license texts but conflicting NVIDIA proprietary metadata expressions:**

| Distribution | Resolved version | Captured license-file text | Metadata discrepancy |
|---|---:|---|---|
| `nvidia-cuda-cccl` | 13.3.5.0.6 | Apache-2.0, LLVM exception, and BSD notices for included components | `LicenseRef-NVIDIA-Proprietary` |
| `nvidia-nccl-cu13` | 2.30.7 | BSD-style source/binary redistribution terms | `LicenseRef-NVIDIA-Proprietary` |
| `nvidia-nvtx` | 13.2.86 | Apache-2.0 with LLVM exception | `LicenseRef-NVIDIA-Proprietary` |

The license-file text and the package metadata disagree for these three wheels. The [NCCL source repository](https://github.com/NVIDIA/nccl) and [CCCL source repository](https://github.com/NVIDIA/cccl) publish open-source component licenses, but this audit does not assume that a source-repository license overrides wheel metadata or covers every bundled binary. Preserve the captured license texts and notices, and resolve the metadata conflict against NVIDIA's exact package release terms before redistributing these wheels.

The additional `cuda-toolkit 13.2.2` distribution exposes `UNKNOWN` for its license expression, metadata, and license text in the same artifact. PyPI describes this package as a [meta-package containing no software that only installs other packages](https://pypi.org/project/cuda-toolkit/13.2.2/); the missing license field therefore belongs to the installer/meta-package, not to the component binaries listed above. The official [CUDA Toolkit 13.2 EULA](https://docs.nvidia.com/cuda/archive/13.2.0/eula/index.html) governs the toolkit content and its Attachment A identifies specific redistributable files and conditions. The component package license files remain the controlling evidence for the separately installed wheels. The PyTorch extra is optional and the NVIDIA distributions are installed separately by pip; they are not bundled into the `sneppx-hub` wheel/sdist by the current package manifest. Do not advertise the combined GPU environment as MIT-only or entirely open source. The Model Hub README now documents a CPU-only installation route using the official PyTorch selector and a runtime check that `torch.version.cuda` is `None`; this route deliberately avoids claiming that the generic `torch` extra is CPU-only.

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

The current inventory is substantially more complete than the original source-path scanner. Core Python dependency resolution has passed the configured 18-job operating-system/Python-version/distribution-root matrix; optional extras are inventoried on Linux/Python 3.11 and are not claimed as cross-platform tested. The Conda recipe remains a blocked, non-reproducible template. MIT remains the project's declared license. No Apache-2.0 or CC BY 4.0 relicensing is authorized by these reports.
