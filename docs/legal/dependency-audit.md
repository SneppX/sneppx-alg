# SneppX-ALG dependency audit

This document defines the reproducible dependency-inventory procedure. It does not certify legal compatibility by itself.

## Generated evidence

The Dependency SBOM and license inventory GitHub Actions workflow resolves each Python distribution root with its declared optional extras, then produces:

- CycloneDX JSON inventories for the resolved Python environments.
- Per-package license and notice metadata, including available full license and notice text.
- CycloneDX JSON inventories for the Rust workspace after resolving its dependency graph.
- Cargo metadata recording the exact resolved Rust packages.

The Python matrix covers the repository root, standalone Python bindings, and Model Hub. It installs all declared extras, including the Model Hub optional PyTorch extra. The Rust job resolves the workspace from its Cargo manifests; generated lockfiles and reports are CI artifacts, not automatic source changes.

Artifacts are retained for 30 days. Download and review all artifacts from the same workflow run together; do not compare reports from different runs as if they represented one dependency resolution.

## Review requirements

A successful workflow means that dependency resolution and report generation completed. It does not mean every license is known, compatible, or approved.

For every generated license inventory:

1. Review every package with an empty, UNKNOWN, or otherwise ambiguous license field.
2. Verify the upstream license text and required notices for each direct and transitive dependency.
3. Check whether the package license expression is an SPDX expression or only free-form metadata.
4. Review bundled assets, model weights, copied source, examples, and generated files separately.
5. Record any exception, its evidence, and the responsible reviewer before distributing the affected component.

The Python CycloneDX report and license inventory are complementary: the SBOM records resolved package identities and versions, while the license report records the license metadata exposed by package distributions. Neither replaces review of upstream license texts.

## Native and non-Python build inputs

The current CMake configuration fetches pybind11 v2.12.0 and GoogleTest v1.14.0 when suitable system packages are unavailable. These build inputs must be reviewed against their exact upstream release archives and notices. The Conda recipe and any additional CMake FetchContent declarations must also be checked; they are not represented by the Python and Cargo reports unless they are dependencies of those package managers.

## Licensing boundary

SneppX-ALG current project license remains MIT. Third-party components retain their own upstream licenses and notices. Generating an SBOM does not grant SNEPPX additional rights and does not authorize relicensing any contribution.

No Apache-2.0 or CC BY 4.0 license is applied by this workflow. Those changes remain blocked until the copyright-holder, contributor-provenance, and third-party compatibility reviews are complete.
