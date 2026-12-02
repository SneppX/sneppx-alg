# Conda recipe status

**Status: reference template only — not a supported or publishable Conda recipe.**

Do not submit this directory to conda-forge, build packages from it, or advertise Conda installation support until every blocker below is resolved.

## Known blockers

- The template version is currently `1.0.0`, while the repository-root Python project metadata has a different version.
- `source.sha256` is an unresolved Jinja variable (`{{ sha256 }}`); it is not a source integrity value.
- Build, host, and run dependencies are not pinned to a tested, platform-specific environment.
- CUDA is forced on in both `script_env` and `cmake_args`, without a CPU variant or a tested CUDA variant matrix.
- The recipe has not been built and tested in conda-build across Linux, Windows, and macOS.
- The Python and Rust SBOM workflows do not inventory the Conda build environment.

## Requirements before activation

1. Select a real, immutable source release or commit and calculate its archive SHA-256 from the exact downloaded bytes.
2. Align the recipe version with the selected source metadata.
3. Define explicit CPU and supported CUDA variants; never force CUDA for all builds.
4. Pin and resolve build/host/run dependencies for each supported platform and Python version.
5. Generate and review a Conda-specific dependency/license inventory, including compiler and CUDA build inputs.
6. Run conda-build and package import/tests on every declared platform/variant.
7. Review all upstream notices and redistribution terms before publishing.

Until those requirements pass, this template remains intentionally blocked. The project does not claim to publish or support a Conda package.
