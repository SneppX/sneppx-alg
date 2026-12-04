# Licensing migration record

**Main baseline:** `aa52afea7316d300dca69595eb4f491d6b4f3ee3`
**Working branch:** `validation/single-license-file-mainline-20261204`
**Status:** The MIT OR Apache-2.0 software direction and CC BY 4.0 documentation scope are already present on main. This branch validates consolidating project-owned license material into one canonical root file. It is not merged or released.

## Approved project direction

- Software: MIT OR Apache-2.0. Recipients may choose either license; the choices are alternatives, not cumulative requirements.
- Eligible project-authored documentation prose and individually identified original diagrams: CC BY 4.0.
- Third-party code, dependencies, test vectors, datasets, images, and other externally owned material retain their original terms.
- Copyright remains with its respective rights holder. No copyright assignment is part of this migration.
- Existing MIT grants remain valid and are not revoked or retroactively replaced.

## Historical account identity

The maintainer has confirmed that the historical GitHub account `ARIX-Algo` is also their account. This resolves the GitHub-account identity mapping for the original repository foundation and historical rebrand commits. It does not independently establish the provenance of every binary asset, copied excerpt, generated file, or third-party component.

## Single-file consolidation candidate

The candidate uses the root `LICENSE` as the canonical source-tree license document. It contains the complete MIT and Apache-2.0 license texts, followed by a clearly scoped CC BY 4.0 documentation notice linking to the canonical Creative Commons legal code.

The candidate aligns the distribution surfaces:

- Python wheels and source distributions use one `LICENSE`; the nested bindings and Model Hub build roots stage the same canonical file before packaging.
- Rust workspace members inherit the root `license-file` path, which Cargo resolves relative to the workspace root.
- CMake install and CPack metadata point to the canonical `LICENSE`.
- Conda metadata names only the canonical `LICENSE`.
- The browser playground archive is regenerated with one canonical `LICENSE`, and its integrity test compares the archived bytes with the repository file.

The playground source archive contains 219 package entries. This inventory is not proof that every source file has cleared provenance or can be relicensed.

## Rights and release blockers

1. The contributor-agreement document remains a draft. Do not treat it as adopted or as an effective grant from external contributors.
2. Complete source-level provenance review of the 219 playground package entries.
3. Confirm the original creation and redistribution rights for the logo and social-preview images. Historical account attribution alone is insufficient.
4. Refresh Python and Rust SBOMs and dependency-license inventories against the exact release dependency graph, including optional NVIDIA/SDK/EULA and platform-specific components.
5. Preserve upstream terms for NIST ACVP vectors, third-party excerpts, datasets, and all externally licensed assets.
6. Obtain qualified legal review of the final license scope and contributor terms.

## Effective-date and publication rule

This validation branch does not change the public default branch or any published release. The consolidated file becomes the repository's active source-tree notice only after all required CI and packaging checks pass and the authorized change is merged. It does not retroactively alter prior grants or third-party rights. No GitHub release, PyPI publication, or package publication is authorized by this record.
