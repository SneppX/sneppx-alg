> **Historical evidence snapshot:** This report was last assembled against an
> earlier repository commit and must not be treated as a current-main legal
> clearance or current license declaration. For the licensing migration
> candidate, see [the migration record](migration-record.md) and
> [current licensing policy](licensing.md). The historical findings below are
> retained for traceability and require refresh before release.

---
description: "Evidence-based review of SneppX-ALG license files, contribution terms, Git history, package metadata, and dependency declarations."
---

# Copyright and licensing review

**Review date:** 2026-12-03
**Repository:** [SneppX/sneppx-alg](https://github.com/SneppX/sneppx-alg)
**Repository snapshot reviewed:** `16e8f2e4539ea59aa78dbb72c50e2e9e167c6641`
**Status:** Original-work ownership confirmation recorded; third-party dependency and provenance clearance is not complete.

This is a repository evidence review, not a legal opinion. It deliberately distinguishes what the repository proves from what still needs confirmation.

## Executive findings

1. The declared project license remains MIT across the inspected package metadata.
2. All six root and nested `LICENSE`/`COPYING` files contain identical MIT text and the same `Copyright (c) 2024-2026 Ammar [SNEPPX]` notice.
3. `CONTRIBUTING.md` grants contributions under MIT. No CLA or copyright assignment was found in the inspected contribution process.
4. A direct/transitive Python and Rust SBOM snapshot now exists, alongside a Python license/notice inventory. The optional LGPL dependencies are separate installs and are not bundled in current project distributions; their upstream terms still apply to users who install them. NVIDIA EULA and package-metadata conflicts remain open; the Conda template is blocked, and image/logo asset provenance still needs rights-holder confirmation.
5. **No license change was made.** MIT remains the only declared project license.

## License-file history

| Evidence | Observed fact |
|---|---|
| Initial `LICENSE` commit, `9d7bb3a541e30f3b0a62f0c37115e8b04ab333fe`, 2026-06-24 | Added the initial MIT license text; historical Git metadata is preserved. |
| `COPYING` commit, `10cddd22c30a0983ee17d37e83020dca0ccbb687`, 2026-06-27 | Added a second copy of the MIT license text; historical Git metadata is preserved. |
| `LICENSE` update, `20e38c518939992af7fc43c548ead7aa7462ee9f`, 2026-07-10 | Updated the copyright notice and year range; current notices use the SNEPPX identity. |
| Current `AUTHORS` | Names Ammar [SNEPPX] as lead maintainer and refers readers to `CONTRIBUTORS.md`. |
| Current `CONTRIBUTORS.md` | Lists the SNEPPX account as the core maintainer; it is not a complete copyright assignment or contributor license record. |

**Copyright notice consistency:** the root `LICENSE` notice is the canonical existing notice: `Copyright (c) 2024-2026 Ammar [SNEPPX]`. The root `COPYING` and the two nested `COPYING` files have now been aligned to that exact notice. All six root/nested `LICENSE` and `COPYING` files therefore carry identical MIT text and copyright years. The existing 2024 start year was preserved rather than independently inferred from repository history. The six files also resolve to the same Git blob SHA, `2cb1740039c0d468957a5da5295c1ff373fdb648`, confirming byte-for-byte identity.

**Project identity decision recorded (2026-12-01):** SNEPPX is the sole project and copyright identity used in current repository files and notices. This naming decision does not establish rights to third-party material, co-authored contributions, employer-owned work, or generated/copied assets.

## Owner confirmation

**Owner confirmation received:** 2026-12-02. Ammar [SNEPPX] confirms that they own all original SneppX-ALG code and documentation, including original material created before the SNEPPX identity was adopted. This records the owner's representation; it is not an independent legal verification and does not extend to third-party code, dependency packages, externally licensed assets, or contributions whose rights belong to another party.

## Contributor and authorship review

A complete paginated GitHub commit-history scan was refreshed on 2026-12-03 against main commit `b19b8e0765b3d79f559f74524118e270cb847250`. It returned **3,084 commit records across 31 non-empty pages** (the following page was empty). The earliest record remains the initial repository commit `c3bf738a47b707a2d8facea4f4eea2079589db59` (2026-06-24), and the latest reviewed record is the current main commit. This is a commit-metadata inventory, not a complete authorship or copyright audit. The detailed author-label counts below are retained from the 2026-12-02 scan and were not recomputed in this refresh:

- `ammar49-cyber`: 2,578
- `legacy pre-SNEPPX Git author label`: 338
- `Ammar`: 18
- `SNEPPX Algo`: 3
- `github-actions[bot]`: 32
- `dependabot[bot]`: 3
- `claude`: 3

These are GitHub API author labels, not independent proof that historical unlinked names identify the same legal person. Ammar [SNEPPX] has separately confirmed ownership of all original SneppX-ALG code and documentation, including material created before the SNEPPX identity was adopted. Automation accounts are not treated as human rights holders.

The three commits attributed to `claude` contain `Co-Authored-By: Claude Sonnet 5.5` trailers and session references:

- `7a0a92fc5fc88224399c73f4fe51310680d25f9f`: documentation page metadata, docs content, `mkdocs.yml`, and the site override.
- `1e010b88e12f971bd3b68f1e5dd5f824f8178f98`: documentation pages and a documentation blog post.
- `f161291d14cacdb721c688040f5452b351938a1c`: README and tutorial edits, `.gitignore`, docs helper-script moves, an archived documentation snapshot, and removal of generated `proof.lean`.

The inspected diffs do not modify C, C++, Python, or Rust implementation files. They do include documentation, README, build/site metadata, and repository-support changes. The Git history records this AI-assisted provenance; it does not by itself establish copyright status or interpret the provider's terms. The owner confirmation covers the owner's representation about original project material, but it does not grant rights to third-party material.

Anthropic's published Consumer Terms of Service effective 2025-10-08 state that, subject to compliance and to the extent permitted by applicable law, Anthropic assigns the user its right, title, and interest (if any) in generated Outputs. The official [Anthropic Legal Center](https://www.anthropic.com/legal) identifies the applicable consumer and commercial terms. This is relevant contractual evidence for the three Claude-attributed commits, all dated after that effective date, but the repository does not record which Claude service/contract or account terms applied to each session. The assignment does not establish that an output is copyrightable, original, free of third-party material, or that all prompts and source material were owned by the user. Preserve the AI-assistance disclosure and keep third-party similarity/source review open. See the [Consumer Terms of Service](https://assets.claude.com/ed7f1f94a2ecb7657fb4be5af6f66c66b38fb148.pdf).

The paginated scan covers GitHub commit metadata, not work submitted outside GitHub, and does not prove the provenance of every generated/copied file or asset. Source-level and asset provenance checks therefore remain separate clearance items.

## Repository asset inventory

The recursive Git tree at reviewed main commit `16e8f2e4539ea59aa78dbb72c50e2e9e167c6641` (tree `80382a44f17c8b1a745c35b2e523b9df9079f950`) contains **1,994 entries**: 1,687 blobs/files and 307 tree/directory entries. Four binary/non-text assets were identified:

- `.github/social-preview.png`, added in commit `41e888ff58ea306d32a35547842e8ceb6fd75603` under the `ammar49-cyber` GitHub author identity.
- `docs/assets/social-preview.png`, added in commit `a3238cf55af129f7dfe68d73ed8e073455c18fb5` under the `ammar49-cyber` GitHub author identity.
- `docs/logo.jpeg`, added in commit `94980a06e2ffe1242a659b7fdc8a58f24ab37854` by the separate `ARIX-Algo` GitHub account; the commit message identifies it as an ARIX logo.
- `docs/assets/sneppx_py.zip`, the pure-Python source archive used by the browser playground, first added in commit `d9d9819f85b8c6d523861a083a7cc66831401210` under the `ammar49-cyber` GitHub identity. Commit `3d95056c49d3b4e9e96cd5612772eb0a97e8a443` subsequently added both MIT notice files to the archive.

The reviewed Git tree records these object identities and sizes (Git blob IDs are content-addressed Git object identifiers, not standalone SHA-256 checksums):

| Asset | Git blob ID | Size | Provenance status |
|---|---|---:|---|
| `.github/social-preview.png` | `58d5cd0dd44981ec0ba01d29862a3b78a4d0a62b` | 112,949 bytes | Added under `ammar49-cyber`; underlying artwork rights unconfirmed |
| `docs/assets/social-preview.png` | `0e7873d737c02b3c89edb448936ef4d939cab269` | 134,039 bytes | Added under `ammar49-cyber`; underlying artwork rights unconfirmed |
| `docs/logo.jpeg` | `b6e1dc401a52b4185c95a8f4d0b78e2fa36060c7` | 12,954 bytes | Added by `ARIX-Algo`; external rights-holder confirmation required |
| `docs/assets/sneppx_py.zip` | `8aa31b5947c51fdd107628469838953ea8cc1ccb` | 537,505 bytes | Added under `ammar49-cyber`; source contents require independent review; MIT notices are present and tested |

The Git author fields for the two social-preview images are provenance signals, not proof of copyright ownership or the absence of third-party artwork. Their source and rights remain unconfirmed. The `docs/logo.jpeg` commit is explicitly attributed to the separate `ARIX-Algo` account and describes the file as an ARIX logo; it is not covered by the owner's confirmation of original SneppX-ALG code and documentation. Do not redistribute, relicense, or represent this logo as cleared without confirmation from the relevant rights holder. The playground ZIP's Git author identity is a provenance signal only; its contents still require source-level review. None of these records independently proves that the underlying material is original or free of third-party rights. The three visual assets must be cleared before any future CC BY 4.0 or dual-license scope. Packaging detail: `MANIFEST.in` recursively includes image files under `docs/`, so `docs/assets/social-preview.png` and `docs/logo.jpeg` are present in source-distribution inputs. `.github/social-preview.png` is outside that inclusion rule and is not part of the Python sdist. The two packaged images must be cleared before any source-distribution publication; no PyPI or GitHub release has been made by this work.

A follow-up recursive tree inventory of reviewed main commit `16e8f2e4539ea59aa78dbb72c50e2e9e167c6641` found 1,994 tracked entries and exactly four binary/non-text assets by extension: the two social-preview PNGs, `docs/logo.jpeg`, and `docs/assets/sneppx_py.zip`. No committed model-weight or native binary artifacts with `.pt`, `.pth`, `.onnx`, `.safetensors`, `.whl`, `.so`, `.dll`, or `.exe` extensions were found. This is a repository-path inventory; it does not prove that SVGs, embedded snippets, or generated text content are original, nor does it establish image copyright ownership.

The playground archive contained 219 entries under `SneppX_ALG/` and no `LICENSE` or `COPYING` entry. Because the archive is downloaded by the public browser playground, that omitted the MIT notice from this source-code distribution. The archive now includes both root MIT notice files (221 entries total), and a regression test checks ZIP integrity, safe member paths, and exact notice parity with the repository files.

## Package and dependency declarations inspected

The following package manifests identify MIT for their own project package:

| Manifest | Declared license / relevant dependencies |
|---|---|
| Root `pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional pytest, SciPy, Hugging Face, Uvicorn, and documentation tooling |
| `bindings/python/pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional development, serving, Hugging Face, and documentation packages |
| `model_hub/pyproject.toml` | MIT; NumPy, Pydantic, Boto3; optional FastAPI, Uvicorn, Click, Requests, Rich, Hugging Face, and PyTorch |
| Root `Cargo.toml`, `lib/rust/Cargo.toml`, `net/distributed/Cargo.toml` | MIT; distributed crate declares Tokio, libc, rand, serde, serde_json, and bincode |

The CMake configuration fetches **pybind11 v2.12.0 (BSD-3-Clause)** for Python bindings and **GoogleTest v1.14.0 (BSD-3-Clause)** for tests when system packages are unavailable. Both are build/test inputs, not Python runtime dependencies.

The `tests/data/acvp/` directory contains selected NIST ACVP sample data from `usnistgov/ACVP-Server`, pinned to upstream commit `c719d09ba78c58c8a2083f0967c23fafb2e088bc`. The source repository's [ACVP licensing terms](https://github.com/usnistgov/ACVP#licensing-terms), reviewed at commit `019589be4b7e0e053374f8fcfeeef310f6b7ae1e`, state the data is provided as a public service, is public domain in the United States to the extent created by NIST employees, and grants a worldwide royalty-free right to publish, adapt, and distribute to the extent NIST may hold copyright elsewhere. The terms require explicit NIST acknowledgement and a notice describing modifications. `tests/data/acvp/NOTICE.md` now records the source, pinned revision, selected subsets, transformations, and attribution. These test vectors are not relicensed under SneppX-ALG's MIT license. The ACVP licensing statement notes third-party contributors and grants worldwide rights only to the extent NIST may hold copyright outside the United States; the published notice does not identify the rights status of each third-party contribution. The NIST attribution is recorded, but any separately identified third-party-authored material remains subject to independent review. The ML-KEM roundtrip seed file is project self-parity data derived from NIST key-generation prompt inputs, not an official NIST encapsulation/decapsulation result set. A source-by-source comparison also found that several older files labelled as official NIST vectors did not match the cited upstream data and contained synthetic placeholders; those files were replaced in the current tree with pinned upstream subsets and the correction is documented in `docs/pqc_kat.md`.

The reviewed recursive Git tree contains 1,994 entries at main commit `16e8f2e4539ea59aa78dbb72c50e2e9e167c6641` (2026-12-03 review). It includes the root and nested Python `pyproject.toml` files, the Python `setup.py` shim, the root and two nested Cargo manifests, the Conda `meta.yaml` recipe, and CMake build definitions. No committed dependency lockfiles or obvious `vendor`, `third_party`, or `external` directories were found. The CI audit now captures resolved Python requirements, Python CycloneDX SBOMs, Python license/notice inventories, per-crate Rust CycloneDX SBOMs, Cargo metadata, and the generated `Cargo.lock` as run artifacts. These artifacts are not committed lockfiles. The source inventory utility remains a path/header inventory, not an SBOM generator. The Python wheel and sdist validation checks both notices in all three Python distribution roots. GitHub code search did not find project SPDX headers beyond the inventory utility and its tests; that search is not exhaustive.

**Result:** package declarations and all six project MIT notices are internally aligned, and direct/transitive Python and Rust SBOMs exist for the recorded Linux/Python 3.11 snapshot. Legal compatibility is not fully cleared: optional LGPL dependencies are installed separately and are not bundled in current project distributions; the Model Hub GPU extra contains NVIDIA SDK components with unresolved metadata-versus-license-file conflicts and EULA redistribution conditions; the Conda recipe remains a blocked, non-reproducible template; and the source/rights for three image assets remain unconfirmed.

## Contribution terms

The current contribution guide says contributions are licensed under MIT. No CLA, copyright assignment, or explicit additional-license grant was found in the inspected policy. The project therefore must not assume it can add Apache-2.0 or CC BY 4.0 to existing contributions.

The contribution guide now clarifies that the current grant is MIT-only, is not a copyright assignment, and does not silently authorize additional licenses. Any future CLA must be explicit, prospective, and non-exclusive unless the project separately decides otherwise.

### Prospective contributor agreement design (not adopted)

If the project later approves MIT OR Apache-2.0 for code and CC BY 4.0 for project-authored documentation, the proposed contributor agreement should:

- Apply only to contributions submitted after the agreement's effective date; it must not purport to relicense earlier contributions.
- Grant the project a worldwide, perpetual, irrevocable, non-exclusive, royalty-free right to use, reproduce, modify, sublicense, and distribute contributed code under the approved project licenses.
- Include an express patent license limited to patent claims necessarily infringed by the contribution or its combination with the project, with a clearly drafted patent-litigation termination clause.
- Address documentation contributions separately, with an explicit CC BY 4.0 grant for contributor-authored documentation and exclusions for embedded code and third-party content.
- Require contributors to identify third-party material, its source, and its license, and to confirm they have authority to make the grant (including any employer or contractor approvals).
- Preserve contributor copyright ownership; no assignment is proposed.
- Include no proprietary/commercial-only licensing grant and no requirement that contributors surrender unrelated intellectual property.

This is a design specification, not an operative agreement. It must receive qualified legal review and explicit project approval before being published as a required contribution condition. A fuller [non-binding contributor agreement draft](contributor-agreement-draft.md) is published separately and remains not adopted.

## Decisions implemented in this phase

- Keep the MIT license in force.
- Standardize current notices on SNEPPX while preserving the MIT license terms and existing grants.
- Do not apply Apache-2.0 or CC BY 4.0 yet.
- Do not introduce a proprietary or paid commercial license.
- Clarify MIT's actual effect: downstream commercial use is permitted by MIT; the project is not offering a separate proprietary commercial license.
- Require third-party provenance and license information for new copied or adapted material.
- Publish this review and the licensing policy in the documentation.

## Dependency inventory implementation

The CI workflow at `.github/workflows/dependency-sbom.yml` generates Python and Rust SBOMs and license/notice artifacts. The successful run `47164411700`, attempt 4, validated the reviewed source commit `aae2afdc1b4676f9d2499a9e779c4284de115938` across 22 jobs: 18 Python core-compatibility matrix jobs, three Python dependency inventories, and one Rust workspace SBOM job. All 22 jobs completed successfully; the run produced 22 artifacts, including platform-specific inventories. The other nine push-triggered workflows for the same commit also completed successfully. This records CI evidence for the reviewed snapshot; it does not itself constitute legal clearance. The 2026-12-03 Linux/Python 3.11 snapshot found 80 resolved distributions each for the repository root and standalone bindings (zero unknown license fields and zero reported vulnerabilities), and 72 resolved distributions for Model Hub with `full,torch,s3` extras (one unknown license-metadata record for `cuda-toolkit 13.2.2`, zero reported vulnerabilities). The Model Hub GPU extra resolved 15 NVIDIA-branded components. Their license treatment must be determined per exact wheel/artifact: NVIDIA SDK EULAs and open-source source-repository licenses are not interchangeable, and a source license does not automatically establish redistribution rights for a separately packaged binary wheel. The Rust distributed crate resolved 32 dependencies with license expressions present for all 32. pybind11 2.12.0 and GoogleTest 1.14.0 were verified as BSD-3-Clause build/test inputs. The detailed counts, scope, and limitations are recorded in dependency-audit.md. These reports do not settle legal ownership, approve NVIDIA terms, resolve the Conda template, or authorize relicensing.

## Remaining clearance checklist

- [x] Use SNEPPX as the sole project and copyright identity in current repository files and notices.
- [x] Record Ammar [SNEPPX]'s 2026-12-02 confirmation of ownership of all original SneppX-ALG code and documentation, including material created before the SNEPPX identity was adopted.
- [x] Review the three Claude co-authored commit diffs; the refreshed 2026-12-03 GitHub history inventory contains 3,084 commit records. Source-level provenance of imported/generated assets remains a separate open item.
- [x] Generate Python and Rust direct/transitive SBOMs and Python license/notice inventories for the recorded Linux/Python 3.11 snapshot.
- [x] Identify and pin the NIST ACVP test-vector source, add the required NIST attribution/modification notice, and distinguish official vectors from project self-parity seeds.
- [x] Extract and review the exact NVIDIA package versions and license-file texts from the pinned Model Hub CI artifact: 12 wheels carry NVIDIA EULA/SDK terms; CCCL, NCCL, and NVTX have open-source license text that conflicts with their proprietary metadata expressions.
- [x] Resolve the `cuda-toolkit 13.2.2` unknown license-metadata field as a no-software meta-package; assess the separately installed component packages rather than treating the meta-package as a standalone binary.
- [x] Verify that the current `sneppx-hub` wheel/sdist does not bundle the 15 NVIDIA distributions; they are resolved separately only when users install the optional `torch` extra.
- [ ] Resolve the CCCL/NCCL/NVTX metadata-versus-license-file conflicts and complete a legal review of redistribution rights under the exact NVIDIA EULAs before bundling or redistributing a GPU environment. Keep the GPU extra optional.
- [x] Identify CairoSVG 2.9.1 as LGPL-3.0-or-later in the optional documentation/imaging extra and record SciPy 1.17.1's BSD license plus its conditional libquadmath LGPL-2.1-or-later notice in the optional development extra.
- [x] Verify that the current Python wheels/sdists declare these as separately installed dependencies and do not bundle CairoSVG, SciPy, or libquadmath. Reassess if future installers or binary bundles vendor dependencies.
- [x] Document the Conda recipe as a blocked, non-publishable reference template; its source hash, version, build/host pins, and CUDA variants are not reproducible.
- [ ] Before advertising Conda support, either replace the template with a pinned, tested feedstock or formally remove the unsupported path.
- [x] Add both MIT notices to the browser playground source archive and validate its integrity, member paths, and notice parity in CI.
- [ ] Confirm the source and rights for `.github/social-preview.png`, `docs/assets/social-preview.png`, and `docs/logo.jpeg`; Git author metadata is not sufficient proof. Review any other generated/copied assets, examples, snippets, or model files before relicensing.
- [x] Verify that source distributions and wheels include both license notices in all three Python distribution roots.
- [ ] Only after the above, decide whether to enable MIT OR Apache-2.0 for code and CC BY 4.0 for documentation, and obtain any required explicit permissions.

## Conclusion

The safe legal baseline is documented: **MIT remains in force; no additional license has been applied.** The proposed dual-license and documentation-license changes remain gated on contributor-rights clearance and a complete third-party audit. This is intentional risk control, not an implementation omission.
