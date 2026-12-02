---
description: "Evidence-based review of SneppX-ALG license files, contribution terms, Git history, package metadata, and dependency declarations."
---

# Copyright and licensing review

**Review date:** 2026-12-02
**Repository:** [SneppX/sneppx-alg](https://github.com/SneppX/sneppx-alg)
**Reviewed main commit:** `2c6d5a59b98a4cce99968aaaf466de2a68dc1996`
**Status:** Original-work ownership confirmation recorded; third-party dependency and provenance clearance is not complete.

This is a repository evidence review, not a legal opinion. It deliberately distinguishes what the repository proves from what still needs confirmation.

## Executive findings

1. The declared project license remains MIT across the inspected package metadata.
2. Current license notices use the SNEPPX identity, retain MIT terms, and have matching 2024–2026 copyright ranges in the inspected root and nested copies.
3. `CONTRIBUTING.md` grants contributions under MIT. No CLA or copyright assignment was found in the inspected contribution process.
4. A direct/transitive Python and Rust SBOM snapshot now exists, alongside a Python license/notice inventory. Manual compatibility review is still open for optional LGPL and NVIDIA components, the Conda recipe, and contributor provenance.
5. **No license change was made.** MIT remains the only declared project license.

## License-file history

| Evidence | Observed fact |
|---|---|
| Initial `LICENSE` commit, `9d7bb3a541e30f3b0a62f0c37115e8b04ab333fe`, 2026-06-24 | Added the initial MIT license text; historical Git metadata is preserved. |
| `COPYING` commit, `10cddd22c30a0983ee17d37e83020dca0ccbb687`, 2026-06-27 | Added a second copy of the MIT license text; historical Git metadata is preserved. |
| `LICENSE` update, `20e38c518939992af7fc43c548ead7aa7462ee9f`, 2026-07-10 | Updated the copyright notice and year range; current notices use the SNEPPX identity. |
| Current `AUTHORS` | Names Ammar [SNEPPX] as lead maintainer and refers readers to `CONTRIBUTORS.md`. |
| Current `CONTRIBUTORS.md` | Lists the SNEPPX account as the core maintainer; it is not a complete copyright assignment or contributor license record. |

**Current notice consistency:** the root `LICENSE` and `COPYING` both say `Copyright (c) 2024-2026 Ammar [SNEPPX]` and contain the same MIT terms. The corresponding files in `bindings/python` and `model_hub` are also byte-identical copies of their root counterparts. No current year-range discrepancy was found in the inspected `main` snapshot. The owner has confirmed ownership of original project code and documentation; the exact first-publication/creation date represented by the 2024 start year was not independently established by this repository check.

**Project identity decision recorded (2026-12-01):** SNEPPX is the sole project and copyright identity used in current repository files and notices. This naming decision does not establish rights to third-party material, co-authored contributions, employer-owned work, or generated/copied assets.

## Owner confirmation

**Owner confirmation received:** 2026-12-02. Ammar [SNEPPX] confirms that they own all original SneppX-ALG code and documentation, including original material created before the SNEPPX identity was adopted. This records the owner's representation; it is not an independent legal verification and does not extend to third-party code, dependency packages, externally licensed assets, or contributions whose rights belong to another party.

## Contributor and authorship review

The complete GitHub commit-list pagination returned 3,000 commit records across 30 pages (the next page was empty) at the 2026-12-02 review. The GitHub author fields group those records as follows:

- `ammar49-cyber`: 2,603 commits
- `ARIX-Algo`: 338 commits
- `github-actions[bot]`: 32 commits
- `Ammar`: 18 commits
- `claude`: 3 commits
- `dependabot[bot]`: 3 commits
- `SNEPPX Algo`: 3 commits

The owner has confirmed that all original SneppX-ALG code and documentation, including material created before adopting the SNEPPX identity, are owned by them. The historical `ARIX-Algo`, `Ammar`, and `SNEPPX Algo` author strings are therefore recorded as historical Git metadata, not treated as independent evidence of another rights holder. The bot and AI-assisted records remain distinct from ordinary human-authored commit attribution. Commit metadata does not prove the authorship or rights status of every individual file.

The three recent `claude` commits include explicit `Co-Authored-By: Claude Sonnet 5.5` trailers and session references. The inspected diffs cover README content and links, `.gitignore`/generated proof-file cleanup, a profiling tutorial link correction, SEO descriptions across documentation pages, technical explainers for matmul/Conv2d/autograd/optimizers, status clarifications on roadmap/vision/distributed/compliance/serving pages, and an audit blog post. The inspected diffs did not show third-party code being copied into the repository or a change to the project's license terms. These commits are AI-assisted authorship/provenance signals; they do not independently establish copyrightability, provider-term compliance, or rights in any embedded third-party content. The owner has confirmed ownership of original project code and documentation, but source-level review of all generated/copied content and any third-party material remains necessary before relicensing. Automation commits are not treated as human copyright ownership. GitHub author fields, commit signatures, co-author trailers, and the current `AUTHORS` file are useful provenance signals, but none alone establishes the legal identity or rights of every contributor.

The commit-list metadata was reviewed across all 3,000 records returned by GitHub. This does not reveal contributions made outside the repository, establish the legal identity behind every historical author string, or prove the provenance of every generated/copied file. Those source-level and external-contribution checks remain open.

## Package and dependency declarations inspected

The following package manifests identify MIT for their own project package:

| Manifest | Declared license / relevant dependencies |
|---|---|
| Root `pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional pytest, SciPy, Hugging Face, Uvicorn, and documentation tooling |
| `bindings/python/pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional development, serving, Hugging Face, and documentation packages |
| `model_hub/pyproject.toml` | MIT; NumPy, Pydantic, Boto3; optional FastAPI, Uvicorn, Click, Requests, Rich, Hugging Face, and PyTorch |
| Root `Cargo.toml`, `lib/rust/Cargo.toml`, `net/distributed/Cargo.toml` | MIT; distributed crate declares Tokio, libc, rand, serde, serde_json, and bincode |

The CMake configuration fetches **pybind11 v2.12.0 (BSD-3-Clause)** for Python bindings and **GoogleTest v1.14.0 (BSD-3-Clause)** for tests when system packages are unavailable. Both are build/test inputs, not Python runtime dependencies.

The current recursive Git tree contains 1,987 entries at the 2026-12-01 snapshot. It includes the root and nested Python `pyproject.toml` files, the Python `setup.py` shim, the root and two nested Cargo manifests, the Conda `meta.yaml` recipe, and CMake build definitions. No committed dependency lockfiles or obvious `vendor`, `third_party`, or `external` directories were found. The CI audit now captures resolved Python requirements, Python CycloneDX SBOMs, Python license/notice inventories, per-crate Rust CycloneDX SBOMs, Cargo metadata, and the generated `Cargo.lock` as run artifacts. These artifacts are not committed lockfiles. The source inventory utility remains a path/header inventory, not an SBOM generator. The Python wheel and sdist validation checks both notices in all three Python distribution roots. GitHub code search did not find project SPDX headers beyond the inventory utility and its tests; that search is not exhaustive.

**Result:** package declarations are internally aligned on MIT, and direct/transitive Python and Rust SBOMs now exist for the recorded Linux/Python 3.11 snapshot. Legal compatibility is not cleared: the optional Model Hub torch extra pulls proprietary NVIDIA components, one CUDA toolkit license remains unknown, optional docs/dev dependencies carry LGPL notices, the Conda recipe is unresolved, and contributor ownership/provenance remains open.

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

This is a design specification, not an operative agreement. It must receive qualified legal review and explicit project approval before being published as a required contribution condition.

## Decisions implemented in this phase

- Keep the MIT license in force.
- Standardize current notices on SNEPPX while preserving the MIT license terms and existing grants.
- Do not apply Apache-2.0 or CC BY 4.0 yet.
- Do not introduce a proprietary or paid commercial license.
- Clarify MIT's actual effect: downstream commercial use is permitted by MIT; the project is not offering a separate proprietary commercial license.
- Require third-party provenance and license information for new copied or adapted material.
- Publish this review and the licensing policy in the documentation.

## Dependency inventory implementation

The CI workflow at .github/workflows/dependency-sbom.yml generates Python and Rust SBOMs and license/notice artifacts. The 2026-12-02 snapshot found 80 resolved distributions each for the repository root and standalone bindings (zero unknown license fields and zero reported vulnerabilities), and 72 resolved distributions for Model Hub with `full,torch` extras (one unknown license record for `cuda-toolkit 13.2.2`, zero reported vulnerabilities). The Model Hub torch extra also resolved 15 NVIDIA components with proprietary license terms. The Rust distributed crate resolved 32 dependencies with license expressions present for all 32. pybind11 2.12.0 and GoogleTest 1.14.0 were verified as BSD-3-Clause build/test inputs. The detailed counts, scope, and limitations are recorded in dependency-audit.md. These reports do not settle legal ownership, approve NVIDIA terms, resolve the Conda template, or authorize relicensing.

## Remaining clearance checklist

- [x] Use SNEPPX as the sole project and copyright identity in current repository files and notices.
- [x] Record Ammar [SNEPPX]'s 2026-12-02 confirmation of ownership of all original SneppX-ALG code and documentation, including material created before the SNEPPX identity was adopted.
- [ ] Review the full Git history and source-level authorship for code and documentation, including the three Claude co-authored commits and any generated/copied contributions.
- [x] Generate Python and Rust direct/transitive SBOMs and Python license/notice inventories for the recorded Linux/Python 3.11 snapshot.
- [ ] Review the optional LGPL dependencies, NVIDIA proprietary components, and the unresolved `cuda-toolkit` license record before distributing affected environments.
- [ ] Resolve the unpinned Conda recipe and audit Windows/macOS and Python 3.9-specific dependency resolutions.
- [ ] Review generated assets, examples, copied snippets, model files, and any future bundled third-party materials.
- [x] Verify that source distributions and wheels include both license notices in all three Python distribution roots.
- [ ] Only after the above, decide whether to enable MIT OR Apache-2.0 for code and CC BY 4.0 for documentation, and obtain any required explicit permissions.

## Conclusion

The safe legal baseline is documented: **MIT remains in force; no additional license has been applied.** The proposed dual-license and documentation-license changes remain gated on contributor-rights clearance and a complete third-party audit. This is intentional risk control, not an implementation omission.
