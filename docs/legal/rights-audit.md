---
description: "Evidence-based review of SneppX-ALG license files, contribution terms, Git history, package metadata, and dependency declarations."
---

# Copyright and licensing review

**Review date:** 2026-12-01
**Repository:** [SneppX/sneppx-alg](https://github.com/SneppX/sneppx-alg)
**Reviewed main commit:** `2c6d5a59b98a4cce99968aaaf466de2a68dc1996`
**Status:** Baseline audit recorded; additional-license clearance is not complete.

This is a repository evidence review, not a legal opinion. It deliberately distinguishes what the repository proves from what still needs confirmation.

## Executive findings

1. The declared project license is MIT across the inspected package and citation metadata.
2. The root `LICENSE` and `COPYING` files are byte-identical and use the single SNEPPX copyright identity.
4. `CONTRIBUTING.md` grants contributions under MIT. No CLA or copyright assignment was found in the inspected contribution process. That is not sufficient evidence to add Apache-2.0 or CC BY 4.0 to existing contributions.
5. The three Python build roots declare MIT and include both license notices; CI checks wheel and source-distribution contents. A direct dependency license inventory is published, but the resolved transitive SBOM remains outstanding.
6. **No license change was made.** MIT remains the only declared project license.

## License-file history

| Evidence | Observed fact |
|---|---|
| Initial `LICENSE` commit, `9d7bb3a541e30f3b0a62f0c37115e8b04ab333fe`, 2026-06-24 | Added the initial MIT license text; historical Git metadata is preserved. |
| `COPYING` commit, `10cddd22c30a0983ee17d37e83020dca0ccbb687`, 2026-06-27 | Added a second copy of the MIT license text; historical Git metadata is preserved. |
| `LICENSE` update, `20e38c518939992af7fc43c548ead7aa7462ee9f`, 2026-07-10 | Updated the copyright notice and year range; current notices use the SNEPPX identity. |
| Current `AUTHORS` | Names Ammar [SNEPPX] as lead maintainer and refers readers to `CONTRIBUTORS.md`. |
| Current `CONTRIBUTORS.md` | Lists the SNEPPX account as the core maintainer; it is not a complete copyright assignment or contributor license record. |

**Project identity decision recorded (2026-12-01):** SNEPPX is the sole project and copyright identity used in current repository files and notices. This naming decision does not establish rights to third-party material, co-authored contributions, employer-owned work, or generated/copied assets.

## Contributor and authorship review

A full GitHub API enumeration of the default-branch history at the 2026-12-01 snapshot returned **2,970 commits**. The API author fields grouped them as follows:

| GitHub author field / display record | Commits |
|---|---:|
| `ammar49-cyber` | 2,574 |
| Legacy GitHub identity | 338 |
| `Ammar` display-name record without a linked login | 18 |
| `SNEPPX Algo` display-name record | 3 |
| `claude` | 3 |
| `github-actions[bot]` | 32 |
| `dependabot[bot]` | 2 |

Three commits (`f161291d14ca`, `1e010b88e12f`, and `7a0a92fc5fc8`) contain explicit Claude Sonnet 5.5 co-author trailers and session references. Their diffs include documentation, README content, support scripts, and a proof source file. Two commits (`209053934e88` and `dbc59fa04ad2`) contain co-author trailers for the primary GitHub account. Bot commits are automation provenance, not separate human copyright grants.

These counts are GitHub metadata, not proof of copyright ownership. The 338 commits under a legacy account, 18 `Ammar` display-name records, and 3 `SNEPPX Algo` records still need source-level and rights-holder confirmation. The three AI-coauthored commits also need review of human authorship, selection, editing, and applicable provider terms before any additional license is applied. External contributions outside GitHub and generated/copied assets are not captured by this API census.

The current tracked source tree uses SNEPPX as the sole project identity. Historical commit author fields and messages were preserved; no Git history rewrite was performed.

**Owner confirmation still required:** confirm whether the 338 commits attributed to the legacy GitHub account and the 18 `Ammar` / 3 `SNEPPX Algo` display-name records are your original work and whether the associated rights are controlled by SNEPPX. Until confirmed, they remain excluded from any additional-license clearance.

## Package and dependency declarations inspected

The following package manifests identify MIT for their own project package:

| Manifest | Declared license / relevant dependencies |
|---|---|
| Root `pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional pytest, SciPy, Hugging Face, Uvicorn, and documentation tooling |
| `bindings/python/pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional development, serving, Hugging Face, and documentation packages |
| `model_hub/pyproject.toml` | MIT; NumPy, Pydantic, Boto3; optional FastAPI, Uvicorn, Click, Requests, Rich, Hugging Face, and PyTorch |
| Root `Cargo.toml`, `lib/rust/Cargo.toml`, `net/distributed/Cargo.toml` | MIT; distributed crate declares Tokio, libc, rand, serde, serde_json, and bincode |

The CMake configuration fetches **pybind11 v2.12.0** for Python bindings and **GoogleTest v1.14.0** for tests when system packages are unavailable.

The current recursive Git tree contains 1,989 entries. It includes eight package/build metadata files: the root and nested Python `pyproject.toml` files, the Python `setup.py` shim, the root and two nested Cargo manifests, and the Conda `meta.yaml` recipe. CMake build definitions are additional dependency/build inputs. No committed dependency lockfiles or obvious `vendor`, `third_party`, or `external` directories were found; the root `LICENSE` and `COPYING` are copied byte-for-byte into the independent `bindings/python` and `model_hub` build roots so each distribution can carry both notices. Consequently, transitive dependency versions and licenses are not fixed by committed lockfiles. The inventory utility now discovers nested license files and dependency/build manifests, including `CMakeLists.txt` and Conda `meta.yaml`; its regression test covers nested Python, Conda, CMake, and third-party license paths. The utility remains a source-header and path inventory, not a dependency resolver or SBOM generator. CI now runs the recursive inventory against the full checkout. The [direct dependency license inventory](dependency-license-inventory.md) records manifest declarations and upstream license findings; exact resolved transitive dependency artifacts have not been generated. GitHub code search did not find project SPDX headers beyond the inventory utility and its tests; that search is not exhaustive.

**Result:** package declarations are internally aligned on MIT, but the dependency and bundled-content audit is preliminary, not a completed SBOM or legal compatibility certification.

## Contribution terms

The current contribution guide says contributions are licensed under MIT. No CLA, copyright assignment, or explicit additional-license grant was found in the inspected policy. The project therefore must not assume it can add Apache-2.0 or CC BY 4.0 to existing contributions.

The contribution guide clarifies that the current grant is MIT-only, is not a copyright assignment, and does not silently authorize additional licenses. A detailed [non-binding CLA discussion draft](contributor-agreement-draft.md) now specifies a prospective code grant, a separate documentation grant, patent terms, third-party disclosures, and no assignment. It is not adopted and is not required.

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

## Remaining clearance checklist

- [x] Use SNEPPX as the sole project and copyright identity in current repository files and notices.
- [ ] Confirm that no unrecorded contributors or external contractors own rights in material intended to be relicensed.
- [x] Enumerate all 2,970 GitHub commit records and co-author trailers; source-level authorship and rights clearance for ambiguous records remain open.
- [x] Run the recursive repository license and manifest inventory in CI; review flagged source headers and generated assets remains open.
- [x] Publish a direct dependency license inventory; [ ] generate a complete resolved transitive SBOM and verify every optional dependency.
- [ ] Review generated assets, examples, copied snippets, model files, and any future bundled third-party materials.
- [x] Verify that source distributions and wheels include the correct license and notice files (validated by the Phase 1 package-artifact workflow).
- [x] Publish a non-binding contributor agreement design draft; [ ] obtain legal review, rights-holder confirmations, and explicit permissions before enabling MIT OR Apache-2.0 for code or CC BY 4.0 for documentation.

## Conclusion

The safe legal baseline is documented: **MIT remains in force; no additional license has been applied.** The proposed dual-license and documentation-license changes remain gated on contributor-rights clearance and a complete third-party audit. This is intentional risk control, not an implementation omission.
