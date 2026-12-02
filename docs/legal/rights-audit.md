---
description: "Evidence-based review of SneppX-ALG license files, contribution terms, Git history, package metadata, and dependency declarations."
---

# Copyright and licensing review

**Review date:** 2026-12-01
**Repository:** [SneppX/sneppx-alg](https://github.com/SneppX/sneppx-alg)
**Reviewed main commit:** `fc321517de75f7034163f64cd54f799211a48000`
**Status:** Baseline audit recorded; additional-license clearance is not complete.

This is a repository evidence review, not a legal opinion. It deliberately distinguishes what the repository proves from what still needs confirmation.

## Executive findings

1. The declared project license is MIT across the inspected package and citation metadata.
2. The root `LICENSE` and `COPYING` files contain the same MIT terms and now use the SNEPPX copyright identity.
3. The `LICENSE` and `COPYING` files now use the single SNEPPX copyright identity. The MIT license terms remain unchanged.
4. `CONTRIBUTING.md` grants contributions under MIT. No CLA or copyright assignment was found in the inspected contribution process. That is not sufficient evidence to add Apache-2.0 or CC BY 4.0 to existing contributions.
5. Package metadata consistently says MIT, but the repository has multiple independently packaged components and third-party dependencies. A complete third-party license and notice inventory remains necessary.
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

The latest 100 commit records at the 2026-12-01 snapshot identify three GitHub author categories:

- `ammar49-cyber`: 86 commits
- `claude`: 3 commits
- `github-actions[bot]`: 11 commits

The three recent `claude` commits include explicit `Co-Authored-By: Claude Sonnet 5.5` trailers and session references; their diffs include README changes, support scripts, and documentation edits across multiple pages. This provenance does not establish a human rights holder or an additional-license grant. Before applying CC BY 4.0 to affected documentation, verify who supplied, selected, edited, and approved the material and review applicable provider terms. Automation commits are not treated as human copyright ownership. GitHub author fields, commit signatures, co-author trailers, and the current `AUTHORS` file are useful provenance signals, but none alone establishes the legal identity or rights of every contributor.

The review did not establish a complete contributor list across the entire repository history, external contributions made outside GitHub, or the provenance of every generated/copied file. Those remain open checks.

## Package and dependency declarations inspected

The following package manifests identify MIT for their own project package:

| Manifest | Declared license / relevant dependencies |
|---|---|
| Root `pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional pytest, SciPy, Hugging Face, Uvicorn, and documentation tooling |
| `bindings/python/pyproject.toml` | MIT; NumPy, PyYAML, cryptography; optional development, serving, Hugging Face, and documentation packages |
| `model_hub/pyproject.toml` | MIT; NumPy, Pydantic, Boto3; optional FastAPI, Uvicorn, Click, Requests, Rich, Hugging Face, and PyTorch |
| Root `Cargo.toml`, `lib/rust/Cargo.toml`, `net/distributed/Cargo.toml` | MIT; distributed crate declares Tokio, libc, rand, serde, serde_json, and bincode |

The CMake configuration fetches **pybind11 v2.12.0** for Python bindings and **GoogleTest v1.14.0** for tests when system packages are unavailable.

The current recursive Git tree contains 1,987 entries. It includes eight package/build metadata files: the root and nested Python `pyproject.toml` files, the Python `setup.py` shim, the root and two nested Cargo manifests, and the Conda `meta.yaml` recipe. CMake build definitions are additional dependency/build inputs. No committed dependency lockfiles or obvious `vendor`, `third_party`, or `external` directories were found; the root `LICENSE` and `COPYING` are copied byte-for-byte into the independent `bindings/python` and `model_hub` build roots so each distribution can carry both notices. Consequently, transitive dependency versions and licenses are not fixed by committed lockfiles. The inventory utility now discovers nested license files and dependency/build manifests, including `CMakeLists.txt` and Conda `meta.yaml`; its regression test covers nested Python, Conda, CMake, and third-party license paths. The utility remains a source-header and path inventory, not a dependency resolver or SBOM generator. The wheel and sdist validation workflow now verifies that both notices appear in all three Python distribution roots. A complete scan of exact resolved transitive dependency artifacts has not been executed in this remote-only review. GitHub code search did not find project SPDX headers beyond the inventory utility and its tests; that search is not exhaustive.

**Result:** package declarations are internally aligned on MIT, but the dependency and bundled-content audit is preliminary, not a completed SBOM or legal compatibility certification.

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

The CI workflow at .github/workflows/dependency-sbom.yml now resolves the three Python package roots with their declared extras and the Rust workspace, then uploads CycloneDX SBOMs and Python license/notice inventories as run artifacts. The review procedure and limitations are documented in dependency-audit.md. This is evidence generation, not an automatic legal compatibility decision: unknown license metadata, native CMake/Conda build inputs, bundled assets, and source-level provenance still require human review.

## Remaining clearance checklist

- [x] Use SNEPPX as the sole project and copyright identity in current repository files and notices.
- [ ] Confirm that no unrecorded contributors or external contractors own rights in material intended to be relicensed.
- [ ] Review the full Git history and source-level authorship for code and documentation, including the scope of AI-assisted/generated contributions.
- [ ] Run the repository license inventory against a complete checkout and review flagged source headers.
- [ ] Generate a complete direct and transitive dependency SBOM; verify each upstream license and required notice.
- [ ] Review generated assets, examples, copied snippets, model files, and any future bundled third-party materials.
- [x] Verify that source distributions and wheels include the correct license and notice files (validated by the Phase 1 package-artifact workflow).
- [ ] Only after the above, decide whether to enable MIT OR Apache-2.0 for code and CC BY 4.0 for documentation, and obtain any required explicit permissions.

## Conclusion

The safe legal baseline is documented: **MIT remains in force; no additional license has been applied.** The proposed dual-license and documentation-license changes remain gated on contributor-rights clearance and a complete third-party audit. This is intentional risk control, not an implementation omission.
