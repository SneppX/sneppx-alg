---
description: "Evidence-based review of SneppX-ALG license files, contribution terms, Git history, package metadata, and dependency declarations."
---

# Copyright and licensing review

**Review date:** 2026-12-01  
**Repository:** [SneppX/sneppx-alg](https://github.com/SneppX/sneppx-alg)  
**Reviewed main commit:** `5050564e8d7892b259d8dc0cd9af45c7a6393ac2`  
**Status:** Baseline audit recorded; additional-license clearance is not complete.

This is a repository evidence review, not a legal opinion. It deliberately distinguishes what the repository proves from what still needs confirmation.

## Executive findings

1. The declared project license is MIT across the inspected package and citation metadata.
2. The root `LICENSE` and `COPYING` files contain the same MIT terms but different copyright notices. Both are preserved.
3. Git history shows the original `LICENSE` and `COPYING` were introduced by the `ARIX-Algo` GitHub identity. A later commit changed the `LICENSE` notice to `Ammar [SNEPPX]`, while `COPYING` retained `Ammar [ARIX-Algo]`. This is consistent with a rebrand, but Git metadata alone does not prove that the identities represent the same legal rights holder.
4. `CONTRIBUTING.md` grants contributions under MIT. No CLA or copyright assignment was found in the inspected contribution process. That is not sufficient evidence to add Apache-2.0 or CC BY 4.0 to existing contributions.
5. Package metadata consistently says MIT, but the repository has multiple independently packaged components and third-party dependencies. A complete third-party license and notice inventory remains necessary.
6. **No license change was made.** MIT remains the only declared project license.

## License-file history

| Evidence | Observed fact |
|---|---|
| Initial `LICENSE` commit, `9d7bb3a541e30f3b0a62f0c37115e8b04ab333fe`, 2026-06-24 | Added MIT text with `Copyright (c) 2026 Ammar [ARIX-Algo]`; GitHub author identity was `ARIX-Algo`. |
| `COPYING` commit, `10cddd22c30a0983ee17d37e83020dca0ccbb687`, 2026-06-27 | Added a second MIT text with the same ARIX-Algo notice; GitHub author identity was `ARIX-Algo`. |
| `LICENSE` update, `20e38c518939992af7fc43c548ead7aa7462ee9f`, 2026-07-10 | Changed the `LICENSE` notice from Ammar [ARIX-Algo] to Ammar [SNEPPX] and expanded the year range to 2024–2026. `COPYING` was not changed in that commit. |
| Current `AUTHORS` | Names Ammar [SNEPPX] as lead maintainer and refers readers to `CONTRIBUTORS.md`. |
| Current `CONTRIBUTORS.md` | Lists the SNEPPX account as the core maintainer; it is not a complete copyright assignment or contributor license record. |

**Required confirmation:** the project owner must confirm whether Ammar [ARIX-Algo] and Ammar [SNEPPX] are the same legal rights holder, and whether all code and documentation introduced under the historical identity are owned or controlled by that rights holder. The repository history is evidence of commit authorship, not a substitute for that confirmation.

## Contributor and authorship review

The 100 most recent commit records available at the reviewed snapshot (2026-11-24 through 2026-11-30) identify three GitHub author categories:

- `ammar49-cyber`: 84 commits
- `claude`: 3 commits
- `github-actions[bot]`: 13 commits

The three recent `claude` commits are documented as README/documentation work. Automation commits are not treated as human copyright ownership. GitHub author fields, commit signatures, co-author trailers, and the current `AUTHORS` file are useful provenance signals, but none alone establishes the legal identity or rights of every contributor.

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

The reviewed tree contains seven package/build manifests, no obvious `vendor`, `third_party`, or `external` directory, and no dependency lockfile. This means transitive dependency versions and licenses are not fully fixed by committed lockfiles. The tree search found only the two root license/notice files. The repository's `ctm_license_inventory.py` utility exists, but a full local scan of all 1,978 tracked paths was not executed in this remote-only review. GitHub code search did not find project SPDX headers beyond the inventory tool and its tests; that search is not exhaustive.

**Result:** package declarations are internally aligned on MIT, but the dependency and bundled-content audit is preliminary, not a completed SBOM or legal compatibility certification.

## Contribution terms

The current contribution guide says contributions are licensed under MIT. No CLA, copyright assignment, or explicit additional-license grant was found in the inspected policy. The project therefore must not assume it can add Apache-2.0 or CC BY 4.0 to existing contributions.

The contribution guide now clarifies that the current grant is MIT-only, is not a copyright assignment, and does not silently authorize additional licenses. Any future CLA must be explicit, prospective, and non-exclusive unless the project separately decides otherwise.

## Decisions implemented in this phase

- Keep the MIT license in force.
- Preserve both `LICENSE` and `COPYING` until the rights-holder identity and scope are confirmed.
- Do not apply Apache-2.0 or CC BY 4.0 yet.
- Do not introduce a proprietary or paid commercial license.
- Clarify MIT's actual effect: downstream commercial use is permitted by MIT; the project is not offering a separate proprietary commercial license.
- Require third-party provenance and license information for new copied or adapted material.
- Publish this review and the licensing policy in the documentation.

## Remaining clearance checklist

- [ ] Confirm that the ARIX-Algo and SNEPPX copyright notices refer to the same rights holder, or document the distinct rights holders and their permissions.
- [ ] Confirm that no unrecorded contributors or external contractors own rights in material intended to be relicensed.
- [ ] Review the full Git history and source-level authorship for code and documentation, including the scope of AI-assisted/generated contributions.
- [ ] Run the repository license inventory against a complete checkout and review flagged source headers.
- [ ] Generate a complete direct and transitive dependency SBOM; verify each upstream license and required notice.
- [ ] Review generated assets, examples, copied snippets, model files, and any future bundled third-party materials.
- [ ] Verify that source distributions and wheels include the correct license and notice files.
- [ ] Only after the above, decide whether to enable MIT OR Apache-2.0 for code and CC BY 4.0 for documentation, and obtain any required explicit permissions.

## Conclusion

The safe legal baseline is now documented: **MIT remains in force; no additional license has been applied.** The proposed dual-license and documentation-license changes remain gated on rights-holder confirmation and a complete third-party audit. This is intentional risk control, not an implementation omission.
