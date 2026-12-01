---
description: "Current MIT licensing terms, contributor rights, third-party notices, and the conditions for any future licensing changes."
---

# Licensing and copyright

**Current license: MIT.** This page describes the license currently applied to project-authored material and the safeguards required before any future licensing change. It is project information, not legal advice.

## Current licensing position

The repository currently identifies the project license as MIT:

- [LICENSE](https://github.com/SneppX/sneppx-alg/blob/main/LICENSE) contains the MIT grant and the current SNEPPX copyright notice.
- [COPYING](https://github.com/SneppX/sneppx-alg/blob/main/COPYING) contains the same MIT license text and uses the same SNEPPX copyright identity.
- The repository-root package, standalone Python bindings package, and Model Hub package identify MIT in their package metadata. Each Python distribution includes both `LICENSE` and `COPYING`; the package-validation workflow verifies the notices in wheels and source distributions. The Rust workspace and crates also identify MIT.
- [CITATION.cff](https://github.com/SneppX/sneppx-alg/blob/main/CITATION.cff) also identifies MIT.
- The [direct dependency license inventory](dependency-license-inventory.md) records the current manifest-level dependency review.
- The [proposed contributor agreement](contributor-agreement-draft.md) is a non-binding discussion draft only; it is not adopted and no signature is required.

The MIT license is permissive. It allows recipients to use, modify, distribute, sublicense, and sell copies, subject to its notice and disclaimer conditions. **The project does not offer a separate proprietary or paid commercial license.** This policy does not prohibit downstream commercial use; MIT itself permits it.

Third-party libraries, copied material, generated assets, and externally sourced content are not automatically relicensed by the repository's MIT notice. Their upstream license terms and required notices continue to apply.

## Contributor rights

Contributions are currently accepted under the MIT License. The current contribution process does not assign copyright to the project and does not provide a blanket grant for additional licenses.

Before accepting a contribution, contributors must identify copied or adapted third-party material and provide its source and license. Maintainers must preserve applicable notices and verify compatibility before distributing it.

No contributor is required to sign a CLA today. If the project later adopts a multi-license model, it must first publish an explicit contributor agreement for new contributions. That agreement should grant the project a non-exclusive right to distribute the contribution under the approved project licenses; it should not silently transfer copyright ownership. Existing contributions require separate, documented rights clearance before any additional license is applied.

See the [contributor guide](https://github.com/SneppX/sneppx-alg/blob/main/CONTRIBUTING.md), [copyright and dependency review](rights-audit.md), and [dependency license inventory](dependency-license-inventory.md).

## Future licensing direction

The proposed direction, **not yet in force**, is:

| Material | Proposed license | Condition |
|---|---|---|
| Project source code | MIT OR Apache-2.0 | Only after rights-holder permission is documented for all affected contributions and third-party compatibility is verified |
| Project-authored documentation and tutorials | CC BY 4.0 | Only after documentation authorship and rights are cleared; embedded code and third-party content must retain their own license terms |
| Third-party dependencies and assets | Their upstream licenses | Preserve notices and satisfy each license's conditions |

The proposed MIT OR Apache-2.0 expression would let recipients choose either permissive license. Apache-2.0 adds an express patent license and additional notice requirements; it does not impose copyleft. It must not be added retroactively to code for which the project lacks the necessary rights.

Until every prerequisite is met, **MIT remains the only declared project license**. No metadata, package, release, source header, or documentation page should claim that Apache-2.0 or CC BY 4.0 is already available.

## Trademarks and project identity

Software copyright licenses do not automatically grant rights to use project names, logos, or branding in a way that implies endorsement. Any future trademark guidance will be published separately. This page does not claim that a mark is registered.

## License changes

A proposed license change requires all of the following before implementation:

1. Identify every relevant copyright holder and contributor for the affected material.
2. Use SNEPPX as the sole project and copyright identity in current repository files and notices.
3. Obtain and retain explicit permission for any additional license that is not already granted.
4. Inventory source headers, generated files, documentation, bundled assets, and third-party code.
5. Verify dependency license compatibility and preserve required notices.
6. Update repository license files, package metadata, documentation, and distribution manifests together.
7. Record the decision and effective scope in the repository.

The project will preserve existing MIT grants. A future policy change cannot revoke rights already granted to recipients under the MIT License.
