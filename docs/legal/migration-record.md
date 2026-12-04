# Licensing migration record

**Candidate baseline:** `02c7ff397b695f69470231222e36d623d046c40f` 
**Working branch:** `validation/licensing-mit-apache-docs-cc-by-4.0`  
**Status:** Migration candidate; not yet merged or released.

## Approved project direction

- Software: MIT OR Apache-2.0. Recipients may choose either license.
- Eligible project-authored documentation prose: CC BY 4.0.
- Third-party code, dependencies, test vectors, datasets, images, and other
  externally owned material retain their original terms.
- Copyright remains with its respective rights holder. No copyright assignment
  is part of this migration.
- Existing MIT grants remain valid and are not revoked.

## Historical account identity

The maintainer has confirmed that the historical GitHub account `ARIX-Algo`
is also their account. This resolves the GitHub-account identity mapping for
the original repository foundation and the historical rebrand commits. It does
not independently establish the provenance of every binary asset, copied
excerpt, generated file, or third-party component.

## Evidence reviewed for this candidate

- Original repository foundation commit:
  `9d7bb3a541e30f3b0a62f0c37115e8b04ab333fe`.
- Rebrand commit:
  `7578a37d7b10c2ea0cab6f444fb40fca1541b078`.
- Historical logo addition:
  `94980a06e2ffe1242a659b7fdc8a58f24ab37854`.
- Browser playground ZIP at the candidate baseline: 221 ZIP entries, comprising
  219 package entries and two MIT notice files. A candidate archive update has
  been prepared to add the Apache-2.0 text and a corresponding integrity test. Archive structure and notices
  were inspected; every source file still requires provenance review before
  blanket relicensing.
- Contributor Covenant 2.1 attribution is retained and its upstream CC BY 4.0
  license is explicitly linked.
- The dependency/license audit remains a dated inventory. It must be refreshed
  against the exact release dependency graph and platform artifacts.

## Remaining release blockers

1. Obtain a final, operative contributor grant and affirmative acceptance
   mechanism before accepting external contributions under both software
   licenses or CC BY 4.0. The published agreement file is still a draft.
2. Complete source-level review of all 219 playground package entries.
3. Confirm the original creation/provenance and ownership of the logo and social
   preview images. Historical Git account attribution alone is insufficient.
4. Refresh Python/Rust SBOMs and dependency license inventory, including
   optional NVIDIA/SDK/EULA and platform-specific components. Unverified logo
   and social-preview assets are excluded from source package inputs pending
   provenance and redistribution clearance.
5. Validate actual wheel, sdist, Rust crate, and playground ZIP contents,
   including full license texts and upstream notices.
6. Obtain qualified legal review of the final license and contributor terms.

## Effective-date rule

This candidate branch does not change the public default branch or any
published release. The migration becomes effective only after the candidate
has passed all required CI and packaging checks, the remaining rights and
contributor-grant blockers have been resolved, the final legal text has been
reviewed, and the authorized change is merged. No release or package
publication is authorized by this record.
