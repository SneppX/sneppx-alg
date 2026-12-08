# NIST ACVP test-vector attribution and terms

This directory contains selected and structurally adapted test-vector data from the National Institute of Standards and Technology (NIST) Automated Cryptographic Validation Protocol (ACVP) project.

## Pinned upstream source

- ACVP server repository: <https://github.com/usnistgov/ACVP-Server>
- Source revision used for the current fixtures: `c719d09ba78c58c8a2083f0967c23fafb2e088bc`
- ACVP protocol and data licensing terms: <https://github.com/usnistgov/ACVP#licensing-terms> (reviewed at `usnistgov/ACVP@019589be4b7e0e053374f8fcfeeef310f6b7ae1e`)
- ACVP server license notice: <https://github.com/usnistgov/ACVP-Server#license>

The JSON fixtures record their exact upstream path and source revision in each file's `source` and `source_commit` fields.

## Included subsets and transformations

- `sha3_256_kat.json`: 40 SHA3-256 vectors selected from the NIST SHA3-256 sample set.
- `mldsa_keygen_kat.json`: three ML-DSA key-generation vectors, one for each parameter set, combining the NIST prompt and expected-result records by test ID.
- `mldsa_sigver_kat.json`: four ML-DSA signature-verification vectors selected from external, pure-prehash groups with empty context because the current harness does not pass context or pre-hash parameters.
- `mlkem_keygen_kat.json`: three ML-KEM key-generation vectors, one for each parameter set, combining NIST prompt and expected-result records by test ID.
- `slhdsa_keygen_kat.json`: twelve SLH-DSA key-generation vectors, one for each parameter set. The current C key-generation API cannot accept the three NIST seed inputs independently, so these vectors are retained for provenance/format checks and are reported as unsupported by the byte-comparison runner.
- `slhdsa_sigver_kat.json`: twelve SLH-DSA signature-verification vectors, one per parameter set, selected from external, pure-prehash groups with empty context.
- `mlkem_roundtrip_seeds.json`: six project self-parity cases for the experimental fixed 768-like CPA prototype, using `d` inputs taken from NIST ML-KEM key-generation prompts. These are **not** an ML-KEM implementation, NIST encapsulation/decapsulation vectors, or a CCA-security test.

The selected NIST cryptographic input/output values are preserved; the JSON shape is adapted to the local test harness and only the stated subsets are included. The Kyber CPA self-parity file is project test data derived from NIST key-generation inputs, not an ML-KEM implementation or NIST test-vector set.

## NIST licensing and attribution

The NIST ACVP project's published licensing terms state that its data was developed by NIST employees in collaboration with third-party contributors. Under 17 U.S.C. § 105, works of NIST employees are not subject to copyright protection in the United States. The NIST terms also grant a non-exclusive, irrevocable, unconditional, royalty-free worldwide right to publish, prepare derivative works, and distribute NIST data to the extent NIST may hold copyright outside the United States.

The NIST terms require users to acknowledge NIST as the source. Modified works should carry a notice stating that they were changed and should note the date and nature of the changes. This repository therefore preserves the upstream source reference, commit, selection scope, and transformation description above.

The upstream material is provided "AS IS", without warranties. The NIST terms and source repository notices govern this data; the SneppX-ALG MIT license does not replace or relicense it. The NIST licensing statement also notes collaboration with third-party contributors and grants rights only to the extent NIST may hold copyright outside the United States. This notice records the published NIST terms; it is not independent proof that every possible third-party contribution is covered by NIST's grant. Any separately identified third-party material requires its own rights review.

**Attribution:** National Institute of Standards and Technology (NIST), Automated Cryptographic Validation Protocol (ACVP), sample test-vector data, source revision `c719d09ba78c58c8a2083f0967c23fafb2e088bc`. Selected and structurally adapted for SneppX-ALG tests on 2026-12-02.
