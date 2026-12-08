---
description: "Post-quantum cryptography known-answer test status for SneppX-ALG: NIST ACVP vectors, results and documented interoperability gaps."
---

# Post-Quantum Crypto Known-Answer Testing (PQC KAT) — status and write-up

 > 2026-12-02 update. Companion to issue **#16** (official NIST ACVP vector
> harness) in the SneppX/sneppx-alg tracker. The deterministic RNG used by
> seeded key-generation tests is now compiled only into explicit test builds.

## What was implemented

`SneppX_ALG.interface_bindings.acvp_kat` — a NIST ACVP harness for the C
crypto backend (`_SNEPPX_c.crypto`), plus vendored official vectors:
`tests/data/acvp/*.json`.

Test suites (availability depends on build configuration):

| suite | tests | what it proves |
|---|---|---|
| `tests/python/test_acvp_sha3.py` | 4 | **C `sha3_256` == NIST official KATs** (40 byte-aligned SHA3-256 AFT vectors from `SHA3-256-2.0`), C==hashlib on the same messages, FIPS 202 empty-string KAT |
| `tests/python/test_acvp_mlkem.py` | conditional | Official ML-KEM keyGen byte-comparison is explicitly skipped because the test RNG cannot inject both `d` and `z`; a separate self-parity check exercises only the experimental 768-like CPA prototype. It is not a KEM or FIPS 203 test. |
| `tests/python/test_acvp_slhdsa.py` | conditional | Twelve official signature-verification samples (one per parameter set, empty context); nine invalid and three valid. Invalid signatures must be rejected; valid ones expose the known fixed-parameter mismatch. KeyGen byte-comparison is skipped because the API cannot inject all three NIST seed inputs. |
| `tests/python/test_acvp_mldsa.py` | conditional | Four official invalid signature-verification samples with empty context; all must be rejected. C roundtrip/tamper tests remain. KeyGen byte-comparison requires a test-only extension. |

## Fixture provenance correction (2026-12-02)

A source-by-source comparison found that several earlier files labelled as
official NIST ACVP vectors did not match the cited upstream records and
contained synthetic placeholder values. Those current-tree fixtures were
replaced with subsets reconstructed from the pinned NIST `prompt.json` and
`expectedResults.json` files, joined by test-group and test IDs. The SHA3-256
subset was verified against upstream expected digests. Kyber CPA prototype self-parity
seeds are now stored separately and explicitly are not NIST encap/decap KATs.
The earlier incorrect files remain only in Git history; they are no longer
part of the current source tree.

Vector provenance: `usnistgov/ACVP-Server` `gen-val/json-files/` sample
sets pinned to commit `c719d09ba78c58c8a2083f0967c23fafb2e088bc`.
Exact source paths, selection scope, and NIST attribution terms are recorded
in `tests/data/acvp/NOTICE.md` and each fixture's metadata. The ML-KEM
roundtrip seed file is project self-parity data derived from official
keyGen prompt seeds; it is not an official NIST encapsulation/decapsulation
expected-result set.

## Bit-level vector policy (why SHA3-256 subset is byte-aligned)

ACVP `msg` values are **bit strings** (`len` counts *bits*, final nibble
zero-padded). The finalized SHA-3 approved function pads *after the last
message bit*, so when `len % 8 != 0` the digest is not the digest of any
byte string: the padding pattern lands mid-byte. Those vectors equal the
Keccak Team's `ShortMsgKAT_SHA3-256.txt` bit-level digests (verified against
the published XKCP test-vector file).

Neither the C byte-string API nor Python `hashlib` can absorb bit-level
messages, so we vendor **byte-aligned (`len % 8 == 0`) vectors only** for
autonomous testing. The selected ML-DSA and SLH-DSA sigVer cases are byte-aligned and restricted
to external, pure-prehash, empty-context vectors supported by the current C API.

Verifying bit-level KATs would require a bit-length sponge API on the C
side; that is the documented follow-up.

## Honest interop report

`acvp_kat.interop_report(crypto, vectors, runner)` aggregates C-verifier
decisions against NIST's `testPassed` flags.

- **SHA3-256**: 100 % KAT agreement (C digest == NIST `md` == `hashlib`
  on all 40 vendored byte-aligned vectors).
- **ML-KEM (Kyber)**: official keyGen byte-comparison is skipped because the
  test RNG accepts one seed but FIPS 203 requires independent `d` and `z`.
  The `kyber768_cpa_self_parity_seeds.json` suite is project self-parity, not an ACVP
  encapsulation/decapsulation KAT. The implementation is not FIPS validated.
- **ML-DSA**: four supported NIST-invalid, empty-context signatures are all
  rejected. The subset excludes contexts and pre-hash cases the API cannot
  currently pass to the verifier.
- **SLH-DSA**: nine NIST-invalid samples are rejected; three valid samples
  expose the known fixed-parameter mismatch. The implementation remains
  experimental and is not FIPS validated.

Keygen coverage:

- **ML-KEM keyGen**: byte comparison is explicitly skipped until the test
  RNG can inject both FIPS 203 seed inputs (`d` and `z`). A `d`-only
  comparison would not be a valid NIST KAT.
- **ML-DSA keyGen**: `run_mldsa_keygen()` seeds the C test RNG with each
  vector's official `seed` value and compares `pk`/`sk` against FIPS 204
  expected values. The implementation remains experimental.
- **SLH-DSA keyGen**: explicitly marked unsupported because the current API
  cannot accept the three independent NIST seed inputs (`skSeed`, `skPrf`,
  and `pkSeed`). Those vectors are counted as skipped, not as successful
  interoperability.

The harness reports unsupported suites as skipped. It is a regression and
interoperability tool, not a FIPS validation certificate. No invalid signature
is accepted by the tested signature-verification paths.

## How to reproduce

```powershell
$env:PYTHONPATH = "bindings/python"
python -m pytest tests/python/test_acvp_sha3.py -q -p no:cacheprovider
python -m pytest tests/python/test_acvp_mlkem.py -q -p no:cacheprovider
python -m pytest tests/python/test_acvp_slhdsa.py -q -p no:cacheprovider
python -m pytest tests/python/test_acvp_mldsa.py -q -p no:cacheprovider
```

The `_SNEPPX_c` extension must be built. Production builds omit deterministic
RNG controls. To run seeded key-generation tests, configure a separate test
build with `-DSNEPPX_ENABLE_TEST_RNG=ON` and build the Python extension. Never
ship or distribute that test build. Signature-verification tests that do not
need deterministic key generation can run against a production extension.
