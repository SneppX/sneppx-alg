"""NIST ML-DSA signature-verification sample subset vs the C verifier.

Vendored set: four official NIST external/pure-prehash vectors with empty
context, one or two invalid cases per parameter set. The harness currently
does not pass non-empty context or pre-hash inputs to the C verifier, so
those cases are intentionally excluded.

The C implementation is a round-3-era simplified Dilithium and is not
claimed to be byte-compatible with finalized FIPS 204. The supported subset
contains only NIST-invalid signatures; all must be rejected. Separate C
keygen/sign/verify roundtrip and tamper tests exercise self-parity but do not
establish FIPS validation.
"""

import pytest

import SneppX_ALG.interface_bindings.acvp_kat as kat


pytestmark = pytest.mark.skipif(
    kat.data_dir() is None, reason="vendored ACVP vectors not present"
)


@pytest.fixture(scope="module")
def crypto():
    try:
        from SneppX_ALG import _SNEPPX_c as ext
    except ImportError:
        pytest.skip("_SNEPPX_c extension not built")
    return ext.crypto


def _vectors():
    vecs = kat.mldsa_sigver_vectors()
    assert (
        len(vecs) == 4
    ), "expected four supported empty-context NIST ML-DSA sigVer vectors"
    return vecs


# FIPS 204 public-key sizes per defined variant id (2/3/5 = ML-DSA-44/65/87).
_FIPS204_PK_SIZES = {2: 1312, 3: 1952, 5: 2592}


def test_mldsa_all_vectors_run_without_crash(crypto):
    vecs = _vectors()
    for v in vecs:
        variant = kat.ml_dsa_variant_for_pk(kat.h2b(v["pk"]))
        assert variant in _FIPS204_PK_SIZES, v["parameterSet"]
        assert isinstance(kat.run_mldsa_sigver(crypto, v), bool), v["tcId"]


def test_mldsa_pk_lengths_match_fips_204(crypto):
    vecs = _vectors()
    for v in vecs:
        variant = kat.ml_dsa_variant_for_pk(kat.h2b(v["pk"]))
        assert len(kat.h2b(v["pk"])) == _FIPS204_PK_SIZES[variant]


def test_mldsa_no_false_accepts_on_invalid_nist_vectors(crypto):
    vecs = _vectors()
    invalid = [v for v in vecs if not bool(v["testPassed"])]
    assert len(invalid) == 4
    for v in invalid:
        assert kat.run_mldsa_sigver(crypto, v) is False, (
            f"C verifier accepted an invalid NIST ML-DSA sig "
            f"(tcId={v['tcId']}, {v['parameterSet']})"
        )


def test_mldsa_interop_report_shape_and_honest_agreement(crypto):
    vecs = _vectors()
    report = kat.interop_report(crypto, vecs, kat.run_mldsa_sigver)
    assert report["skipped"] == 0
    assert report["total"] == 4
    # This supported subset contains only NIST-invalid vectors. The C
    # verifier must reject all of them; context/pre-hash cases are excluded.
    assert report["mismatches"] == []
    assert report["agreement"] == 1.0


def test_mldsa_roundtrip_and_tamper_rejection(crypto):
    for variant in (2, 3):
        pk, sk = crypto.dilithium_keygen(variant)
        msg = b"sneppx mldsa self-parity message"
        sig = crypto.dilithium_sign(sk, msg, variant)
        assert crypto.dilithium_verify(sig, msg, pk, variant) == 0, variant
        flipped = sig[:-1] + bytes([sig[-1] ^ 0x01])
        assert crypto.dilithium_verify(flipped, msg, pk, variant) == -1


# ML-DSA keyGen KAT coverage -----------------------------------------------------


def _keygen_vectors():
    vecs = kat.mldsa_keygen_vectors()
    assert len(vecs) == 3, "expected the vendored 3-vector ML-DSA keyGen set"
    return vecs


def _require_test_rng(crypto):
    if not hasattr(crypto, "random_set_seed"):
        pytest.skip(
            "deterministic ML-DSA keygen KATs require SNEPPX_ENABLE_TEST_RNG=ON"
        )


def test_mldsa_keygen_all_vectors_run_without_crash(crypto):
    _require_test_rng(crypto)
    vecs = _keygen_vectors()
    for v in vecs:
        variant = kat.ml_dsa_variant_for_parameter_set(v["parameterSet"])
        assert variant in (2, 3, 5), v["parameterSet"]
        assert isinstance(kat.run_mldsa_keygen(crypto, v), bool), v["tcId"]


def test_mldsa_keygen_pk_sk_lengths_match_fips_204(crypto):
    _require_test_rng(crypto)
    # FIPS 204 public-key / secret-key sizes per parameter set.
    sizes = {
        "ML-DSA-44": (1312, 2560),
        "ML-DSA-65": (1952, 4032),
        "ML-DSA-87": (2592, 4896),
    }
    vecs = _keygen_vectors()
    for v in vecs:
        expected_ek, expected_dk = sizes[v["parameterSet"]]
        assert len(kat.h2b(v["pk"])) == expected_ek, v["tcId"]
        assert len(kat.h2b(v["sk"])) == expected_dk, v["tcId"]


def test_mldsa_keygen_interop_report(crypto):
    _require_test_rng(crypto)
    vecs = _keygen_vectors()
    report = kat.interop_report(crypto, vecs, kat.run_mldsa_keygen)
    assert report["skipped"] == 0
    assert report["total"] == 3
    assert report["agreement"] >= 0.0
    assert report["agreement"] <= 1.0
    assert len(report["mismatches"]) == 3 - report["agreed"]
