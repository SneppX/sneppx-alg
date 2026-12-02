"""NIST SLH-DSA signature-verification sample subset vs the C verifier.

Vendored set: one official NIST external/pure-prehash vector with empty
context per each of the 12 parameter sets. The subset contains nine invalid
and three valid signatures. Context/pre-hash cases are excluded because the
current C API does not accept those inputs.

The C ``sphincs_*`` implementation is a pre-FIPS SPHINCS+ variant with a
fixed parameter set and is not byte-compatible with finalized FIPS 205.
Tests require all nine invalid vectors to be rejected; the three valid
vectors are expected to mismatch the current fixed implementation. Separate
C sign/verify roundtrip and tamper tests exercise self-parity only.
NIST keyGen output vectors are retained for provenance, but byte comparison
is skipped because the current API cannot accept all three NIST seed inputs.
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
    vecs = kat.slhdsa_sigver_vectors()
    assert (
        len(vecs) == 12
    ), "expected one empty-context NIST vector per SLH-DSA parameter set"
    return vecs


def _all_param_sets(vecs):
    return {v["parameterSet"] for v in vecs}


def test_slhdsa_no_false_accepts_on_invalid_nist_vectors(crypto):
    vecs = _vectors()
    invalid = [v for v in vecs if not bool(v["testPassed"])]
    assert len(invalid) == 9
    for v in invalid:
        variant = kat.slhdsa_variant_for_parameter_set(v["parameterSet"])
        assert kat.run_slhdsa_sigver(crypto, v, variant) is False, (
            f"C verifier accepted an invalid NIST SLH-DSA sig (tcId={v['tcId']}, "
            f"{v['parameterSet']})"
        )


def test_slhdsa_all_vectors_run_without_crash(crypto):
    vecs = _vectors()
    for v in vecs:
        variant = kat.slhdsa_variant_for_parameter_set(v["parameterSet"])
        assert isinstance(kat.run_slhdsa_sigver(crypto, v, variant), bool), v["tcId"]


def test_slhdsa_interop_report_shape_and_honest_agreement(crypto):
    vecs = _vectors()
    report = kat.interop_report(
        crypto,
        vecs,
        lambda c, v: kat.run_slhdsa_sigver(
            c, v, kat.slhdsa_variant_for_parameter_set(v["parameterSet"])
        ),
    )
    assert report["skipped"] == 0
    assert report["total"] == 12
    # Nine NIST-invalid vectors must be rejected. Three valid vectors are
    # expected to mismatch because this C implementation has one fixed,
    # pre-FIPS parameter set; that limitation is documented above.
    assert report["mismatches"] == [v["tcId"] for v in vecs if v["testPassed"]]
    assert report["agreement"] == pytest.approx(0.75)
    # every parameter set of FIPS 205 is represented
    assert len(_all_param_sets(vecs)) == 12


def test_slhdsa_c_roundtrip_and_tamper_rejection(crypto):
    msg = b"sneppx slhdsa self-parity message"
    pk, sk = crypto.sphincs_keygen(0)
    sig = crypto.sphincs_sign(sk, msg, 0)
    assert crypto.sphincs_verify(sig, msg, pk, 0) is True
    assert kat.b2h(pk).upper() != kat.b2h(sk).upper()
    tampered = sig[:-1] + bytes([sig[-1] ^ 0x01])
    assert crypto.sphincs_verify(tampered, msg, pk, 0) is False


def _require_test_rng(crypto):
    if not hasattr(crypto, "random_set_seed"):
        pytest.skip(
            "deterministic SLH-DSA keygen KATs require SNEPPX_ENABLE_TEST_RNG=ON"
        )


def test_slhdsa_seeded_deterministic_keygen(crypto):
    _require_test_rng(crypto)
    try:
        crypto.random_set_seed(bytes(32))
        p1, s1 = crypto.sphincs_keygen(0)
        crypto.random_set_seed(bytes(32))
        p2, s2 = crypto.sphincs_keygen(0)
        assert p1 == p2 and s1 == s2
    finally:
        crypto.random_clear_seed()


# SLH-DSA keyGen KAT coverage ---------------------------------------------------


def _slhdsa_keygen_vectors():
    vecs = kat.slhdsa_keygen_vectors()
    assert vecs, "expected SLH-DSA keyGen vectors"
    return vecs


def test_slhdsa_keygen_vectors_are_skipped_without_reproducible_entropy_inputs(crypto):
    vecs = _slhdsa_keygen_vectors()
    for vector in vecs:
        assert kat.run_slhdsa_keygen(crypto, vector) is None


def test_slhdsa_keygen_interop_report_marks_vectors_skipped(crypto):
    vecs = _slhdsa_keygen_vectors()
    report = kat.interop_report(crypto, vecs, kat.run_slhdsa_keygen)
    assert report["skipped"] == len(vecs)
    assert report["total"] == 0
    assert report["agreement"] == 0.0
    assert report["mismatches"] == []
