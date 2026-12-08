"""NIST ML-KEM keyGen vectors and C Kyber self-parity checks.

The official keyGen vectors provide independent ``d`` and ``z`` inputs. The
current test RNG accepts only one 32-byte seed, so byte-for-byte FIPS 203
keyGen comparison is explicitly skipped until both inputs can be injected.
The separate self-parity tests verify that the C implementation can keygen,
encapsulate, and decapsulate consistently; they are not NIST encap/decap KATs.
"""

import pytest

import SneppX_ALG.interface_bindings.acvp_kat as kat


try:
    from SneppX_ALG import _SNEPPX_c as _extension

    _HAS_TEST_RNG = hasattr(_extension.crypto, "random_set_seed")
except ImportError:
    _HAS_TEST_RNG = False

pytestmark = pytest.mark.skipif(
    kat.data_dir() is None or not _HAS_TEST_RNG,
    reason="ML-KEM ACVP keygen tests require vectors and SNEPPX_ENABLE_TEST_RNG=ON",
)


@pytest.fixture(scope="module")
def crypto():
    try:
        from SneppX_ALG import _SNEPPX_c as ext
    except ImportError:
        pytest.skip("_SNEPPX_c extension not built")
    return ext.crypto


def _vectors():
    vecs = kat.mlkem_keygen_vectors()
    assert len(vecs) == 3, "expected the vendored 3-vector ML-KEM keyGen set"
    return vecs


# FIPS 203 public-key / secret-key sizes per parameter set.
_FIPS203_SIZES = {
    "ML-KEM-512": (800, 1632),
    "ML-KEM-768": (1184, 2400),
    "ML-KEM-1024": (1568, 3168),
}


def test_mlkem_keygen_is_explicitly_skipped_until_two_seed_rng_support(crypto):
    vecs = _vectors()
    for v in vecs:
        variant = kat.ml_kem_variant_for_parameter_set(v["parameterSet"])
        assert variant in (2, 3, 4), v["parameterSet"]
        assert kat.run_mlkem_keygen(crypto, v) is None, v["tcId"]


def test_mlkem_pk_sk_lengths_match_fips_203(crypto):
    vecs = _vectors()
    for v in vecs:
        variant = kat.ml_kem_variant_for_parameter_set(v["parameterSet"])
        expected_ek, expected_dk = _FIPS203_SIZES[v["parameterSet"]]
        assert len(kat.h2b(v["ek"])) == expected_ek, v["tcId"]
        assert len(kat.h2b(v["dk"])) == expected_dk, v["tcId"]


def test_mlkem_interop_report(crypto):
    vecs = _vectors()
    report = kat.interop_report(crypto, vecs, kat.run_mlkem_keygen)
    assert report["skipped"] == 3
    assert report["total"] == 0
    assert report["agreement"] == 0.0
    assert report["mismatches"] == []


# Experimental Kyber CPA prototype self-parity coverage -----------------------------------


def _roundtrip_vectors():
    doc = kat.load_kat("mlkem_roundtrip_seeds.json")
    vecs = doc["vectors"]
    assert vecs, "expected ML-KEM self-roundtrip seed vectors"
    return vecs


def test_kyber768_cpa_self_parity_only_runs_supported_variant(crypto):
    vecs = _roundtrip_vectors()
    for v in vecs:
        variant = kat.ml_kem_variant_for_parameter_set(v["parameterSet"])
        result = kat.run_kyber768_cpa_self_parity(crypto, v)
        if variant == 3:
            assert (
                result is True
            ), f"Kyber-768-like CPA self-parity failed (tcId={v['tcId']})"
        else:
            assert (
                result is None
            ), f"unsupported parameter set was not skipped: {v['parameterSet']}"


def test_kyber768_cpa_self_parity_report(crypto):
    vecs = _roundtrip_vectors()
    report = kat.interop_report(crypto, vecs, kat.run_kyber768_cpa_self_parity)
    assert report["skipped"] == 4
    assert report["total"] == 2
    assert report["agreed"] == 2
    assert report["mismatches"] == []
    assert report["agreement"] == 1.0


# Aggregate PQC KAT runner -------------------------------------------------------


def test_run_all_pqc_kats(crypto):
    report = kat.run_all_pqc_kats(crypto)
    assert "overall" in report
    assert "sha3_256" in report
    assert "mlkem_keygen" in report
    assert "kyber768_cpa_self_parity" in report
    assert "mldsa_sigver" in report
    assert "mldsa_keygen" in report
    assert "slhdsa_sigver" in report
    assert "slhdsa_keygen" in report
    overall = report["overall"]
    assert overall["total"] >= 0
    assert 0.0 <= overall["agreement"] <= 1.0
    assert len(overall["mismatches"]) == overall["total"] - overall["agreed"]
    assert len(overall["errors"]) <= len(overall["mismatches"])
