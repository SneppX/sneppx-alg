"""Regression tests for the documented package-level import surface."""

import SneppX_ALG


def test_documented_api_symbols_are_in_package_all():
    expected = {"Tensor", "Linear", "AdamW", "Trainer"}
    assert expected.issubset(set(SneppX_ALG.__all__))


def test_star_import_exposes_documented_api_symbols():
    namespace = {}
    exec("from SneppX_ALG import *", namespace)
    for name in ("Tensor", "Linear", "AdamW", "Trainer"):
        assert name in namespace
