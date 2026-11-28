"""Bit-exact software codecs for FP8 E4M3FN and E5M2 formats."""

import math

import numpy as np


def _round_to_nearest_even(value: float) -> int:
    """Round a non-negative value to the nearest integer, ties to even."""
    return int(round(value))


def _float_to_fp8_e4m3(value: float) -> int:
    """Encode float32 as finite-only FP8 E4M3FN (exponent bias 7)."""
    with np.errstate(over="ignore", invalid="ignore"):
        value32 = np.float32(value)
    value = float(value32)
    sign = 0x80 if np.signbit(value32) else 0

    if math.isnan(value):
        return sign | 0x7F

    magnitude = abs(value)
    if math.isinf(value) or magnitude >= 448.0:
        return sign | 0x7E
    if magnitude == 0.0:
        return sign

    if magnitude < 2.0**-6:
        mantissa = _round_to_nearest_even(math.ldexp(magnitude, 9))
        if mantissa == 0:
            return sign
        if mantissa >= 8:
            return sign | 0x08
        return sign | mantissa

    fraction, exponent = math.frexp(magnitude)
    unbiased_exponent = exponent - 1
    mantissa = _round_to_nearest_even((fraction * 2.0 - 1.0) * 8.0)
    if mantissa == 8:
        mantissa = 0
        unbiased_exponent += 1

    exponent_field = unbiased_exponent + 7
    if exponent_field > 15 or (exponent_field == 15 and mantissa > 6):
        return sign | 0x7E
    return sign | (exponent_field << 3) | mantissa


def _fp8_e4m3_to_float(fp8: int) -> float:
    """Decode finite-only FP8 E4M3FN, including subnormals and NaN."""
    fp8 = int(fp8) & 0xFF
    sign = (fp8 >> 7) & 1
    exponent = (fp8 >> 3) & 0x0F
    mantissa = fp8 & 0x07

    if exponent == 0x0F and mantissa == 0x07:
        return math.copysign(float("nan"), -1.0 if sign else 1.0)

    if exponent == 0:
        magnitude = math.ldexp(float(mantissa), -9)
    else:
        magnitude = math.ldexp(1.0 + mantissa / 8.0, exponent - 7)
    return -magnitude if sign else magnitude


def _float_to_fp8_e5m2(value: float) -> int:
    """Encode float32 as FP8 E5M2 (exponent bias 15)."""
    with np.errstate(over="ignore", invalid="ignore"):
        value32 = np.float32(value)
    value = float(value32)
    sign = 0x80 if np.signbit(value32) else 0

    if math.isnan(value):
        return sign | 0x7E
    if math.isinf(value):
        return sign | 0x7C

    magnitude = abs(value)
    if magnitude == 0.0:
        return sign

    if magnitude < 2.0**-14:
        mantissa = _round_to_nearest_even(math.ldexp(magnitude, 16))
        if mantissa == 0:
            return sign
        if mantissa >= 4:
            return sign | 0x04
        return sign | mantissa

    fraction, exponent = math.frexp(magnitude)
    unbiased_exponent = exponent - 1
    mantissa = _round_to_nearest_even((fraction * 2.0 - 1.0) * 4.0)
    if mantissa == 4:
        mantissa = 0
        unbiased_exponent += 1

    exponent_field = unbiased_exponent + 15
    if exponent_field >= 31:
        return sign | 0x7C
    return sign | (exponent_field << 2) | mantissa


def _fp8_e5m2_to_float(fp8: int) -> float:
    """Decode FP8 E5M2, including subnormals, infinities, and NaN."""
    fp8 = int(fp8) & 0xFF
    sign = (fp8 >> 7) & 1
    exponent = (fp8 >> 2) & 0x1F
    mantissa = fp8 & 0x03

    if exponent == 0x1F:
        if mantissa == 0:
            return float("-inf") if sign else float("inf")
        return math.copysign(float("nan"), -1.0 if sign else 1.0)

    if exponent == 0:
        magnitude = math.ldexp(float(mantissa), -16)
    else:
        magnitude = math.ldexp(1.0 + mantissa / 4.0, exponent - 15)
    return -magnitude if sign else magnitude
