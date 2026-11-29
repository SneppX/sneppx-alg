#include "quantization.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/*
 * SNEPPX - FP8 Quantization
 *
 * E4M3 uses the finite-only E4M3FN encoding: exponent bias 7, subnormals,
 * maximum finite magnitude 448, and one NaN encoding per sign. Infinities
 * and finite overflow saturate to the maximum finite value.
 *
 * E5M2 uses exponent bias 15, IEEE-style subnormals, infinities, and NaNs.
 * Both encoders use round-to-nearest, ties-to-even.
 */

static unsigned int round_to_even_nonnegative(float value)
{
    float integral = floorf(value);
    float fraction = value - integral;
    unsigned int rounded = (unsigned int) integral;
    if (fraction > 0.5f || (fraction == 0.5f && (rounded & 1U) != 0U))
        ++rounded;
    return rounded;
}

/* ---- E4M3FN ---- */
uint8_t SNEPPX_float_to_fp8_e4m3(float value)
{
    uint8_t sign = signbit(value) ? 0x80U : 0U;
    if (isnan(value))
        return (uint8_t) (sign | 0x7FU);

    float magnitude = fabsf(value);
    if (isinf(value) || magnitude >= 448.0f)
        return (uint8_t) (sign | 0x7EU);
    if (magnitude == 0.0f)
        return sign;

    if (magnitude < 0.015625f)
    {
        unsigned int mantissa = round_to_even_nonnegative(ldexpf(magnitude, 9));
        if (mantissa == 0U)
            return sign;
        if (mantissa >= 8U)
            return (uint8_t) (sign | 0x08U);
        return (uint8_t) (sign | mantissa);
    }

    int exponent;
    float fraction = frexpf(magnitude, &exponent);
    int unbiased_exponent = exponent - 1;
    unsigned int mantissa = round_to_even_nonnegative((fraction * 2.0f - 1.0f) * 8.0f);
    if (mantissa == 8U)
    {
        mantissa = 0U;
        ++unbiased_exponent;
    }

    int exponent_field = unbiased_exponent + 7;
    if (exponent_field > 15 || (exponent_field == 15 && mantissa > 6U))
        return (uint8_t) (sign | 0x7EU);
    return (uint8_t) (sign | ((unsigned int) exponent_field << 3) | mantissa);
}

float SNEPPX_fp8_e4m3_to_float(uint8_t fp8)
{
    unsigned int sign = (fp8 >> 7) & 1U;
    unsigned int exponent = (fp8 >> 3) & 0x0FU;
    unsigned int mantissa = fp8 & 0x07U;

    if (exponent == 0x0FU && mantissa == 0x07U)
        return copysignf(NAN, sign ? -1.0f : 1.0f);

    float magnitude;
    if (exponent == 0U)
        magnitude = ldexpf((float) mantissa, -9);
    else
        magnitude = ldexpf(1.0f + (float) mantissa / 8.0f, (int) exponent - 7);
    return sign ? -magnitude : magnitude;
}

int SNEPPX_quantize_fp8_e4m3(const float* input, uint8_t* output, size_t n)
{
    if (!input || !output)
        return -1;
    for (size_t i = 0; i < n; ++i)
        output[i] = SNEPPX_float_to_fp8_e4m3(input[i]);
    return 0;
}

int SNEPPX_dequantize_fp8_e4m3(const uint8_t* input, float* output, size_t n)
{
    if (!input || !output)
        return -1;
    for (size_t i = 0; i < n; ++i)
        output[i] = SNEPPX_fp8_e4m3_to_float(input[i]);
    return 0;
}

/* ---- E5M2 ---- */
uint8_t SNEPPX_float_to_fp8_e5m2(float value)
{
    uint8_t sign = signbit(value) ? 0x80U : 0U;
    if (isnan(value))
        return (uint8_t) (sign | 0x7EU);
    if (isinf(value))
        return (uint8_t) (sign | 0x7CU);

    float magnitude = fabsf(value);
    if (magnitude == 0.0f)
        return sign;

    if (magnitude < 0.00006103515625f)
    {
        unsigned int mantissa = round_to_even_nonnegative(ldexpf(magnitude, 16));
        if (mantissa == 0U)
            return sign;
        if (mantissa >= 4U)
            return (uint8_t) (sign | 0x04U);
        return (uint8_t) (sign | mantissa);
    }

    int exponent;
    float fraction = frexpf(magnitude, &exponent);
    int unbiased_exponent = exponent - 1;
    unsigned int mantissa = round_to_even_nonnegative((fraction * 2.0f - 1.0f) * 4.0f);
    if (mantissa == 4U)
    {
        mantissa = 0U;
        ++unbiased_exponent;
    }

    int exponent_field = unbiased_exponent + 15;
    if (exponent_field >= 31)
        return (uint8_t) (sign | 0x7CU);
    return (uint8_t) (sign | ((unsigned int) exponent_field << 2) | mantissa);
}

float SNEPPX_fp8_e5m2_to_float(uint8_t fp8)
{
    unsigned int sign = (fp8 >> 7) & 1U;
    unsigned int exponent = (fp8 >> 2) & 0x1FU;
    unsigned int mantissa = fp8 & 0x03U;

    if (exponent == 0x1FU)
    {
        if (mantissa == 0U)
            return sign ? -INFINITY : INFINITY;
        return copysignf(NAN, sign ? -1.0f : 1.0f);
    }

    float magnitude;
    if (exponent == 0U)
        magnitude = ldexpf((float) mantissa, -16);
    else
        magnitude = ldexpf(1.0f + (float) mantissa / 4.0f, (int) exponent - 15);
    return sign ? -magnitude : magnitude;
}

int SNEPPX_quantize_fp8_e5m2(const float* input, uint8_t* output, size_t n)
{
    if (!input || !output)
        return -1;
    for (size_t i = 0; i < n; ++i)
        output[i] = SNEPPX_float_to_fp8_e5m2(input[i]);
    return 0;
}

int SNEPPX_dequantize_fp8_e5m2(const uint8_t* input, float* output, size_t n)
{
    if (!input || !output)
        return -1;
    for (size_t i = 0; i < n; ++i)
        output[i] = SNEPPX_fp8_e5m2_to_float(input[i]);
    return 0;
}
