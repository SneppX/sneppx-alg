/*
 * SNEPPX - Quantize Cuda
 *
 * WHAT
 *   Quantize Cuda.
 *
 * CONCEPT
 *   Provides the Quantize Cuda.
 *
 * ROLE
 *   SNEPPX-Algo core component. See docs/COMMENTING.md for the
 *   four-layer commenting standard used across this codebase.
 *
 */


/**
 * SNEPPX CUDA Quantization Kernels
 *
 * GPU-accelerated INT8, FP8, AWQ, and GPTQ operations.
 */
#include "quantization.h"
#include <cuda_runtime.h>
#include <math.h>
#include <float.h>

// ============================================================================
// INT8 Quantization Kernels
// ============================================================================

__global__ void quantize_int8_sym_kernel(const float* input, int8_t* output,
                                          size_t n, float* scale)
{
    extern __shared__ float sdata[];
    float max_abs = 0.0f;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        float a = fabsf(input[i]);
        if (a > max_abs) max_abs = a;
    }
    sdata[threadIdx.x] = max_abs;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sdata[threadIdx.x + s] > sdata[threadIdx.x])
                sdata[threadIdx.x] = sdata[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float m = sdata[0];
        *scale = (m < 1e-10f) ? 1.0f : m / 127.0f;
    }
    __syncthreads();
    float s = *scale;
    float inv_s = 1.0f / s;
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) {
        int q = __float2int_rn(input[i] * inv_s);
        output[i] = (int8_t)max(-128, min(127, q));
    }
}

__global__ void dequantize_int8_sym_kernel(const int8_t* input, float* output,
                                            size_t n, float scale)
{
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x) {
        output[i] = (float)input[i] * scale;
    }
}

__global__ void quantize_int8_channel_kernel(const float* input, int8_t* output,
                                              size_t rows, size_t cols,
                                              float* scales)
{
    extern __shared__ float sdata[];
    size_t row = blockIdx.x;
    if (row >= rows) return;
    float max_abs = 0.0f;
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        float a = fabsf(input[row * cols + c]);
        if (a > max_abs) max_abs = a;
    }
    sdata[threadIdx.x] = max_abs;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && sdata[threadIdx.x + s] > sdata[threadIdx.x])
            sdata[threadIdx.x] = sdata[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float m = sdata[0];
        scales[row] = (m < 1e-10f) ? 1.0f : m / 127.0f;
    }
    __syncthreads();
    float inv_s = 1.0f / scales[row];
    for (size_t c = threadIdx.x; c < cols; c += blockDim.x) {
        int q = __float2int_rn(input[row * cols + c] * inv_s);
        output[row * cols + c] = (int8_t)max(-128, min(127, q));
    }
}

// ============================================================================
// FP8 CUDA software fallback kernels (E4M3FN)
// ============================================================================

__device__ inline unsigned int fp8_round_to_even_nonnegative(float value)
{
    float integral = floorf(value);
    float fraction = value - integral;
    unsigned int rounded = (unsigned int)integral;
    if (fraction > 0.5f || (fraction == 0.5f && (rounded & 1U) != 0U))
        ++rounded;
    return rounded;
}

__device__ inline uint8_t fp8_float_to_e4m3fn(float value)
{
    uint8_t sign = (uint8_t)((__float_as_uint(value) >> 24) & 0x80U);
    if (isnan(value))
        return (uint8_t)(sign | 0x7FU);

    float magnitude = fabsf(value);
    if (isinf(value) || magnitude >= 448.0f)
        return (uint8_t)(sign | 0x7EU);
    if (magnitude == 0.0f)
        return sign;

    if (magnitude < 0.015625f)
    {
        unsigned int mantissa = fp8_round_to_even_nonnegative(ldexpf(magnitude, 9));
        if (mantissa == 0U)
            return sign;
        if (mantissa >= 8U)
            return (uint8_t)(sign | 0x08U);
        return (uint8_t)(sign | mantissa);
    }

    int exponent;
    float fraction = frexpf(magnitude, &exponent);
    int unbiased_exponent = exponent - 1;
    unsigned int mantissa =
        fp8_round_to_even_nonnegative((fraction * 2.0f - 1.0f) * 8.0f);
    if (mantissa == 8U)
    {
        mantissa = 0U;
        ++unbiased_exponent;
    }

    int exponent_field = unbiased_exponent + 7;
    if (exponent_field > 15 || (exponent_field == 15 && mantissa > 6U))
        return (uint8_t)(sign | 0x7EU);
    return (uint8_t)(sign | ((unsigned int)exponent_field << 3) | mantissa);
}

__device__ inline float fp8_e4m3fn_to_float(uint8_t code)
{
    unsigned int sign = (code >> 7) & 1U;
    unsigned int exponent = (code >> 3) & 0x0FU;
    unsigned int mantissa = code & 0x07U;

    if (exponent == 0x0FU && mantissa == 0x07U)
        return copysignf(NAN, sign ? -1.0f : 1.0f);

    float magnitude;
    if (exponent == 0U)
        magnitude = ldexpf((float)mantissa, -9);
    else
        magnitude = ldexpf(1.0f + (float)mantissa / 8.0f, (int)exponent - 7);
    return sign ? -magnitude : magnitude;
}

__global__ void quantize_fp8_e4m3_sw_kernel(const float* input, uint8_t* output,
                                             size_t n)
{
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        output[i] = fp8_float_to_e4m3fn(input[i]);
}

__global__ void dequantize_fp8_e4m3_sw_kernel(const uint8_t* input,
                                               float* output, size_t n)
{
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += blockDim.x * gridDim.x)
        output[i] = fp8_e4m3fn_to_float(input[i]);
}

// ============================================================================
// CUDA API wrappers
// ============================================================================

extern "C" {

int sneppx_cuda_quantize_int8_sym(const float* input, int8_t* output,
                                   size_t n, float* scale, cudaStream_t stream)
{
    if (!input || !output || !scale || n == 0) return -1;
    int threads = 256;
    int blocks = 1;
    quantize_int8_sym_kernel<<<blocks, threads, threads * sizeof(float), stream>>>(
        input, output, n, scale);
    return 0;
}

int sneppx_cuda_dequantize_int8_sym(const int8_t* input, float* output,
                                     size_t n, float scale, cudaStream_t stream)
{
    if (!input || !output || n == 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    blocks = min(blocks, 1024);
    dequantize_int8_sym_kernel<<<blocks, threads, 0, stream>>>(
        input, output, n, scale);
    return 0;
}

int sneppx_cuda_quantize_fp8_e4m3(const float* input, uint8_t* output,
                                    size_t n, cudaStream_t stream)
{
    if (!input || !output || n == 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    blocks = min(blocks, 1024);
quantize_fp8_e4m3_sw_kernel<<<blocks, threads, 0, stream>>>(input, output, n);
    return 0;
}

int sneppx_cuda_dequantize_fp8_e4m3(const uint8_t* input, float* output,
                                      size_t n, cudaStream_t stream)
{
    if (!input || !output || n == 0) return -1;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    blocks = min(blocks, 1024);
dequantize_fp8_e4m3_sw_kernel<<<blocks, threads, 0, stream>>>(input, output, n);
    return 0;
}

} // extern "C"
