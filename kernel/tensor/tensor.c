#include "multidimensional_tensor_engine.h"
#include "polymorphic_memory_allocator.h"
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The current reference NN kernels use flat contiguous NCL/NCHW indexing.
 * Reject views and malformed storage until stride-aware kernels are available. */
static int tensor_has_valid_contiguous_shape(const SNEPPXTensor* tensor, size_t min_ndim, size_t max_ndim)
{
    if (!tensor || !tensor->data || !tensor->shape || !tensor->strides || tensor->ndim < min_ndim ||
        tensor->ndim > max_ndim || tensor->item_size == 0 || tensor->size == 0 || !SNEPPX_tensor_is_contiguous(tensor))
        return 0;
    size_t expected_size = 1;
    for (size_t i = 0; i < tensor->ndim; ++i)
    {
        if (tensor->shape[i] == 0 || expected_size > SIZE_MAX / tensor->shape[i])
            return 0;
        expected_size *= tensor->shape[i];
    }
    if (expected_size != tensor->size)
        return 0;
    if (tensor->storage)
    {
        if (tensor->storage->num_bytes % tensor->item_size != 0)
            return 0;
        const size_t capacity = tensor->storage->num_bytes / tensor->item_size;
        if (tensor->offset > capacity || expected_size > capacity - tensor->offset)
            return 0;
    }
    return 1;
}

/*
 * SNEPPX - Tensor
 *
 * WHAT
 *   Tensor.
 *
 * CONCEPT
 *   Provides tensor operations.
 *
 * ROLE
 *   SNEPPX-Algo core component. See docs/COMMENTING.md for the
 *   four-layer commenting standard used across this codebase.
 *
 */

static size_t compute_offset(const SNEPPXTensor* tensor, const size_t* indices)
{
    size_t offset = 0;
    for (size_t i = 0; i < tensor->ndim; i++)
    {
        offset += indices[i] * tensor->strides[i];
    }
    return offset;
}

static int compute_offset_checked(const SNEPPXTensor* tensor, const size_t* indices, size_t* out_offset)
{
    if (!tensor || !out_offset || !tensor->data ||
        (tensor->ndim > 0 && (!indices || !tensor->shape || !tensor->strides)))
    {
        return 0;
    }

    size_t offset = 0;
    for (size_t i = 0; i < tensor->ndim; ++i)
    {
        if (indices[i] >= tensor->shape[i])
            return 0;
        if (tensor->strides[i] != 0 && indices[i] > (SIZE_MAX - offset) / tensor->strides[i])
            return 0;
        offset += indices[i] * tensor->strides[i];
    }

    if (tensor->item_size == 0)
        return 0;
    if (tensor->storage)
    {
        if (tensor->storage->num_bytes % tensor->item_size != 0)
            return 0;
        const size_t capacity = tensor->storage->num_bytes / tensor->item_size;
        if (tensor->offset > capacity || offset >= capacity - tensor->offset)
            return 0;
    }
    *out_offset = offset;
    return 1;
}

static int compute_offset_flat_checked(const SNEPPXTensor* tensor, size_t flat_index, size_t* out_offset)
{
    if (!tensor || !out_offset || !tensor->data || flat_index >= tensor->size ||
        (tensor->ndim > 0 && (!tensor->shape || !tensor->strides)))
        return 0;

    size_t remaining = flat_index;
    size_t offset = 0;
    for (size_t i = tensor->ndim; i > 0; --i)
    {
        const size_t dim = tensor->shape[i - 1];
        if (dim == 0)
            return 0;
        const size_t coordinate = remaining % dim;
        remaining /= dim;
        const size_t stride = tensor->strides[i - 1];
        if (stride != 0 && coordinate > (SIZE_MAX - offset) / stride)
            return 0;
        offset += coordinate * stride;
    }

    if (tensor->item_size == 0)
        return 0;
    if (tensor->storage)
    {
        if (tensor->storage->num_bytes % tensor->item_size != 0)
            return 0;
        const size_t capacity = tensor->storage->num_bytes / tensor->item_size;
        if (tensor->offset > capacity || offset >= capacity - tensor->offset)
            return 0;
    }
    *out_offset = offset;
    return 1;
}

static void* aligned_alloc_wrapper(size_t size, size_t alignment)
{
    return SNEPPX_malloc(size, alignment);
}

/* ===== SNEPPXStorage implementation ===== */

/**
 * @brief Create Storage.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXStorage* SNEPPX_storage_create(size_t num_bytes)
{
    SNEPPXStorage* s = (SNEPPXStorage*) aligned_alloc_wrapper(sizeof(SNEPPXStorage), 64);
    if (!s)
        return NULL;
    s->data = aligned_alloc_wrapper(num_bytes, 64);
    if (!s->data && num_bytes > 0)
    {
        SNEPPX_free(s, sizeof(SNEPPXStorage));
        return NULL;
    }
    s->num_bytes = num_bytes;
    s->ref_count = 1;
    return s;
}

/**
 * @brief Perform Storage Retain.
 */
void SNEPPX_storage_retain(SNEPPXStorage* s)
{
    if (s)
        s->ref_count++;
}

/**
 * @brief Perform Storage Release.
 */
void SNEPPX_storage_release(SNEPPXStorage* s)
{
    if (!s)
        return;
    if (--s->ref_count <= 0)
    {
        if (s->data)
            SNEPPX_free(s->data, s->num_bytes);
        SNEPPX_free(s, sizeof(SNEPPXStorage));
    }
}

/* ===== View creation helpers ===== */

static SNEPPXTensor* tensor_view_alloc(const SNEPPXTensor* src, size_t view_ndim)
{
    (void) src;
    const size_t ndim = view_ndim > 0 ? view_ndim : 1;
    if (ndim > SIZE_MAX / sizeof(size_t))
        return NULL;
    const size_t metadata_bytes = ndim * sizeof(size_t);

    SNEPPXTensor* t = (SNEPPXTensor*) aligned_alloc_wrapper(sizeof(SNEPPXTensor), 64);
    if (!t)
        return NULL;
    memset(t, 0, sizeof(*t));
    t->shape = (size_t*) aligned_alloc_wrapper(metadata_bytes, 64);
    t->strides = (size_t*) aligned_alloc_wrapper(metadata_bytes, 64);
    if (!t->shape || !t->strides)
    {
        SNEPPX_free(t->shape, metadata_bytes);
        SNEPPX_free(t->strides, metadata_bytes);
        SNEPPX_free(t, sizeof(SNEPPXTensor));
        return NULL;
    }
    return t;
}

/**
 * @brief Perform Tensor As Strided.
 *
 * @param src [in] Src value.
 * @param offset [in] Offset value.
 * @param shape [in] Shape value.
 * @param ndim [in] Ndim value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_as_strided(const SNEPPXTensor* src, size_t offset, const size_t* shape, size_t ndim,
                                       const size_t* strides)
{
    if (!src || !src->storage || src->item_size == 0 || (ndim > 0 && (!shape || !strides)))
        return NULL;
    if (src->storage->num_bytes % src->item_size != 0)
        return NULL;

    size_t view_size = 1;
    size_t max_offset = offset;
    int is_empty = 0;
    for (size_t i = 0; i < ndim; ++i)
    {
        if (shape[i] == 0)
        {
            is_empty = 1;
            view_size = 0;
        }
        else
        {
            if (view_size > SIZE_MAX / shape[i])
                return NULL;
            view_size *= shape[i];
            const size_t last_index = shape[i] - 1;
            if (strides[i] != 0 && last_index > SIZE_MAX / strides[i])
                return NULL;
            const size_t delta = last_index * strides[i];
            if (max_offset > SIZE_MAX - delta)
                return NULL;
            max_offset += delta;
        }
    }

    const size_t capacity = src->storage->num_bytes / src->item_size;
    if (offset > capacity)
        return NULL;
    if (!is_empty && max_offset >= capacity)
        return NULL;

    SNEPPXTensor* t = tensor_view_alloc(src, ndim);
    if (!t)
        return NULL;
    for (size_t i = 0; i < ndim; ++i)
    {
        t->shape[i] = shape[i];
        t->strides[i] = strides[i];
    }

    SNEPPX_storage_retain(src->storage);
    t->storage = src->storage;
    t->offset = offset;
    t->ndim = ndim;
    t->size = view_size;
    t->dtype = src->dtype;
    t->item_size = src->item_size;
    t->device = src->device;
    t->device_id = src->device_id;
    t->layout = src->layout;
    t->owns_data = 0;
    t->backend_handle = NULL;
    t->data = src->storage->data ? (unsigned char*) src->storage->data + offset * t->item_size : NULL;
    return t;
}
/**
 * @brief Perform Tensor Narrow.
 *
 * @param src [in] Src value.
 * @param dim [in] Dim value.
 * @param start [in] Start value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_narrow(const SNEPPXTensor* src, size_t dim, size_t start, size_t size)
{
    if (!src || !src->shape || !src->strides || dim >= src->ndim)
        return NULL;
    if (start > src->shape[dim] || size > src->shape[dim] - start)
        return NULL;
    if (start != 0 && src->strides[dim] > SIZE_MAX / start)
        return NULL;

    const size_t ndim = src->ndim;
    if (ndim > SIZE_MAX / sizeof(size_t))
        return NULL;
    const size_t bytes = ndim * sizeof(size_t);
    size_t* new_shape = (size_t*) SNEPPX_malloc(bytes, 64);
    size_t* new_strides = (size_t*) SNEPPX_malloc(bytes, 64);
    if (!new_shape || !new_strides)
    {
        SNEPPX_free(new_shape, bytes);
        SNEPPX_free(new_strides, bytes);
        return NULL;
    }

    memcpy(new_shape, src->shape, bytes);
    memcpy(new_strides, src->strides, bytes);
    new_shape[dim] = size;

    const size_t delta = start * src->strides[dim];
    if (src->offset > SIZE_MAX - delta)
    {
        SNEPPX_free(new_shape, bytes);
        SNEPPX_free(new_strides, bytes);
        return NULL;
    }
    const size_t offset = src->offset + delta;
    SNEPPXTensor* view = SNEPPX_tensor_as_strided(src, offset, new_shape, ndim, new_strides);
    SNEPPX_free(new_shape, bytes);
    SNEPPX_free(new_strides, bytes);
    return view;
}
/* ===== Backward-compat: ensure storage exists for legacy code paths ===== */
static SNEPPXStorage* ensure_storage(SNEPPXTensor* t)
{
    if (!t->storage)
    {
        size_t nb = t->size * t->item_size;
        t->storage = SNEPPX_storage_create(nb);
        if (t->storage && t->data)
        {
            memcpy(t->storage->data, t->data, nb);
            /* keep data pointing to storage */
            t->data = t->storage->data;
            t->offset = 0;
        }
    }
    return t->storage;
}

/**
 * @brief Perform Tensor Fill Scalar.
 *
 * @param t [out] T value.
 */
SNEPPXTensor* SNEPPX_tensor_create(const size_t* shape, size_t ndim, SNEPPXDtype dtype)
{
    if (ndim > 0 && !shape)
        return NULL;

    const size_t item_size = SNEPPX_tensor_dtype_size(dtype);
    if (item_size == 0)
        return NULL;

    size_t total = 1;
    for (size_t i = 0; i < ndim; ++i)
    {
        if (shape[i] != 0 && total > SIZE_MAX / shape[i])
            return NULL;
        total *= shape[i];
    }

    /* Validate row-major stride products independently, including zero-sized shapes. */
    size_t stride = 1;
    for (size_t i = ndim; i > 0; --i)
    {
        const size_t dim = shape[i - 1];
        if (dim != 0 && stride > SIZE_MAX / dim)
            return NULL;
        stride *= dim;
    }

    if (total != 0 && item_size > SIZE_MAX / total)
        return NULL;
    const size_t num_bytes = total * item_size;
    const size_t safe_ndim = ndim > 0 ? ndim : 1;
    if (safe_ndim > SIZE_MAX / sizeof(size_t))
        return NULL;
    const size_t metadata_bytes = safe_ndim * sizeof(size_t);

    SNEPPXTensor* tensor = (SNEPPXTensor*) aligned_alloc_wrapper(sizeof(SNEPPXTensor), 64);
    if (!tensor)
        return NULL;
    memset(tensor, 0, sizeof(*tensor));

    tensor->shape = (size_t*) aligned_alloc_wrapper(metadata_bytes, 64);
    tensor->strides = (size_t*) aligned_alloc_wrapper(metadata_bytes, 64);
    if (!tensor->shape || !tensor->strides)
    {
        SNEPPX_free(tensor->shape, metadata_bytes);
        SNEPPX_free(tensor->strides, metadata_bytes);
        SNEPPX_free(tensor, sizeof(SNEPPXTensor));
        return NULL;
    }

    tensor->ndim = ndim;
    tensor->size = total;
    tensor->dtype = dtype;
    tensor->item_size = item_size;
    tensor->device = SNEPPX_DEVICE_CPU;
    tensor->device_id = 0;
    tensor->layout = SNEPPX_LAYOUT_ROW_MAJOR;
    tensor->owns_data = 1;

    stride = 1;
    for (size_t i = ndim; i > 0; --i)
    {
        tensor->shape[i - 1] = shape[i - 1];
        tensor->strides[i - 1] = stride;
        stride *= shape[i - 1];
    }

    tensor->storage = SNEPPX_storage_create(num_bytes);
    if (!tensor->storage)
    {
        SNEPPX_free(tensor->shape, metadata_bytes);
        SNEPPX_free(tensor->strides, metadata_bytes);
        SNEPPX_free(tensor, sizeof(SNEPPXTensor));
        return NULL;
    }
    tensor->data = tensor->storage->data;
    return tensor;
}
/**
 * @brief Destroy Tensor.
 */
void SNEPPX_tensor_destroy(SNEPPXTensor* tensor)
{
    if (!tensor)
        return;
    SNEPPX_storage_release(tensor->storage);
    size_t ndim = tensor->ndim > 0 ? tensor->ndim : 1;
    SNEPPX_free(tensor->shape, ndim * sizeof(size_t));
    SNEPPX_free(tensor->strides, ndim * sizeof(size_t));
    SNEPPX_free(tensor, sizeof(SNEPPXTensor));
}

/**
 * @brief Perform Tensor Get F32.
 *
 * @param tensor [in] Tensor value.
 *
 * @return The result value, or 0 on error.
 */
float SNEPPX_tensor_get_f32(const SNEPPXTensor* tensor, const size_t* indices)
{
    if (!tensor || tensor->dtype != SNEPPX_FLOAT32)
        return 0.0f;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return 0.0f;
    return ((float*) tensor->data)[offset];
}

/**
 * @brief Perform Tensor Set F32.
 *
 * @param tensor [out] Tensor value.
 * @param indices [in] Indices value.
 */
void SNEPPX_tensor_set_f32(SNEPPXTensor* tensor, const size_t* indices, float value)
{
    if (!tensor || tensor->dtype != SNEPPX_FLOAT32)
        return;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return;
    ((float*) tensor->data)[offset] = value;
}

/**
 * @brief Perform Tensor Get F64.
 *
 * @param tensor [in] Tensor value.
 *
 * @return The result value, or 0 on error.
 */
double SNEPPX_tensor_get_f64(const SNEPPXTensor* tensor, const size_t* indices)
{
    if (!tensor || tensor->dtype != SNEPPX_FLOAT64)
        return 0.0;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return 0.0;
    return ((double*) tensor->data)[offset];
}

/**
 * @brief Perform Tensor Set F64.
 *
 * @param tensor [out] Tensor value.
 * @param indices [in] Indices value.
 */
void SNEPPX_tensor_set_f64(SNEPPXTensor* tensor, const size_t* indices, double value)
{
    if (!tensor || tensor->dtype != SNEPPX_FLOAT64)
        return;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return;
    ((double*) tensor->data)[offset] = value;
}

/**
 * @brief Perform Tensor Get I32.
 *
 * @param tensor [in] Tensor value.
 *
 * @return 0 on success, -1 on error.
 */
int32_t SNEPPX_tensor_get_i32(const SNEPPXTensor* tensor, const size_t* indices)
{
    if (!tensor || tensor->dtype != SNEPPX_INT32)
        return 0;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return 0;
    return ((int32_t*) tensor->data)[offset];
}

/**
 * @brief Perform Tensor Set I32.
 *
 * @param tensor [out] Tensor value.
 * @param indices [in] Indices value.
 */
void SNEPPX_tensor_set_i32(SNEPPXTensor* tensor, const size_t* indices, int32_t value)
{
    if (!tensor || tensor->dtype != SNEPPX_INT32)
        return;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return;
    ((int32_t*) tensor->data)[offset] = value;
}

/**
 * @brief Perform Tensor Get I64.
 *
 * @param tensor [in] Tensor value.
 *
 * @return 0 on success, -1 on error.
 */
int64_t SNEPPX_tensor_get_i64(const SNEPPXTensor* tensor, const size_t* indices)
{
    if (!tensor || tensor->dtype != SNEPPX_INT64)
        return 0;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return 0;
    return ((int64_t*) tensor->data)[offset];
}

/**
 * @brief Perform Tensor Set I64.
 *
 * @param tensor [out] Tensor value.
 * @param indices [in] Indices value.
 */
void SNEPPX_tensor_set_i64(SNEPPXTensor* tensor, const size_t* indices, int64_t value)
{
    if (!tensor || tensor->dtype != SNEPPX_INT64)
        return;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return;
    ((int64_t*) tensor->data)[offset] = value;
}

/**
 * @brief Perform Tensor Get Bool.
 *
 * @param tensor [in] Tensor value.
 *
 * @return 0 on success, -1 on error.
 */
uint8_t SNEPPX_tensor_get_bool(const SNEPPXTensor* tensor, const size_t* indices)
{
    if (!tensor || tensor->dtype != SNEPPX_BOOL)
        return 0;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return 0;
    return ((uint8_t*) tensor->data)[offset];
}

/**
 * @brief Perform Tensor Set Bool.
 *
 * @param tensor [out] Tensor value.
 * @param indices [in] Indices value.
 */
void SNEPPX_tensor_set_bool(SNEPPXTensor* tensor, const size_t* indices, uint8_t value)
{
    if (!tensor || tensor->dtype != SNEPPX_BOOL)
        return;
    size_t offset = 0;
    if (!compute_offset_checked(tensor, indices, &offset))
        return;
    ((uint8_t*) tensor->data)[offset] = value ? 1 : 0;
}

/**
 * @brief Perform Tensor Fill F32.
 *
 * @param tensor [out] Tensor value.
 */
void SNEPPX_tensor_fill_f32(SNEPPXTensor* tensor, float value)
{
    if (!tensor || tensor->dtype != SNEPPX_FLOAT32)
        return;
    float* data = (float*) tensor->data;
    for (size_t i = 0; i < tensor->size; ++i)
    {
        size_t offset = 0;
        if (!compute_offset_flat_checked(tensor, i, &offset))
            return;
        data[offset] = value;
    }
}

/**
 * @brief Perform Tensor Fill F64.
 *
 * @param tensor [out] Tensor value.
 */
void SNEPPX_tensor_fill_f64(SNEPPXTensor* tensor, double value)
{
    if (!tensor || tensor->dtype != SNEPPX_FLOAT64)
        return;
    double* data = (double*) tensor->data;
    for (size_t i = 0; i < tensor->size; ++i)
    {
        size_t offset = 0;
        if (!compute_offset_flat_checked(tensor, i, &offset))
            return;
        data[offset] = value;
    }
}

/**
 * @brief Perform Tensor Empty.
 *
 * @param shape [in] Shape value.
 * @param ndim [in] Ndim value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_empty(const size_t* shape, size_t ndim, SNEPPXDtype dtype)
{
    return SNEPPX_tensor_create(shape, ndim, dtype);
}

/**
 * @brief Perform Tensor Zeros.
 *
 * @param shape [in] Shape value.
 * @param ndim [in] Ndim value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_zeros(const size_t* shape, size_t ndim, SNEPPXDtype dtype)
{
    SNEPPXTensor* tensor = SNEPPX_tensor_create(shape, ndim, dtype);
    if (!tensor)
        return NULL;
    if (tensor->size > 0)
    {
        memset(tensor->data, 0, tensor->size * tensor->item_size);
    }
    return tensor;
}

/**
 * @brief Perform Tensor Ones.
 *
 * @param shape [in] Shape value.
 * @param ndim [in] Ndim value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_ones(const size_t* shape, size_t ndim, SNEPPXDtype dtype)
{
    /* FLOAT8 has no single declared encoding (E4M3 and E5M2 differ). */
    if (dtype == SNEPPX_FLOAT8)
        return NULL;

    SNEPPXTensor* tensor = SNEPPX_tensor_create(shape, ndim, dtype);
    if (!tensor)
        return NULL;

    switch (dtype)
    {
        case SNEPPX_FLOAT32:
        {
            float* data = (float*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = 1.0f;
            break;
        }
        case SNEPPX_FLOAT64:
        {
            double* data = (double*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = 1.0;
            break;
        }
        case SNEPPX_FLOAT16:
        {
            uint16_t* data = (uint16_t*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = UINT16_C(0x3c00);
            break;
        }
        case SNEPPX_BFLOAT16:
        {
            uint16_t* data = (uint16_t*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = UINT16_C(0x3f80);
            break;
        }
        case SNEPPX_INT32:
        {
            int32_t* data = (int32_t*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = 1;
            break;
        }
        case SNEPPX_INT64:
        {
            int64_t* data = (int64_t*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = 1;
            break;
        }
        case SNEPPX_INT16:
        {
            int16_t* data = (int16_t*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = 1;
            break;
        }
        case SNEPPX_INT8:
        {
            int8_t* data = (int8_t*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
                data[i] = 1;
            break;
        }
        case SNEPPX_UINT8:
        case SNEPPX_BOOL:
            if (tensor->size > 0)
            {
                memset(tensor->data, 1, tensor->size * tensor->item_size);
            }
            break;
        case SNEPPX_COMPLEX64:
        {
            float* data = (float*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
            {
                data[2 * i] = 1.0f;
                data[2 * i + 1] = 0.0f;
            }
            break;
        }
        case SNEPPX_COMPLEX128:
        {
            double* data = (double*) tensor->data;
            for (size_t i = 0; i < tensor->size; ++i)
            {
                data[2 * i] = 1.0;
                data[2 * i + 1] = 0.0;
            }
            break;
        }
        case SNEPPX_FLOAT8:
        default:
            SNEPPX_tensor_destroy(tensor);
            return NULL;
    }
    return tensor;
}
/**
 * @brief Perform Tensor Full.
 *
 * @param shape [in] Shape value.
 * @param ndim [in] Ndim value.
 * @param dtype [in] Dtype value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_full(const size_t* shape, size_t ndim, SNEPPXDtype dtype, const void* value)
{
    SNEPPXTensor* tensor = SNEPPX_tensor_create(shape, ndim, dtype);
    if (!tensor || !value)
        return tensor;
    size_t item_size = tensor->item_size;
    unsigned char* data = (unsigned char*) tensor->data;
    for (size_t i = 0; i < tensor->size; i++)
    {
        memcpy(data + i * item_size, value, item_size);
    }
    return tensor;
}

/**
 * @brief Perform Tensor Arange.
 *
 * @param start [in] Start value.
 * @param stop [in] Stop value.
 * @param step [in] Step value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_arange(float start, float stop, float step, SNEPPXDtype dtype)
{
    if (step == 0.0f)
        return NULL;
    if ((step > 0.0f && start >= stop) || (step < 0.0f && start <= stop))
        return NULL;
    size_t n = (size_t) ((stop - start) / step);
    size_t shape[] = {n};
    SNEPPXTensor* tensor = SNEPPX_tensor_create(shape, 1, dtype);
    if (!tensor)
        return NULL;
    if (dtype == SNEPPX_FLOAT32)
    {
        float* data = (float*) tensor->data;
        for (size_t i = 0; i < n; i++)
            data[i] = start + i * step;
    }
    else if (dtype == SNEPPX_FLOAT64)
    {
        double* data = (double*) tensor->data;
        for (size_t i = 0; i < n; i++)
            data[i] = (double) (start + i * step);
    }
    else if (dtype == SNEPPX_INT32)
    {
        int32_t* data = (int32_t*) tensor->data;
        for (size_t i = 0; i < n; i++)
            data[i] = (int32_t) (start + i * step);
    }
    else if (dtype == SNEPPX_INT64)
    {
        int64_t* data = (int64_t*) tensor->data;
        for (size_t i = 0; i < n; i++)
            data[i] = (int64_t) (start + i * step);
    }
    return tensor;
}

/**
 * @brief Perform Tensor Linspace.
 *
 * @param start [in] Start value.
 * @param stop [in] Stop value.
 * @param steps [in] Steps value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_linspace(float start, float stop, size_t steps, SNEPPXDtype dtype)
{
    if (steps == 0)
        return NULL;
    size_t shape[] = {steps};
    SNEPPXTensor* tensor = SNEPPX_tensor_create(shape, 1, dtype);
    if (!tensor)
        return NULL;
    float step = (steps > 1) ? (stop - start) / (float) (steps - 1) : 0.0f;
    if (dtype == SNEPPX_FLOAT32)
    {
        float* data = (float*) tensor->data;
        for (size_t i = 0; i < steps; i++)
            data[i] = start + i * step;
    }
    else if (dtype == SNEPPX_FLOAT64)
    {
        double* data = (double*) tensor->data;
        for (size_t i = 0; i < steps; i++)
            data[i] = (double) (start + i * step);
    }
    return tensor;
}

/**
 * @brief Perform Tensor Eye.
 *
 * @param n [in] N value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_eye(size_t n, SNEPPXDtype dtype)
{
    size_t shape[] = {n, n};
    SNEPPXTensor* tensor = SNEPPX_tensor_zeros(shape, 2, dtype);
    if (!tensor)
        return NULL;
    unsigned char* data = (unsigned char*) tensor->data;
    size_t is = tensor->item_size;
    for (size_t i = 0; i < n; i++)
    {
        if (dtype == SNEPPX_FLOAT64)
        {
            *(double*) (data + (i * n + i) * is) = 1.0;
        }
        else if (dtype == SNEPPX_INT32 || dtype == SNEPPX_INT64)
        {
            memset(data + (i * n + i) * is, 1, is);
        }
        else
        {
            *(float*) (data + (i * n + i) * is) = 1.0f;
        }
    }
    return tensor;
}

static unsigned long lcg_state = 123456789;

static float uniform_01(void)
{
    lcg_state = lcg_state * 1103515245UL + 12345UL;
    return (float) ((lcg_state >> 16) & 0x7FFF) / 32767.0f;
}

/**
 * @brief Perform Tensor Randn.
 *
 * @param shape [in] Shape value.
 * @param ndim [in] Ndim value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_randn(const size_t* shape, size_t ndim, SNEPPXDtype dtype)
{
    SNEPPXTensor* tensor = SNEPPX_tensor_create(shape, ndim, dtype);
    if (!tensor)
        return NULL;
    float* data = (float*) tensor->data;
    for (size_t i = 0; i < tensor->size; i += 2)
    {
        float u1 = uniform_01();
        float u2 = uniform_01();
        float r = sqrtf(-2.0f * logf(u1 + 1e-10f));
        float theta = 2.0f * 3.14159265f * u2;
        data[i] = r * cosf(theta);
        if (i + 1 < tensor->size)
        {
            data[i + 1] = r * sinf(theta);
        }
    }
    return tensor;
}

/**
 * @brief Perform Tensor Copy.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_copy(const SNEPPXTensor* src)
{
    if (!src || (src->ndim > 0 && (!src->shape || !src->strides)) || src->item_size == 0 ||
        SNEPPX_tensor_dtype_size(src->dtype) != src->item_size)
        return NULL;

    SNEPPXTensor* contiguous_src = SNEPPX_tensor_contiguous(src);
    if (!contiguous_src)
        return NULL;

    SNEPPXTensor* dst = SNEPPX_tensor_create(src->shape, src->ndim, src->dtype);
    if (dst && src->size > 0)
        memcpy(dst->data, contiguous_src->data, src->size * src->item_size);
    SNEPPX_tensor_destroy(contiguous_src);
    return dst;
}

/**
 * @brief Perform Tensor Clone.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_clone(const SNEPPXTensor* src)
{
    return SNEPPX_tensor_copy(src);
}

/**
 * @brief Perform Tensor Slice.
 *
 * @param src [in] Src value.
 * @param dim [in] Dim value.
 * @param start [in] Start value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_slice(const SNEPPXTensor* src, size_t dim, size_t start, size_t end)
{
    if (!src || dim >= src->ndim || start >= end || end > src->shape[dim])
        return NULL;
    return SNEPPX_tensor_narrow(src, dim, start, end - start);
}

/**
 * @brief Perform Tensor Reshape.
 *
 * @param src [in] Src value.
 * @param new_shape [in] New Shape value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_reshape(const SNEPPXTensor* src, const size_t* new_shape, size_t new_ndim)
{
    if (!src || (new_ndim > 0 && !new_shape) || !src->shape || !src->strides || src->item_size == 0 ||
        new_ndim > SIZE_MAX / sizeof(size_t))
        return NULL;

    size_t known_size = 1;
    size_t inferred_dim = new_ndim;
    int has_inferred_dim = 0;
    for (size_t i = 0; i < new_ndim; ++i)
    {
        if (new_shape[i] == SIZE_MAX)
        {
            if (has_inferred_dim)
                return NULL;
            has_inferred_dim = 1;
            inferred_dim = i;
            continue;
        }
        if (new_shape[i] != 0 && known_size > SIZE_MAX / new_shape[i])
            return NULL;
        known_size *= new_shape[i];
    }

    if (has_inferred_dim)
    {
        if (known_size == 0 || src->size % known_size != 0)
            return NULL;
    }
    else if (known_size != src->size)
        return NULL;

    const size_t metadata_ndim = new_ndim > 0 ? new_ndim : 1;
    const size_t metadata_bytes = metadata_ndim * sizeof(size_t);
    size_t* resolved_shape = (size_t*) aligned_alloc_wrapper(metadata_bytes, 64);
    if (!resolved_shape)
        return NULL;
    for (size_t i = 0; i < new_ndim; ++i)
        resolved_shape[i] = (has_inferred_dim && i == inferred_dim) ? (src->size / known_size) : new_shape[i];

    if (SNEPPX_tensor_is_contiguous(src))
    {
        size_t* new_strides = (size_t*) aligned_alloc_wrapper(metadata_bytes, 64);
        if (!new_strides)
        {
            SNEPPX_free(resolved_shape, metadata_bytes);
            return NULL;
        }
        size_t stride = 1;
        for (size_t i = new_ndim; i > 0; --i)
        {
            new_strides[i - 1] = stride;
            stride *= resolved_shape[i - 1];
        }
        SNEPPXTensor* result = SNEPPX_tensor_as_strided(src, src->offset, resolved_shape, new_ndim, new_strides);
        SNEPPX_free(new_strides, metadata_bytes);
        SNEPPX_free(resolved_shape, metadata_bytes);
        return result;
    }

    SNEPPXTensor* contiguous_src = SNEPPX_tensor_contiguous(src);
    if (!contiguous_src)
    {
        SNEPPX_free(resolved_shape, metadata_bytes);
        return NULL;
    }
    SNEPPXTensor* result = SNEPPX_tensor_empty(resolved_shape, new_ndim, src->dtype);
    if (result && src->size > 0)
        memcpy(result->data, contiguous_src->data, result->size * result->item_size);
    SNEPPX_tensor_destroy(contiguous_src);
    SNEPPX_free(resolved_shape, metadata_bytes);
    return result;
}

/**
 * @brief Perform Tensor Permute.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_permute(const SNEPPXTensor* src, const size_t* axes)
{
    if (!src)
        return NULL;
    size_t new_shape[16], new_strides[16];
    for (size_t i = 0; i < src->ndim; i++)
    {
        new_shape[i] = src->shape[axes[i]];
        new_strides[i] = src->strides[axes[i]];
    }
    return SNEPPX_tensor_as_strided(src, src->offset, new_shape, src->ndim, new_strides);
}

/**
 * @brief Perform Tensor Expand.
 *
 * @param src [in] Src value.
 * @param new_shape [in] New Shape value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_expand(const SNEPPXTensor* src, const size_t* new_shape, size_t new_ndim)
{
    if (!src || new_ndim < src->ndim)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_empty(new_shape, new_ndim, src->dtype);
    if (!result)
        return NULL;
    size_t* src_indices = (size_t*) aligned_alloc_wrapper(src->ndim * sizeof(size_t), 64);
    size_t* dst_indices = (size_t*) aligned_alloc_wrapper(new_ndim * sizeof(size_t), 64);
    if (!src_indices || !dst_indices)
    {
        SNEPPX_free(src_indices, src->ndim * sizeof(size_t));
        SNEPPX_free(dst_indices, new_ndim * sizeof(size_t));
        SNEPPX_tensor_destroy(result);
        return NULL;
    }
    memset(src_indices, 0, src->ndim * sizeof(size_t));
    memset(dst_indices, 0, new_ndim * sizeof(size_t));
    unsigned char* src_data = (unsigned char*) src->data;
    unsigned char* dst_data = (unsigned char*) result->data;
    size_t is = src->item_size;
    size_t offset_src = new_ndim - src->ndim;
    for (size_t flat = 0; flat < result->size; flat++)
    {
        size_t tmp = flat;
        for (size_t i = new_ndim; i > 0; i--)
        {
            dst_indices[i - 1] =
                (result->strides[i - 1] > 0) ? (tmp / result->strides[i - 1]) % result->shape[i - 1] : 0;
            if (result->strides[i - 1] > 0)
                tmp %= result->strides[i - 1];
        }
        for (size_t i = 0; i < src->ndim; i++)
        {
            size_t sdim = dst_indices[i + offset_src];
            src_indices[i] = (sdim >= src->shape[i]) ? 0 : sdim;
        }
        size_t soff = compute_offset(src, src_indices);
        memcpy(dst_data + flat * is, src_data + soff * is, is);
    }
    SNEPPX_free(src_indices, src->ndim * sizeof(size_t));
    SNEPPX_free(dst_indices, new_ndim * sizeof(size_t));
    return result;
}

/**
 * @brief Perform Tensor Squeeze.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_squeeze(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim || src->shape[dim] != 1)
        return SNEPPX_tensor_copy(src);
    size_t new_ndim = src->ndim - 1;
    size_t new_shape[16], new_strides[16];
    size_t j = 0;
    for (size_t i = 0; i < src->ndim; i++)
    {
        if (i != dim)
        {
            new_shape[j] = src->shape[i];
            new_strides[j] = src->strides[i];
            j++;
        }
    }
    return SNEPPX_tensor_as_strided(src, src->offset, new_shape, new_ndim, new_strides);
}

/**
 * @brief Perform Tensor Unsqueeze.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_unsqueeze(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim > src->ndim)
        return NULL;
    size_t new_ndim = src->ndim + 1;
    size_t new_shape[16], new_strides[16];
    size_t j = 0;
    for (size_t i = 0; i < new_ndim; i++)
    {
        if (i == dim)
        {
            new_shape[i] = 1;
            new_strides[i] = 0;
        }
        else
        {
            new_shape[i] = src->shape[j];
            new_strides[i] = src->strides[j];
            j++;
        }
    }
    return SNEPPX_tensor_as_strided(src, src->offset, new_shape, new_ndim, new_strides);
}

/**
 * @brief Perform Tensor Concat.
 *
 * @param tensors [in] Tensors value.
 * @param num_tensors [in] Num Tensors value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_concat(const SNEPPXTensor** tensors, size_t num_tensors, size_t dim)
{
    if (!tensors || num_tensors == 0)
        return NULL;
    const SNEPPXTensor* first = tensors[0];
    if (!first || dim >= first->ndim)
        return NULL;
    size_t total_dim = 0;
    for (size_t t = 0; t < num_tensors; t++)
    {
        if (!tensors[t] || tensors[t]->ndim != first->ndim)
            return NULL;
        for (size_t i = 0; i < first->ndim; i++)
        {
            if (i != dim && tensors[t]->shape[i] != first->shape[i])
                return NULL;
        }
        total_dim += tensors[t]->shape[dim];
    }
    size_t* new_shape = (size_t*) aligned_alloc_wrapper(first->ndim * sizeof(size_t), 64);
    if (!new_shape)
        return NULL;
    for (size_t i = 0; i < first->ndim; i++)
        new_shape[i] = first->shape[i];
    new_shape[dim] = total_dim;
    SNEPPXTensor* result = SNEPPX_tensor_empty(new_shape, first->ndim, first->dtype);
    SNEPPX_free(new_shape, first->ndim * sizeof(size_t));
    if (!result)
        return NULL;
    unsigned char* dst = (unsigned char*) result->data;
    size_t item_size = first->item_size;
    size_t offset = 0;
    size_t slice_size = first->size / first->shape[dim];
    for (size_t t = 0; t < num_tensors; t++)
    {
        size_t n = tensors[t]->shape[dim] * slice_size;
        memcpy(dst + offset * item_size, tensors[t]->data, n * item_size);
        offset += n;
    }
    return result;
}

/**
 * @brief Perform Tensor Split.
 *
 * @param src [in] Src value.
 * @param num_splits [in] Num Splits value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor** SNEPPX_tensor_split(const SNEPPXTensor* src, size_t num_splits, size_t dim)
{
    if (!src || num_splits == 0 || dim >= src->ndim || src->shape[dim] % num_splits != 0)
        return NULL;
    size_t split_size = src->shape[dim] / num_splits;
    SNEPPXTensor** results = (SNEPPXTensor**) aligned_alloc_wrapper(num_splits * sizeof(SNEPPXTensor*), 64);
    if (!results)
        return NULL;
    memset(results, 0, num_splits * sizeof(SNEPPXTensor*));
    for (size_t s = 0; s < num_splits; s++)
    {
        results[s] = SNEPPX_tensor_slice(src, dim, s * split_size, (s + 1) * split_size);
        if (!results[s])
        {
            for (size_t k = 0; k < s; k++)
                SNEPPX_tensor_destroy(results[k]);
            SNEPPX_free(results, num_splits * sizeof(SNEPPXTensor*));
            return NULL;
        }
    }
    return results;
}

/**
 * @brief Perform Tensor Tile.
 *
 * @param src [in] Src value.
 * @param reps [in] Reps value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_tile(const SNEPPXTensor* src, const size_t* reps, size_t reps_ndim)
{
    if (!src || !reps || reps_ndim > 16)
        return NULL;
    size_t out_ndim = (src->ndim > reps_ndim) ? src->ndim : reps_ndim;
    if (out_ndim > 16)
        return NULL;
    size_t out_shape[16];
    size_t offset = out_ndim - src->ndim;
    for (size_t i = 0; i < out_ndim; i++)
    {
        size_t s = (i < offset) ? 1 : src->shape[i - offset];
        size_t r = (i < reps_ndim) ? reps[i] : 1;
        out_shape[i] = s * r;
    }
    SNEPPXTensor* result = SNEPPX_tensor_empty(out_shape, out_ndim, src->dtype);
    if (!result)
        return NULL;
    unsigned char* src_data = (unsigned char*) src->data;
    unsigned char* dst_data = (unsigned char*) result->data;
    size_t is = src->item_size;
    size_t* indices = (size_t*) aligned_alloc_wrapper(out_ndim * sizeof(size_t), 64);
    if (!indices)
    {
        SNEPPX_tensor_destroy(result);
        return NULL;
    }
    for (size_t flat = 0; flat < result->size; flat++)
    {
        size_t tmp = flat;
        for (size_t i = out_ndim; i > 0; i--)
        {
            indices[i - 1] = (result->strides[i - 1] > 0) ? (tmp / result->strides[i - 1]) % result->shape[i - 1] : 0;
            if (result->strides[i - 1] > 0)
                tmp %= result->strides[i - 1];
        }
        size_t src_flat = 0;
        for (size_t i = 0; i < src->ndim; i++)
        {
            size_t si = indices[offset + i] % src->shape[i];
            src_flat += si * src->strides[i];
        }
        memcpy(dst_data + flat * is, src_data + src_flat * is, is);
    }
    SNEPPX_free(indices, out_ndim * sizeof(size_t));
    return result;
}

/**
 * @brief Perform Tensor Repeat.
 *
 * @param src [in] Src value.
 * @param repeats [in] Repeats value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_repeat(const SNEPPXTensor* src, size_t repeats, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    size_t* reps = (size_t*) aligned_alloc_wrapper(src->ndim * sizeof(size_t), 64);
    if (!reps)
        return NULL;
    for (size_t i = 0; i < src->ndim; i++)
        reps[i] = (i == dim) ? repeats : 1;
    SNEPPXTensor* result = SNEPPX_tensor_tile(src, reps, src->ndim);
    SNEPPX_free(reps, src->ndim * sizeof(size_t));
    return result;
}

/**
 * @brief Perform Tensor Gather.
 *
 * @param src [in] Src value.
 * @param dim [in] Dim value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_gather(const SNEPPXTensor* src, size_t dim, const SNEPPXTensor* indices)
{
    if (!src || !indices || dim >= src->ndim || indices->ndim != src->ndim)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_empty(indices->shape, indices->ndim, src->dtype);
    if (!result)
        return NULL;
    unsigned char* src_data = (unsigned char*) src->data;
    unsigned char* dst_data = (unsigned char*) result->data;
    size_t is = src->item_size;
    size_t* idx = (size_t*) aligned_alloc_wrapper(src->ndim * sizeof(size_t), 64);
    if (!idx)
    {
        SNEPPX_tensor_destroy(result);
        return NULL;
    }
    int32_t* idx_data = (int32_t*) indices->data;
    for (size_t flat = 0; flat < result->size; flat++)
    {
        size_t tmp = flat;
        for (size_t i = result->ndim; i > 0; i--)
        {
            idx[i - 1] = (result->strides[i - 1] > 0) ? (tmp / result->strides[i - 1]) % result->shape[i - 1] : 0;
            if (result->strides[i - 1] > 0)
                tmp %= result->strides[i - 1];
        }
        size_t gather_idx = idx_data[flat];
        if (gather_idx >= src->shape[dim])
            gather_idx = src->shape[dim] - 1;
        idx[dim] = gather_idx;
        size_t soff = compute_offset(src, idx);
        memcpy(dst_data + flat * is, src_data + soff * is, is);
    }
    SNEPPX_free(idx, src->ndim * sizeof(size_t));
    return result;
}

/**
 * @brief Perform Tensor Scatter.
 *
 * @param dest [out] Dest value.
 * @param dim [in] Dim value.
 * @param indices [in] Indices value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_scatter(SNEPPXTensor* dest, size_t dim, const SNEPPXTensor* indices,
                                    const SNEPPXTensor* src)
{
    if (!dest || !indices || !src || dim >= dest->ndim)
        return NULL;
    unsigned char* src_data = (unsigned char*) src->data;
    size_t is = dest->item_size;
    size_t* idx = (size_t*) aligned_alloc_wrapper(dest->ndim * sizeof(size_t), 64);
    if (!idx)
        return NULL;
    int32_t* idx_data = (int32_t*) indices->data;
    for (size_t flat = 0; flat < src->size; flat++)
    {
        size_t tmp = flat;
        for (size_t i = src->ndim; i > 0; i--)
        {
            idx[i - 1] = (src->strides[i - 1] > 0) ? (tmp / src->strides[i - 1]) % src->shape[i - 1] : 0;
            if (src->strides[i - 1] > 0)
                tmp %= src->strides[i - 1];
        }
        size_t scatter_idx = idx_data[flat];
        if (scatter_idx >= dest->shape[dim])
            scatter_idx = dest->shape[dim] - 1;
        idx[dim] = scatter_idx;
        size_t doff = compute_offset(dest, idx);
        memcpy(((unsigned char*) dest->data) + doff * is, src_data + flat * is, is);
    }
    SNEPPX_free(idx, dest->ndim * sizeof(size_t));
    return dest;
}

/**
 * @brief Perform Tensor Masked Select.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_masked_select(const SNEPPXTensor* src, const SNEPPXTensor* mask)
{
    if (!src || !mask || src->size != mask->size)
        return NULL;
    unsigned char* mask_data = (unsigned char*) mask->data;
    size_t count = 0;
    for (size_t i = 0; i < mask->size; i++)
    {
        if (mask_data[i])
            count++;
    }
    size_t shape[] = {count};
    SNEPPXTensor* result = SNEPPX_tensor_empty(shape, 1, src->dtype);
    if (!result)
        return NULL;
    unsigned char* src_data = (unsigned char*) src->data;
    unsigned char* dst_data = (unsigned char*) result->data;
    size_t is = src->item_size;
    size_t j = 0;
    for (size_t i = 0; i < src->size; i++)
    {
        if (mask_data[i])
        {
            memcpy(dst_data + j * is, src_data + i * is, is);
            j++;
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Masked Fill.
 *
 * @param src [out] Src value.
 * @param mask [in] Mask value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_masked_fill(SNEPPXTensor* src, const SNEPPXTensor* mask, const void* value)
{
    if (!src || !mask || !value || src->size != mask->size)
        return src;
    unsigned char* mask_data = (unsigned char*) mask->data;
    unsigned char* src_data = (unsigned char*) src->data;
    size_t is = src->item_size;
    for (size_t i = 0; i < src->size; i++)
    {
        if (mask_data[i])
        {
            memcpy(src_data + i * is, value, is);
        }
    }
    return src;
}

/**
 * @brief Perform Tensor Where.
 *
 * @param condition [in] Condition value.
 * @param x [in] X value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_where(const SNEPPXTensor* condition, const SNEPPXTensor* x, const SNEPPXTensor* y)
{
    if (!condition || !x || !y)
        return NULL;
    size_t n = x->size < y->size ? x->size : y->size;
    if (condition->size < n)
        n = condition->size;
    SNEPPXTensor* result = SNEPPX_tensor_copy(x);
    if (!result)
        return NULL;
    unsigned char* cond_data = (unsigned char*) condition->data;
    unsigned char* y_data = (unsigned char*) y->data;
    unsigned char* dst_data = (unsigned char*) result->data;
    size_t is = x->item_size;
    for (size_t i = 0; i < n; i++)
    {
        if (!cond_data[i])
        {
            memcpy(dst_data + i * is, y_data + i * is, is);
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Cast.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
static int tensor_dtype_is_supported_numeric(SNEPPXDtype dtype)
{
    switch (dtype)
    {
        case SNEPPX_FLOAT32:
        case SNEPPX_FLOAT64:
        case SNEPPX_INT32:
        case SNEPPX_INT64:
        case SNEPPX_INT16:
        case SNEPPX_INT8:
        case SNEPPX_UINT8:
        case SNEPPX_BOOL:
            return 1;
        default:
            return 0;
    }
}

static long double tensor_read_numeric(const SNEPPXTensor* tensor, size_t index)
{
    switch (tensor->dtype)
    {
        case SNEPPX_FLOAT32:
            return ((const float*) tensor->data)[index];
        case SNEPPX_FLOAT64:
            return ((const double*) tensor->data)[index];
        case SNEPPX_INT32:
            return ((const int32_t*) tensor->data)[index];
        case SNEPPX_INT64:
            return (long double) ((const int64_t*) tensor->data)[index];
        case SNEPPX_INT16:
            return ((const int16_t*) tensor->data)[index];
        case SNEPPX_INT8:
            return ((const int8_t*) tensor->data)[index];
        case SNEPPX_UINT8:
            return ((const uint8_t*) tensor->data)[index];
        case SNEPPX_BOOL:
            return ((const uint8_t*) tensor->data)[index] != 0;
        default:
            return 0.0L;
    }
}

static void tensor_write_numeric(SNEPPXTensor* tensor, size_t index, long double value)
{
    if (isnan(value))
        value = 0.0L;

    switch (tensor->dtype)
    {
        case SNEPPX_FLOAT32:
            ((float*) tensor->data)[index] = (float) value;
            break;
        case SNEPPX_FLOAT64:
            ((double*) tensor->data)[index] = (double) value;
            break;
        case SNEPPX_INT32:
            if (value >= (long double) INT32_MAX)
                ((int32_t*) tensor->data)[index] = INT32_MAX;
            else if (value <= (long double) INT32_MIN)
                ((int32_t*) tensor->data)[index] = INT32_MIN;
            else
                ((int32_t*) tensor->data)[index] = (int32_t) value;
            break;
        case SNEPPX_INT64:
            if (value >= (long double) INT64_MAX)
                ((int64_t*) tensor->data)[index] = INT64_MAX;
            else if (value <= (long double) INT64_MIN)
                ((int64_t*) tensor->data)[index] = INT64_MIN;
            else
                ((int64_t*) tensor->data)[index] = (int64_t) value;
            break;
        case SNEPPX_INT16:
            if (value >= (long double) INT16_MAX)
                ((int16_t*) tensor->data)[index] = INT16_MAX;
            else if (value <= (long double) INT16_MIN)
                ((int16_t*) tensor->data)[index] = INT16_MIN;
            else
                ((int16_t*) tensor->data)[index] = (int16_t) value;
            break;
        case SNEPPX_INT8:
            if (value >= (long double) INT8_MAX)
                ((int8_t*) tensor->data)[index] = INT8_MAX;
            else if (value <= (long double) INT8_MIN)
                ((int8_t*) tensor->data)[index] = INT8_MIN;
            else
                ((int8_t*) tensor->data)[index] = (int8_t) value;
            break;
        case SNEPPX_UINT8:
            if (value >= (long double) UINT8_MAX)
                ((uint8_t*) tensor->data)[index] = UINT8_MAX;
            else if (value <= 0.0L)
                ((uint8_t*) tensor->data)[index] = 0;
            else
                ((uint8_t*) tensor->data)[index] = (uint8_t) value;
            break;
        case SNEPPX_BOOL:
            ((uint8_t*) tensor->data)[index] = value != 0.0L;
            break;
        default:
            break;
    }
}

SNEPPXTensor* SNEPPX_tensor_cast(const SNEPPXTensor* src, SNEPPXDtype dtype)
{
    if (!src)
        return NULL;
    if (dtype == src->dtype)
        return SNEPPX_tensor_copy(src);
    if (SNEPPX_tensor_dtype_size(dtype) == 0 || !tensor_dtype_is_supported_numeric(src->dtype) ||
        !tensor_dtype_is_supported_numeric(dtype))
        return NULL;

    SNEPPXTensor* contiguous_src = SNEPPX_tensor_contiguous(src);
    if (!contiguous_src)
        return NULL;

    SNEPPXTensor* result = SNEPPX_tensor_empty(src->shape, src->ndim, dtype);
    if (!result)
    {
        SNEPPX_tensor_destroy(contiguous_src);
        return NULL;
    }

    for (size_t i = 0; i < src->size; ++i)
        tensor_write_numeric(result, i, tensor_read_numeric(contiguous_src, i));

    SNEPPX_tensor_destroy(contiguous_src);
    return result;
}

/**
 * @brief Perform Tensor To Device.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_to_device(const SNEPPXTensor* src, SNEPPXDevice device)
{
    (void) device;
    if (!src)
        return NULL;
    SNEPPXTensor* dst = SNEPPX_tensor_copy(src);
    if (!dst)
        return NULL;
    dst->device = device;
    return dst;
}

/**
 * @brief Perform Tensor To Layout.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_to_layout(const SNEPPXTensor* src, SNEPPXLayout layout)
{
    if (!src)
        return NULL;
    if (src->layout == layout)
        return SNEPPX_tensor_copy(src);
    SNEPPXTensor* dst = SNEPPX_tensor_copy(src);
    if (!dst)
        return NULL;
    if (layout == SNEPPX_LAYOUT_COL_MAJOR && src->ndim == 2)
    {
        size_t m = src->shape[0], n = src->shape[1];
        float* s = (float*) src->data;
        float* d = (float*) dst->data;
        for (size_t i = 0; i < m; i++)
            for (size_t j = 0; j < n; j++)
                d[j * m + i] = s[i * n + j];
        dst->strides[0] = 1;
        dst->strides[1] = m;
    }
    dst->layout = layout;
    return dst;
}

/**
 * @brief Save Tensor.
 *
 * @param src [in] Src value.
 *
 * @return 0 on success, -1 on error.
 */
int SNEPPX_tensor_save(const SNEPPXTensor* src, const char* path)
{
    if (!src || !path)
        return -1;
    FILE* f = fopen(path, "wb");
    if (!f)
        return -1;
    uint32_t magic = 0x41524958;
    uint32_t version = 1;
    fwrite(&magic, sizeof(magic), 1, f);
    fwrite(&version, sizeof(version), 1, f);
    uint64_t ndim = (uint64_t) src->ndim;
    fwrite(&ndim, sizeof(ndim), 1, f);
    for (size_t i = 0; i < src->ndim; i++)
    {
        uint64_t dim = (uint64_t) src->shape[i];
        fwrite(&dim, sizeof(dim), 1, f);
    }
    uint32_t dtype = (uint32_t) src->dtype;
    fwrite(&dtype, sizeof(dtype), 1, f);
    fwrite(src->data, src->size * src->item_size, 1, f);
    fclose(f);
    return 0;
}

/**
 * @brief Load Tensor.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_load(const char* path)
{
    if (!path)
        return NULL;
    FILE* f = fopen(path, "rb");
    if (!f)
        return NULL;
    uint32_t magic, version;
    if (fread(&magic, sizeof(magic), 1, f) != 1 || magic != 0x41524958)
    {
        fclose(f);
        return NULL;
    }
    if (fread(&version, sizeof(version), 1, f) != 1 || version != 1)
    {
        fclose(f);
        return NULL;
    }
    uint64_t ndim;
    if (fread(&ndim, sizeof(ndim), 1, f) != 1)
    {
        fclose(f);
        return NULL;
    }
    size_t shape[16];
    for (uint64_t i = 0; i < ndim; i++)
    {
        uint64_t dim;
        if (fread(&dim, sizeof(dim), 1, f) != 1)
        {
            fclose(f);
            return NULL;
        }
        shape[i] = (size_t) dim;
    }
    uint32_t dtype;
    if (fread(&dtype, sizeof(dtype), 1, f) != 1)
    {
        fclose(f);
        return NULL;
    }
    SNEPPXTensor* tensor = SNEPPX_tensor_create(shape, (size_t) ndim, (SNEPPXDtype) dtype);
    if (!tensor)
    {
        fclose(f);
        return NULL;
    }
    size_t bytes = tensor->size * tensor->item_size;
    if (fread(tensor->data, bytes, 1, f) != 1)
    {
        SNEPPX_tensor_destroy(tensor);
        fclose(f);
        return NULL;
    }
    fclose(f);
    return tensor;
}

/* Forward declaration of contiguity helper */
static const SNEPPXTensor* tensor_prep_contiguous(const SNEPPXTensor* src, SNEPPXTensor** out);

static SNEPPXTensor* compare_op(const SNEPPXTensor* a, const SNEPPXTensor* b, int (*cmp)(float, float))
{
    if (!a || !b)
        return NULL;
    SNEPPXTensor *ta = NULL, *tb = NULL;
    a = tensor_prep_contiguous(a, &ta);
    b = tensor_prep_contiguous(b, &tb);
    size_t n = a->size < b->size ? a->size : b->size;
    SNEPPXTensor* result = SNEPPX_tensor_empty(a->shape, a->ndim, SNEPPX_BOOL);
    if (!result)
    {
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return NULL;
    }
    float* ad = (float*) a->data;
    float* bd = (float*) b->data;
    uint8_t* rd = (uint8_t*) result->data;
    for (size_t i = 0; i < n; i++)
        rd[i] = cmp(ad[i], bd[i]) ? 1 : 0;
    if (ta)
        SNEPPX_tensor_destroy(ta);
    if (tb)
        SNEPPX_tensor_destroy(tb);
    return result;
}

static int cmp_eq(float a, float b)
{
    return fabsf(a - b) < 1e-6f;
}
static int cmp_ne(float a, float b)
{
    return fabsf(a - b) >= 1e-6f;
}
static int cmp_lt(float a, float b)
{
    return a < b;
}
static int cmp_le(float a, float b)
{
    return a <= b;
}
static int cmp_gt(float a, float b)
{
    return a > b;
}
static int cmp_ge(float a, float b)
{
    return a >= b;
}

/**
 * @brief Perform Tensor Eq.
 *
 * @param a [in] A value.
 * @param a [in] A value.
 * @param b [in] B value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_eq(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    return compare_op(a, b, cmp_eq);
}
/**
 * @brief Perform Tensor Ne.
 *
 * @param a [in] A value.
 * @param a [in] A value.
 * @param b [in] B value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_ne(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    return compare_op(a, b, cmp_ne);
}
/**
 * @brief Perform Tensor Lt.
 *
 * @param a [in] A value.
 * @param a [in] A value.
 * @param b [in] B value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_lt(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    return compare_op(a, b, cmp_lt);
}
/**
 * @brief Perform Tensor Le.
 *
 * @param a [in] A value.
 * @param a [in] A value.
 * @param b [in] B value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_le(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    return compare_op(a, b, cmp_le);
}
/**
 * @brief Perform Tensor Gt.
 *
 * @param a [in] A value.
 * @param a [in] A value.
 * @param b [in] B value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_gt(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    return compare_op(a, b, cmp_gt);
}
/**
 * @brief Perform Tensor Ge.
 *
 * @param a [in] A value.
 * @param a [in] A value.
 * @param b [in] B value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_ge(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    return compare_op(a, b, cmp_ge);
}

/* Helper: binary op with contiguity support.
 * Dtype-following: f32/f64 inputs compute and stay in their dtype; any
 * other (or mixed) dtype combination returns NULL instead of misreading
 * the storage as f32 (which produced garbage). */
#define BINARY_OP_F32(name, body_f32, body_f64)                                                                        \
    SNEPPXTensor* SNEPPX_tensor_##name(const SNEPPXTensor* a, const SNEPPXTensor* b)                                   \
    {                                                                                                                  \
        if (!a || !b)                                                                                                  \
            return NULL;                                                                                               \
        SNEPPXTensor *ta = NULL, *tb = NULL;                                                                           \
        a = tensor_prep_contiguous(a, &ta);                                                                            \
        b = tensor_prep_contiguous(b, &tb);                                                                            \
        size_t sz = a->size < b->size ? a->size : b->size;                                                             \
        if (a->dtype != b->dtype || (a->dtype != SNEPPX_FLOAT32 && a->dtype != SNEPPX_FLOAT64))                        \
        {                                                                                                              \
            if (ta)                                                                                                    \
                SNEPPX_tensor_destroy(ta);                                                                             \
            if (tb)                                                                                                    \
                SNEPPX_tensor_destroy(tb);                                                                             \
            return NULL;                                                                                               \
        }                                                                                                              \
        SNEPPXTensor* result = SNEPPX_tensor_create(a->shape, a->ndim, a->dtype);                                      \
        if (!result)                                                                                                   \
        {                                                                                                              \
            if (ta)                                                                                                    \
                SNEPPX_tensor_destroy(ta);                                                                             \
            if (tb)                                                                                                    \
                SNEPPX_tensor_destroy(tb);                                                                             \
            return NULL;                                                                                               \
        }                                                                                                              \
        if (a->dtype == SNEPPX_FLOAT64)                                                                                \
        {                                                                                                              \
            double* rd = (double*) result->data;                                                                       \
            double* ad = (double*) a->data;                                                                            \
            double* bd = (double*) b->data;                                                                            \
            for (size_t i = 0; i < sz; i++)                                                                            \
            {                                                                                                          \
                body_f64;                                                                                              \
            }                                                                                                          \
        }                                                                                                              \
        else                                                                                                           \
        {                                                                                                              \
            float* rd = (float*) result->data;                                                                         \
            float* ad = (float*) a->data;                                                                              \
            float* bd = (float*) b->data;                                                                              \
            for (size_t i = 0; i < sz; i++)                                                                            \
            {                                                                                                          \
                body_f32;                                                                                              \
            }                                                                                                          \
        }                                                                                                              \
        if (ta)                                                                                                        \
            SNEPPX_tensor_destroy(ta);                                                                                 \
        if (tb)                                                                                                        \
            SNEPPX_tensor_destroy(tb);                                                                                 \
        return result;                                                                                                 \
    }

/* add has broadcasting support */
/**
 * @brief Add Tensor.
 *
 * @param a [in] A value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_add(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    if (!a || !b)
        return NULL;
    SNEPPXTensor *ta = NULL, *tb = NULL;
    a = tensor_prep_contiguous(a, &ta);
    b = tensor_prep_contiguous(b, &tb);
    size_t sz = a->size < b->size ? a->size : b->size;
    if (a->dtype != b->dtype || (a->dtype != SNEPPX_FLOAT32 && a->dtype != SNEPPX_FLOAT64))
    {
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return NULL;
    }
    SNEPPXTensor* result = SNEPPX_tensor_create(a->shape, a->ndim, a->dtype);
    if (!result)
    {
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return NULL;
    }
    if (a->dtype == SNEPPX_FLOAT64)
    {
        const double* ad = (const double*) a->data;
        const double* bd = (const double*) b->data;
        double* rd = (double*) result->data;
        if (a->size == b->size)
        {
            for (size_t i = 0; i < sz; i++)
                rd[i] = ad[i] + bd[i];
        }
        else
        {
            size_t last = a->shape[a->ndim - 1];
            for (size_t i = 0; i < a->size; i++)
                rd[i] = ad[i] + bd[i % last];
        }
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return result;
    }
    float* rd = (float*) result->data;
    float* ad = (float*) a->data;
    float* bd = (float*) b->data;
    if (a->size == b->size)
    {
        for (size_t i = 0; i < sz; i++)
            rd[i] = ad[i] + bd[i];
    }
    else
    {
        size_t last = a->shape[a->ndim - 1];
        for (size_t i = 0; i < a->size; i++)
            rd[i] = ad[i] + bd[i % last];
    }
    if (ta)
        SNEPPX_tensor_destroy(ta);
    if (tb)
        SNEPPX_tensor_destroy(tb);
    return result;
}
BINARY_OP_F32(sub, rd[i] = ad[i] - bd[i], rd[i] = ad[i] - bd[i])
BINARY_OP_F32(mul, rd[i] = ad[i] * bd[i], rd[i] = ad[i] * bd[i])
BINARY_OP_F32(div, rd[i] = ad[i] / (bd[i] + 1e-10f), rd[i] = ad[i] / (bd[i] + 1e-10))
BINARY_OP_F32(minimum, rd[i] = ad[i] < bd[i] ? ad[i] : bd[i], rd[i] = ad[i] < bd[i] ? ad[i] : bd[i])
BINARY_OP_F32(maximum, rd[i] = ad[i] > bd[i] ? ad[i] : bd[i], rd[i] = ad[i] > bd[i] ? ad[i] : bd[i])
BINARY_OP_F32(pow, rd[i] = powf(ad[i], bd[i]), rd[i] = pow(ad[i], bd[i]))

/* ===== Contiguity helper =====
 * If src is non-contiguous, creates a contiguous copy and returns it via *out.
 * The caller must destroy *out after use (if non-NULL).
 * Returns a pointer usable for flat-indexed access (either src or the copy).
 */
static const SNEPPXTensor* tensor_prep_contiguous(const SNEPPXTensor* src, SNEPPXTensor** out)
{
    *out = NULL;
    if (!src || SNEPPX_tensor_is_contiguous(src))
        return src;
    *out = SNEPPX_tensor_contiguous(src);
    return *out ? *out : src;
}

static SNEPPXTensor* unary_op(const SNEPPXTensor* src, float (*opf32)(float), double (*opf64)(double))
{
    if (!src)
        return NULL;
    SNEPPXTensor* tmp = NULL;
    src = tensor_prep_contiguous(src, &tmp);
    /* dtype-following: f64 inputs stay f64 (was f32 hardcode -> misread garbage) */
    SNEPPXDtype dt = (src->dtype == SNEPPX_FLOAT64) ? SNEPPX_FLOAT64 : SNEPPX_FLOAT32;
    SNEPPXTensor* result = SNEPPX_tensor_create(src->shape, src->ndim, dt);
    if (!result)
    {
        if (tmp)
            SNEPPX_tensor_destroy(tmp);
        return NULL;
    }
    if (dt == SNEPPX_FLOAT64)
    {
        const double* sd = (const double*) src->data;
        double* rd = (double*) result->data;
        for (size_t i = 0; i < src->size; i++)
            rd[i] = opf64(sd[i]);
    }
    else
    {
        float* sd = (float*) src->data;
        float* rd = (float*) result->data;
        for (size_t i = 0; i < src->size; i++)
            rd[i] = opf32(sd[i]);
    }
    if (tmp)
        SNEPPX_tensor_destroy(tmp);
    return result;
}

static float negate_f32(float x)
{
    return -x;
}
static float sign_f32(float x)
{
    return (x > 0) ? 1.0f : (x < 0) ? -1.0f : 0.0f;
}
static double negate_f64(double x)
{
    return -x;
}
static double sign_f64(double x)
{
    return (x > 0) ? 1.0 : (x < 0) ? -1.0 : 0.0;
}

/**
 * @brief Perform Tensor Neg.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_neg(const SNEPPXTensor* src)
{
    return unary_op(src, negate_f32, negate_f64);
}
/**
 * @brief Perform Tensor Abs.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_abs(const SNEPPXTensor* src)
{
    return unary_op(src, fabsf, fabs);
}
/**
 * @brief Sign Tensor.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_sign(const SNEPPXTensor* src)
{
    return unary_op(src, sign_f32, sign_f64);
}
/**
 * @brief Perform Tensor Floor.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_floor(const SNEPPXTensor* src)
{
    return unary_op(src, floorf, floor);
}
/**
 * @brief Perform Tensor Ceil.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_ceil(const SNEPPXTensor* src)
{
    return unary_op(src, ceilf, ceil);
}
/**
 * @brief Perform Tensor Round.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_round(const SNEPPXTensor* src)
{
    return unary_op(src, roundf, round);
}
/**
 * @brief Perform Tensor Trunc.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_trunc(const SNEPPXTensor* src)
{
    return unary_op(src, truncf, trunc);
}
/**
 * @brief Perform Tensor Exp.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_exp(const SNEPPXTensor* src)
{
    return unary_op(src, expf, exp);
}
/**
 * @brief Perform Tensor Log.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_log(const SNEPPXTensor* src)
{
    return unary_op(src, logf, log);
}
/**
 * @brief Perform Tensor Sqrt.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_sqrt(const SNEPPXTensor* src)
{
    return unary_op(src, sqrtf, sqrt);
}
/**
 * @brief Perform Tensor Sin.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_sin(const SNEPPXTensor* src)
{
    return unary_op(src, sinf, sin);
}
/**
 * @brief Perform Tensor Cos.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_cos(const SNEPPXTensor* src)
{
    return unary_op(src, cosf, cos);
}
/**
 * @brief Perform Tensor Tan.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_tan(const SNEPPXTensor* src)
{
    return unary_op(src, tanf, tan);
}
/**
 * @brief Perform Tensor Asin.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_asin(const SNEPPXTensor* src)
{
    return unary_op(src, asinf, asin);
}
/**
 * @brief Perform Tensor Acos.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_acos(const SNEPPXTensor* src)
{
    return unary_op(src, acosf, acos);
}
/**
 * @brief Perform Tensor Atan.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_atan(const SNEPPXTensor* src)
{
    return unary_op(src, atanf, atan);
}
/**
 * @brief Perform Tensor Sinh.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_sinh(const SNEPPXTensor* src)
{
    return unary_op(src, sinhf, sinh);
}
/**
 * @brief Perform Tensor Cosh.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_cosh(const SNEPPXTensor* src)
{
    return unary_op(src, coshf, cosh);
}
/**
 * @brief Perform Tensor Tanh.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_tanh(const SNEPPXTensor* src)
{
    return unary_op(src, tanhf, tanh);
}

/**
 * @brief Perform Tensor Sum.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_sum(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    SNEPPXTensor* tmp = NULL;
    src = tensor_prep_contiguous(src, &tmp);
    size_t out_ndim = src->ndim;
    size_t out_shape[16];
    for (size_t i = 0; i < src->ndim; i++)
        out_shape[i] = (i == dim) ? 1 : src->shape[i];
    /* dtype-following: f64 reductions stay f64 (f32 hardcoded downcast) */
    SNEPPXDtype dt = (src->dtype == SNEPPX_FLOAT64) ? SNEPPX_FLOAT64 : SNEPPX_FLOAT32;
    SNEPPXTensor* result = SNEPPX_tensor_zeros(out_shape, out_ndim, dt);
    if (!result)
    {
        if (tmp)
            SNEPPX_tensor_destroy(tmp);
        return NULL;
    }
    size_t inner = 1, outer = 1, reduce = src->shape[dim];
    for (size_t i = 0; i < dim; i++)
        outer *= src->shape[i];
    for (size_t i = dim + 1; i < src->ndim; i++)
        inner *= src->shape[i];
    if (dt == SNEPPX_FLOAT64)
    {
        const double* sd = (const double*) src->data;
        double* rd = (double*) result->data;
        for (size_t o = 0; o < outer; o++)
            for (size_t r = 0; r < reduce; r++)
                for (size_t i = 0; i < inner; i++)
                    rd[o * inner + i] += sd[o * reduce * inner + r * inner + i];
    }
    else
    {
        float* sd = (float*) src->data;
        float* rd = (float*) result->data;
        for (size_t o = 0; o < outer; o++)
        {
            for (size_t r = 0; r < reduce; r++)
            {
                for (size_t i = 0; i < inner; i++)
                {
                    rd[o * inner + i] += sd[o * reduce * inner + r * inner + i];
                }
            }
        }
    }
    if (tmp)
        SNEPPX_tensor_destroy(tmp);
    return result;
}

/**
 * @brief Perform Tensor Mean.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_mean(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    SNEPPXTensor* sum = SNEPPX_tensor_sum(src, dim);
    if (!sum)
        return NULL;
    if (sum->dtype == SNEPPX_FLOAT64)
    {
        double* rd64 = (double*) sum->data;
        double inv_n64 = 1.0 / (double) src->shape[dim];
        for (size_t i = 0; i < sum->size; i++)
            rd64[i] *= inv_n64;
        return sum;
    }
    float* rd = (float*) sum->data;
    float inv_n = 1.0f / (float) src->shape[dim];
    for (size_t i = 0; i < sum->size; i++)
        rd[i] *= inv_n;
    return sum;
}

/**
 * @brief Perform Tensor Var.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_var(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    SNEPPXTensor* tmp = NULL;
    src = tensor_prep_contiguous(src, &tmp);
    SNEPPXTensor* mean = SNEPPX_tensor_mean(src, dim);
    if (!mean)
    {
        if (tmp)
            SNEPPX_tensor_destroy(tmp);
        return NULL;
    }
    size_t inner = 1, outer = 1, reduce = src->shape[dim];
    for (size_t i = 0; i < dim; i++)
        outer *= src->shape[i];
    for (size_t i = dim + 1; i < src->ndim; i++)
        inner *= src->shape[i];
    /* dtype-following: f64 inputs stay f64 */
    SNEPPXDtype dt = (src->dtype == SNEPPX_FLOAT64) ? SNEPPX_FLOAT64 : SNEPPX_FLOAT32;
    SNEPPXTensor* result = SNEPPX_tensor_zeros(mean->shape, mean->ndim, dt);
    if (!result)
    {
        SNEPPX_tensor_destroy(mean);
        if (tmp)
            SNEPPX_tensor_destroy(tmp);
        return NULL;
    }
    if (dt == SNEPPX_FLOAT64)
    {
        const double* sd = (const double*) src->data;
        const double* md = (const double*) mean->data;
        double* rd = (double*) result->data;
        for (size_t o = 0; o < outer; o++)
        {
            for (size_t r = 0; r < reduce; r++)
            {
                for (size_t i = 0; i < inner; i++)
                {
                    double d = sd[o * reduce * inner + r * inner + i] - md[o * inner + i];
                    rd[o * inner + i] += d * d;
                }
            }
        }
    }
    else
    {
        float* sd = (float*) src->data;
        float* md = (float*) mean->data;
        float* rd = (float*) result->data;
        for (size_t o = 0; o < outer; o++)
        {
            for (size_t r = 0; r < reduce; r++)
            {
                for (size_t i = 0; i < inner; i++)
                {
                    float d = sd[o * reduce * inner + r * inner + i] - md[o * inner + i];
                    rd[o * inner + i] += d * d;
                }
            }
        }
    }
    if (dt == SNEPPX_FLOAT64)
    {
        double inv_n = 1.0 / (double) reduce;
        double* rd = (double*) result->data;
        for (size_t i = 0; i < result->size; i++)
            rd[i] *= inv_n;
    }
    else
    {
        float inv_n = 1.0f / (float) reduce;
        float* rd = (float*) result->data;
        for (size_t i = 0; i < result->size; i++)
            rd[i] *= inv_n;
    }
    SNEPPX_tensor_destroy(mean);
    if (tmp)
        SNEPPX_tensor_destroy(tmp);
    return result;
}

/**
 * @brief Perform Tensor Std.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_std(const SNEPPXTensor* src, size_t dim)
{
    SNEPPXTensor* v = SNEPPX_tensor_var(src, dim);
    if (!v)
        return NULL;
    if (v->dtype == SNEPPX_FLOAT64)
    {
        double* d = (double*) v->data;
        for (size_t i = 0; i < v->size; i++)
            d[i] = sqrt(d[i]);
    }
    else
    {
        float* d = (float*) v->data;
        for (size_t i = 0; i < v->size; i++)
            d[i] = sqrtf(d[i]);
    }
    return v;
}

/**
 * @brief Perform Tensor Min.
 *
 * @return The result value, or 0 on error.
 */
float SNEPPX_tensor_min(const SNEPPXTensor* src)
{
    if (!src || src->size == 0)
        return 0.0f;
    SNEPPXTensor* tmp = NULL;
    src = tensor_prep_contiguous(src, &tmp);
    float* d = (float*) src->data;
    float val = d[0];
    for (size_t i = 1; i < src->size; i++)
        if (d[i] < val)
            val = d[i];
    if (tmp)
        SNEPPX_tensor_destroy(tmp);
    return val;
}

/**
 * @brief Perform Tensor Max.
 *
 * @return The result value, or 0 on error.
 */
float SNEPPX_tensor_max(const SNEPPXTensor* src)
{
    if (!src || src->size == 0)
        return 0.0f;
    SNEPPXTensor* tmp = NULL;
    src = tensor_prep_contiguous(src, &tmp);
    float* d = (float*) src->data;
    float val = d[0];
    for (size_t i = 1; i < src->size; i++)
        if (d[i] > val)
            val = d[i];
    if (tmp)
        SNEPPX_tensor_destroy(tmp);
    return val;
}

/**
 * @brief Perform Tensor Argmin.
 *
 * @return The computed size/count, or 0 on error.
 */
size_t SNEPPX_tensor_argmin(const SNEPPXTensor* src)
{
    if (!src || src->size == 0)
        return 0;
    SNEPPXTensor* tmp = NULL;
    src = tensor_prep_contiguous(src, &tmp);
    float* d = (float*) src->data;
    size_t idx = 0;
    for (size_t i = 1; i < src->size; i++)
        if (d[i] < d[idx])
            idx = i;
    if (tmp)
        SNEPPX_tensor_destroy(tmp);
    return idx;
}

/**
 * @brief Perform Tensor Argmax.
 *
 * @return The computed size/count, or 0 on error.
 */
size_t SNEPPX_tensor_argmax(const SNEPPXTensor* src)
{
    if (!src || src->size == 0)
        return 0;
    SNEPPXTensor* tmp = NULL;
    src = tensor_prep_contiguous(src, &tmp);
    float* d = (float*) src->data;
    size_t idx = 0;
    for (size_t i = 1; i < src->size; i++)
        if (d[i] > d[idx])
            idx = i;
    if (tmp)
        SNEPPX_tensor_destroy(tmp);
    return idx;
}

/**
 * @brief Perform Tensor Cumsum.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_cumsum(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    size_t inner = 1, outer = 1;
    for (size_t i = 0; i < dim; i++)
        outer *= src->shape[i];
    for (size_t i = dim + 1; i < src->ndim; i++)
        inner *= src->shape[i];
    size_t reduce = src->shape[dim];
    float* rd = (float*) result->data;
    for (size_t o = 0; o < outer; o++)
    {
        for (size_t i = 0; i < inner; i++)
        {
            for (size_t r = 1; r < reduce; r++)
            {
                rd[o * reduce * inner + r * inner + i] += rd[o * reduce * inner + (r - 1) * inner + i];
            }
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Cumprod.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_cumprod(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    size_t inner = 1, outer = 1;
    for (size_t i = 0; i < dim; i++)
        outer *= src->shape[i];
    for (size_t i = dim + 1; i < src->ndim; i++)
        inner *= src->shape[i];
    size_t reduce = src->shape[dim];
    float* rd = (float*) result->data;
    for (size_t o = 0; o < outer; o++)
    {
        for (size_t i = 0; i < inner; i++)
        {
            for (size_t r = 1; r < reduce; r++)
            {
                rd[o * reduce * inner + r * inner + i] *= rd[o * reduce * inner + (r - 1) * inner + i];
            }
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Dot.
 *
 * @param a [in] A value.
 *
 * @return The result value, or 0 on error.
 */
float SNEPPX_tensor_dot(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    if (!a || !b || a->size != b->size)
        return 0.0f;
    if (a->dtype != b->dtype)
        return 0.0f;
    if (a->dtype == SNEPPX_FLOAT64)
    {
        /* float64 inputs: accumulate in double (the float return caps the
         * final precision, but the accumulation must not misread the
         * f64 storage as f32 — that produced garbage). */
        const double* ad = (const double*) a->data;
        const double* bd = (const double*) b->data;
        double sum = 0.0;
        for (size_t i = 0; i < a->size; i++)
            sum += ad[i] * bd[i];
        return (float) sum;
    }
    float* ad = (float*) a->data;
    float* bd = (float*) b->data;
    float sum = 0.0f;
    for (size_t i = 0; i < a->size; i++)
        sum += ad[i] * bd[i];
    return sum;
}

/**
 * @brief Perform Tensor Matmul.
 *
 * @param a [in] A value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_matmul(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    if (!a || !b || a->ndim < 1 || a->ndim > 8 || b->ndim < 1 || b->ndim > 8)
        return NULL;
    SNEPPXTensor *ta = NULL, *tb = NULL;
    a = tensor_prep_contiguous(a, &ta);
    b = tensor_prep_contiguous(b, &tb);

    int a1 = (a->ndim == 1), b1 = (b->ndim == 1);
    if (a1 && b1)
    {
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return NULL;
    }
    size_t a_m = a1 ? 1 : a->shape[a->ndim - 2];
    size_t a_k = a1 ? a->shape[0] : a->shape[a->ndim - 1];
    size_t b_k = b1 ? b->shape[0] : b->shape[b->ndim - 2];
    size_t b_n = b1 ? 1 : b->shape[b->ndim - 1];
    if (a_k != b_k)
    {
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return NULL;
    }

    size_t a_lead_ndim = a1 ? 0 : a->ndim - 2;
    size_t b_lead_ndim = b1 ? 0 : b->ndim - 2;
    size_t a_lead[8], b_lead[8];
    for (size_t i = 0; i < a_lead_ndim; i++)
        a_lead[i] = a->shape[i];
    for (size_t i = 0; i < b_lead_ndim; i++)
        b_lead[i] = b->shape[i];
    size_t out_lead_ndim = a_lead_ndim > b_lead_ndim ? a_lead_ndim : b_lead_ndim;
    size_t out_lead[8];
    for (size_t i = 0; i < out_lead_ndim; i++)
    {
        long ai = (long) i - (long) (out_lead_ndim - a_lead_ndim);
        long bi = (long) i - (long) (out_lead_ndim - b_lead_ndim);
        size_t av = ai >= 0 ? a_lead[ai] : 1;
        size_t bv = bi >= 0 ? b_lead[bi] : 1;
        if (av != bv && av != 1 && bv != 1)
        {
            if (ta)
                SNEPPX_tensor_destroy(ta);
            if (tb)
                SNEPPX_tensor_destroy(tb);
            return NULL;
        }
        out_lead[i] = av > bv ? av : bv;
    }
    size_t out_ndim = out_lead_ndim + (a1 ? 0 : 1) + (b1 ? 0 : 1);
    size_t out_shape[8];
    for (size_t i = 0; i < out_lead_ndim; i++)
        out_shape[i] = out_lead[i];
    if (!a1)
        out_shape[out_lead_ndim] = a_m;
    if (!b1)
        out_shape[out_lead_ndim + (a1 ? 0 : 1)] = b_n;
    SNEPPXDtype mm_dtype = (a->dtype == b->dtype) ? a->dtype : SNEPPX_FLOAT32;
    if (mm_dtype != SNEPPX_FLOAT32 && mm_dtype != SNEPPX_FLOAT64)
    {
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return NULL;
    }
    SNEPPXTensor* result = SNEPPX_tensor_zeros(out_shape, out_ndim, mm_dtype);
    if (!result)
    {
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return NULL;
    }

    size_t batches = 1;
    for (size_t i = 0; i < out_lead_ndim; i++)
        batches *= out_lead[i];
    if (batches == 0)
        batches = 1;

    if (mm_dtype == SNEPPX_FLOAT64)
    {
        /* float64 path — element offsets are in double counts */
        const double* a64 = (const double*) a->data;
        const double* b64 = (const double*) b->data;
        double* r64 = (double*) result->data;
        for (size_t batch2 = 0; batch2 < batches; batch2++)
        {
            size_t rem64 = batch2, coords64[8];
            for (long i = (long) out_lead_ndim - 1; i >= 0; i--)
            {
                coords64[i] = rem64 % out_lead[i];
                rem64 /= out_lead[i];
            }
            long aoff64 = 0, boff64 = 0;
            for (size_t i = 0; i < out_lead_ndim; i++)
            {
                long ai = (long) i - (long) (out_lead_ndim - a_lead_ndim);
                long bi = (long) i - (long) (out_lead_ndim - b_lead_ndim);
                size_t ac = ai >= 0 ? (a_lead[ai] == 1 ? 0 : coords64[i]) : 0;
                size_t bc = bi >= 0 ? (b_lead[bi] == 1 ? 0 : coords64[i]) : 0;
                if (ai >= 0)
                {
                    size_t pre = 1;
                    for (long k = 0; k < ai; k++)
                        pre *= a_lead[k];
                    aoff64 += (long) (ac * pre);
                }
                if (bi >= 0)
                {
                    size_t pre = 1;
                    for (long k = 0; k < bi; k++)
                        pre *= b_lead[k];
                    boff64 += (long) (bc * pre);
                }
            }
            size_t Ab = (size_t) aoff64 * (a1 ? a_k : a_m * a_k);
            size_t Bb = (size_t) boff64 * (b1 ? b_k : b_k * b_n);
            size_t Cb = batch2 * (a1 ? 0 : a_m) * (b1 ? 0 : b_n);
            if (a1 && b1)
            {
                double s = 0.0f;
                for (size_t l = 0; l < a_k; l++)
                    s += a64[Ab + l] * b64[Bb + l];
                r64[batch2] = s;
            }
            else if (a1)
            {
                for (size_t j = 0; j < b_n; j++)
                {
                    double s = 0.0f;
                    for (size_t l = 0; l < a_k; l++)
                        s += a64[Ab + l] * b64[Bb + l * b_n + j];
                    r64[Cb + j] = s;
                }
            }
            else if (b1)
            {
                for (size_t i = 0; i < a_m; i++)
                {
                    double s = 0.0f;
                    for (size_t l = 0; l < a_k; l++)
                        s += a64[Ab + i * a_k + l] * b64[Bb + l];
                    r64[Cb + i] = s;
                }
            }
            else
            {
                for (size_t i = 0; i < a_m; i++)
                    for (size_t j = 0; j < b_n; j++)
                    {
                        double s = 0.0f;
                        for (size_t l = 0; l < a_k; l++)
                            s += a64[Ab + i * a_k + l] * b64[Bb + l * b_n + j];
                        r64[Cb + i * b_n + j] = s;
                    }
            }
        }
        if (ta)
            SNEPPX_tensor_destroy(ta);
        if (tb)
            SNEPPX_tensor_destroy(tb);
        return result;
    }

    float* ad = (float*) a->data;
    float* bd = (float*) b->data;
    float* rd = (float*) result->data;

    for (size_t batch = 0; batch < batches; batch++)
    {
        /* decompose batch into out_lead coords */
        size_t rem = batch, coords[8];
        for (long i = (long) out_lead_ndim - 1; i >= 0; i--)
        {
            coords[i] = rem % out_lead[i];
            rem /= out_lead[i];
        }
        long aoff = 0, boff = 0;
        for (size_t i = 0; i < out_lead_ndim; i++)
        {
            long ai = (long) i - (long) (out_lead_ndim - a_lead_ndim);
            long bi = (long) i - (long) (out_lead_ndim - b_lead_ndim);
            size_t ac = ai >= 0 ? (a_lead[ai] == 1 ? 0 : coords[i]) : 0;
            size_t bc = bi >= 0 ? (b_lead[bi] == 1 ? 0 : coords[i]) : 0;
            if (ai >= 0)
            {
                size_t pre = 1;
                for (long k = 0; k < ai; k++)
                    pre *= a_lead[k];
                aoff += (long) (ac * pre);
            }
            if (bi >= 0)
            {
                size_t pre = 1;
                for (long k = 0; k < bi; k++)
                    pre *= b_lead[k];
                boff += (long) (bc * pre);
            }
        }
        size_t Abase = (size_t) aoff * (a1 ? a_k : a_m * a_k);
        size_t Bbase = (size_t) boff * (b1 ? b_k : b_k * b_n);
        size_t Cbase = batch * (a1 ? 0 : a_m) * (b1 ? 0 : b_n) + 0;
        if (a1 && b1)
        {
            float s = 0.0f;
            for (size_t l = 0; l < a_k; l++)
                s += ad[Abase + l] * bd[Bbase + l];
            rd[batch] = s;
        }
        else if (a1)
        {
            for (size_t j = 0; j < b_n; j++)
            {
                float s = 0.0f;
                for (size_t l = 0; l < a_k; l++)
                    s += ad[Abase + l] * bd[Bbase + l * b_n + j];
                rd[Cbase + j] = s;
            }
        }
        else if (b1)
        {
            for (size_t i = 0; i < a_m; i++)
            {
                float s = 0.0f;
                for (size_t l = 0; l < a_k; l++)
                    s += ad[Abase + i * a_k + l] * bd[Bbase + l];
                rd[Cbase + i] = s;
            }
        }
        else
        {
            for (size_t i = 0; i < a_m; i++)
                for (size_t j = 0; j < b_n; j++)
                {
                    float s = 0.0f;
                    for (size_t l = 0; l < a_k; l++)
                        s += ad[Abase + i * a_k + l] * bd[Bbase + l * b_n + j];
                    rd[Cbase + i * b_n + j] = s;
                }
        }
    }
    if (ta)
        SNEPPX_tensor_destroy(ta);
    if (tb)
        SNEPPX_tensor_destroy(tb);
    return result;
}

/**
 * @brief Perform Tensor Transpose.
 *
 * @param src [in] Src value.
 * @param dim1 [in] Dim1 value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_transpose(const SNEPPXTensor* src, size_t dim1, size_t dim2)
{
    if (!src || dim1 >= src->ndim || dim2 >= src->ndim)
        return NULL;
    size_t* axes = (size_t*) aligned_alloc_wrapper(src->ndim * sizeof(size_t), 64);
    if (!axes)
        return NULL;
    for (size_t i = 0; i < src->ndim; i++)
        axes[i] = i;
    axes[dim1] = dim2;
    axes[dim2] = dim1;
    SNEPPXTensor* result = SNEPPX_tensor_permute(src, axes);
    SNEPPX_free(axes, src->ndim * sizeof(size_t));
    return result;
}

/**
 * @brief Perform Tensor Inverse.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_inverse(const SNEPPXTensor* src)
{
    if (!src || src->ndim != 2 || src->shape[0] != src->shape[1])
        return NULL;
    size_t n = src->shape[0];
    SNEPPXTensor* result = SNEPPX_tensor_create(src->shape, 2, SNEPPX_FLOAT32);
    if (!result)
        return NULL;
    float* a = (float*) aligned_alloc_wrapper(n * n * 2 * sizeof(float), 64);
    if (!a)
    {
        SNEPPX_tensor_destroy(result);
        return NULL;
    }
    float* s = (float*) src->data;
    for (size_t i = 0; i < n; i++)
    {
        for (size_t j = 0; j < n; j++)
            a[i * 2 * n + j] = s[i * n + j];
        for (size_t j = 0; j < n; j++)
            a[i * 2 * n + n + j] = (i == j) ? 1.0f : 0.0f;
    }
    for (size_t i = 0; i < n; i++)
    {
        size_t pivot = i;
        for (size_t r = i + 1; r < n; r++)
            if (fabsf(a[r * 2 * n + i]) > fabsf(a[pivot * 2 * n + i]))
                pivot = r;
        if (pivot != i)
            for (size_t j = 0; j < 2 * n; j++)
            {
                float t = a[i * 2 * n + j];
                a[i * 2 * n + j] = a[pivot * 2 * n + j];
                a[pivot * 2 * n + j] = t;
            }
        float piv = a[i * 2 * n + i];
        if (fabsf(piv) < 1e-10f)
        {
            SNEPPX_free(a, n * n * 2 * sizeof(float));
            SNEPPX_tensor_destroy(result);
            return NULL;
        }
        for (size_t j = 0; j < 2 * n; j++)
            a[i * 2 * n + j] /= piv;
        for (size_t k = 0; k < n; k++)
        {
            if (k == i)
                continue;
            float factor = a[k * 2 * n + i];
            for (size_t j = 0; j < 2 * n; j++)
                a[k * 2 * n + j] -= factor * a[i * 2 * n + j];
        }
    }
    float* rd = (float*) result->data;
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < n; j++)
            rd[i * n + j] = a[i * 2 * n + n + j];
    SNEPPX_free(a, n * n * 2 * sizeof(float));
    return result;
}

/**
 * @brief Perform Tensor Det.
 *
 * @return The result value, or 0 on error.
 */
float SNEPPX_tensor_det(const SNEPPXTensor* src)
{
    if (!src || src->ndim != 2 || src->shape[0] != src->shape[1])
        return 0.0f;
    size_t n = src->shape[0];
    float* m = (float*) aligned_alloc_wrapper(n * n * sizeof(float), 64);
    if (!m)
        return 0.0f;
    float* s = (float*) src->data;
    for (size_t i = 0; i < n * n; i++)
        m[i] = s[i];
    float det = 1.0f;
    for (size_t i = 0; i < n; i++)
    {
        size_t pivot = i;
        for (size_t j = i + 1; j < n; j++)
            if (fabsf(m[j * n + i]) > fabsf(m[pivot * n + i]))
                pivot = j;
        if (pivot != i)
        {
            for (size_t j = 0; j < n; j++)
            {
                float t = m[i * n + j];
                m[i * n + j] = m[pivot * n + j];
                m[pivot * n + j] = t;
            }
            det = -det;
        }
        if (fabsf(m[i * n + i]) < 1e-10f)
        {
            SNEPPX_free(m, n * n * sizeof(float));
            return 0.0f;
        }
        det *= m[i * n + i];
        for (size_t j = i + 1; j < n; j++)
        {
            float f = m[j * n + i] / m[i * n + i];
            for (size_t k = i + 1; k < n; k++)
                m[j * n + k] -= f * m[i * n + k];
        }
    }
    SNEPPX_free(m, n * n * sizeof(float));
    return det;
}

/**
 * @brief Perform Tensor Conv1d.
 *
 * @param input [in] Input value.
 * @param kernel [in] Kernel value.
 * @param stride [in] Stride value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_conv1d(const SNEPPXTensor* input, const SNEPPXTensor* kernel, size_t stride, size_t padding)
{
    if (!tensor_has_valid_contiguous_shape(input, 3, 16) || !tensor_has_valid_contiguous_shape(kernel, 2, 3) ||
        stride == 0 || (kernel->ndim != 2 && kernel->ndim != 3))
        return NULL;
    if (input->dtype != kernel->dtype || (input->dtype != SNEPPX_FLOAT32 && input->dtype != SNEPPX_FLOAT64))
        return NULL;
    const size_t expected_item_size = input->dtype == SNEPPX_FLOAT32 ? sizeof(float) : sizeof(double);
    if (input->item_size != expected_item_size || kernel->item_size != expected_item_size)
        return NULL;
    size_t L = input->shape[input->ndim - 1];
    size_t K = kernel->shape[kernel->ndim - 1];
    if (padding > (SIZE_MAX - L) / 2)
        return NULL;
    const size_t padded_length = L + 2 * padding;
    if (padded_length > (size_t) INT_MAX || padded_length < K)
        return NULL;
    const size_t out_len = (padded_length - K) / stride + 1;
    size_t in_channels = input->shape[input->ndim - 2];
    /* torch conv1d weight layout is (C_out, C_in, K): the output-channel
     * count lives at shape[ndim-3] (or is absent for a (C_in, K) kernel). */
    size_t kernel_channels = kernel->ndim >= 3 ? kernel->shape[kernel->ndim - 3] : 1;
    size_t kernel_in_channels = kernel->shape[kernel->ndim - 2];
    if (kernel_in_channels != in_channels)
        return NULL;
    if (input->dtype != kernel->dtype || (input->dtype != SNEPPX_FLOAT32 && input->dtype != SNEPPX_FLOAT64))
        return NULL;
    /* dtype-following: f64 inputs stay f64 */
    SNEPPXDtype dt = input->dtype;
    size_t out_ndim = input->ndim;
    size_t out_shape[16];
    for (size_t i = 0; i < out_ndim - 1; i++)
        /* channel axis (ndim-2) must report the KERNEL's out-channel count,
         * not the input's (torch conv1d: (N, C_out, L_out)). */
        out_shape[i] = (i == out_ndim - 2) ? kernel_channels : input->shape[i];
    out_shape[out_ndim - 1] = out_len;
    SNEPPXTensor* result = SNEPPX_tensor_zeros(out_shape, out_ndim, dt);
    if (!result)
        return NULL;
    size_t batch = input->size / (in_channels * L);
    if (dt == SNEPPX_FLOAT64)
    {
        const double* id = (const double*) input->data;
        const double* kd = (const double*) kernel->data;
        double* rd = (double*) result->data;
        for (size_t b = 0; b < batch; b++)
        {
            for (size_t c_in = 0; c_in < in_channels; c_in++)
            {
                for (size_t c_out = 0; c_out < kernel_channels; c_out++)
                {
                    for (size_t pos = 0; pos < out_len; pos++)
                    {
                        double sum = 0.0;
                        for (size_t k = 0; k < K; k++)
                        {
                            int inp_pos = (int) (pos * stride + k) - (int) padding;
                            if (inp_pos >= 0 && inp_pos < (int) L)
                                sum += id[b * in_channels * L + c_in * L + (size_t) inp_pos] *
                                       kd[c_out * in_channels * K + c_in * K + k];
                        }
                        rd[b * kernel_channels * out_len + c_out * out_len + pos] += sum;
                    }
                }
            }
        }
    }
    else
    {
        float* id = (float*) input->data;
        float* kd = (float*) kernel->data;
        float* rd = (float*) result->data;
        for (size_t b = 0; b < batch; b++)
        {
            for (size_t c_in = 0; c_in < in_channels; c_in++)
            {
                for (size_t c_out = 0; c_out < kernel_channels; c_out++)
                {
                    for (size_t pos = 0; pos < out_len; pos++)
                    {
                        float sum = 0.0f;
                        for (size_t k = 0; k < K; k++)
                        {
                            int inp_pos = (int) (pos * stride + k) - (int) padding;
                            if (inp_pos >= 0 && inp_pos < (int) L)
                                sum += id[b * in_channels * L + c_in * L + (size_t) inp_pos] *
                                       kd[c_out * in_channels * K + c_in * K + k];
                        }
                        rd[b * kernel_channels * out_len + c_out * out_len + pos] += sum;
                    }
                }
            }
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Conv2d.
 *
 * @param input [in] Input value.
 * @param kernel [in] Kernel value.
 * @param stride_h [in] Stride H value.
 * @param stride_w [in] Stride W value.
 * @param pad_h [in] Pad H value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_conv2d(const SNEPPXTensor* input, const SNEPPXTensor* kernel, size_t stride_h,
                                   size_t stride_w, size_t pad_h, size_t pad_w)
{
    if (!tensor_has_valid_contiguous_shape(input, 4, 16) || !tensor_has_valid_contiguous_shape(kernel, 3, 4) ||
        stride_h == 0 || stride_w == 0 || (kernel->ndim != 3 && kernel->ndim != 4))
        return NULL;
    if (input->dtype != kernel->dtype || (input->dtype != SNEPPX_FLOAT32 && input->dtype != SNEPPX_FLOAT64))
        return NULL;
    const size_t expected_item_size = input->dtype == SNEPPX_FLOAT32 ? sizeof(float) : sizeof(double);
    if (input->item_size != expected_item_size || kernel->item_size != expected_item_size)
        return NULL;
    size_t H = input->shape[input->ndim - 2], W = input->shape[input->ndim - 1];
    size_t KH = kernel->shape[kernel->ndim - 2], KW = kernel->shape[kernel->ndim - 1];
    if (pad_h > (SIZE_MAX - H) / 2 || pad_w > (SIZE_MAX - W) / 2)
        return NULL;
    const size_t padded_h = H + 2 * pad_h;
    const size_t padded_w = W + 2 * pad_w;
    if (padded_h > (size_t) INT_MAX || padded_w > (size_t) INT_MAX || padded_h < KH || padded_w < KW)
        return NULL;
    const size_t out_h = (padded_h - KH) / stride_h + 1;
    const size_t out_w = (padded_w - KW) / stride_w + 1;
    size_t in_channels = input->shape[input->ndim - 3];
    /* torch conv2d weight layout is (C_out, C_in, KH, KW): the output-
     * channel count lives at shape[ndim-4] (absent for a (C_in, KH, KW)
     * kernel, i.e. single output channel). */
    size_t out_channels = kernel->ndim >= 4 ? kernel->shape[kernel->ndim - 4] : 1;
    size_t kernel_in_channels = kernel->shape[kernel->ndim - 3];
    if (kernel_in_channels != in_channels)
        return NULL;
    if (input->dtype != kernel->dtype || (input->dtype != SNEPPX_FLOAT32 && input->dtype != SNEPPX_FLOAT64))
        return NULL;
    /* dtype-following: f64 inputs stay f64 */
    SNEPPXDtype dt = input->dtype;
    size_t out_ndim = input->ndim;
    size_t out_shape[16];
    for (size_t i = 0; i < out_ndim - 2; i++)
        /* channel axis (ndim-3) must report the KERNEL's out-channel count,
         * not the input's (torch conv2d: (N, C_out, H_out, W_out)). */
        out_shape[i] = (i == out_ndim - 3) ? out_channels : input->shape[i];
    out_shape[out_ndim - 2] = out_h;
    out_shape[out_ndim - 1] = out_w;
    SNEPPXTensor* result = SNEPPX_tensor_zeros(out_shape, out_ndim, dt);
    if (!result)
        return NULL;
    size_t batch = input->size / (in_channels * H * W);
    if (dt == SNEPPX_FLOAT64)
    {
        const double* id = (const double*) input->data;
        const double* kd = (const double*) kernel->data;
        double* rd = (double*) result->data;
        for (size_t b = 0; b < batch; b++)
        {
            for (size_t co = 0; co < out_channels; co++)
            {
                for (size_t ci = 0; ci < in_channels; ci++)
                {
                    for (size_t oh = 0; oh < out_h; oh++)
                    {
                        for (size_t ow = 0; ow < out_w; ow++)
                        {
                            double sum = 0.0;
                            for (size_t kh = 0; kh < KH; kh++)
                            {
                                int ih = (int) (oh * stride_h + kh) - (int) pad_h;
                                for (size_t kw = 0; kw < KW; kw++)
                                {
                                    int iw = (int) (ow * stride_w + kw) - (int) pad_w;
                                    if (ih >= 0 && ih < (int) H && iw >= 0 && iw < (int) W)
                                        sum +=
                                            id[b * in_channels * H * W + ci * H * W + (size_t) ih * W + (size_t) iw] *
                                            kd[co * in_channels * KH * KW + ci * KH * KW + kh * KW + kw];
                                }
                            }
                            rd[b * out_channels * out_h * out_w + co * out_h * out_w + oh * out_w + ow] += sum;
                        }
                    }
                }
            }
        }
    }
    else
    {
        float* id = (float*) input->data;
        float* kd = (float*) kernel->data;
        float* rd = (float*) result->data;
        for (size_t b = 0; b < batch; b++)
        {
            for (size_t co = 0; co < out_channels; co++)
            {
                for (size_t ci = 0; ci < in_channels; ci++)
                {
                    for (size_t oh = 0; oh < out_h; oh++)
                    {
                        for (size_t ow = 0; ow < out_w; ow++)
                        {
                            float sum = 0.0f;
                            for (size_t kh = 0; kh < KH; kh++)
                            {
                                int ih = (int) (oh * stride_h + kh) - (int) pad_h;
                                for (size_t kw = 0; kw < KW; kw++)
                                {
                                    int iw = (int) (ow * stride_w + kw) - (int) pad_w;
                                    if (ih >= 0 && ih < (int) H && iw >= 0 && iw < (int) W)
                                        sum +=
                                            id[b * in_channels * H * W + ci * H * W + (size_t) ih * W + (size_t) iw] *
                                            kd[co * in_channels * KH * KW + ci * KH * KW + kh * KW + kw];
                                }
                            }
                            rd[b * out_channels * out_h * out_w + co * out_h * out_w + oh * out_w + ow] += sum;
                        }
                    }
                }
            }
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Pool1d.
 *
 * @param src [in] Src value.
 * @param kernel_size [in] Kernel Size value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_pool1d(const SNEPPXTensor* src, size_t kernel_size, size_t stride)
{
    if (!tensor_has_valid_contiguous_shape(src, 3, 16) || kernel_size == 0 || stride == 0 ||
        src->dtype != SNEPPX_FLOAT32 || src->item_size != sizeof(float))
        return NULL;
    size_t L = src->shape[src->ndim - 1];
    if (kernel_size > L)
        return NULL;
    size_t out_len = (L - kernel_size) / stride + 1;
    if (out_len == 0)
        return NULL;
    size_t out_ndim = src->ndim;
    size_t out_shape[16];
    for (size_t i = 0; i < out_ndim - 1; i++)
        out_shape[i] = src->shape[i];
    out_shape[out_ndim - 1] = out_len;
    SNEPPXTensor* result = SNEPPX_tensor_zeros(out_shape, out_ndim, SNEPPX_FLOAT32);
    if (!result)
        return NULL;
    float* sd = (float*) src->data;
    float* rd = (float*) result->data;
    size_t channels = src->shape[src->ndim - 2];
    size_t batch = src->size / (channels * L);
    for (size_t b = 0; b < batch; b++)
    {
        for (size_t c = 0; c < channels; c++)
        {
            for (size_t pos = 0; pos < out_len; pos++)
            {
                float max_val = -FLT_MAX;
                for (size_t k = 0; k < kernel_size; k++)
                    if (sd[b * channels * L + c * L + pos * stride + k] > max_val)
                        max_val = sd[b * channels * L + c * L + pos * stride + k];
                rd[b * channels * out_len + c * out_len + pos] = max_val;
            }
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Pool2d.
 *
 * @param src [in] Src value.
 * @param kernel_h [in] Kernel H value.
 * @param kernel_w [in] Kernel W value.
 * @param stride_h [in] Stride H value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_pool2d(const SNEPPXTensor* src, size_t kernel_h, size_t kernel_w, size_t stride_h,
                                   size_t stride_w)
{
    if (!tensor_has_valid_contiguous_shape(src, 4, 16) || kernel_h == 0 || kernel_w == 0 || stride_h == 0 ||
        stride_w == 0 || src->dtype != SNEPPX_FLOAT32 || src->item_size != sizeof(float))
        return NULL;
    size_t H = src->shape[src->ndim - 2], W = src->shape[src->ndim - 1];
    if (kernel_h > H || kernel_w > W)
        return NULL;
    size_t out_h = (H - kernel_h) / stride_h + 1;
    size_t out_w = (W - kernel_w) / stride_w + 1;
    if (out_h == 0 || out_w == 0)
        return NULL;
    size_t out_ndim = src->ndim;
    size_t out_shape[16];
    for (size_t i = 0; i < out_ndim - 2; i++)
        out_shape[i] = src->shape[i];
    out_shape[out_ndim - 2] = out_h;
    out_shape[out_ndim - 1] = out_w;
    SNEPPXTensor* result = SNEPPX_tensor_zeros(out_shape, out_ndim, SNEPPX_FLOAT32);
    if (!result)
        return NULL;
    float* sd = (float*) src->data;
    float* rd = (float*) result->data;
    size_t channels = src->shape[src->ndim - 3];
    size_t batch = src->size / (channels * H * W);
    for (size_t b = 0; b < batch; b++)
    {
        for (size_t c = 0; c < channels; c++)
        {
            for (size_t oh = 0; oh < out_h; oh++)
            {
                for (size_t ow = 0; ow < out_w; ow++)
                {
                    float max_val = -FLT_MAX;
                    for (size_t kh = 0; kh < kernel_h; kh++)
                        for (size_t kw = 0; kw < kernel_w; kw++)
                            if (sd[b * channels * H * W + c * H * W + (oh * stride_h + kh) * W + (ow * stride_w + kw)] >
                                max_val)
                                max_val = sd[b * channels * H * W + c * H * W + (oh * stride_h + kh) * W +
                                             (ow * stride_w + kw)];
                    rd[b * channels * out_h * out_w + c * out_h * out_w + oh * out_w + ow] = max_val;
                }
            }
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Softmax.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_softmax(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    size_t inner = 1, outer = 1, reduce = src->shape[dim];
    for (size_t i = 0; i < dim; i++)
        outer *= src->shape[i];
    for (size_t i = dim + 1; i < src->ndim; i++)
        inner *= src->shape[i];
    float* rd = (float*) result->data;
    for (size_t o = 0; o < outer; o++)
    {
        for (size_t i = 0; i < inner; i++)
        {
            float max_val = rd[o * reduce * inner + i];
            for (size_t r = 1; r < reduce; r++)
            {
                float v = rd[o * reduce * inner + r * inner + i];
                if (v > max_val)
                    max_val = v;
            }
            float sum = 0.0f;
            for (size_t r = 0; r < reduce; r++)
            {
                float ex = expf(rd[o * reduce * inner + r * inner + i] - max_val);
                rd[o * reduce * inner + r * inner + i] = ex;
                sum += ex;
            }
            float inv_sum = 1.0f / (sum + 1e-10f);
            for (size_t r = 0; r < reduce; r++)
            {
                rd[o * reduce * inner + r * inner + i] *= inv_sum;
            }
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Log Softmax.
 *
 * @param src [in] Src value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_log_softmax(const SNEPPXTensor* src, size_t dim)
{
    if (!src || dim >= src->ndim)
        return NULL;
    SNEPPXTensor* sm = SNEPPX_tensor_softmax(src, dim);
    if (!sm)
        return NULL;
    float* d = (float*) sm->data;
    for (size_t i = 0; i < sm->size; i++)
        d[i] = logf(d[i] + 1e-10f);
    return sm;
}

/**
 * @brief Perform Tensor Relu.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_relu(const SNEPPXTensor* src)
{
    if (!src)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    for (size_t i = 0; i < result->size; i++)
        if (rd[i] < 0)
            rd[i] = 0.0f;
    return result;
}

/**
 * @brief Perform Tensor Fake Quant (symmetric affine).
 *
 * @param src [in] Src value.
 * @param scale [in] Scale value (> 0).
 * @param bits [in] Bit width (2..16).
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_fake_quant(const SNEPPXTensor* src, float scale, int bits)
{
    if (!src || !src->data || scale <= 0.0f || bits < 2 || bits > 16)
        return NULL;
    int qmax = (1 << (bits - 1)) - 1;
    int qmin = -(1 << (bits - 1));
    float inv_scale = 1.0f / scale;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    for (size_t i = 0; i < result->size; i++)
    {
        float qf = floorf(rd[i] * inv_scale + 0.5f);
        if (qf < (float) qmin)
            qf = (float) qmin;
        if (qf > (float) qmax)
            qf = (float) qmax;
        rd[i] = qf * scale;
    }
    return result;
}

/**
 * @brief Perform Tensor Gelu.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_gelu(const SNEPPXTensor* src)
{
    if (!src)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    for (size_t i = 0; i < result->size; i++)
    {
        float x = rd[i];
        rd[i] = 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
    }
    return result;
}

/**
 * @brief Perform Tensor Silu.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_silu(const SNEPPXTensor* src)
{
    if (!src)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    for (size_t i = 0; i < result->size; i++)
    {
        float x = rd[i];
        rd[i] = x / (1.0f + expf(-x));
    }
    return result;
}

/**
 * @brief Perform Tensor Sigmoid.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_sigmoid(const SNEPPXTensor* src)
{
    if (!src)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    for (size_t i = 0; i < result->size; i++)
    {
        rd[i] = 1.0f / (1.0f + expf(-rd[i]));
    }
    return result;
}

/**
 * @brief Perform Tensor Dropout.
 *
 * @param src [in] Src value.
 * @param rate [in] Rate value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_dropout(const SNEPPXTensor* src, float rate, unsigned int seed)
{
    (void) seed;
    if (!src)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    unsigned long s = (seed) ? (unsigned long) seed : 123456789;
    float scale = 1.0f / (1.0f - rate);
    for (size_t i = 0; i < result->size; i++)
    {
        s = s * 1103515245UL + 12345UL;
        float r = (float) ((s >> 16) & 0x7FFF) / 32767.0f;
        if (r < rate)
            rd[i] = 0.0f;
        else
            rd[i] *= scale;
    }
    return result;
}

static int tensor_nn_is_valid_float32(const SNEPPXTensor* tensor)
{
    return tensor && tensor->dtype == SNEPPX_FLOAT32 && tensor->item_size == sizeof(float) && tensor->data &&
           tensor->ndim > 0 && tensor->shape && tensor->strides && tensor->size > 0;
}
static int tensor_nn_same_shape(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    if (!a || !b || a->ndim != b->ndim || !a->shape || !b->shape)
        return 0;
    for (size_t i = 0; i < a->ndim; ++i)
        if (a->shape[i] != b->shape[i])
            return 0;
    return 1;
}

static int tensor_nn_same_numel(const SNEPPXTensor* a, const SNEPPXTensor* b)
{
    return a && b && a->size == b->size;
}
static int tensor_nn_valid_affine(const SNEPPXTensor* parameter, size_t width)
{
    return !parameter ||
           (tensor_nn_is_valid_float32(parameter) && parameter->ndim == 1 && parameter->shape[0] == width);
}

static int tensor_nn_valid_layer_affine(const SNEPPXTensor* parameter, const SNEPPXTensor* src, size_t width)
{
    return !parameter ||
           (tensor_nn_is_valid_float32(parameter) &&
            ((parameter->ndim == 1 && parameter->shape[0] == width) || tensor_nn_same_shape(parameter, src)));
}
static int tensor_nn_valid_epsilon(float eps)
{
    return isfinite(eps) && eps > 0.0f;
}

/**
 * @brief Perform Tensor Layer Norm.
 *
 * @param src [in] Src value.
 * @param gamma [in] Gamma value.
 * @param beta [in] Beta value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_layer_norm(const SNEPPXTensor* src, const SNEPPXTensor* gamma, const SNEPPXTensor* beta,
                                       float eps)
{
    if (!tensor_nn_is_valid_float32(src) || !tensor_nn_valid_epsilon(eps))
        return NULL;
    const size_t width = src->shape[src->ndim - 1];
    if (width == 0 || !tensor_nn_valid_layer_affine(gamma, src, width) ||
        !tensor_nn_valid_layer_affine(beta, src, width))
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    const size_t rows = src->size / width;
    float* rd = (float*) result->data;
    const float* gd = gamma ? (const float*) gamma->data : NULL;
    const float* bd = beta ? (const float*) beta->data : NULL;
    for (size_t i = 0; i < rows; ++i)
    {
        double sum = 0.0, sum2 = 0.0;
        for (size_t j = 0; j < width; ++j)
        {
            const double value = rd[i * width + j];
            sum += value;
            sum2 += value * value;
        }
        const double mean = sum / (double) width;
        const double variance = fmax(0.0, sum2 / (double) width - mean * mean);
        const double inv_std = 1.0 / sqrt(variance + (double) eps);
        for (size_t j = 0; j < width; ++j)
        {
            double value = ((double) rd[i * width + j] - mean) * inv_std;
            const size_t gamma_index = gamma && gamma->size == src->size ? i * width + j : j;
            const size_t beta_index = beta && beta->size == src->size ? i * width + j : j;
            if (gd)
                value *= gd[gamma_index];
            if (bd)
                value += bd[beta_index];
            rd[i * width + j] = (float) value;
        }
    }
    return result;
}

/**
 * @brief Perform Tensor Batch Norm.
 *
 * @param src [in] Src value.
 * @param gamma [in] Gamma value.
 * @param beta [in] Beta value.
 * @param running_mean [in] Running Mean value.
 * @param running_var [in] Running Var value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_batch_norm(const SNEPPXTensor* src, const SNEPPXTensor* gamma, const SNEPPXTensor* beta,
                                       const SNEPPXTensor* running_mean, const SNEPPXTensor* running_var, float eps)
{
    if (!tensor_nn_is_valid_float32(src) || src->ndim < 2 || !tensor_nn_valid_epsilon(eps))
        return NULL;
    const size_t channels = src->shape[1];
    if (channels == 0 || !tensor_nn_valid_affine(gamma, channels) || !tensor_nn_valid_affine(beta, channels) ||
        !tensor_nn_valid_affine(running_mean, channels) || !tensor_nn_valid_affine(running_var, channels))
        return NULL;
    size_t spatial = 1;
    for (size_t dim = 2; dim < src->ndim; ++dim)
    {
        if (src->shape[dim] == 0 || spatial > SIZE_MAX / src->shape[dim])
            return NULL;
        spatial *= src->shape[dim];
    }
    const size_t batch = src->shape[0];
    if (batch == 0 || channels == 0 || spatial == 0 || channels > SIZE_MAX / spatial ||
        batch > SIZE_MAX / (channels * spatial) || batch * channels * spatial != src->size)
        return NULL;
    const float* rm = running_mean ? (const float*) running_mean->data : NULL;
    const float* rv = running_var ? (const float*) running_var->data : NULL;
    for (size_t ch = 0; rv && ch < channels; ++ch)
        if (!isfinite(rv[ch]) || rv[ch] < 0.0f || (rm && !isfinite(rm[ch])))
            return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    const float* gd = gamma ? (const float*) gamma->data : NULL;
    const float* bd = beta ? (const float*) beta->data : NULL;
    for (size_t b = 0; b < batch; ++b)
        for (size_t ch = 0; ch < channels; ++ch)
        {
            const float mean = rm ? rm[ch] : 0.0f;
            const float variance = rv ? rv[ch] : 1.0f;
            const float inv_std = 1.0f / sqrtf(variance + eps);
            for (size_t p = 0; p < spatial; ++p)
            {
                const size_t index = (b * channels + ch) * spatial + p;
                float value = (rd[index] - mean) * inv_std;
                if (gd)
                    value *= gd[ch];
                if (bd)
                    value += bd[ch];
                rd[index] = value;
            }
        }
    return result;
}

/**
 * @brief Perform Tensor Group Norm.
 *
 * @param src [in] Src value.
 * @param gamma [in] Gamma value.
 * @param beta [in] Beta value.
 * @param num_groups [in] Num Groups value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_group_norm(const SNEPPXTensor* src, const SNEPPXTensor* gamma, const SNEPPXTensor* beta,
                                       size_t num_groups, float eps)
{
    if (!tensor_nn_is_valid_float32(src) || src->ndim < 2 || num_groups == 0 || !tensor_nn_valid_epsilon(eps))
        return NULL;
    const size_t batch = src->shape[0], channels = src->shape[1];
    if (batch == 0 || channels == 0 || channels % num_groups != 0 || !tensor_nn_valid_affine(gamma, channels) ||
        !tensor_nn_valid_affine(beta, channels))
        return NULL;
    size_t spatial = 1;
    for (size_t dim = 2; dim < src->ndim; ++dim)
    {
        if (src->shape[dim] == 0 || spatial > SIZE_MAX / src->shape[dim])
            return NULL;
        spatial *= src->shape[dim];
    }
    if (spatial == 0 || channels > SIZE_MAX / spatial || batch > SIZE_MAX / (channels * spatial) ||
        batch * channels * spatial != src->size)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    float* rd = (float*) result->data;
    const float* gd = gamma ? (const float*) gamma->data : NULL;
    const float* bd = beta ? (const float*) beta->data : NULL;
    const size_t channels_per_group = channels / num_groups;
    const size_t elements_per_group = channels_per_group * spatial;
    for (size_t b = 0; b < batch; ++b)
        for (size_t group = 0; group < num_groups; ++group)
        {
            const size_t first_channel = group * channels_per_group;
            double sum = 0.0, sum2 = 0.0;
            for (size_t ch = first_channel; ch < first_channel + channels_per_group; ++ch)
                for (size_t p = 0; p < spatial; ++p)
                {
                    const double value = rd[(b * channels + ch) * spatial + p];
                    sum += value;
                    sum2 += value * value;
                }
            const double mean = sum / (double) elements_per_group;
            const double variance = fmax(0.0, sum2 / (double) elements_per_group - mean * mean);
            const double inv_std = 1.0 / sqrt(variance + (double) eps);
            for (size_t ch = first_channel; ch < first_channel + channels_per_group; ++ch)
                for (size_t p = 0; p < spatial; ++p)
                {
                    const size_t index = (b * channels + ch) * spatial + p;
                    double value = ((double) rd[index] - mean) * inv_std;
                    if (gd)
                        value *= gd[ch];
                    if (bd)
                        value += bd[ch];
                    rd[index] = (float) value;
                }
        }
    return result;
}

/**
 * @brief Perform Tensor Instance Norm.
 *
 * @param src [in] Src value.
 * @param gamma [in] Gamma value.
 * @param beta [in] Beta value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_instance_norm(const SNEPPXTensor* src, const SNEPPXTensor* gamma, const SNEPPXTensor* beta,
                                          float eps)
{
    if (!src)
        return NULL;
    SNEPPXTensor* result = SNEPPX_tensor_copy(src);
    if (!result)
        return NULL;
    size_t n = src->shape[0], c = src->shape[1];
    size_t hw = src->size / (n * c);
    float* rd = (float*) result->data;
    float* gd = gamma ? (float*) gamma->data : NULL;
    float* bd = beta ? (float*) beta->data : NULL;
    for (size_t b = 0; b < n; b++)
    {
        for (size_t ch = 0; ch < c; ch++)
        {
            float sum = 0.0f, sum2 = 0.0f;
            for (size_t p = 0; p < hw; p++)
            {
                float v = rd[b * c * hw + ch * hw + p];
                sum += v;
                sum2 += v * v;
            }
            float mean = sum / (float) hw;
            float var = sum2 / (float) hw - mean * mean;
            float inv_std = 1.0f / sqrtf(var + eps);
            for (size_t p = 0; p < hw; p++)
            {
                size_t idx = b * c * hw + ch * hw + p;
                float x = (rd[idx] - mean) * inv_std;
                if (gd)
                    x *= gd[ch];
                if (bd)
                    x += bd[ch];
                rd[idx] = x;
            }
        }
    }
    return result;
}

static size_t read_index(const SNEPPXTensor* t, size_t i)
{
    switch (t->dtype)
    {
        case SNEPPX_INT32:
            return (size_t) ((int32_t*) t->data)[i];
        case SNEPPX_INT64:
            return (size_t) ((int64_t*) t->data)[i];
        case SNEPPX_FLOAT32:
            return (size_t) ((float*) t->data)[i];
        default:
            return ((size_t*) t->data)[i];
    }
}

/**
 * @brief Perform Tensor Embedding.
 *
 * @param weight [in] Weight value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_embedding(const SNEPPXTensor* weight, const SNEPPXTensor* indices)
{
    if (!weight || !indices || weight->ndim != 2)
        return NULL;
    size_t num_embeddings = weight->shape[0];
    size_t embedding_dim = weight->shape[1];
    size_t n = indices->size;
    size_t out_shape[] = {n, embedding_dim};
    SNEPPXTensor* result = SNEPPX_tensor_empty(out_shape, 2, weight->dtype);
    if (!result)
        return NULL;
    unsigned char* wd = (unsigned char*) weight->data;
    unsigned char* rd = (unsigned char*) result->data;
    size_t is = weight->item_size;
    for (size_t i = 0; i < n; i++)
    {
        size_t emb_idx = read_index(indices, i);
        if (emb_idx >= num_embeddings)
            emb_idx = 0;
        memcpy(rd + i * embedding_dim * is, wd + emb_idx * embedding_dim * is, embedding_dim * is);
    }
    return result;
}

/**
 * @brief Perform Tensor Cross Entropy.
 *
 * @param pred [in] Pred value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_cross_entropy(const SNEPPXTensor* pred, const SNEPPXTensor* target)
{
    if (!tensor_nn_is_valid_float32(pred) || !target || !target->data || !target->shape || !target->strides ||
        pred->ndim < 2 || pred->size == 0 || target->size == 0)
        return NULL;

    const size_t classes = pred->shape[pred->ndim - 1];
    if (classes == 0 || pred->size % classes != 0)
        return NULL;
    const size_t samples = pred->size / classes;
    if (samples == 0)
        return NULL;

    const int index_target = target->ndim + 1 == pred->ndim && target->size == samples;
    const int one_hot_target = target->ndim == pred->ndim && target->size == pred->size;
    if (!index_target && !one_hot_target)
        return NULL;
    if (index_target)
    {
        if (target->dtype != SNEPPX_FLOAT32 && target->dtype != SNEPPX_INT32 && target->dtype != SNEPPX_INT64)
            return NULL;
        for (size_t i = 0; i < target->ndim; ++i)
            if (target->shape[i] != pred->shape[i])
                return NULL;
    }
    else
    {
        if (target->dtype != SNEPPX_FLOAT32)
            return NULL;
        for (size_t i = 0; i < pred->ndim; ++i)
            if (target->shape[i] != pred->shape[i])
                return NULL;
    }

    SNEPPXTensor* p = SNEPPX_tensor_contiguous(pred);
    SNEPPXTensor* t = SNEPPX_tensor_contiguous(target);
    if (!p || !t)
    {
        SNEPPX_tensor_destroy(p);
        SNEPPX_tensor_destroy(t);
        return NULL;
    }

    const float* pd = (const float*) p->data;
    double loss = 0.0;
    for (size_t i = 0; i < samples; ++i)
    {
        double max_logit = -INFINITY;
        for (size_t j = 0; j < classes; ++j)
        {
            const float logit = pd[i * classes + j];
            if (!isfinite(logit))
            {
                SNEPPX_tensor_destroy(p);
                SNEPPX_tensor_destroy(t);
                return NULL;
            }
            if ((double) logit > max_logit)
                max_logit = (double) logit;
        }

        double exp_sum = 0.0;
        for (size_t j = 0; j < classes; ++j)
            exp_sum += exp((double) pd[i * classes + j] - max_logit);
        if (!isfinite(exp_sum) || exp_sum <= 0.0)
        {
            SNEPPX_tensor_destroy(p);
            SNEPPX_tensor_destroy(t);
            return NULL;
        }
        const double log_sum_exp = max_logit + log(exp_sum);

        if (index_target)
        {
            size_t class_index = 0;
            if (t->dtype == SNEPPX_FLOAT32)
            {
                const float label = ((const float*) t->data)[i];
                if (!isfinite(label) || label < 0.0f || floorf(label) != label || (double) label >= (double) classes)
                {
                    SNEPPX_tensor_destroy(p);
                    SNEPPX_tensor_destroy(t);
                    return NULL;
                }
                class_index = (size_t) label;
            }
            else
            {
                class_index = read_index(t, i);
                if (class_index >= classes)
                {
                    SNEPPX_tensor_destroy(p);
                    SNEPPX_tensor_destroy(t);
                    return NULL;
                }
            }
            loss += log_sum_exp - (double) pd[i * classes + class_index];
        }
        else
        {
            const float* td = (const float*) t->data;
            for (size_t j = 0; j < classes; ++j)
            {
                const float target_value = td[i * classes + j];
                if (!isfinite(target_value) || target_value < 0.0f)
                {
                    SNEPPX_tensor_destroy(p);
                    SNEPPX_tensor_destroy(t);
                    return NULL;
                }
                loss += (double) target_value * (log_sum_exp - (double) pd[i * classes + j]);
            }
        }
    }

    const size_t scalar_shape[] = {1};
    SNEPPXTensor* result = SNEPPX_tensor_zeros(scalar_shape, 1, SNEPPX_FLOAT32);
    if (result)
        ((float*) result->data)[0] = (float) (loss / (double) samples);
    SNEPPX_tensor_destroy(p);
    SNEPPX_tensor_destroy(t);
    return result;
}
/**
 * @brief Perform Tensor Mse Loss.
 *
 * @param pred [in] Pred value.
 *
 * @return Pointer on success, NULL on error.
 */

SNEPPXTensor* SNEPPX_tensor_mse_loss(const SNEPPXTensor* pred, const SNEPPXTensor* target)
{
    if (!tensor_nn_is_valid_float32(pred) || !tensor_nn_is_valid_float32(target) || !tensor_nn_same_numel(pred, target))
        return NULL;
    SNEPPXTensor* p = SNEPPX_tensor_contiguous(pred);
    SNEPPXTensor* t = SNEPPX_tensor_contiguous(target);
    if (!p || !t)
    {
        SNEPPX_tensor_destroy(p);
        SNEPPX_tensor_destroy(t);
        return NULL;
    }
    size_t shape[] = {1};
    SNEPPXTensor* result = SNEPPX_tensor_zeros(shape, 1, SNEPPX_FLOAT32);
    if (result)
    {
        const float* pd = (const float*) p->data;
        const float* td = (const float*) t->data;
        double sum = 0.0;
        for (size_t i = 0; i < pred->size; ++i)
        {
            const double d = (double) pd[i] - (double) td[i];
            sum += d * d;
        }
        ((float*) result->data)[0] = (float) (sum / (double) pred->size);
    }
    SNEPPX_tensor_destroy(p);
    SNEPPX_tensor_destroy(t);
    return result;
}

/**
 * @brief Perform Tensor Mae Loss.
 *
 * @param pred [in] Pred value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_mae_loss(const SNEPPXTensor* pred, const SNEPPXTensor* target)
{
    if (!tensor_nn_is_valid_float32(pred) || !tensor_nn_is_valid_float32(target) || !tensor_nn_same_numel(pred, target))
        return NULL;
    SNEPPXTensor* p = SNEPPX_tensor_contiguous(pred);
    SNEPPXTensor* t = SNEPPX_tensor_contiguous(target);
    if (!p || !t)
    {
        SNEPPX_tensor_destroy(p);
        SNEPPX_tensor_destroy(t);
        return NULL;
    }
    size_t shape[] = {1};
    SNEPPXTensor* result = SNEPPX_tensor_zeros(shape, 1, SNEPPX_FLOAT32);
    if (result)
    {
        const float* pd = (const float*) p->data;
        const float* td = (const float*) t->data;
        double sum = 0.0;
        for (size_t i = 0; i < pred->size; ++i)
            sum += fabs((double) pd[i] - (double) td[i]);
        ((float*) result->data)[0] = (float) (sum / (double) pred->size);
    }
    SNEPPX_tensor_destroy(p);
    SNEPPX_tensor_destroy(t);
    return result;
}

/**
 * @brief Perform Tensor Nll Loss.
 *
 * @param pred [in] Pred value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_nll_loss(const SNEPPXTensor* pred, const SNEPPXTensor* target)
{
    if (!tensor_nn_is_valid_float32(pred) || !tensor_nn_is_valid_float32(target) || pred->ndim < 2 ||
        target->ndim + 1 != pred->ndim)
        return NULL;
    const size_t classes = pred->shape[pred->ndim - 1];
    if (classes == 0 || pred->size % classes != 0)
        return NULL;
    const size_t samples = pred->size / classes;
    if (samples == 0 || target->size != samples)
        return NULL;
    for (size_t i = 0; i < target->ndim; ++i)
        if (target->shape[i] != pred->shape[i])
            return NULL;
    SNEPPXTensor* p = SNEPPX_tensor_contiguous(pred);
    SNEPPXTensor* t = SNEPPX_tensor_contiguous(target);
    if (!p || !t)
    {
        SNEPPX_tensor_destroy(p);
        SNEPPX_tensor_destroy(t);
        return NULL;
    }
    const float* pd = (const float*) p->data;
    const float* td = (const float*) t->data;
    double sum = 0.0;
    for (size_t i = 0; i < samples; ++i)
    {
        const float index = td[i];
        if (!isfinite(index) || index < 0.0f || floorf(index) != index || (double) index >= (double) classes)
        {
            SNEPPX_tensor_destroy(p);
            SNEPPX_tensor_destroy(t);
            return NULL;
        }
        const float probability = pd[i * classes + (size_t) index];
        if (!isfinite(probability) || probability <= 0.0f || probability > 1.0f)
        {
            SNEPPX_tensor_destroy(p);
            SNEPPX_tensor_destroy(t);
            return NULL;
        }
        sum -= log((double) probability);
    }
    size_t shape[] = {1};
    SNEPPXTensor* result = SNEPPX_tensor_zeros(shape, 1, SNEPPX_FLOAT32);
    if (result)
        ((float*) result->data)[0] = (float) (sum / (double) samples);
    SNEPPX_tensor_destroy(p);
    SNEPPX_tensor_destroy(t);
    return result;
}

/**
 * @brief Perform Tensor Kl Div.
 *
 * @param pred [in] Pred value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_kl_div(const SNEPPXTensor* pred, const SNEPPXTensor* target)
{
    if (!tensor_nn_is_valid_float32(pred) || !tensor_nn_is_valid_float32(target) || !tensor_nn_same_numel(pred, target))
        return NULL;
    SNEPPXTensor* p = SNEPPX_tensor_contiguous(pred);
    SNEPPXTensor* t = SNEPPX_tensor_contiguous(target);
    if (!p || !t)
    {
        SNEPPX_tensor_destroy(p);
        SNEPPX_tensor_destroy(t);
        return NULL;
    }
    const float* pd = (const float*) p->data;
    const float* td = (const float*) t->data;
    double sum = 0.0;
    for (size_t i = 0; i < pred->size; ++i)
    {
        if (!isfinite(pd[i]) || !isfinite(td[i]) || pd[i] <= 0.0f || td[i] < 0.0f || td[i] > 1.0f)
        {
            SNEPPX_tensor_destroy(p);
            SNEPPX_tensor_destroy(t);
            return NULL;
        }
        if (td[i] > 0.0f)
            sum += (double) td[i] * log((double) td[i] / (double) pd[i]);
    }
    size_t shape[] = {1};
    SNEPPXTensor* result = SNEPPX_tensor_zeros(shape, 1, SNEPPX_FLOAT32);
    if (result)
        ((float*) result->data)[0] = (float) sum;
    SNEPPX_tensor_destroy(p);
    SNEPPX_tensor_destroy(t);
    return result;
}

/**
 * @brief Perform Tensor Binary Cross Entropy.
 *
 * @param pred [in] Pred value.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_binary_cross_entropy(const SNEPPXTensor* pred, const SNEPPXTensor* target)
{
    if (!tensor_nn_is_valid_float32(pred) || !tensor_nn_is_valid_float32(target) || !tensor_nn_same_numel(pred, target))
        return NULL;
    SNEPPXTensor* p = SNEPPX_tensor_contiguous(pred);
    SNEPPXTensor* t = SNEPPX_tensor_contiguous(target);
    if (!p || !t)
    {
        SNEPPX_tensor_destroy(p);
        SNEPPX_tensor_destroy(t);
        return NULL;
    }
    const float* pd = (const float*) p->data;
    const float* td = (const float*) t->data;
    double sum = 0.0;
    for (size_t i = 0; i < pred->size; ++i)
    {
        if (!isfinite(pd[i]) || !isfinite(td[i]) || pd[i] < 0.0f || pd[i] > 1.0f || td[i] < 0.0f || td[i] > 1.0f)
        {
            SNEPPX_tensor_destroy(p);
            SNEPPX_tensor_destroy(t);
            return NULL;
        }
        const double probability = fmin(1.0 - 1e-7, fmax(1e-7, (double) pd[i]));
        sum -= (double) td[i] * log(probability) + (1.0 - (double) td[i]) * log(1.0 - probability);
    }
    size_t shape[] = {1};
    SNEPPXTensor* result = SNEPPX_tensor_zeros(shape, 1, SNEPPX_FLOAT32);
    if (result)
        ((float*) result->data)[0] = (float) (sum / (double) pred->size);
    SNEPPX_tensor_destroy(p);
    SNEPPX_tensor_destroy(t);
    return result;
}

/**
 * @brief Perform Tensor Print.
 */
void SNEPPX_tensor_print(const SNEPPXTensor* tensor)
{
    if (!tensor)
        return;
    printf("Tensor shape: [");
    for (size_t i = 0; i < tensor->ndim; i++)
    {
        printf("%zu", tensor->shape[i]);
        if (i < tensor->ndim - 1)
            printf(", ");
    }
    printf("]\n");
    printf("Dtype: %s\n", SNEPPX_tensor_dtype_name(tensor->dtype));
    printf("Size: %zu elements\n", tensor->size);
    printf("Device: %s\n", tensor->device == SNEPPX_DEVICE_CPU ? "cpu" : "cuda");
    if (tensor->dtype == SNEPPX_FLOAT32)
    {
        size_t n = tensor->size < 20 ? tensor->size : 20;
        printf("Data (first %zu): [", n);
        float* data = (float*) tensor->data;
        for (size_t i = 0; i < n; i++)
        {
            printf("%f", data[i]);
            if (i < n - 1)
                printf(", ");
        }
        printf("]\n");
    }
    else if (tensor->dtype == SNEPPX_INT32)
    {
        size_t n = tensor->size < 20 ? tensor->size : 20;
        printf("Data (first %zu): [", n);
        int32_t* data = (int32_t*) tensor->data;
        for (size_t i = 0; i < n; i++)
        {
            printf("%d", data[i]);
            if (i < n - 1)
                printf(", ");
        }
        printf("]\n");
    }
}

/**
 * @brief Perform Tensor Contiguous.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTensor* SNEPPX_tensor_contiguous(const SNEPPXTensor* src)
{
    if (!src)
        return NULL;
    if (SNEPPX_tensor_is_contiguous(src))
        return SNEPPX_tensor_as_strided(src, src->offset, src->shape, src->ndim, src->strides);
    SNEPPXTensor* result = SNEPPX_tensor_create(src->shape, src->ndim, src->dtype);
    if (!result)
        return NULL;
    /* Strided copy: iterate over all indices */
    unsigned char* dst = (unsigned char*) result->data;
    unsigned char* src_data = (unsigned char*) src->data;
    size_t is = src->item_size;
    size_t* indices = (size_t*) aligned_alloc_wrapper(src->ndim * sizeof(size_t), 64);
    if (!indices)
    {
        SNEPPX_tensor_destroy(result);
        return NULL;
    }
    memset(indices, 0, src->ndim * sizeof(size_t));
    for (size_t flat = 0; flat < src->size; flat++)
    {
        size_t tmp = flat;
        for (size_t i = src->ndim; i > 0; --i)
        {
            indices[i - 1] = tmp % src->shape[i - 1];
            tmp /= src->shape[i - 1];
        }
        size_t offset = 0;
        for (size_t i = 0; i < src->ndim; i++)
            offset += indices[i] * src->strides[i];
        memcpy(dst + flat * is, src_data + offset * is, is);
    }
    SNEPPX_free(indices, src->ndim * sizeof(size_t));
    return result;
}

/**
 * @brief Perform Tensor Dtype Size.
 *
 * @return The computed size/count, or 0 on error.
 */
size_t SNEPPX_tensor_dtype_size(SNEPPXDtype dtype)
{
    switch (dtype)
    {
        case SNEPPX_FLOAT8:
            return 1;
        case SNEPPX_FLOAT16:
            return 2;
        case SNEPPX_BFLOAT16:
            return 2;
        case SNEPPX_FLOAT32:
            return sizeof(float);
        case SNEPPX_FLOAT64:
            return sizeof(double);
        case SNEPPX_INT8:
            return 1;
        case SNEPPX_INT16:
            return 2;
        case SNEPPX_INT32:
            return sizeof(int32_t);
        case SNEPPX_INT64:
            return sizeof(int64_t);
        case SNEPPX_UINT8:
            return 1;
        case SNEPPX_BOOL:
            return 1;
        case SNEPPX_COMPLEX64:
            return 8;
        case SNEPPX_COMPLEX128:
            return 16;
    }
    return 0;
}

/**
 * @brief Perform Tensor Numel.
 *
 * @return The computed size/count, or 0 on error.
 */
size_t SNEPPX_tensor_numel(const SNEPPXTensor* tensor)
{
    if (!tensor)
        return 0;
    return tensor->size;
}

/**
 * @brief Perform Tensor Is Contiguous.
 *
 * @return 0 on success, -1 on error.
 */
int SNEPPX_tensor_is_contiguous(const SNEPPXTensor* tensor)
{
    if (!tensor || tensor->ndim == 0)
        return 1;
    size_t expected = 1;
    for (size_t i = tensor->ndim; i > 0; i--)
    {
        if (tensor->strides[i - 1] != expected)
            return 0;
        expected *= tensor->shape[i - 1];
    }
    return 1;
}

/**
 * @brief Perform Tensor Dtype Name.
 *
 * @return Pointer on success, NULL on error.
 */
const char* SNEPPX_tensor_dtype_name(SNEPPXDtype dtype)
{
    switch (dtype)
    {
        case SNEPPX_FLOAT8:
            return "float8";
        case SNEPPX_FLOAT16:
            return "float16";
        case SNEPPX_BFLOAT16:
            return "bfloat16";
        case SNEPPX_FLOAT32:
            return "float32";
        case SNEPPX_FLOAT64:
            return "float64";
        case SNEPPX_INT8:
            return "int8";
        case SNEPPX_INT16:
            return "int16";
        case SNEPPX_INT32:
            return "int32";
        case SNEPPX_INT64:
            return "int64";
        case SNEPPX_UINT8:
            return "uint8";
        case SNEPPX_BOOL:
            return "bool";
        case SNEPPX_COMPLEX64:
            return "complex64";
        case SNEPPX_COMPLEX128:
            return "complex128";
    }
    return "unknown";
}
