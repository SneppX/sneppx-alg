#include "automatic_differentiation_framework.h"
#include "polymorphic_memory_allocator.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/*
 * SNEPPX - Kernel Module
 *
 * WHAT
 *   Kernel Module.
 *
 * CONCEPT
 *   Kernel Module implementation.
 *
 * ROLE
 *   Core kernel module used throughout the SNEPPX-Algo system.
 *
 * REFERENCES
 *   None (internal kernel module).
 */

/**
 * @brief Create Tape.
 *
 * @return Pointer on success, NULL on error.
 */
SNEPPXTape* SNEPPX_tape_create(void)
{
    SNEPPXTape* tape = (SNEPPXTape*) SNEPPX_malloc(sizeof(SNEPPXTape), 64);
    if (!tape)
        return NULL;
    memset(tape, 0, sizeof(SNEPPXTape));
    tape->capacity = 64;
    tape->num_vars = 0;
    tape->vars = (SNEPPXVariable**) SNEPPX_malloc(tape->capacity * sizeof(SNEPPXVariable*), 64);
    if (!tape->vars)
    {
        SNEPPX_free(tape, sizeof(SNEPPXTape));
        return NULL;
    }
    memset(tape->vars, 0, tape->capacity * sizeof(SNEPPXVariable*));
    return tape;
}

/**
 * @brief Destroy Tape.
 */
void SNEPPX_tape_destroy(SNEPPXTape* tape)
{
    if (!tape)
        return;
    for (size_t i = 0; i < tape->num_vars; i++)
    {
        if (tape->vars[i])
            SNEPPX_variable_destroy(tape->vars[i]);
    }
    if (tape->vars)
        SNEPPX_free(tape->vars, tape->capacity * sizeof(SNEPPXVariable*));
    SNEPPX_free(tape, sizeof(SNEPPXTape));
}

/**
 * @brief Perform Tape Record.
 *
 * @param tape [out] Tape value.
 */
void SNEPPX_tape_record(SNEPPXTape* tape, SNEPPXVariable* var)
{
    if (!tape || !var)
        return;
    /* The tape OWNS every recorded variable (destroyed in tape_destroy).
     * Recording the same variable twice would register two destroy entries
     * for one pointer -> double free at teardown. Skip duplicates. */
    for (size_t i = 0; i < tape->num_vars; i++)
    {
        if (tape->vars[i] == var)
            return;
    }
    if (tape->num_vars >= tape->capacity)
    {
        /* Keep the current allocation and its capacity consistent if growth
         * fails. Update the capacity only after the replacement succeeds. */
        if (tape->capacity > SIZE_MAX / sizeof(*tape->vars) / 2)
            return;

        const size_t old_capacity = tape->capacity;
        const size_t new_capacity = old_capacity * 2;
        SNEPPXVariable** new_vars = (SNEPPXVariable**) SNEPPX_malloc(new_capacity * sizeof(*tape->vars), 64);
        if (!new_vars)
            return;

        memcpy(new_vars, tape->vars, tape->num_vars * sizeof(*tape->vars));
        SNEPPX_free(tape->vars, old_capacity * sizeof(*tape->vars));
        tape->vars = new_vars;
        tape->capacity = new_capacity;
    }
    tape->vars[tape->num_vars++] = var;
    if (tape->checkpointing && var->backward_ctx && var->recompute_ctx)
    {
        var->checkpointed = 1;
        var->free_ctx(var->backward_ctx);
        var->backward_ctx = NULL;
    }
}

/**
 * @brief Perform Tape Checkpoint Begin.
 */
void SNEPPX_tape_checkpoint_begin(SNEPPXTape* tape)
{
    if (tape)
        tape->checkpointing = 1;
}

/**
 * @brief Perform Tape Checkpoint End.
 */
void SNEPPX_tape_checkpoint_end(SNEPPXTape* tape)
{
    if (tape)
        tape->checkpointing = 0;
}

static int tape_topological_sort(SNEPPXTape* tape, SNEPPXVariable** sorted, size_t* num_sorted)
{
    if (!tape || !sorted || !num_sorted)
        return 0;

    const size_t n = tape->num_vars;
    *num_sorted = 0;
    if (n == 0)
        return 1;
    if (n > SIZE_MAX / sizeof(size_t))
        return 0;

    /* State: 0 = unvisited, 1 = on the active DFS path, 2 = complete. */
    size_t* stack = (size_t*) SNEPPX_malloc(n * sizeof(*stack), 64);
    size_t* next_parent = (size_t*) SNEPPX_malloc(n * sizeof(*next_parent), 64);
    unsigned char* state = (unsigned char*) SNEPPX_malloc(n * sizeof(*state), 64);
    if (!stack || !next_parent || !state)
    {
        SNEPPX_free(stack, n * sizeof(*stack));
        SNEPPX_free(next_parent, n * sizeof(*next_parent));
        SNEPPX_free(state, n * sizeof(*state));
        return 0;
    }
    memset(state, 0, n * sizeof(*state));

    int success = 1;
    for (size_t root = 0; root < n && success; ++root)
    {
        if (state[root] != 0)
            continue;

        size_t stack_size = 1;
        stack[0] = root;
        next_parent[0] = 0;
        state[root] = 1;

        while (stack_size > 0)
        {
            const size_t top = stack_size - 1;
            const size_t index = stack[top];
            SNEPPXVariable* var = tape->vars[index];

            if (var && var->parents && next_parent[top] < var->num_parents)
            {
                SNEPPXVariable* parent = var->parents[next_parent[top]++];
                if (!parent)
                    continue;

                size_t parent_index = 0;
                while (parent_index < n && tape->vars[parent_index] != parent)
                    ++parent_index;

                /* Parents outside this tape are not owned or traversed here. */
                if (parent_index == n)
                    continue;

                if (state[parent_index] == 1)
                {
                    /* A back-edge means the graph is cyclic, not a DAG. */
                    success = 0;
                    break;
                }

                if (state[parent_index] == 0)
                {
                    if (stack_size >= n)
                    {
                        success = 0;
                        break;
                    }
                    stack[stack_size] = parent_index;
                    next_parent[stack_size] = 0;
                    state[parent_index] = 1;
                    ++stack_size;
                }
                continue;
            }

            state[index] = 2;
            sorted[(*num_sorted)++] = var;
            --stack_size;
        }
    }

    SNEPPX_free(stack, n * sizeof(*stack));
    SNEPPX_free(next_parent, n * sizeof(*next_parent));
    SNEPPX_free(state, n * sizeof(*state));

    if (!success)
        *num_sorted = 0;
    return success;
}

/**
 * @brief Run the backward pass for Tape.
 *
 * @param tape [out] Tape value.
 */
void SNEPPX_tape_backward(SNEPPXTape* tape, SNEPPXVariable* loss)
{
    if (!tape || !loss)
        return;
    if (!loss->data)
    {
        if (loss->grad)
        {
            SNEPPX_tensor_destroy(loss->grad);
            loss->grad = NULL;
        }
        return;
    }

    if (loss->grad)
        SNEPPX_tensor_destroy(loss->grad);
    loss->grad = SNEPPX_tensor_ones(loss->data->shape, loss->data->ndim, SNEPPX_FLOAT32);
    if (!loss->grad)
        return;

    SNEPPXVariable** sorted = NULL;
    size_t n = tape->num_vars;
    size_t num_sorted = 0;
    if (n == 0)
        return;
    if (n > SIZE_MAX / sizeof(*sorted))
        goto abort_backward;

    sorted = (SNEPPXVariable**) SNEPPX_malloc(n * sizeof(*sorted), 64);
    if (!sorted || !tape_topological_sort(tape, sorted, &num_sorted))
        goto abort_backward;

    for (size_t i = num_sorted; i > 0; i--)
    {
        SNEPPXVariable* var = sorted[i - 1];
        if (!var || !var->backward_fn || !var->grad)
            continue;
        if (!var->backward_ctx && var->checkpointed && var->recompute_ctx)
        {
            var->backward_ctx = var->recompute_ctx(var, var->params, var->param_count);
        }
        if (!var->backward_ctx)
            continue;
        var->backward_fn(var->backward_ctx, var->grad);
        if (var->backward_ctx && var->free_ctx)
        {
            var->free_ctx(var->backward_ctx);
            var->backward_ctx = NULL;
        }
        for (size_t p = 0; p < var->num_parents; p++)
        {
            SNEPPXVariable* parent = var->parents[p];
            if (!parent)
                continue;
            parent->ref_count--;
        }
    }

    SNEPPX_free(sorted, n * sizeof(*sorted));
    return;

abort_backward:
    if (sorted)
        SNEPPX_free(sorted, n * sizeof(*sorted));
    SNEPPX_tensor_destroy(loss->grad);
    loss->grad = NULL;
    fprintf(stderr, "ERROR: tape backward aborted: graph traversal failed or graph contains a cycle\n");
}

/**
 * @brief Perform Tape Zero Grad.
 */
void SNEPPX_tape_zero_grad(SNEPPXTape* tape)
{
    if (!tape)
        return;
    for (size_t i = 0; i < tape->num_vars; i++)
    {
        if (tape->vars[i] && tape->vars[i]->grad)
        {
            SNEPPX_tensor_destroy(tape->vars[i]->grad);
            tape->vars[i]->grad = NULL;
        }
    }
}

/**
 * @brief Perform Tape Global Norm.
 *
 * @return The result value, or 0 on error.
 */
float SNEPPX_tape_global_norm(SNEPPXTape* tape)
{
    if (!tape)
        return 0.0f;
    float sum_sq = 0.0f;
    for (size_t i = 0; i < tape->num_vars; i++)
    {
        SNEPPXVariable* var = tape->vars[i];
        if (!var || !var->grad)
            continue;
        float* gd = (float*) var->grad->data;
        size_t sz = var->grad->size;
        for (size_t j = 0; j < sz; j++)
            sum_sq += gd[j] * gd[j];
    }
    return sqrtf(sum_sq);
}

/* ---------- no_grad context ---------- */
static int g_no_grad_depth = 0;
/**
 * @brief Perform No Grad Enter.
 */
void SNEPPX_no_grad_enter(void)
{
    g_no_grad_depth++;
}
/**
 * @brief Perform No Grad Exit.
 */
void SNEPPX_no_grad_exit(void)
{
    if (g_no_grad_depth > 0)
        g_no_grad_depth--;
}
/**
 * @brief Perform No Grad Is Active.
 *
 * @return 0 on success, -1 on error.
 */
int SNEPPX_no_grad_is_active(void)
{
    return g_no_grad_depth > 0;
}

/**
 * @brief Perform Tape Clip Grad Norm.
 *
 * @param tape [out] Tape value.
 */
void SNEPPX_tape_clip_grad_norm(SNEPPXTape* tape, float max_norm)
{
    if (!tape || max_norm <= 0.0f)
        return;
    float total_norm = SNEPPX_tape_global_norm(tape);
    if (total_norm <= max_norm)
        return;
    float scale = max_norm / (total_norm + 1e-7f);
    for (size_t i = 0; i < tape->num_vars; i++)
    {
        SNEPPXVariable* var = tape->vars[i];
        if (!var || !var->grad)
            continue;
        float* gd = (float*) var->grad->data;
        for (size_t j = 0; j < var->grad->size; j++)
            gd[j] *= scale;
    }
}
