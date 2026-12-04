---
description: "Index to the authoritative native C API headers and generated Doxygen reference for SneppX-ALG."
---

# C API Reference

The native C API is declared in the headers under `include/neural_core/`. Those headers are the source of truth for function signatures, parameter types, ownership, and return conventions.

This page deliberately does **not** duplicate function prototypes. The previous hand-maintained prototype list had drifted from the actual headers, including incorrect include names, argument types, and function signatures. Duplicating declarations in Markdown creates a second API surface that can silently become wrong.

## Browse the generated reference

The GitHub Pages workflow runs Doxygen from the checked-in headers and publishes the generated HTML reference.

[Open the generated C/C++ API reference](index.md)

The generated output is written to `docs/api/doxygen/html/index.html` during the documentation build. It is generated content and is not committed to the source tree.

## Include paths

For an in-tree CMake build, the repository's `include/` directory is the public include root. For example:

```c
#include "neural_core/kernel/multidimensional_tensor_engine.h"
#include "neural_core/kernel/automatic_differentiation_framework.h"

#include <stddef.h>

int main(void) {
    const size_t shape[] = {2, 2};
    SNEPPXTensor *tensor =
        SNEPPX_tensor_zeros(shape, 2, SNEPPX_FLOAT32);
    if (tensor == NULL) {
        return 1;
    }

    SNEPPX_tensor_destroy(tensor);
    return 0;
}
```

Use the exact declarations and documented ownership rules in the generated reference before calling other functions. Do not infer that similarly named Python and C APIs have identical semantics.

## Native header map

| API area | Authoritative header |
|---|---|
| Tensor storage, dtypes, devices, layouts, and operations | `include/neural_core/kernel/multidimensional_tensor_engine.h` |
| Autodiff variables, tapes, and gradient operations | `include/neural_core/kernel/automatic_differentiation_framework.h` |
| Optimizers and learning-rate schedulers | `include/neural_core/kernel/gradient_optimization_suite.h` |
| HSS model and state-space operations | `include/neural_core/architecture/hierarchical_state_space.h` |
| Sparse expert routing | `include/neural_core/architecture/sparse_expert_routing.h` |
| Adversarial robustness certification | `include/neural_core/architecture/adversarial_robustness_certification.h` |
| Neural programming engine and VM | `include/neural_core/architecture/neural_programming_engine.h` |
| Fractal memory orchestration | `include/neural_core/architecture/fractal_memory_orchestrator.h` |
| Distributed operations | `include/neural_core/architecture/distributed.h` |
| Checkpoint coordination and persistence | `include/neural_core/kernel/checkpoint.h` |
| Profiling and timing | `include/neural_core/kernel/profiler.h` |
| Quantization primitives | `include/neural_core/kernel/quantization.h` |
| Model configuration and weight metadata | `include/neural_core/kernel/model_zoo.h` |
| CUDA trainer integration | `include/neural_core/kernel/trainer_cuda.h` |
| Memory allocation and secure zeroing | `include/neural_core/kernel/polymorphic_memory_allocator.h` |
| Cryptographic primitives umbrella | `include/neural_core/security/cryptographic_primitives_bundle.h` |

## Build configuration

The Python extension is optional. Configure the native project with `-DSNEPPX_BUILD_PYTHON=ON` when you need the pybind11 module. CUDA, tests, and other optional backends are controlled by their corresponding CMake options; a successful CPU build does not imply that optional accelerator backends are enabled.

See the root `CMakeLists.txt`, the header-specific Doxygen entries, and the [Python API reference](python.md) for the separate Python surface.
