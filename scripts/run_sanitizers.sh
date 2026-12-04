#!/usr/bin/env bash
# Build and execute focused native tensor/autograd tests in isolated ASan and UBSan build trees.
# Usage: BUILD_ROOT=build/sanitizers JOBS=2 ./scripts/run_sanitizers.sh

set -euo pipefail

BUILD_ROOT="${BUILD_ROOT:-build/sanitizers}"
JOBS="${JOBS:-2}"

run_variant() {
    local name="$1"
    local asan="$2"
    local ubsan="$3"
    local build_dir="${BUILD_ROOT}/${name}"

    printf '\n=== Configuring %s ===\n' "$name"
    cmake -S . -B "$build_dir" -G Ninja \
        -DCMAKE_BUILD_TYPE=Debug \
        -DSNEPPX_BUILD_TESTS=ON \
        -DSNEPPX_BUILD_BENCHMARKS=OFF \
        -DSNEPPX_BUILD_CUDA=OFF \
        "-DSNEPPX_USE_ASAN=${asan}" \
        "-DSNEPPX_USE_UBSAN=${ubsan}"

    printf '\n=== Building %s ===\n' "$name"
    cmake --build "$build_dir" --parallel "$JOBS"

    printf '\n=== Testing %s ===\n' "$name"
    ctest --test-dir "$build_dir" -R "^(test_tensor_nn|test_tensor_ops|test_gradient_check|test_attn_train_convergence|test_e2e_training_loop|test_npe_jit_pipeline|test_vizmon|object_pool_native|test_network_fuzzer|test_inference|test_sha3)$" --output-on-failure --timeout 120
}

run_variant address ON OFF
run_variant undefined OFF ON

printf '\n=== ASan and UBSan runs completed ===\n'
