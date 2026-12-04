---
description: "SneppX-ALG development roadmap: completed phases, current priorities, and the work still open before components are production-ready."
---

# Roadmap

<div class="admonition info" markdown>
<p class="admonition-title">Status of this roadmap</p>

The **Done** markers record when each milestone was first delivered. Some of those areas have since been re-scoped after review. Multi-process distributed training (ZeRO, FSDP, multi-node) is not validated in the current Python backend, and the S0–S9 security areas are experimental and not independently certified. See [Project scope and limitations](why-sneppx-alg.md) and the [distributed support matrix](distributed-guide.md) for current status.

</div>

## v1.0.0 — Historical milestone (2026-07-25)

This section preserves the original roadmap record. Its completion labels are
historical project claims, not a current support guarantee. The package metadata
currently classifies SneppX-ALG as **Alpha**; the API is not declared frozen, and
individual features must be checked against current implementation, tests, and
[project limitations](why-sneppx-alg.md).

### Historical completion record

The original v1.0.0 roadmap described eight development phases as complete. The
entries below are retained for historical context and must not be read as proof
that the listed subsystems are production-ready today:

| Area | Deliverable | Status |
|------|-------------|--------|
| Model Zoo | `from_pretrained()`, ModelHub, ModelConfig/Card/Registry, C/C++/Python integration | **Done** |
| Distributed Training | ZeRO-1/2/3, pipeline/tensor/expert parallel, elastic, fault tolerance | **Done** |
| Advanced Architectures | Differential Attention, Mamba-2, FlexAttention, MoD, gated activations, YaRN, ALiBi | **Done** |
| Security | S0-S9 complete (21,984+ LOC), 4-ring firewall, 123 test executables | **Done** |
| Quantization | INT8/FP8/AWQ/GPTQ, Python + CUDA kernels | **Done** |
| Checkpointing | Async save/load, heartbeat, elastic training, binary format reader | **Done** |
| Profiling | Profiler, structured logging, NVTX, sanitizer scripts | **Done** |
| CUDA Backend | Tensor-core GEMM, Flash Attention v2/v3, autodiff, memory pool, RNG | **Done** |

## v1.1 — Model Serving, Fine-Tuning & Model Hub (Completed — v1.1.1)

| Area | Deliverable | Status |
|------|-------------|--------|
| **Serving** | C HTTP Server, FastAPI inference engine, continuous batching | **Done (v1.1.1)** |
| **Fine-tuning** | LoRA/QLoRA adapters, DPO/GRPO trainers | **Done (v1.1.0)** |
| **Evaluation** | Synthetic and benchmark eval harnesses (MMLU, GSM8K, HumanEval) | **Done (v1.1.0)** |
| **Model Hub** | Centralized registry, CLI (`sneppx-hub`), storage backend, C WinHTTP client | **Done (v1.1.1)** |
| **Security Hardening** | C safety refactoring, Dilithium/Kyber crypto fixes, Ninja build presets | **Done (v1.1.1)** |
| **ONNX toolkit** | Standalone numpy-only parse/serialize/check/infer/optimize/QDQ/external-data, numpy + onnxruntime runtimes, `sneppx-onnx` CLI, legacy-wire-compatible exporter bridge | **Done (Unreleased)** |

## v1.2 — Production Hardening

| Area | Deliverable | Metric |
|------|-------------|--------|
| **Performance** | CUDA graph capture, INT4/FP8 inference kernels | 2x inference speedup |
| **Memory** | PagedAttention v2, vLLM-style KV cache | 4x batch size increase |
| **Reliability** | Circuit breakers, retry logic, health checks for distributed training | 99.9% job success |
| **Monitoring** | Prometheus metrics, Grafana dashboards, tracing | Real-time visibility |

## v1.5 — Python DL Ecosystem, Higher-Order AD & Site Polish

| Area | Deliverable | Status |
|------|-------------|--------|
| **Higher-Order AD** | `create_graph=True`, JVP/VJP forward/reverse tangent engine, Hessian-vector products | **Done (v1.5.0)** |
| **NN Module Parity** | `InstanceNorm1d/2d/3d`, `BatchNorm3d`, `Conv3d`, `ConvTranspose*`, `Unfold`/`Fold` | **Done (v1.5.0)** |
| **Functional API** | Pure `F.*` namespace with ~70 differentiable operations and loss functions | **Done (v1.5.0)** |
| **Sparse Tensors** | COO/CSR/CSC/BSR formats with `sparse_mm`, `sparse_addmm`, and `SparseAdam` | **Done (v1.5.0)** |
| **Community Health** | Canonical Contributor Covenant v2.1, structured issue templates, secret scanning | **Done (v1.5.1)** |
| **Interactive Docs** | Pyodide browser playground, Model Zoo browser, API explorer, and smooth UX | **Done (v1.5.2)** |
| **PyPI Discovery** | Multi-directory packaging resolution and PyPI build configuration | **Done (v1.5.2)** |

## v2.0 — Competitive with LLaMA-3

- 70B parameters, 1M LOC
- Multi-node training, 64+ GPUs
- Adaptive state size per HSS layer
- Hierarchical MoE with 256 experts
- Self-modifying NPE programs with meta-optimization
- Cross-datacenter federated learning
- S4 ZK proofs complete, S5 on-device runtime
- Formal verification of critical paths

## v3.0 — Competitive with GPT-4

- 1T parameters, 5M LOC
- Fully learned routing, 1000+ GPU cluster
- S6 federated contribution protocol
- On-device attestation

## v4.0 — Beyond Existing Systems

- 10T parameters, 15M LOC
- Self-evolving architecture
- S7 self-evolving NPE paths
- S8-S9 formal verification + pentest
- Full formal proof of alignment

## Quarterly Milestones (Updated)

| Quarter | Milestone | Status |
|---------|-----------|--------|
| **2026 Q3-Q4** | Historical v1.0.0 roadmap milestone | Historical record; not a current stability claim |
| **2027 Q1** | Model serving (vLLM/TensorRT-LLM), LoRA fine-tuning, LM Eval Harness, FSDP | Pending (future milestone as of 2026-12-04) |
| **2027 Q2** | CUDA graph capture, PagedAttention v2, Prometheus monitoring | Pending |
| **2027 Q3** | 7B model pre-training, distributed checkpoint resume | Pending |
| **2027 Q4** | Multi-GPU training, FSDP, 13B model | Pending |
| **2028** | 70B model, S6-S9 full integration, formal verification | Pending |
