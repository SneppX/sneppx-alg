---
description: "Runnable SneppX-ALG tutorials covering tensor operations, model building, training, and documented backend requirements."
---

# Tutorials

Tutorials for SneppX-ALG, with companion Jupyter notebooks stored under
`docs/tutorials/notebooks/`. Notebook links point to files tracked in the
repository. Each notebook must be checked against the capability status stated
by its corresponding tutorial before use:

```powershell
$env:PYTHONPATH = "bindings/python"
pip install jupyter
jupyter notebook docs/tutorials/notebooks/classification.ipynb
```

> Backend requirements differ by operation. A NumPy-backed tensor path does not
> imply that native training, autograd, accelerator execution, or distributed
> collectives are available. Each tutorial must state and enforce its own
> prerequisites; see the [distributed support status](distributed_training.md)
> before attempting multi-process or multi-GPU execution.

## Tutorial map

| Tutorial | Notebook | Skill | What you build |
|----------|----------|-------|----------------|
| [Classification](classification.md) | [classification.ipynb](notebooks/classification.ipynb) | Beginner | MLP on synthetic image data |
| [Text Generation](generation.md) | [generation.ipynb](notebooks/generation.ipynb) | Beginner–Int | Greedy / sampling / beam search |
| [RLHF Fine-Tuning](fine_tuning_rlhf.md) | [fine_tuning_rlhf.ipynb](notebooks/fine_tuning_rlhf.ipynb) | Advanced | LoRA + DPOTrainer (backend-dependent) |
| [Quantization + Serving](quantization_serving.md) | [quantization_serving.ipynb](notebooks/quantization_serving.ipynb) | Intermediate | INT4/AWQ quant + `sneppx-serve` |
| [Distributed Training](distributed_training.md) | [distributed_training.ipynb](notebooks/distributed_training.ipynb) | Advanced | Local sampler partitioning only |
| [MoE SER Routing](moe_ser_routing.md) | [moe_ser_routing.ipynb](notebooks/moe_ser_routing.ipynb) | Intermediate | 8-expert top-2 routing (native backend) |
| [Security Scanning](security_scanning.md) | [security_scanning.ipynb](notebooks/security_scanning.ipynb) | Intermediate | Static analysis + experimental crypto |
| [Profiling & Benchmarks](profiling_benchmarks.md) | [profiling_benchmarks.ipynb](notebooks/profiling_benchmarks.ipynb) | Intermediate | `Profiler` + `sneppx-bench` |
| [Data Pipeline](data_pipeline.md) | [data_pipeline.ipynb](notebooks/data_pipeline.ipynb) | Beginner | Tokenizer + DataLoader + local sampling |
| [Model Conversion](model_conversion.md) | [model_conversion.ipynb](notebooks/model_conversion.ipynb) | Intermediate | HF → SneppX checkpoint conversion |

## Prerequisites

```powershell
# Build (for real training/gradient steps)
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
$env:PYTHONPATH = "bindings/python"

# Verify
python -c "import SneppX_ALG as s; print('C backend:', s._HAS_C_BACKEND)"
```
