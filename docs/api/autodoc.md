---
description: "Auto-generated SneppX-ALG Python API reference built from source docstrings with mkdocstrings, covering tensors, autograd and nn modules."
---

# Python API — Auto-generated Reference

This page is rendered from the `SneppX_ALG` source by
[`mkdocstrings`](https://mkdocstrings.github.io/) using the Python handler
configured in the canonical [`mkdocs.yml`](https://github.com/SneppX/sneppx-alg/blob/main/mkdocs.yml). The handler searches
`bindings/python`; this page is part of the normal strict documentation build.
The curated [Python API](python.md) guide remains the user-facing behavior and
compatibility reference.

The C backend (`_SNEPPX_c`) is optional, and backend behavior varies by module:
some APIs expose explicit native operations, some use Python/NumPy implementations,
and some require the compiled extension and raise when it is unavailable. Do not
assume automatic native dispatch or a universal NumPy fallback. The post-quantum crypto implementations are experimental
and are not yet fully interoperable with finalized FIPS 203–205. See
[`docs/pqc_kat.md`](../pqc_kat.md) for measured ACVP coverage and known
signature-format gaps. Release/update signing currently uses Ed25519.

For the full method-level reference, see the curated
[Python API](python.md) guide. The blocks below surface selected public classes' docstrings and constructor signatures. For behavior and limitations, use the curated [Python API](python.md) guide.

## Core tensors & autodiff

::: SneppX_ALG.Tensor
    :members: false

::: SneppX_ALG.Linear
    :members: false

::: SneppX_ALG.Sequential
    :members: false

## Optimizers & training

::: SneppX_ALG.AdamW
    :members: false

::: SneppX_ALG.Optimizer
    :members: false

## Pipeline components

::: SneppX_ALG.HSSModel
    :members: false

::: SneppX_ALG.SERModel
    :members: false

::: SneppX_ALG.ARCModel
    :members: false

::: SneppX_ALG.QuantizedLinear
    :members: false

## Persistence & observability

::: SneppX_ALG.CheckpointWriter
    :members: false

::: SneppX_ALG.Profiler
    :members: false

## Model zoo

::: SneppX_ALG.from_pretrained
    :members: false
