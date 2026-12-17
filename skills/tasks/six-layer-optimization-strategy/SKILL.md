---
name: six-layer-optimization-strategy
description: Full L1-L6 hierarchical optimization strategy, dynamic layer progression, pipeline vs kernel bottleneck routing, and pre-stop coverage verification across heterogeneous GPUs.
roles:
  - director
  - optimizer
tags:
  - strategy
  - six-layers
  - profiling
  - triton
  - cuda
---

# Six-Layer Optimization Strategy (`L1`–`L6`)

Systematically explore and attribute performance across all six optimization layers, skipping low-yield layers quickly rather than stalling when hardware telemetry points deeper:

## 1. Layer Taxonomy (`L1` -> `L6`)
- **`L1` (`logic`) — Execution Pipeline, Dataflow & Launch Logic**:
  - Eliminate redundant CPU/GPU syncs (`.item()`, `.cpu()`, eager allocations inside loops), unnecessary copies, Python dispatch overhead, and data-pipeline starvation (`_pipeline/*.py` `DataLoader` `num_workers`, `pin_memory`, `persistent_workers`, async `non_blocking=True` H2D, CUDA stream prefetch, length-sorted micro-batching).
- **`L2` (`semantics`) — Mathematical Equivalence, Precision & Recomputation Semantics**:
  - Algebraically equivalent rewrites preserving convergence/output semantics: avoiding upcasts when native accumulator suffices, eliminating dead masks/outputs (`use_cache=False`, `return_dict=False`), fused gradient clipping/norm scaling, or selective recomputation boundaries.
- **`L3` (`graph`) — Graph Capture, `torch.compile`, Engine & Batch Scheduling**:
  - `torch.compile` (`default` / `reduce-overhead` / `max-autotune-no-cudagraphs`), static CUDA Graph capture & replay, `torch.backends.cudnn.benchmark`, KV-cache & continuous batching parameters (`EngineArgs` in `_pipeline/*.py`), eliminating graph breaks.
- **`L4` (`subgraph`) — Subgraph Layout, Memory Access & Algebraic Fusion**:
  - Consistent `channels_last` layout for 4D vision tensors (model + input together), contiguous index packing, multi-op PyTorch/ATen fusion (e.g., QKV concat/split, GQA projection grouping, residual+norm sequences) reducing intermediate DRAM round-trips.
- **`L5` (`operator`) — Custom Operator Algorithm & Tiling Design**:
  - Algorithmic rewrites in Triton (`@triton.jit`) or autograd `Function` that avoid materializing huge intermediates: online softmax, chunked cross-entropy/logprob fusion, fused RMSNorm/RoPE/SwiGLU, fused activation+loss epilogues, placing private helpers `_xxx` in the target file or new modules under `<package>/_myinfra_kernels/`.
- **`L6` (`hardware`) — Hardware-Mapped Kernel Scheduling & Register/SM Tuning**:
  - Architecture-specific block/warp/stage autotuning (`@triton.autotune`), vectorized 128-bit coalesced loads, shared-memory bank-conflict elimination, occupancy balancing (`num_warps`, `num_stages`), tensor-core tile alignment (`BLOCK_K >= 16`), or `load_inline` CUDA C++ kernels tailored to target compute capability (`sm_61`, `sm_80`, `sm_86`, `sm_89`, `sm_90`).

## Choosing depth and breadth
Use the layers as a vocabulary for independent changes. Pick only applicable mechanisms.
Compare time left, measured cost per intervention, estimated payoff, uncertainty and dependencies.
Revisit a rejected proposal only when its mechanism is supported and the failed constraint can be repaired.
Check pending work before proposing overlapping experiments. Explain convergence or a blocked evaluation with existing node evidence.
