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

## 2. Focused Depth-Per-Layer & Dynamic Escalation Discipline
- Inspect `gpu_telemetry` + `layer_state` (`layers_evaluated`, `layers_near_miss`, `layers_passed`, `min_evals_per_layer`, `unexplored_layers`) at every wave:
  - **Single-layer focused waves**: Dedicate all 3 branches of a wave to the same target layer (`plan.layer`) along orthogonal mechanisms or failure-driven refinements — avoid scattering `L1`, `L3`, `L5` across one branch each.
  - **Minimum exploration depth (`>= 6` evaluated trials per applicable layer)**: Spend at least 2 full waves (`>= 6` non-INVALID evaluated trials) per applicable layer before declaring it saturated, unless 1 full evaluated wave + hardware telemetry clearly confirms zero remaining headroom.
  - **Mandatory near-miss follow-up**: Whenever a candidate yields meaningful speedup (`>= 1.03x`) but triggers a correctness or tail-latency rejection (`ndcg_at_10_regression`, `query_p95_ms_regression`, `top1_regression`, `grad_norm_regression`), stay on that same layer next wave to fix the regression while keeping the speedup.
  - If `gpu_util_mean_pct < 75%` or `power_wall_ratio < 0.65` in training/dense workloads, prioritize **`L1`/`L3` in `_pipeline/*.py`** alongside model code to eliminate data-loading/H2D/scheduler starvation first.
  - Once GPU util is high or per-kernel launch/memory-bandwidth dominates and lower layers complete thorough exploration, dynamically escalate to **`L4`–`L6`** (private `@triton.jit` fused kernels or `<package>/_myinfra_kernels/*.py`).
  - Before returning `action: "stop"`, verify every high-leverage applicable layer in `L1`–`L6` has either been thoroughly evaluated (`layers_evaluated`) or explicitly justified as infeasible under the invariant hardware/correctness contract.
