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
Use the layers as a vocabulary for independent changes. Pick only applicable mechanisms, and actively explore deep optimization headroom rather than stopping defensively:
- **First PASS is a stepping stone, not convergence**: A modest initial Stage-2 PASS (e.g. `1.02×–1.05×` from one layer) establishes a stronger incumbent parent — keep searching and compounding orthogonal mechanisms across applicable layers (`L1` pipeline/sync, `L2` precision/algebra, `L3` compile/graph/engine, `L4` layout/subgraph, `L5` Triton/autograd fused operators, `L6` architecture-tuned kernels) as long as measurable hardware or phase headroom remains.
- **Systematic Near-Miss Refinement**: When a candidate delivers substantial speedup (e.g. `>= 1.05×` or well above current best) but fails a repairable constraint (accuracy/recall/NLL drift, tail P95 regression, or `inconclusive_speedup` / `unstable_baseline`), follow up in the next wave to diagnose and fix the failure (FP32 accumulation, exact order/tie preservation, preallocation/warmup) rather than abandoning the mechanism or declaring convergence.
- **High Bar for `stop_kind`**: Only declare `converged` after orthogonal applicable mechanisms (including both `_pipeline/*.py` and model/kernel targets when authorized) have been experimentally evaluated on top of the best parent and show diminishing returns, supplying exact Stage-2 confirmed IDs in `evidence_ids`. Never declare `blocked` simply because 1–2 branches failed static validation or abstained while other authorized files/layers remain untested or in-flight trials have not yet completed.
- **Prefer Verifiable Experiments over Premature `skip`**: Use `action: "skip"` only when the assigned mechanism is genuinely infeasible under the contract. An unverified (`null`) capability in controller metadata is a cue to test cleanly on the leased worker with a portable fallback, not a reason to abstain.
- Compare time left, measured cost per intervention, estimated payoff, uncertainty and dependencies; check pending work (`inflight_nodes`) before proposing overlapping experiments, and explain convergence or blocked evaluations strictly with verified node evidence.

## 跨波次记忆

- 结合 `context_memory.tier2_summary` 的里程碑和死胡同与 `tier3_long_term` 跨运行经验，核对当前源码和硬件后再采用；不要重复已证伪路径，也不要覆盖权限或裁判。
