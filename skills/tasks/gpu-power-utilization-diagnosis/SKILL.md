---
name: gpu-power-utilization-diagnosis
description: Hardware telemetry diagnosis for deciding optimization saturation vs launch, sync, memory-bandwidth, or data-pipeline starvation across different workload types.
roles:
  - director
  - optimizer
tags:
  - hardware
  - gpu
  - power-wall
  - utilization
  - diagnostics
---
# Diagnosing utilization

Compare counters for the same device, arm and phase. Establish healthy ranges from controls for this workload and record missing samples.

1. **Low `gpu_util` / Low `power_wall_ratio` (Host, I/O, or Launch Starvation)**:
   - Indicates host/I/O/Python dispatch/sync starvation or serialized CPU stages. Aggressively co-optimize `_pipeline/*.py` (async H2D prefetch, DataLoader `num_workers`/`pin_memory`/`persistent_workers`, length bucketing, eliminating `.item()`/`.cpu()` syncs) alongside `L3` graph capture / `torch.compile`.
2. **High `gpu_util` + Low `power_wall_ratio` + Low `mem_util` (Collective Spin or Tiny Launch Fragmentation)**:
   - Reflects collective wait spin or tiny fragmented kernel launches rather than real arithmetic saturation. Inspect phase timings, rank timelines, and effective configuration, then eliminate per-step collectives or fuse short op chains (`L3` CUDA Graph, `L4` subgraph fusion, `L5` Triton fusion).
3. **High `mem_util` Relative to `gpu_util` (Memory-Bandwidth Bound)**:
   - DRAM traffic dominates even at moderate or high SM utilization. Escalate to `L4` contiguous/`channels_last` layout and buffer reuse, and `L5`/`L6` Triton fused kernels to eliminate intermediate HBM round-trips.
4. **High `gpu_util` + High `power_wall_ratio` (Compute Saturated — Still Check Overhead)**:
   - Do not treat high power draw alone as complete saturation: verify `L2` redundant work/padding/recomputation elimination, `L3` epilogue fusion, and `L5`/`L6` non-GEMM tail/normalization fusion before concluding diminishing returns.
5. **Verification Discipline**:
   - A telemetry heuristic suggests concrete experiments; always verify the actual execution path and task metric through paired trials, and dispatch orthogonal branches via `dispatch` whenever active runs reveal actionable bottlenecks.
