---
name: action-ladder
description: L0->L4 optimization ladder, confirming ablations, straggler/GC/NUMA comm checks, and torch.compile poisoning defense.
scope: generic
---

# Action Ladder (`L0 -> L4`) & Confirming Ablations

Operate in single-variable iterations bounded to <= 30 minutes per round, comparing every candidate against the **original frozen baseline** (not the previous candidate) behind a default-off toggle.

## 1. The `L0 -> L4` Action Ladder

Always exhaust lower-risk levels for a given bottleneck before escalating; **never skip `L0`/`L1` to write `L4` custom kernels**:

- **`L0` — Config & Runtime Switches**: Existing engine flags, env variables, batch/bucket budgets, precision/dtype/layout flags, pinning/NUMA/GC policy.
- **`L1` — Library & Backend Selection**: Switch attention/GEMM/sampler/collective backends or activate an existing `Fast-Path Inventory` path blocked by a guard.
- **`L2` — Bounded Parameter Sweep**: Small, pre-registered sweep (2–6 points) over tile/chunk/bucket/prefetch sizes.
- **`L3` — Graph, Python & Dataflow Restructuring**: Varlen packing, CUDA Graph capture bucketing, selective activation checkpointing adjustments, async offload, host-sync removal.
- **`L4` — Custom Kernels**: Fused Triton/CUDA kernels only after `Fast-Path Inventory` deduplication and `kernel_util.py` + bytes-model evidence confirm an unmet opportunity.

## 2. Confirming Ablations Before Investing Effort

1. **High tail latency / idle gaps**: Align GPU kernel busy time vs wall clock; check `.item()` syncs, `graph miss`, and `short` (< 5 us) kernel share before rewriting ops.
2. **Suspected "fast-path installed but inactive"**: Verify expected fused kernel symbol appears in trace; check dtype/stride/alignment guards and `torch.compile` health.
3. **Suspected communication bottleneck**: **Hard rule — check straggler rank, manual GC, and NUMA first**:
   - Measure single-rank wall time at identical `per_rank_batch` to detect slow ranks.
   - Disable automatic Python GC (`gc.disable()`) and invoke `gc.collect()` only at step boundaries to rule out asymmetric GC stalls across ranks.
   - Verify CPU/memory NUMA affinity against GPU PCI locality before tuning NCCL/IPC/all-reduce.
4. **Data or checkpoint stalls**: Cache one real batch in memory to isolate `next(it)` I/O time from compute; compare warm vs cold page cache.

## 3. `TorchDispatchMode` / SAC `torch.compile` Poisoning Defense

- Selective Activation Checkpointing (SAC) or custom `TorchDispatchMode` wrappers can **permanently poison** `torch.compile`, causing silent fallback to eager mode or hitting `recompile_limit=8`.
- Confirm health with `TORCH_LOGS=recompiles,graph_breaks`, isolate dispatch modes outside compiled regions, bucket dynamic sequence lengths, and verify zero window-internal recompilations.
