---
name: tiered-profiling
description: Four-tier Stage->Module->Op->Kernel attribution, anti-sync hygiene, hotspot classification, and RmProfilingAdminOnly=1 fallback.
scope: generic
---

# Tiered Profiling (`Stage -> Module -> Op -> Kernel`)

Never guess bottlenecks from `nvidia-smi` utilization alone. Always drill top-down through four aligned tiers before proposing a change.

## 1. Four-Tier Attribution Workflow

1. **Stage**: Decompose end-to-end step or request wall time into discrete phases (data/tokenization, rollout/prefill/decode, queue wait, weight sync, forward, backward, optimizer, checkpoint/GC). Compare exposed wall time against actual GPU execution spans (Amdahl ceiling).
2. **Module**: Within the dominant stage, attribute time to Python/C++ modules (model blocks, attention wrapper, sampler, logprob/loss chunker, dataloader, collective launcher).
3. **Op**: Inspect PyTorch dispatcher / autograd / Inductor ops and host launch gaps (Python overhead, `.item()` syncs, `.contiguous()` copies, recompiles, dynamic-shape graph breaks).
4. **Kernel**: Run `kernel_util.py` on Kineto or `nsys` SQLite traces to estimate SM grid coverage, `short` (< 5 us), `under-filled` (< 50% SM), `tail`, roofline bandwidth (`--bytes-model`), and recurring short-kernel chains.

## 2. Anti-Sync Profiling Hygiene

- **Separate profiling from clean timing**: Never mix profiler traces, debug syncs, or extra Python hooks into formal benchmark timing windows.
- **Detect hidden host synchronization**: Look for `.item()`, `.cpu()`, `.numpy()`, `torch.cuda.synchronize()`, blocking H2D/D2H copies, or stream-wait stalls creating launch gaps between GPU kernels.
- **Check wall time vs GPU kernel union time**: A large `wall_span_us - gpu_busy_us` gap indicates host overhead, straggler rank imbalance, GC pauses, or communication waits rather than compute saturation.

## 3. Hotspot Classification (Mandatory 3-Way Triage)

Tag every major hotspot as exactly one of:

1. **Missed Fast-Path**: A fused kernel, CUDA graph, or optimized backend already exists in the `Fast-Path Inventory`, but is bypassed due to dtype/stride/contiguity guards, shape mismatch, or dispatch-mode poisoning.
2. **Config or Backend Mismatch**: Suboptimal runtime switch, attention/GEMM backend selection, CUDA graph bucket sizing, or async/worker configuration.
3. **Genuine Optimization Opportunity**: Confirmed by trace + bytes-model roofline after ruling out (1) and (2).

## 4. `RmProfilingAdminOnly=1` Fallback Protocol

When host kernel permissions set `RmProfilingAdminOnly=1` and non-root `ncu` hardware performance counters are unavailable:

- **Primary timeline & kernel analysis**: PyTorch Profiler (Kineto `.json`/`.json.gz`) and `nsys profile --cuda-graph-trace=node` exported via `nsys export --type sqlite`, analyzed with `kernel_util.py`.
- **Stage timing**: CUDA Event pairs around coarse stage boundaries (outside formal timing windows).
- **Power & clock telemetry**: NVML 200 ms sampling (power draw, temperature, SM clock, memory clock) to catch thermal/power throttling.
- **Provenance**: Explicitly record the hardware-counter restriction in telemetry metadata; never fabricate hardware PMU metrics.
