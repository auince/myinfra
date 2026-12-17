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

# GPU Power & Utilization Diagnosis Skill

Interpret `gpu_telemetry` (`power_draw_w_mean`, `power_limit_w`, `power_wall_ratio`, `gpu_util_mean_pct`, `mem_util_mean_pct`) strictly according to the **physical regime of the target workload**:

1. **Compute-Bound Training & Large-Batch Dense Workloads (SFT, GRPO/RLHF, CNN Training, Large-Batch Detection/Embedding)**
   - Healthy peak regimes typically achieve high sustained SM residency (`gpu_util_mean_pct >= 85-95%`) and approach the thermal/power wall (`power_wall_ratio` moving substantially upward toward rated limits).
   - Low `power_wall_ratio` paired with low GPU utilization (`gpu_util_mean_pct < 75%`) usually indicates host Python overhead, synchronous D2H/CPU syncs, dataloader/JPEG decode starvation, tiny fragmented kernel launch gaps, or collective/barrier stalls — **do not stop early while these gaps remain**.
   - **Actionable routing**: Whenever `_pipeline/*.py` is in `targets`, co-optimize data loading (`num_workers`, `pin_memory`, `persistent_workers`), async `non_blocking` H2D prefetch, fused optimizers, `torch.compile`, and engine scheduler settings in `_pipeline/*.py` (preserving exact task data and judge semantics) — never box yourself into only editing model layers while host starvation persists. Conversely, when GPU utilization is high and model compute/memory dominates, escalate to `L4`–`L6` private `@triton.jit` kernels or `<package>/_myinfra_kernels/*.py`.

2. **Memory-Bandwidth-Bound, Low-Batch, Single-Request, or Edge Latency Workloads (BS=1 Decode, Streaming Inference)**
   - Bottleneck is DRAM bandwidth (bytes transferred per token/frame) or launch overhead rather than ALU saturation; an optimization that eliminates redundant tensors, fuses elementwise chains, or cuts KV traffic can simultaneously **improve TPOT/FPS AND reduce power draw**.
   - Judge convergence by effective bandwidth saturation, steady-state TPOT/TTFT/RTF/FPS gains across Stage-2 confirmation, and diminishing marginal returns rather than forcing power draw toward TDP.

3. **Online Serving Under SLO / Mixed Concurrency (vLLM / Continuous Batching)**
   - Evaluate goodput under latency SLOs and concurrency headroom; ensure batch scheduler overhead and KV-cache paging do not stall active slots between prefill/decode steps.

4. **Live In-Flight Inspection & Mid-Flight Dispatch (`live_observe` + `inspect`)**
   - Do not wait passively for long trials to finish before diagnosing bottlenecks. Upon receiving an in-flight `inflight_runs` check where `power_wall_ratio < 0.65` or `gpu_util_mean_pct < 75%` or `bottleneck_hint in ("memory_bandwidth_bound", "comm_or_launch_spin_bound")`:
     1. Trigger `action: "inspect"` with `query_memory_compute_profile` (`node_id`) and `query_process_and_log` to separate **DRAM memory-bandwidth bound** (`mem_util_mean_pct` elevated relative to `gpu_util_mean_pct`), **`comm_or_launch_spin_bound`** (high `gpu_util >= 75%` with `power_wall_ratio < 0.45` and `mem_util < 25%` — characteristic of NCCL/FSDP2 all-gather spin-waiting when `FSDP_RESHARD_AFTER_FORWARD=true` during autoregressive decode over PCIe, or tiny per-token launch stalls), and **host/launch starvation** (low `gpu_util` and low `mem_util`).
     2. Always check `runtime_config`, `distributed_config`, and fine-grained phase timings (`steady_generate_s` vs `steady_post_rollout_s`) in `profile` before hypothesizing unused backends; then use `query_source_window` with `"symbol"` (e.g., `"_generate_single_turn"`) on the running node's overlay to inspect the exact hotspot method.
     3. Immediately return `action: "dispatch"` with targeted orthogonal follow-up branches (`L4`/`L5` Triton/CUDA fusion & contiguous/channels_last layout for memory-bound steps; reducing per-step FSDP2/NCCL resharding/collectives or switching rollout gathering/graphs for `comm_or_launch_spin_bound`; `L1`/`L3` `_pipeline/*.py` async prefetch, batching, `torch.compile` for host/launch starvation) so optimizers start coding and queueing onto pooled GPUs in parallel while the active trial continues.
