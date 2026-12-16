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
   - Low `power_wall_ratio` paired with low GPU utilization usually indicates host Python overhead, synchronous D2H/CPU syncs, dataloader/JPEG decode starvation, tiny fragmented kernel launch gaps, or collective/barrier stalls — **do not stop early while these gaps remain**.

2. **Memory-Bandwidth-Bound, Low-Batch, Single-Request, or Edge Latency Workloads (BS=1 Decode, Streaming Inference)**
   - Bottleneck is DRAM bandwidth (bytes transferred per token/frame) or launch overhead rather than ALU saturation; an optimization that eliminates redundant tensors, fuses elementwise chains, or cuts KV traffic can simultaneously **improve TPOT/FPS AND reduce power draw**.
   - Judge convergence by effective bandwidth saturation, steady-state TPOT/TTFT/RTF/FPS gains across Stage-2 confirmation, and diminishing marginal returns rather than forcing power draw toward TDP.

3. **Online Serving Under SLO / Mixed Concurrency (vLLM / Continuous Batching)**
   - Evaluate goodput under latency SLOs and concurrency headroom; ensure batch scheduler overhead and KV-cache paging do not stall active slots between prefill/decode steps.
