---
name: measurement-and-fingerprints
description: Target per_rank_batch freeze, 10% multi-window spread veto, B-C-B interleave, INVALID signatures, zero_token_requests, and NVML parity.
scope: generic
---

# Measurement Protocol & `INVALID` Run Fingerprints

Final verdicts come exclusively from the external harness (`check --final` + `accept.py`) running on frozen `bench/`, `numerics/`, and `task/` inputs.

## 1. Workload & Batch Integrity (`per_rank_batch` Rule)

- Freeze local load strictly at **`per_rank_batch = global_batch_size / target_world_size`**.
- Never enlarge local per-rank batch to fill unused device memory or improve compute-to-communication ratios; doing so alters operator shapes and bottlenecks (`N5` violation).
- Maintain exact token/step/request accounting: for inference, **`offered_requests == successful_requests + failed_requests + timed_out_requests`**.
- Always track **`zero_token_requests`** separately from 1-token completions (`TPOT` applies only to outputs with `>= 2` tokens).

## 2. Multi-Window Spread Veto & B-C-B Interleave

- **Single-run multi-window check**: Compute per-window throughput across contiguous measurement windows; if **`(max - min) / median > 10%`**, mark the entire run **`INVALID`** to prevent symmetric drift or noisy results from passing.
- **External `check --final` (B-C-B)**: Run three separate processes in **Baseline -> Candidate -> Baseline** order using an external evaluation marker inaccessible inside the sandbox.
- **Minimum speedup gate**: Use the frozen task's speedup rule within identical SLO and quality constraints. Missing bounds or evidence require review.

## 3. `INVALID` Run Signatures (Auto-Reject)

Scan every benchmark run for worst-case fallback signatures; hitting any signature invalidates the run:

- **`recompile_limit`** exceeded or window-internal `torch.compile` recompilation
- **`eager_fallback`**: compiled region silently falling back to eager execution (`TorchDispatchMode`/SAC poisoning or graph break)
- **`graph_miss`**: CUDA Graph capture skipped or replaying uncaptured fallback path
- **`attention_fallback`**: silent downgrade from fast attention backend to reference/math kernel
- **Precision/quantization violation**: unexpected non-policy dtype (e.g., implicit FP8/INT8 when pure BF16 is required)

## 4. NVML 200 ms Power/Clock Parity & Energy (`J/sample`)

- Sample NVML every **200 ms** during measurement windows: power draw (W), GPU temperature, SM clock (MHz), and memory clock.
- Verify baseline and candidate windows do not differ due to thermal/power-cap throttling bias.
- Report energy efficiency in **`J/sample`** (or `J/token`) alongside primary wall-clock throughput.
