---
name: kernel-utilization-analysis
description: Analyze Kineto and nsys SQLite GPU traces for SM coverage, short/under-filled/tail/bw-poor flags, short-kernel chains, and plateau veto.
scope: generic
---

# Kernel Utilization Analysis (`scripts/kernel_util.py`)

Use `scripts/kernel_util.py` (pure Python 3.11 stdlib) during Stage->Module->Op->Kernel profiling to quantify GPU saturation, roofline bandwidth floor, repeated short-kernel chains, and whether an optimization plateau claim is valid.

## 1. CLI Usage

```sh
# PyTorch Kineto Chrome trace (.json or .json.gz)
python3 skills/kernel-utilization-analysis/scripts/kernel_util.py trace.json.gz \
  --sm-count 142 --peak-bw-gbs 864 \
  --start-ms 100 --end-ms 500 \
  --bytes-model bytes_model.json \
  --out report.md --json report.json

# Nsight Systems SQLite export (captured with --cuda-graph-trace=node)
nsys export --type sqlite --output trace.sqlite trace.nsys-rep
python3 skills/kernel-utilization-analysis/scripts/kernel_util.py trace.sqlite \
  --device 0 --out report.md --json report.json
```

Key flags:
- `--device N`: Select GPU device index.
- `--sm-count S`, `--peak-bw-gbs B`: Override hardware lookup table (`L40`/`L40S` = 142 SMs & 864 GB/s, `H100` = 132 SMs & 3350 GB/s, `H200` = 132 SMs & 4800 GB/s, `A100` = 108 SMs & 2039 GB/s, `B300` = 8000 GB/s).
- `--start-ms A --end-ms B`: Filter window in milliseconds relative to `min(start)`.
- `--short-us 5`: Threshold for `short` kernel median duration.
- `--chain-kernel-us 20 --chain-gap-us 10 --min-chain 3 --max-chain 16`: Repeated short-kernel chain mining parameters.

## 2. Per-Kernel Classification & Flags

- **`sm_coverage = median_blocks / sm_count`**, **`waves = ceil(median_blocks / sm_count)`** (on L40, compare against 142 SMs).
- **`short`**: `median_us < --short-us` (default `5 us`). Launch/dispatch overhead often dominates.
- **`under-filled`**: `sm_coverage < 0.5` (under half of GPU SMs active).
- **`tail`**: `1.0 < sm_coverage < 1.5` (partial final wave leaves SMs idle during the tail wave).
- **`bw-poor`**: Requires `--bytes-model FILE` (`[{"match": "<regex>", "bytes": <int>, "flops": <opt>, "note": "<opt>"}]`). Flags kernels whose achieved bandwidth `bytes / (median_us * 1000)` is `< 0.30 * peak_bw_gbs`.

## 3. Repeated Short-Kernel Chain Miner

Groups kernels by stream, extracts contiguous runs where every kernel has `dur <= --chain-kernel-us` and inter-kernel gap `next.start - prev.end <= --chain-gap-us`, mines non-overlapping sequences of length `--min-chain`..`--max-chain` occurring `>= 2` times, deduplicates strict sub-sequences and cyclic rotations, and ranks by cumulative time (`us`).

## 4. Plateau Veto Rule

Never declare optimization plateau while `plateau_veto.vetoed` is `True`:
- `short_time_pct >= 10%` or `>= 3` major short kernel classes (`>= 1%` each), OR
- `under_filled_time_pct >= 15%`, OR
- `>= 1` repeated short-kernel chain `>= 5%` of kernel time, OR `>= 2` recurring chains.
