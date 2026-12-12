---
name: kernel-utilization-analysis
description: Analyze Kineto and nsys SQLite GPU traces for SM coverage, short/under-filled/tail/bw-poor flags, short-kernel chains, and plateau veto.
scope: generic
---

# Offline kernel diagnosis

Use a completed Kineto JSON or gzip file, or a standalone SQLite export from
Nsight Systems with CUDA graph nodes when available. Keep profiling separate
from benchmark timing. The script reads files only. Supply device specifications
from the task when trace metadata is incomplete.

```sh
python3.11 skills/kernel-utilization-analysis/scripts/kernel_util.py trace.json.gz \
  --device 0 --start-ms 100 --end-ms 500 --top 20 --top-chains 5 \
  --bytes-model bytes.json --out report.md --json report.json
```

- Select a device explicitly on multi-device traces. Untagged launches are
  excluded and counted. Add `--stream`, `--graph-id` and `--graph-node-id`
  to intersect filters. Windows use launch starts in [start, end) relative
  to the first launch of the selected device. Durations include the full launch.
- Compare summed durations with the union of kernel intervals and their outer
  span. Concurrent streams can make the sum exceed the span. Check missing
  stage, module and op labels before attributing a hotspot to host code.
- Classes group one kernel name and grid shape. Median duration below 5 µs
  flags a short class. The short share sums individual durations below 5 µs.
  Grid blocks divided by SM count estimate coverage. Values below 0.5 flag
  under-fill and values between 1 and 1.5 flag a tail. Missing grid or SM
  data contributes separately to unknown time. All shares use kernel time.
- Override `--sm-count` and `--peak-bw-gbs` only with verified inputs.
  For a model such as `[{"match":"^A$", "bytes":400000}]`, estimated GB/s
  equals modeled bytes divided by median µs and 1000. The existing
  `bw-poor` heuristic flags estimates below 30% of peak. Grid and byte
  estimates cannot establish measured SM occupancy or memory traffic.
- Inspect repeated contiguous launches within a stream. Defaults allow
  durations up to 20 µs, gaps up to 10 µs and lengths 3 through 16.
  Match names and grid shapes in order. Chains rank by cumulative duration.
  The combined share counts each event once. Compare unrounded shares. Limits affect display only. Zero shows all and the chain limit
  defaults to the class limit.

Exit 2 and `unverified` indicate unusable evidence. Exit 0 means a diagnostic
was produced. The existing warnings cover short time at least 10%, three
short classes with at least 1% each, under-fill time at least 15%, a repeated
chain at least 5% or two recurring chains. They can block a plateau claim.
Even without a warning the claim remains unverified. Check the attempt log,
missing attribution, workload identity and trace coverage with the reviewer.
This report grants no benchmark or correctness verdict.
