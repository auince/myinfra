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
High busy time with low power can reflect collective waits, tiny launches, or a latency-sensitive phase. Check rank timelines, effective configuration and phase durations before choosing an intervention.
Low busy time can reflect input stalls, synchronization or a light load. Measure queue and transfer time separately.
Memory controller activity measures time busy. Use measured bytes and elapsed time for bandwidth, and operation counts for arithmetic intensity.
A telemetry heuristic suggests an experiment. Verify the actual path and the task metric using paired trials. Dispatch only if evidence and resources justify an independent branch.
