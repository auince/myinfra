---
name: torch-compile-and-cuda-graphs
description: Systematic L3 optimization with torch.compile modes, dynamic shape bucketing, graph-break elimination, cold-start vs steady-state budgeting, and static CUDA Graph capture.
roles:
  - director
  - optimizer
tags:
  - torch-compile
  - cuda-graphs
  - L3
  - graph-optimization
---

# `torch.compile` & CUDA Graph Optimization (`L3`)

Use compilation and graph capture deliberately when Python dispatch or small-kernel launch overhead dominates runtime, avoiding compilation thrashing on dynamic shapes.

## 1. Choosing the Right `torch.compile` Mode
- **Fixed-shape vision / dense workloads (`ResNet-18`, fixed-batch CNNs, static encoders)**:
  - Try `torch.compile(model, mode="reduce-overhead")` (enables CUDAGraphTrees) or `mode="default"` / `mode="max-autotune-no-cudagraphs"`.
  - Beware **warmup/compile time vs benchmark window**: in end-to-end timed loops (where `stamp()` starts before step 1), compilation time is included inside elapsed time! Ensure Inductor compilation + autotuning finishes fast enough (<5–10% of loop time) that **total** elapsed time including compile drops cleanly, OR favor targeted `fullgraph` hot-block compilation over compiling the entire dynamic outer trainer.
- **Variable-length LLM / LoRA / Embedding workloads**:
  - Recompiling for every distinct sequence length (`256..4096`) destroys throughput! Use `dynamic=True` and avoid `.item()`, data-dependent `if tensor.sum() > 0:`, or `torch.nonzero` inside compiled regions.
  - Keep `use_reentrant=False` gradient checkpointing and LoRA hooks compatible — test one targeted hot module (e.g. MLP/RMSNorm/head) before wrapping an entire `PeftModel`.

## 2. Eliminating Graph Breaks & Recompilation Triggers
- Remove scalar D2H transfers (`.item()`, `print(tensor)`), Python `list` conversions inside `forward()`, and dynamic shape assertions in hot loops.
- Pad or bucket variable sequence lengths to a small set of deterministic powers/multiples (within exact loss/attention mask parity) so Inductor/CUDA-Graph pools reuse compiled plans instead of re-capturing every batch.

## 3. Manual CUDA Graphs (`torch.cuda.CUDAGraph`)
- Best for deterministic-shape inference/decode steps (`BS=1` decode, fixed spatial CNN val batches, fixed-shape scoring GEMMs).
- Pre-allocate static input/output buffers on device, warm up >=3 iterations on a side stream to stabilize cuBLAS/cuDNN workspace handles, then `with torch.cuda.graph(g): ...`, updating static buffers via `.copy_()` before `g.replay()`.
- Never mix random host callbacks or dynamic tensor allocations inside a captured graph.
