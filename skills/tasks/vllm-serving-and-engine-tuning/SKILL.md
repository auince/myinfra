---
name: vllm-serving-and-engine-tuning
description: EngineArgs runtime tuning in _pipeline/vllm_serve_pipeline.py combined with in-place vllm model/attention/norm fusion, compilation caching, and greedy parity adapted from vllm-skills and TensorRT-LLM.
roles:
  - director
  - optimizer
tags:
  - vllm
  - inference
  - serving
  - L3
  - L5
---

# Serving and engine tuning

Read the declared arrival pattern, output constraints, cache policy, concurrency and SLO before comparing engine settings, and explore all contract-safe orthogonal axes deeply before stopping:

1. **L3 Engine, Compile & CUDA Graph Tuning (`_pipeline/vllm_serve_pipeline.py`)**
   - Inspect the installed vLLM `EngineArgs` / `CompilationConfig` schema (via `query_source_window`) before editing `engine_options`: test valid CUDA Graph capture modes (e.g., `cudagraph_mode`), compilation cache reuse, `disable_log_stats=True`, and scheduling/prefill-chunking budgets while keeping the driver-owned model, seed, length limits, and `enable_prefix_caching` policy strictly intact.
2. **L1 / L4 Model Forward Overhead (`vllm/model_executor/models/*.py`)**
   - Eliminate per-step dynamic metadata work on hot decode paths: precompute static head/split dimensions on module init (avoiding dynamic floor division or fresh split lists per token/layer), skip unnecessary pipeline-parallel or auxiliary hidden-state gathering on single-rank (`pp_size == 1`) paths with full fallback preserved, and remove graph-break conditionals inside attention/MLP forward passes.
3. **L5 / L6 Fused Decode & Norm/RoPE Operators (`sm_70+`)**
   - When `compute_cap >= 7.0` and `target_triton_version` is present, fuse short memory-bound decode sequences (QK-Norm + RoPE, RMSNorm + residual add, SwiGLU) using private `@triton.jit` kernels (via `try: import triton; import triton.language as tl except ImportError: triton = None; tl = None` + clean portable fallback) with FP32 reductions and exact target-dtype rounding so greedy output tokens match the baseline bit-for-bit.
4. **Anti-Premature-Block & Verification Discipline**
   - Measure each concurrency and cold/warm phase separately; verify exact request identities, output digests, actual prefill/decode counts, EOS behavior, and P95 TTFT/TPOT.
   - If batch-composition or chunked-prefill changes cause minor BF16 rounding differences (`exact_mismatch`), **do not stop `blocked`** — immediately pivot to numerically invariant optimizations (CUDA Graph mode, host/logging elimination, static forward views, FP32-exact fused Triton kernels) across the remaining authorized targets.
