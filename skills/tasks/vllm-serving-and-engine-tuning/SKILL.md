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

# vLLM Serving & Engine Tuning Skill (`L1`–`L6`)

Co-optimize both the vLLM engine runtime configuration (`_pipeline/vllm_serve_pipeline.py`) and the in-place model forward/kernels (`vllm/model_executor/models/*.py`) while preserving exact greedy token-ID parity across all prompt buckets (`BS=1` and `BS=4`).

## 1. Engine & Scheduler Configuration (`_pipeline/vllm_serve_pipeline.py`)
When `_pipeline/vllm_serve_pipeline.py` is in `targets`:
- Keep the exact `LLMEngine` public behavior (`max_model_len=4352`, `enable_prefix_caching=False` when prefix-caching disabled by spec, `seed=42`, deterministic greedy output) intact.
- Safe high-impact engine levers to test via ablation:
  - **`max_num_batched_tokens`**: Raise from small defaults so mixed-length prefills (`256..4096`) pack cleanly in chunked prefill rather than fragmenting across scheduler steps.
  - **`enable_chunked_prefill`**: Prevent long prompt prefills (`2048–4096`) from stalling concurrent decode requests in `BS=4`, sharply cutting P95 TTFT/TPOT tail latency.
  - **`gpu_memory_utilization`**: Maximize KV-cache block headroom (e.g. `0.90–0.92` when free VRAM allows) without triggering OOM; reduce `max_num_seqs` overhead if unnecessary.
  - **`compilation_config` / `enforce_eager` / `disable_log_stats`**: Reduce scheduler Python stats logging (`disable_log_stats=True`), verify CUDA graph capture vs eager overhead on the hardware GPU.

## 2. In-Place Model & Kernel Optimization (`vllm/model_executor/models/`)
- **Eliminate per-step Python & tensor churn**: Pre-bind RoPE cos/sin slices, remove redundant `.contiguous()` / metadata copies in `forward()`, avoid unnecessary intermediate slices in GQA/MLP layers.
- **Custom Triton fusion (`L5`/`L6`)**: Put private `@triton.jit` helpers (`_fused_...`) or `<package>/_myinfra_kernels/` modules to fuse RMSNorm + residual, RoPE + norm, or SwiGLU gate/up epilogues if active vLLM path falls back to eager PyTorch ops.
- **Strict Parity Gate**: Greedy decoding (`temperature=0`) compares exact output token digests (`1_exact`, `4_exact`) and total output tokens across `BS=1` and `BS=4`. Any precision tweak or fusion that changes even one token ID is rejected immediately — keep reductions FP32-safe and reduction order stable.
