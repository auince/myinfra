---
name: llm-inference
description: In-place optimization patterns for autoregressive LLM inference across Transformers and vLLM (KV cache, RoPE/RMSNorm/SwiGLU fusion, generation loop, continuous batching, exact greedy parity).
roles:
  - director
  - optimizer
tags:
  - llm
  - inference
  - transformers
  - vllm
  - kv-cache
---

# LLM Inference Optimization Skill

Focus on end-to-end prefill and autoregressive decode throughput (TPOT, TTFT, mixed-length goodput) while preserving **exact greedy token-ID equivalence** across all prompt buckets:

1. **Decode-Loop & Host Overhead**
   - Eliminate per-token CPU tensor syncs (`.item()`, scalar D2H transfers), redundant mask construction, position-ID recomputation, and dynamic shape reallocations inside `generation/utils.py` and model forward loops.
2. **KV-Cache Management**
   - Avoid repeated `torch.cat` growth on every decode step when preallocation / slice-update or contiguous cache reuse preserves identical cache layout and numerical results.
   - Guard carefully against breaking multi-layer / GQA / hybrid attention state (`cache_utils.py`, `DynamicCache`).
3. **Kernel & Math Path Fusion**
   - Fuse RMSNorm + residual, RoPE `cos`/`sin` slicing/application without unnecessary `.to(float32)` round-trips unless numerical equivalence requires it, and QKV/gate-up projections using contiguous views or Triton kernels.
   - Match token IDs under the declared decoding policy. Report output-length distribution, early EOS and valid latency samples. Long decode claims require real long completions in the measured set.
4. **Online Serving & Continuous Batching**
   - Optimize mixed short/medium/long prompt scheduling, KV block lookup/copy overhead, and sampling/logits processor overhead without changing sampling parameters or prefix-cache semantics.
