---
name: dense-embedding-retrieval
description: Dense bi-encoder embedding indexing and retrieval optimization covering length-sorted dynamic padding, fused pooling/normalization, batched Top-K scoring, and nDCG@10/Recall@100 parity.
roles:
  - director
  - optimizer
tags:
  - retrieval
  - embedding
  - rag
  - inference
---

# Dense Embedding & Retrieval Optimization Skill

Optimize **corpus indexing throughput (docs/s)** and **online query P95 latency** while preserving **exact nDCG@10 and Recall@100** against uncached full-corpus evaluation:

1. **Dynamic Length-Sorted Batching**
   - Sorting corpus passages by token length inside indexing batches (and restoring exact index order afterwards) slashes transformer attention padding FLOPs and DRAM reads dramatically without changing a single embedding vector beyond floating-point tolerance.
2. **Encoder Forward, Pooling & L2 Normalization**
   - Fuse attention projection / RoPE / RMSNorm / last-token or mean pooling + `F.normalize` cleanly without allocating extra full-sequence hidden copies (`return_dict=False`, disable unused gradient tracking via `inference_mode`).
3. **Index Layout & Batched Similarity Search**
   - Store corpus vectors contiguously in GPU/pinned FP16 (`[N, D]`) and execute batched `matmul` + `torch.topk` over large shards rather than Python per-query loops or uncoalesced copies; never cache final query-to-doc answers across benchmark repeats.
4. **Correctness Gate, Pipeline Co-Optimization & L5/L6 Kernel Escalation**
   - Every candidate must cover 100% of evaluation corpus documents and test queries and match reference `nDCG@10` / `Recall@100` within strict numerical tolerance.
   - When `_pipeline/embed_retrieval_pipeline.py` is in `targets`, optimize `prepare_model` (e.g. SDPA/FlashAttention backend, `torch.compile`, `inference_mode`) and `encode_corpus` (length-sorted micro-batching with exact index restoration, larger GPU batch sizes within VRAM budget, vectorized pooling/L2 normalize) in `_pipeline/embed_retrieval_pipeline.py`, and escalate to `L5`–`L6` private `@triton.jit` fused RMSNorm+Residual / RoPE / SwiGLU kernels in `modeling_qwen3.py` or `transformers/_myinfra_kernels/`.
