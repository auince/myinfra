---
name: rl-grpo-training
description: End-to-end RL/GRPO training optimization covering rollout generation, logprob/entropy fused kernels, reward/KL computation, FSDP/DDP communication, and loss/gradient parity.
roles:
  - director
  - optimizer
tags:
  - training
  - grpo
  - trl
  - fsdp
  - triton
---

# RL / GRPO Training Optimization Skill

Prioritize bottlenecks using the measured phase profile across **rollout** and **policy optimization**:

1. **Rollout & Generation Phase**
   - Rollouts dominate wall time on long completions; reduce generation loop overhead, KV-cache fragmentation, and synchronization between distributed ranks while keeping exact rollout generation parameters and EOS behavior.
2. **Logprob, Entropy & Loss Computation**
   - `chunked_logprob` and `logprob_entropy` often allocate massive `[B, T, V]` float32 logits temporaries. Optimize via online chunked softmax / Triton fused log-softmax+entropy keeping float32 accumulation stability and zero loss/gradient drift.
3. **Training Step, FSDP/DDP & Checkpointing**
   - Overlap communication/gradient reduction where safe, minimize optimizer/cast buffers, preserve original user reward function, optimizer (`optim`), `beta`, precision, and gradient accumulation semantics strictly.
4. **Validation Hygiene**
   - Every candidate must satisfy loss relative diff, gradient norm relative diff, peak VRAM overhead limits, non-zero gradient progression, and isolated overlay provenance before promotion.
