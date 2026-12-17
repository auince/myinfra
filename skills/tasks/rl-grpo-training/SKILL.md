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
   - When telemetry shows high SM utilization (`>= 75%`) with low power wall ratio (`< 0.35`) and low memory controller utilization (`< 15%`) while `steady_generate_s` accounts for > 85% of step time under multi-GPU FSDP2 (`reshard_after_forward=true` over PCIe), prioritize eliminating per-token FSDP2 parameter `all-gather`/`reshard` spin and verify generation-time `use_cache` status under `gradient_checkpointing=true` (re-enabling KV cache only within generation scope and restoring training state cleanly).
2. **Logprob, Entropy & Loss Computation**
   - `chunked_logprob` and `logprob_entropy` often allocate massive `[B, T, V]` float32 logits temporaries. Optimize via online chunked softmax / Triton fused log-softmax+entropy keeping float32 accumulation stability and zero loss/gradient drift.
3. **Training Step, FSDP/DDP & Checkpointing**
   - Overlap communication/gradient reduction where safe, minimize optimizer/cast buffers, preserve original user reward function, optimizer (`optim`), `beta`, precision, and gradient accumulation semantics strictly.
   - For PyTorch FSDP2 (`torch.distributed.fsdp.FSDPModule`), use the real public API (`module.set_reshard_after_forward(False)` / `module.unshard()` / `module.reshard()`) and inspect real state fields (e.g., checking `post_forward_mesh_info` or tracking the explicit target boolean state) rather than guessing private attributes like `_fsdp_param_group.reshard_after_forward`.
   - **No silent no-op wrappers**: never wrap FSDP2 or generation hooks in broad `try ... except AttributeError: continue` that silently leaves the target list empty (`saved = []`); verify targeted modules are actually matched and modified, and always restore original reshard, KV cache, and gradient checkpointing state in `finally:` so training semantics and peak VRAM remain intact.
4. **Validation Hygiene**
   - Every candidate must satisfy loss relative diff, gradient norm relative diff, peak VRAM overhead limits, non-zero gradient progression, and isolated overlay provenance before promotion.
