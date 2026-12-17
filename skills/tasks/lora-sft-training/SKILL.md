---
name: lora-sft-training
description: PEFT LoRA supervised fine-tuning optimization on variable-length multi-turn conversations (padding reduction, Flash/SDPA attention, fused cross-entropy/LoRA projections, NLL & reload parity).
roles:
  - director
  - optimizer
tags:
  - training
  - sft
  - lora
  - peft
  - transformers
---

# LoRA Supervised Fine-Tuning (SFT) Skill

Optimize effective **supervised tokens/s** on variable-length conversational data without altering effective batching, label masking, precision, or converged NLL:

1. **Variable-Length Padding & Attention Overhead**
   - Multi-turn dialogue datasets span 256–4096 tokens. Optimize collate/attention mask preparation, KV/mask slicing, and length-homogeneous micro-batching (preserving global optimizer step updates and masked target token counts).
2. **PEFT LoRA Forward & Backward**
   - Eliminate redundant `.to(dtype)` casts, contiguous copies, and dropout overhead in `LoraLayer` / linear wrappers when `lora_dropout == 0`; fuse scaling (`scaling * B(A(x))`) cleanly.
3. **Cross-Entropy Loss & Gradient Accumulation**
   - Pass labels to the model. For an external loss, call observed_loss(loss_fn, output.logits, labels) with the original output tensor and unshifted targets. Perform contiguous conversion or causal shifting inside loss_fn. Backpropagate once before the optimizer step. This lets the driver verify actual targets and gradient flow.
   - Avoid materializing unnecessary full float32 copies of `[B, T-1, V]` logits; fuse shift/ignore-index cross-entropy reductions while matching reference supervised NLL and reload equivalence strictly.
4. **Correctness, Pipeline Co-Optimization & L5/L6 Escalation**
   - Report true non-padding supervised tokens separately from total input tokens; validate held-out supervised NLL, LoRA adapter reload equivalence, and training loss/grad trajectory.
   - When `_pipeline/sft_lora_pipeline.py` is in `targets`, co-optimize batching/packing (grouping micro-batches by length or packing without altering global step effective updates), `AdamW(fused=True)` / `foreach=True`, `torch.amp.autocast`, and selective `torch.compile` inside `_pipeline/sft_lora_pipeline.py`, alongside in-place `peft/tuners/lora/layer.py` / private `@triton.jit` LoRA projection & norm kernels (`L5`/`L6`).
