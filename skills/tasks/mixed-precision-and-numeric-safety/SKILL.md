---
name: mixed-precision-and-numeric-safety
description: Hardware-aware mixed precision (autocast, FP16/BF16/TF32), FP32 reduction/loss/norm invariants, and strict numerical parity preservation across heterogeneous GPUs.
roles:
  - director
  - optimizer
tags:
  - mixed-precision
  - numerics
  - bf16
  - fp32
  - L2
---

# Mixed Precision & Numeric Safety Skill (`L2`)

Use the numerical contract to decide which changes are admissible.

## 1. Precision policy
- Identify the storage, compute, optimizer and reduction dtypes. Distinguish a parameter’s dtype from the effective compute dtype under autocast or sharding.
- Check each target worker for support. An unknown flag or an installed package alone is insufficient evidence. Preserve the current precision if changes are outside the task scope.
- Where permitted, benchmark one change at a time against the same inputs, updates and quality criteria. Include the cost of conversions and any extra memory.

## 2. Numerical Stability Checklist
- **Preserve FP32 reductions**:
  - Softmax, LogSoftmax, Cross-Entropy, RMSNorm/LayerNorm mean & variance, L2 `normalize`, and reward/loss reductions across micro-batches MUST accumulate in `float32`.
- **Keep gradient norms consistent (`SFT` / `GRPO`)**:
  - Changing gradient accumulation order or replacing stable shifted softmax with unshifted exponentials can shift `grad_norm` beyond tolerance even when `loss` looks close. Keep mathematically stable reductions (`x - x_max`) and FP32 grad clipping norms (`clip_grad_norm_`).
- **Exact greedy token-ID parity (`LLM` / `vLLM`)**:
  - In greedy decoding (`temperature=0`), near-tie logits mean naive reordering of reductions across attention heads or matmul precisions can flip one token and cascade into `inputs_mismatch` / `exact` mismatch. Keep standard reduction order or verify bit-stable FP32 logit selection (`argmax`).
- **PEFT Reload & Weight Integrity**:
  - Never alter `state_dict` parameter names, `LoRA` scaling factors, or dtype of saved adapter weights; reloaded models must reproduce identical logits (`atol=1e-4, rtol=1e-4`).
