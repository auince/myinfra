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

Extract precision-safe hardware throughput gains without tripping MyInfra's Stage-1/Stage-2 divergence gates (`loss_regression`, `grad_norm_regression`, `top1_regression`, `nDCG` drop, greedy token-ID mismatch).

## 1. Know Each Hardware Capability Before Changing Precision
- **Pascal (`sm_61`, e.g., TITAN Xp)**: Only FP32 has full-rate native throughput; **no native BF16/TF32 Tensor Cores**, and FP16 arithmetic is low-rate (except `dp4a` INT8). Do NOT blindly enable `bfloat16` autocast on `sm_61`! Even FP16 autocast on `ResNet-18` requires strict `loss`/`top1` parity verification (keep softmax, cross-entropy, BatchNorm, and weight master copy/optimizer update in FP32; consider whether `GradScaler` or FP32 loss prevents divergence).
- **Ampere/Ada (`sm_80`/`sm_86`/`sm_89`, e.g., 4070 Ti SUPER / 4090 / L40)**: Full native BF16 & TF32 Tensor Cores. If a model already runs in `bfloat16` (e.g. LoRA SFT / Qwen3), keep compute in `bfloat16` end-to-end and avoid redundant `.float()` upcasts on entire `[B, T, hidden]` activations unless needed for final loss/softmax/RMSNorm variance. If an FP32 model runs on Ada/Ampere, test `torch.set_float32_matmul_precision("high")` carefully against accuracy/drift tolerances.

## 2. Numerical Stability Checklist
- **Preserve FP32 reductions**:
  - Softmax, LogSoftmax, Cross-Entropy, RMSNorm/LayerNorm mean & variance, L2 `normalize`, and reward/loss reductions across micro-batches MUST accumulate in `float32`.
- **Keep gradient norms consistent (`SFT` / `GRPO`)**:
  - Changing gradient accumulation order or replacing stable shifted softmax with unshifted exponentials can shift `grad_norm` beyond tolerance even when `loss` looks close. Keep mathematically stable reductions (`x - x_max`) and FP32 grad clipping norms (`clip_grad_norm_`).
- **Exact greedy token-ID parity (`LLM` / `vLLM`)**:
  - In greedy decoding (`temperature=0`), near-tie logits mean naive reordering of reductions across attention heads or matmul precisions can flip one token and cascade into `inputs_mismatch` / `exact` mismatch. Keep standard reduction order or verify bit-stable FP32 logit selection (`argmax`).
- **PEFT Reload & Weight Integrity**:
  - Never alter `state_dict` parameter names, `LoRA` scaling factors, or dtype of saved adapter weights; reloaded models must reproduce identical logits (`atol=1e-4, rtol=1e-4`).
