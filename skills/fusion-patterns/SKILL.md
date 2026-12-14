---
name: fusion-patterns
description: Fuse memory-bound chains between GEMMs first, register fake/meta and autograd custom ops, and enforce FP32-safe reductions.
scope: generic
---

# Kernel Fusion Patterns (`L4` Engineering Rules)

Only enter `L4` custom kernel development after confirming via `Fast-Path Inventory` and `kernel_util.py` that no `L0-L3` solution eliminates the bottleneck.

## 1. Fuse Between GEMMs, Not Inside GEMMs Initially

- **Target memory-bound chains between GEMMs first**: Residual + RMSNorm/LayerNorm, QK-Norm + RoPE + KV cache store, gated activations (SwiGLU), and chunked logprob/entropy/loss reductions.
- Avoid fusing epilogues/prologues directly into GEMM mainloops initially; GEMM TensorCore pipelines are fragile to register pressure and shape specialization.
- Before writing a custom kernel, remove redundant `.contiguous()`, `.to()`, and unnecessary layout transposes, and check `--bytes-model` to confirm global memory traffic reduction justifies fusion.

## 2. Mandatory PyTorch Custom Op Registration

Every new CUDA/Triton kernel used in PyTorch models must:

1. **Register a PyTorch custom op (`torch.library.custom_op` / schema)** with complete **`register_fake` (`meta`)** shape/dtype/stride inference so `torch.compile` never suffers graph breaks or silent eager fallback.
2. **Register explicit `autograd` backward** (or `register_autograd` + setup context) when used on any tensor with `requires_grad=True`.
3. **Track guard fallback counts**: Maintain an explicit counter whenever alignment, head_dim, contiguous stride, or dtype guards fall back to the reference path.

## 3. Bitwise & Numerical Reduction Safety

- **Accumulate reductions in FP32**: Even when inputs and outputs are pure BF16, all sums, variances, RMS norms, softmax `max`/`sumexp`, logprob reductions, and loss accumulators must execute in **FP32** before casting back to BF16.
- **No silent precision downgrade**: Preserve input/weight/KV dtypes strictly per `WorkloadSpec.precision_policy`.
- **Optional first-call runtime assertion for `N0`**: When a custom kernel claims `N0` bitwise equivalence, support an optional first-call comparison against the reference op with automatic safe fallback on mismatch.
