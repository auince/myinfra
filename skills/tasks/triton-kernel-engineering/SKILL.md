---
name: triton-kernel-engineering
description: Correctness-first Triton (@triton.jit) kernel authoring rules adapted from huggingface/kernels and NVIDIA/TensorRT-LLM: FP32 reductions, masking, autotuning, PyTorch autograd integration, and MyInfra overlay placement.
roles:
  - director
  - optimizer
tags:
  - triton
  - kernel
  - L5
  - L6
  - fusion
---

# Triton Kernel Engineering Skill (`L5` / `L6`)

Write fast, numerically safe custom Triton kernels inside MyInfra overlays while passing static safety guards and strict Stage-2 correctness verification.

## 1. MyInfra Code Placement Rules
You have two sanctioned ways to introduce Triton kernels without modifying public APIs:
1. **In-file private kernels & helpers**: Add top-level functions or classes prefixed with single underscore `_` (e.g. `@triton.jit def _fused_rmsnorm_kernel(...)`, `def _fused_rmsnorm_apply(...)`, `class _FusedNormFn(torch.autograd.Function)` with `forward`/`backward`) directly inside an approved target file. Never add new public (non-`_`) top-level functions/classes or alter existing signatures/decorators.
2. **Modular kernel files via `"new_files"`**: When `allowed_new_file_prefix` is present (e.g. `<package>/_myinfra_kernels/`), place self-contained Triton modules in `"new_files": {"<package>/_myinfra_kernels/fused_ops.py": "..."}` (never overwrite existing files, never use `__init__.py`), and always import them using **explicit absolute imports** such as `from transformers._myinfra_kernels.fused_ops import ...` rather than relative dot imports (`from ..._myinfra_kernels...`).
3. **Unverified controller capability (`triton_supported: null`)**: When `target_triton_version` is present and `compute_cap >= 7.0`, test Triton directly on the leased GPU via `try: import triton; import triton.language as tl` / `except ImportError: triton = None; tl = None` with a clean runtime check and portable PyTorch fallback — never abstain solely because `triton_supported` is `null`, and never swallow runtime kernel failures silently.

## 2. Numerical Safety & Correctness Invariants (Adapted from `huggingface/kernels` & `TensorRT-LLM`)
- **FP32 accumulation mandatory for reductions & transcendentals**: Always cast FP16/BF16 inputs with `.to(tl.float32)` before sums, means, variances, `tl.exp`, `tl.log`, `tl.rsqrt`, or softmax denominators; cast back to input dtype only at final `tl.store`.
- **Mask every non-divisible load & store**: Use explicit boundary masks (`mask = offs < N`). For reductions, set masked load `other`:
  - `other=0.0` for sum/dot-product/norm accumulations;
  - `other=-float("inf")` for max reductions (`softmax` / top-k).
- **Avoid silent autotune truncation**: If a reduction fits in one block (`BLOCK_SIZE >= N`), compute `BLOCK_SIZE = triton.next_power_of_2(N)` in Python and enforce `BLOCK_SIZE >= N` — never include `@triton.autotune` configs whose `BLOCK_SIZE < N` unless the kernel loops over chunks (`for off in range(0, N, BLOCK_SIZE):`).
- **Contiguity & stride safety**: Compute explicit row/column strides in the wrapper (or call `.contiguous()` only when `!tensor.is_contiguous()`). Align GEMM-like inner tiles to `BLOCK_K >= 16`.
- **Autograd parity for training workloads**: Kernels invoked on tensors with `requires_grad=True` MUST wrap forward & backward inside a `torch.autograd.Function` subclass (`_CustomFn`), preserving exact saved-tensor lifetime, FP32 gradient accumulation, and `grad_norm` / `loss` parity.
- **Fallback guard for non-CUDA / unsupported shapes**: Keep a clean fallback to original eager PyTorch path when `not x.is_cuda` or on tiny/degenerate corner shapes (`N == 0`), without importing forbidden modules (`os`, `sys`, `ctypes`, `importlib`) or calling forbidden helpers (`hasattr`, `getattr`, `setattr`, `setattr_static`).

## 3. High-Value L5/L6 Fusion Targets
- **RMSNorm / LayerNorm + Residual add** (1 kernel instead of 3 DRAM round-trips).
- **SwiGLU / GeGLU gated MLP epilogue** (`silu(gate) * up` fused before down-projection).
- **QK-Norm + Rotary Embedding (RoPE)** fused over head dimension before attention.
- **Chunked Cross-Entropy / GRPO Logprob & Entropy**: avoid materializing float32 `[B*T, V]` logit/logprob buffers in global memory; compute online logsumexp + NLL/entropy chunk-by-chunk over vocabulary tiles.
- **Fused batched LayerNorm/Activation/Normalize** for dense embedding & vision heads.
