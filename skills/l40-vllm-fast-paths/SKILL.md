---
name: l40-vllm-fast-paths
description: Site-scoped Fast-Path Inventory verification checklist for vllm@5df63a7203 on l40-frp (pure BF16, spawn + real .py rule).
scope: "site:l40-frp"
---

# `l40-frp` vLLM Fast-Path Inventory Checklist (`vllm@5df63a7203`)

Site baseline: `l40-frp` (`NVIDIA L40`, Ada `sm_89`, `142` SMs, `96 MiB` L2, `864 GB/s` GDDR6, `vllm@5df63a7203`, `torch==2.13.0+cu129`, pure BF16 with `MYINFRA_NO_QUANT=1`). This card is an inventory verification checklist only — verify which built-in paths actually execute in traces before designing changes.

## 1. Execution & Worktree Prerequisites

- **Real `.py` entrypoint + `spawn` rule**: Always launch vLLM V1 from an on-disk `.py` script guarded by `if __name__ == "__main__":` with `VLLM_WORKER_MULTIPROC_METHOD=spawn`. Never launch via stdin heredoc (`python - <<'PY'`), which fails in `_fixup_main_from_path`.
- **Worktree `.abi3.so` isolation**: Pure-Python worktrees do not receive `.gitignore`d `*.abi3.so` files (including `_C_stable_libtorch.abi3.so`). Symlink baseline `vllm/*.abi3.so` into the worktree and prepend the worktree to job-scoped `PYTHONPATH`; C++/CUDA edits must build in a separate per-job build directory with `CCACHE_DIR`.
- **Pure BF16 & accounting checks**: Confirm zero implicit FP8/INT8 quantization across weights, KV cache, and ops; preserve `offered == successful + failed + timed_out`; report `zero_token_requests` separately.

## 2. Source Inventory Checklist (`vllm@5df63a7203`)

Inspect Kineto / `nsys --cuda-graph-trace=node` + `kernel_util.py` output against these existing source paths to classify hotspots as *missed fast-path*, *config/backend mismatch*, or *new opportunity*:

| Area | Local Repo Path (`vllm@5df63a7203`) | What to Verify in Trace / Config |
| :--- | :--- | :--- |
| Sampling & logprobs | `vllm/v1/sample/sampler.py`, `vllm/v1/sample/ops/logprobs.py` | Verify whether FlashInfer / vectorized sampling and top-K logprob paths are active vs eager/Python fallback; check `logprobs` return modes needed by callers. |
| Attention backends | `vllm/v1/attention/` | Verify selected backend, `LBNHC` KV cache layout, and Q/KV head dispatch (`Q=32, KV=8, head_dim=128` for Qwen3-4B) against `INVALID` attention-fallback signatures. |
| Engine & CUDA Graphs | `vllm/v1/engine/` | Verify CUDA Graph capture coverage, batch bucketing, prefix-cache isolation (`policy_version`), and host launch gaps between graph replays. |
| QK-Norm & RoPE | `csrc/fused_qknorm_rope_kernel.cu` | Verify whether `fused_qknorm_rope` executes in trace rather than separate per-head RMSNorm + rotary short-kernel chains. |
| KV Cache kernels | `csrc/cache_kernels.cu`, `csrc/cache_kernels_fused.cu` | Verify cache reshape/store calls hit fused cache paths rather than extra copy/layout kernels. |
| LayerNorm / RMSNorm | `csrc/layernorm_kernels.cu` | Verify residual + RMSNorm hits `fused_add_rms_norm` with FP32 internal reduction (hidden size `2560`). |
| Activations | `csrc/activation_kernels.cu` | Verify gated SwiGLU activation path executes fused kernel instead of split elementwise chains (FFN width `9728`). |
| LoRA ops | `vllm/lora/ops/` | Verify LoRA matmul/shrink/expand dispatch vs adapter merge latency; check SM coverage against `142` SMs. |
