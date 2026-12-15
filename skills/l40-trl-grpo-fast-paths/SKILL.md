---
name: l40-trl-grpo-fast-paths
description: Site-scoped Fast-Path Inventory checklist for trl@3dc70fba + vllm@5df63a7203 GRPO on l40-frp (N4 isolation, kernels, IPC, NUMA).
scope: "site:l40-frp"
---

# `l40-frp` TRL GRPO Fast-Path Inventory Checklist (`trl@3dc70fba`)

Site baseline: `l40-frp` (`NVIDIA L40`, Ada `sm_89`, `142` SMs, `96 MiB` L2, `864 GB/s` GDDR6, `trl@3dc70fba`, `vllm@5df63a7203`, `torch==2.13.0+cu129`, pure BF16). This card is a verification checklist only — measure real trace/memory breakdowns before enabling or modifying any path.

## 1. Objective Alignment (`N4` Isolation) & Batch Freeze

- **`score_centering` `N4` check (`trl/trainer/async_grpo_config.py`)**: Async GRPO defaults to `score_centering=True` (and requires `num_sampler_logprobs >= 1` for returned sampled + top-K logprobs). Always maintain an isolated `score_centering=False` clipped-GRPO async control group when comparing against synchronous clipped-GRPO so `N4` reward-objective differences are never conflated with systems speed.
- **`per_rank_batch` invariant**: Keep `per_rank_batch = global_batch_size / target_world_size` strictly fixed across baselines and candidates.
- **Ghost-gradient audit**: Inspect any `no_grad` in-place slice overwrite of KV/cache tensors carrying gradients to ensure upstream reference behavior is preserved.

## 2. Training Kernel & Weight-Sync Inventory (`trl@3dc70fba`)

| Area | Local Repo Path (`trl@3dc70fba`) | What to Verify in Trace / Snapshot |
| :--- | :--- | :--- |
| Chunked logprob backward | `trl/kernels/chunked_logprob.py` | Inspect `ChunkedLogProbFunction.backward` allocation/activation peaks and kernel utilization before tuning chunk sizes or touching SAC. |
| Logprob & entropy | `trl/kernels/logprob_entropy.py` | Verify whether LMHead + logprob + entropy kernels hit chunked fused paths and check FP32 reduction precision. |
| Chunked divergence | `trl/kernels/chunked_divergence.py` | Verify KL/divergence kernel execution, loss-mask handling, and memory-bandwidth efficiency (`kernel_util.py --bytes-model`). |
| Weight transfer transport | `trl/generation/weight_transfer.py` | Measure `unique_payload_bytes`, `transfer_ms`, `exposed_sync_ms`, and `publish_to_ready_ms` (note ~8.04 GB full BF16 weights on single PCIe Gen4 x16 have a ~255 ms raw link lower bound). |
| DP > 1 fallback guard | `trl/trainer/async_grpo_trainer.py` | Check upstream `data_parallel_size > 1` fallback to merged full-weight sync; verify per-replica `(run_id, policy_version, payload_hash)` ACK and KV `policy_version` isolation when testing adapter/bucketed paths. |

## 3. `l40-frp` IPC, NCCL & NUMA Topology Checklist

- **Shared IPC namespace for CUDA IPC**: Rollout and Trainer within the same job must share the Linux IPC namespace so `cudaIpcOpenMemHandle` succeeds; keep `bwrap` isolation across jobs, never split IPC inside a single job.
- **Site NCCL flags**: Keep `NCCL_CUMEM_HOST_ENABLE=0`, `NCCL_CUMEM_ENABLE=0`, `NCCL_IB_DISABLE=1` per verified `myinfra` site hook.
- **NUMA affinity (dual EPYC 7513, 8 NUMA nodes)**:
  - **Socket 0**: GPU 0 -> Node 3 (CPUs `24-31,88-95`), GPU 1 -> Node 2 (CPUs `16-23,80-87`), GPU 2 -> Node 1 (CPUs `8-15,72-79`), GPU 3 -> Node 0 (CPUs `0-7,64-71`). Verify PCI mapping before pinning.
  - **Socket 1**: Nodes 4–7 (CPUs `32-63,96-127`) available for controlled ablations offloading tokenization, reward scoring, and async checkpoint saving.
- **`REAL_PATH` atomic recovery**: Confirm candidate modifications pass real-data atomic checkpoint save/stop/resume (`max_steps=3, save_steps=2`) without skipped steps or duplicate sample consumption.

## 4. Synchronous `GRPOTrainer` End-to-End Bottleneck Checklist (Rollout + Training, Drop-In)

Always inspect the measured phase profile (`rollout_pct`, `fwd_bwd_pct`, `optim_pct`, `embed_hooks_per_step`, `dynamo_recompiles`, `peak_mem_mib`) first and attack the largest bottleneck in-place without changing public APIs, inputs, outputs, or training semantics:

- **Rollout (`rollout_pct > 50%` under Transformers `.generate()`)**:
  - Check `GRPOTrainer.__init__` (`trl/trainer/grpo_trainer.py`): `GenerationConfig(..., disable_compile=True)` and `cache_implementation=None` force eager `DynamicCache` decode (~2× slower than compiled `StaticCache`). Note `GenerationConfig.num_beams` defaults to `None` in Transformers 5.x (guard with `(getattr(cfg, "num_beams", None) or 1) == 1`).
  - **Eliminate per-step Dynamo recompilation**:
    1. If `embed_hooks_per_step` grows across steps (`3, 5, 7, ...`), check `_unwrap_model_for_generation` and `disable_gradient_checkpointing` in `trl/models/utils.py`: repeatedly calling `gradient_checkpointing_disable()` / `gradient_checkpointing_enable()` leaks `embed_tokens._forward_hooks` every step and invalidates TorchDynamo guards. Toggle the existing `gradient_checkpointing` / `activation_checkpointing` boolean attribute in place (with `finally:` restore) instead.
    2. Use a reusable power-of-2 bucketed `StaticCache(config=unwrapped_model.config, max_cache_len=max(512, next_pow2(prompt_len + max_completion_length)))` with `.reset()` before each `generate(..., past_key_values=cache)` (omitting `cache_implementation` from the compiled `GenerationConfig` to avoid conflict) and wrap in a safe eager fallback.
  - Check `torch.inference_mode()` vs `torch.no_grad()` around generation (verify compatibility with compiled `StaticCache` and subsequent autograd).
- **Optimizer (`optim_pct > 5%` or high VRAM spikes)**:
  - `Adafactor` in `transformers` casts every 2D parameter and gradient to full FP32 temporaries (`grad.float()`, `p.float()`, `grad**2`, `approx_sq_grad`), causing ~5 GiB peak VRAM overhead and ~500 ms/step latency on 4B–9B models. Override `GRPOTrainer.create_optimizer()` on CUDA to transparently use a drop-in zero-allocation 2-pass Triton `Adafactor` subclass (in `trl/kernels/`) for 2D factored CUDA parameters (keeping exact FP32 math and official fallback for 1D/CPU/first-moment params), and enable `fused=True` for `torch.optim.AdamW` when all trainable params are on CUDA.
- **Training Forward/Backward (`fwd_bwd_pct` / `logps_fwd_s`)**:
  - `trl/kernels/chunked_logprob.py`: bounded forward projection cache + FP32-accumulated BF16-store Triton weight-gradient GEMM supporting arbitrary valid token counts `N` (masking partial `BK` tail blocks for EOS-masked GRPO batches).
  - Fused Triton RoPE (`apply_rotary_pos_emb`, bypassed when `torch.compiler.is_compiling()`) and trimming shared leading left-padding columns from `prompt_ids`/`prompt_mask` in buffered microbatches.
