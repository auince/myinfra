"""GRPO execution hooks. The driver fixes the workload and validates overrides.

Allowed ENV_OVERRIDES keys are restricted by worker_launch.SAFE_CANDIDATE_ENV_ALLOWLIST
(e.g. OMP_NUM_THREADS, PYTORCH_CUDA_ALLOC_CONF, TORCHINDUCTOR_*, NCCL_*).
"""

ENV_OVERRIDES = {}


def runtime_options(args) -> dict:
    """Tune runtime backend flags before model/trainer initialization.

    Allowed keys:
    - allow_tf32 (bool)
    - cudnn_benchmark (bool)
    - deterministic (bool)
    - sdpa_backends (non-empty list/tuple subset of ("flash", "mem_efficient", "math"))
    """
    return {}


def grpo_config_overrides(args) -> dict:
    """Tune validated GRPOConfig fields before trainer construction.

    Allowed top-level keys:
    gradient_checkpointing, gradient_checkpointing_kwargs, optim, optim_args,
    torch_compile, torch_compile_backend, torch_compile_mode, dataloader_num_workers,
    dataloader_pin_memory, dataloader_prefetch_factor, ddp_find_unused_parameters,
    ddp_bucket_cap_mb, tf32, generation_kwargs, use_vllm, vllm_mode,
    vllm_gpu_memory_utilization, vllm_max_model_length, vllm_enable_sleep_mode.

    Allowed generation_kwargs sub-keys:
    use_cache, cache_implementation, cache_config, return_legacy_cache,
    compile_config, disable_compile, prefill_chunk_size, synced_gpus, low_memory.

    Common args attributes:
    optim, dtype, batch_size, max_steps, num_generations, max_completion_length,
    use_vllm, vllm_mode, vllm_gpu_memory_utilization, vllm_max_model_length.
    (Note: args has no cache_implementation attribute; return it inside generation_kwargs.)
    """
    return {}


def prepare_trainer(trainer, args) -> None:
    """Install optimized kernels or a custom optimizer before training.

    Invoked immediately after trl.GRPOTrainer(...) construction and before
    trainer.train() (prior to DDP/Accelerate wrapping).
    """
    return None


def build_rollout_logits_fn(trainer, args):
    """Optionally return a next-token function for external text generation.

    It receives a tuple of active, unpadded token-ID prefixes (one tuple per
    sequence) and returns floating logits [active, vocab] on the trainer device.
    The driver owns sampling, EOS handling, completion limits and logprobs.
    """
    return None
