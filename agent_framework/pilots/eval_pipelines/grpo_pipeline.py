"""GRPO execution hooks. The driver fixes the workload and validates overrides."""


def runtime_options(args) -> dict:
    """Tune allow_tf32, cudnn_benchmark, deterministic or sdpa_backends."""
    return {}


def grpo_config_overrides(args) -> dict:
    """Tune checkpointing, optimizer, compilation, data loading, DDP and KV cache or vLLM."""
    return {}


def prepare_trainer(trainer, args) -> None:
    """Install optimized kernels or a custom optimizer before training."""
    return None
