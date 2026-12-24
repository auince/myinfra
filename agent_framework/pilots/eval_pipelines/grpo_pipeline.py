"""GRPO execution hooks. The driver fixes the workload and validates overrides."""

ENV_OVERRIDES = {}


def runtime_options(args) -> dict:
    """Tune allow_tf32, cudnn_benchmark, deterministic or sdpa_backends."""
    return {}


def grpo_config_overrides(args) -> dict:
    """Tune checkpointing, optimizer, compilation, data loading, DDP and KV cache or vLLM."""
    return {}


def prepare_trainer(trainer, args) -> None:
    """Install optimized kernels or a custom optimizer before training."""
    return None


def build_rollout_logits_fn(trainer, args):
    """Optionally return a next-token function for external text generation.

    It receives a tuple of active, unpadded token-ID prefixes (one tuple per
    sequence) and returns floating logits [active, vocab] on the trainer device.
    The driver owns sampling, EOS handling, completion limits and logprobs.
    """
    return None
