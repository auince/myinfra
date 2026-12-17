"""Preflight model and data coverage for local text workloads."""

from pathlib import Path


def validate_prompts(spec, count, *, training=False):
    from .grpo_loop.bench_driver import load_deterministic_prompts, load_training_columns

    if not spec.model_dir or not Path(spec.train_file).is_file():
        raise ValueError("expected a model and a local training file")
    model = Path(spec.model_dir)
    if (model.is_absolute() or model.exists()) and not model.is_dir():
        raise ValueError("invalid local model directory")
    load = load_training_columns if training else load_deterministic_prompts
    load(Path(spec.train_file), count)
