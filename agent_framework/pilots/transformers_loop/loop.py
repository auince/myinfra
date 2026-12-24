"""Compatibility entry point for Transformers source optimization."""

from __future__ import annotations

import time
from copy import copy

from agent_framework.env_snapshot import record_run_snapshot
from agent_framework.task_registry import get_adapter

# Keep existing integration hooks importable through the public pilot module.
from ..qwen3_loop import transport
from ..source_overlay import apply_overlay
from ..unified_loop import _optimize
from .adapter import DEFAULT_TARGETS, resolve_targets
from .evaluator import GpuBusy, evaluate_transformers_bcb, require_free, run_transformers_subprocess


def _propose(config_dir, traces, source, targets, context, controller, api_retries, *,
             allow_package_reads=False, extra_packages=None):
    return _optimize(config_dir, traces, source, targets, context, controller, api_retries,
                     trace_prefix=f"round_{context['round']:04d}", allow_package_reads=allow_package_reads,
                     extra_packages=extra_packages)


def run_transformers_loop(spec, work_dir, config_dir, *, targets=None, max_rounds=None,
                          duration_s=None, grace_s=None, unlimited=False, chain_best=False, clock=time.monotonic,
                          scheduler_queue=None, task_id="transformers", branches_per_wave=3,
                          api_retries: int = 2, workload_ref=None, propose_fn=None, device_pool=None,
                          adapter="transformers", max_stagnant_waves=12, live_observe=None, live_observe_delay_s=25.0,
                          live_observe_interval_s=60.0, max_live_consults_per_wave=2,
                          max_midflight_branches_per_wave=2, rolling_replenish=None, resume_from=None, memory_dir=None):
    """Route legacy calls through the same Director, scheduler and gates as every adapter."""
    from ..unified_loop import run_unified_loop

    if propose_fn is not None:
        adapter = get_adapter(adapter) if isinstance(adapter, str) else copy(adapter)
        adapter.propose_fn = propose_fn
    return run_unified_loop(
        spec, work_dir, config_dir, adapter=adapter, targets=targets, max_rounds=max_rounds,
        duration_s=duration_s, grace_s=grace_s, unlimited=unlimited, chain_best=chain_best,
        clock=clock, scheduler_queue=scheduler_queue, task_id=task_id, branches_per_wave=branches_per_wave,
        api_retries=api_retries, workload_ref=workload_ref, device_pool=device_pool,
        snapshot_fn=record_run_snapshot, max_stagnant_waves=max_stagnant_waves,
        live_observe=live_observe, live_observe_delay_s=live_observe_delay_s,
        live_observe_interval_s=live_observe_interval_s, max_live_consults_per_wave=max_live_consults_per_wave,
        max_midflight_branches_per_wave=max_midflight_branches_per_wave, rolling_replenish=rolling_replenish, resume_from=resume_from, memory_dir=memory_dir,
    )
