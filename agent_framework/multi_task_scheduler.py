"""Run independent pilots with exclusive leases on their selected devices.

A manifest contains {"session_dir": "...", "tasks": [{"task_id": "detect",
"pilot": "yolo", "kwargs": {"config_dir": "...", "ultralytics_repo": "...",
"weights": "...", "devices": ["0"]}}]}. Workload fields may also be nested
under "spec". GRPO loop settings may be nested under "config".
"""

from __future__ import annotations

import argparse
import heapq
import inspect
import json
import math
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .env_snapshot import record_run_snapshot, write_env_snapshot
from .time_budget import loop_budget, parse_round_limit


@dataclass
class ScheduledExperiment:
    task_id: str
    node_id: str
    parent_ids: tuple[str, ...]
    label: str
    run_fn: Callable[[], Any]
    devices: tuple[str, ...]
    priority: int = 0
    meta: dict = field(default_factory=dict)


@dataclass
class ExperimentResult:
    task_id: str
    node_id: str
    result: Any
    error: Exception | None
    queue_wait_s: float
    duration_s: float
    started_at: float
    finished_at: float


def run_experiment(queue, task_id, node_id, parent_ids, label, devices, run_fn):
    """Keep a complete B-C-B together, including rollback and admission checks."""
    if queue is None:
        return run_fn()
    outcome = queue.submit(ScheduledExperiment(
        task_id, node_id, tuple(parent_ids), label, run_fn, tuple(devices),
    ))
    if (outcome.task_id, outcome.node_id) != (task_id, node_id):
        raise RuntimeError("mismatched hardware result")
    if outcome.error is not None:
        raise outcome.error
    return outcome.result


def _gpu_idle(devices):
    """Fail closed unless every selected GPU has less than 500 MiB in use."""
    if not devices:
        return True
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits",
             "-i", ",".join(map(str, devices))],
            timeout=5, text=True, stderr=subprocess.DEVNULL,
        )
        selected = set(map(str, devices))
        used = {}
        for line in output.splitlines():
            index, _, mib = line.partition(",")
            if index.strip() in selected:
                used[index.strip()] = int(mib)
        return all(0 <= used[str(device)] < 500 for device in devices)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return False


class HardwareLeaseQueue:
    """Round-robin among ready tasks, then priority and FIFO within each task."""

    def __init__(self, session_dir, *, gpu_idle_checker=None, min_free_cooldown_s=0.0,
                 cooldown_timeout_s=60.0):
        if not all(math.isfinite(s) and s >= 0 for s in (min_free_cooldown_s, cooldown_timeout_s)):
            raise ValueError("invalid cooldown settings")
        self.session_dir = Path(session_dir).resolve()
        self.session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._checker = gpu_idle_checker or _gpu_idle
        self._minimum = min_free_cooldown_s
        self._timeout = cooldown_timeout_s
        self._condition = threading.Condition()
        self._pending = OrderedDict()
        self._closed = False
        self._busy = set()
        self._running = set()
        self._previous = {}
        self._sequence = 0
        self._stats = dict(queued=0, completed=0, failed=0, cooldowns=0, tasks={})
        self._journal = self.session_dir / "scheduler_journal.jsonl"
        self._journal.touch(mode=0o600, exist_ok=False)
        record_run_snapshot(self.session_dir, track="multi_task_scheduler",
                            workload={"hardware_leases": "per_device"})
        self._summary()
        self._worker = threading.Thread(target=self._dispatch, name="hardware-lease", daemon=True)
        self._worker.start()

    def _summary(self):
        write_env_snapshot(self.session_dir / "scheduler_summary.json", self._stats)

    def _log(self, event, exp, **data):
        # Never journal a pilot's output, prompt, metadata or exception text here.
        row = dict(event=event, at=time.time(), task_id=exp.task_id, node_id=exp.node_id,
                   parent_ids=exp.parent_ids, label=exp.label, devices=exp.devices, **data)
        with self._journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

    def submit_async(self, experiment: ScheduledExperiment) -> Future:
        # Normalize equivalent indices and freeze the lease before queueing.
        devices = tuple(dict.fromkeys(str(int(d)) for d in experiment.devices))
        experiment = replace(experiment, devices=devices)
        future = Future()
        with self._condition:
            if self._closed:
                raise RuntimeError("scheduler is shut down")
            self._log("queued", experiment, priority=experiment.priority)
            self._sequence += 1
            self._stats["queued"] += 1
            pending = self._pending.setdefault(experiment.task_id, [])
            heapq.heappush(pending, (-experiment.priority, self._sequence, time.monotonic(),
                                     experiment, future))
            self._condition.notify()
        return future

    def submit(self, experiment: ScheduledExperiment) -> ExperimentResult:
        with self._condition:
            if threading.current_thread() in self._running:
                raise RuntimeError("nested hardware lease")
        return self.submit_async(experiment).result()

    def _pick_next(self):
        # A waiting multi-device lease owns nothing until all its indices are free.
        for task, pending in self._pending.items():
            _, _, queued, exp, future = pending[0]
            if not self._busy.isdisjoint(exp.devices):
                continue
            heapq.heappop(pending)
            if pending:
                self._pending.move_to_end(task)
            else:
                del self._pending[task]
            return queued, exp, future
        return None

    def _cooldown(self, exp, devices, previous):
        with self._condition:
            self._stats["cooldowns"] += 1
            self._log("cooldown", exp, previous_task_id=previous, cooldown_devices=devices)
        deadline = time.monotonic() + self._timeout
        idle_since = None
        while True:
            idle = self._checker(devices)
            now = time.monotonic()
            if idle:
                if idle_since is None:
                    idle_since = now
                if now - idle_since >= self._minimum:
                    return
            else:
                idle_since = None
            if now >= deadline:
                raise TimeoutError("GPU cooldown timed out")
            time.sleep(min(0.25, deadline - now))

    def _execute(self, queued, exp):
        result = error = None
        start = None
        try:
            with self._condition:
                switched = tuple(d for d in exp.devices if self._previous.get(d, exp.task_id) != exp.task_id)
                owners = tuple(dict.fromkeys(self._previous[d] for d in switched))
            if switched:
                self._cooldown(exp, switched, owners[0] if len(owners) == 1 else owners)
            with self._condition:
                self._log("dispatched", exp)
                self._previous.update(dict.fromkeys(exp.devices, exp.task_id))
            started_at, start = time.time(), time.monotonic()
            result = exp.run_fn()
        except Exception as exc:
            error = exc
        finished_at, finish = time.time(), time.monotonic()
        if start is None:
            started_at, start = finished_at, finish
        outcome = ExperimentResult(exp.task_id, exp.node_id, result, error, start - queued,
                                   finish - start, started_at, finished_at)
        with self._condition:
            self._stats["completed"] += 1
            self._stats["failed"] += int(error is not None)
            task = self._stats["tasks"].setdefault(exp.task_id, dict(completed=0, failed=0))
            task["completed"] += 1
            task["failed"] += int(error is not None)
            self._log("completed", exp, duration_s=outcome.duration_s, queue_wait_s=outcome.queue_wait_s,
                      started_at=started_at, finished_at=finished_at,
                      error=type(error).__name__ if error else None)
            self._summary()
        return outcome

    def _run_lease(self, queued, exp, future):
        try:
            future.set_result(self._execute(queued, exp))
        except BaseException as exc:
            future.set_exception(exc)
        finally:
            with self._condition:
                self._busy.difference_update(exp.devices)
                self._running.remove(threading.current_thread())
                if exp.task_id in self._pending:
                    self._pending.move_to_end(exp.task_id)
                self._condition.notify_all()

    def _dispatch(self):
        with self._condition:
            while True:
                item = self._pick_next()
                if item is None:
                    if self._closed and not self._pending and not self._running:
                        return
                    self._condition.wait()
                    continue
                _, exp, future = item
                if not future.set_running_or_notify_cancel():
                    continue
                worker = threading.Thread(target=self._run_lease, args=item, name=f"lease-{exp.task_id}")
                self._busy.update(exp.devices)
                self._running.add(worker)
                try:
                    worker.start()
                except RuntimeError as exc:
                    self._busy.difference_update(exp.devices)
                    self._running.remove(worker)
                    future.set_exception(exc)

    def shutdown(self):
        """Stop admission and drain all previously accepted submissions."""
        with self._condition:
            self._closed = True
            self._condition.notify_all()
        self._worker.join()
        self._summary()


@dataclass
class TaskSpec:
    task_id: str
    pilot: str
    kwargs: dict = field(default_factory=dict)

    def __post_init__(self):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.task_id):
            raise ValueError("expected a task ID usable as one directory name")
        if self.pilot not in ("grpo", "transformers", "yolo"):
            raise ValueError(f"unknown pilot: {self.pilot}")


def _options(cls, kwargs, key, **defaults):
    raw = kwargs.pop(key, {})
    # Never mutate a caller's nested options when applying CLI overrides.
    overrides = {item.name: kwargs.pop(item.name) for item in fields(cls) if item.name in kwargs}
    if isinstance(raw, cls):
        return replace(raw, **overrides)
    options = {**defaults, **raw, **overrides}
    for name in ("devices", "target_files"):
        value = options.get(name)
        if value is not None:
            options[name] = tuple(str(v).strip() for v in (value.split(",") if isinstance(value, str) else value))
    return cls(**options)


_LIMITS = ("duration_s", "max_rounds", "unlimited", "grace_s")


def _task_spec(entry, defaults=None):
    """Flatten loop limits without changing a caller's manifest or nested dictionaries."""
    if isinstance(entry, TaskSpec):
        task_id, pilot, options = entry.task_id, entry.pilot, dict(entry.kwargs)
    else:
        raw = dict(entry)
        task_id, pilot = raw.pop("task_id"), raw.pop("pilot")
        options = {**raw.pop("kwargs", {}), **raw}
    for key in ("config", "spec"):
        if isinstance(options.get(key), dict):
            nested = options[key] = options[key].copy()
            for name in (*_LIMITS, "targets", "config_dir"):
                if name in nested:
                    options.setdefault(name, nested.pop(name))
            if not nested:
                del options[key]
    for name in _LIMITS:
        if defaults and name in defaults:
            options.setdefault(name, defaults[name])
    return TaskSpec(task_id, pilot, options)


def _validate_grpo(spec, config, custom_trial):
    from .pilots.grpo_loop.loop import GRPO_TARGET_FILES

    if (spec.mode not in ("synthetic", "kernel-bench", "grpo-trainer")
            or spec.mode == "kernel-bench" and spec.kernel not in ("auto", "both", "chunked_logprob", "logprob_entropy")
            or not all(type(v) is int and v >= 1 for v in (
                spec.max_steps, spec.min_steady_steps, spec.per_device_batch_size,
                spec.num_generations, spec.max_completion_length))
            or not all(math.isfinite(v) and v > 0 for v in (
                spec.timeout_s, spec.min_speedup, spec.max_mem_overhead_ratio))
            or not all(math.isfinite(v) and v >= 0 for v in (
                spec.min_free_mem_mib, spec.max_loss_rel_diff, spec.max_grad_rel_diff, spec.max_baseline_drift))):
        raise ValueError("invalid GRPO workload")
    repo = Path(spec.trl_repo).resolve()
    targets = config.target_files if config.target_files is not None else GRPO_TARGET_FILES
    available = {t for t in targets if (repo / t).is_file() and (repo / t).resolve() == repo / t}
    if not available or config.target_files is not None and available != set(targets):
        raise ValueError("missing or unsafe GRPO target")
    if spec.mode == "kernel-bench" and not custom_trial:
        kernels = set(GRPO_TARGET_FILES[:2])
        if spec.kernel not in ("auto", "both"):
            kernels = {f"trl/kernels/{spec.kernel}.py"}
        if not kernels.intersection(available) or (
                spec.kernel == "both" and not all((repo / f).is_file() for f in kernels)):
            raise ValueError("no matching GRPO kernel target")
    return repo


def _validate_prompts(spec, count):
    from .pilots.grpo_loop.bench_driver import load_deterministic_prompts

    if not spec.model_dir or not Path(spec.train_file).is_file():
        raise ValueError("expected a model and a local training file")
    model = Path(spec.model_dir)
    if (model.is_absolute() or model.exists()) and not model.is_dir():
        raise ValueError("invalid local model directory")
    load_deterministic_prompts(Path(spec.train_file), count)


class MultiTaskScheduler:
    def __init__(self, session_dir, specs, *, gpu_idle_checker=None):
        self.session_dir = Path(session_dir).resolve()
        self.specs = [_task_spec(s) for s in specs]
        if not self.specs or len({s.task_id.casefold() for s in self.specs}) != len(self.specs):
            raise ValueError("expected nonempty tasks with distinct IDs")
        # Resolve every pilot before creating a journal, starting workers or spending API budget.
        self._prepared = {}
        for task in self.specs:
            try:
                self._prepared[task.task_id] = self._prepare(task)
            except (TypeError, ValueError, AttributeError, KeyError, OSError) as exc:
                raise ValueError(f"invalid task {task.task_id}: {exc}") from None
        self.queue = HardwareLeaseQueue(self.session_dir, gpu_idle_checker=gpu_idle_checker)

    def _prepare(self, task):
        from .director_chat import run_populated
        from .pilots.grpo_loop import GrpoLoopConfig, GrpoWorkloadSpec, astra_proposer, run_grpo_loop
        from .pilots.qwen3_loop.transport import validate_provider_config
        from .pilots.source_overlay import validate_targets
        from .pilots.transformers_loop.evaluator import TransformersWorkloadSpec
        from .pilots.transformers_loop.loop import resolve_targets, run_transformers_loop
        from .pilots.vision_pilot.yolo_loop import DEFAULT_TARGETS, YoloWorkloadSpec, run_yolo_loop

        work = self.session_dir / task.task_id
        if work.is_symlink() or run_populated(work):
            raise ValueError("unsafe or populated work directory")
        kwargs = dict(task.kwargs)
        for key, minimum in (("branches_per_wave", 1), ("api_retries", 0), ("grace_s", 0)):
            value = kwargs.get(key, minimum)
            if value is None and key == "grace_s":
                continue
            if type(value) is not int or value < minimum:
                raise ValueError(f"invalid {key}")
        if isinstance(kwargs.get("targets"), str):
            kwargs["targets"] = tuple(t.strip() for t in kwargs["targets"].split(","))
        if task.pilot == "grpo":
            run = run_grpo_loop
            if "targets" in kwargs:
                kwargs["target_files"] = kwargs.pop("targets")
            defaults = dict(model_dir="", train_file="", python_bin=sys.executable)
            raw = kwargs.get("spec")
            if isinstance(raw, dict) and "batch_size" in raw:
                kwargs["spec"] = raw.copy()
                kwargs.setdefault("batch_size", kwargs["spec"].pop("batch_size"))
            if "batch_size" in kwargs:
                defaults["per_device_batch_size"] = kwargs.pop("batch_size")
            spec = _options(GrpoWorkloadSpec, kwargs, "spec", **defaults)
            config = _options(GrpoLoopConfig, kwargs, "config")
            custom = kwargs.get("run_trial_fn")
            if custom is not None and not callable(custom):
                raise ValueError("invalid trial function")
            repo = _validate_grpo(spec, config, custom is not None)
            if spec.mode == "grpo-trainer" and custom is None:
                confirmation = config.confirmation(spec)
                steps = max(spec.max_steps, confirmation.max_steps if confirmation else 0)
                _validate_prompts(spec, steps * spec.per_device_batch_size * len(spec.devices))
            propose = kwargs.pop("propose_fn", None)
            directory = kwargs.pop("config_dir", None)
            if propose is None:
                if not directory:
                    raise ValueError("missing config_dir")
                validate_provider_config(directory)
                propose = astra_proposer(Path(directory), repo, trace_dir=work / "api-traces",
                                         workload_hint=f"mode={spec.mode}")
            if not callable(propose):
                raise ValueError("invalid proposal function")
            kwargs.update(propose_fn=propose, config=config)
        else:
            kwargs["duration_s"], kwargs["max_rounds"], kwargs["unlimited"] = loop_budget(
                kwargs.get("duration_s"), kwargs.get("max_rounds"), kwargs.get("unlimited", False))
            if task.pilot == "transformers":
                run = run_transformers_loop
                spec = _options(TransformersWorkloadSpec, kwargs, "spec")
                repo = spec.checkout
                kwargs["targets"] = resolve_targets(spec, kwargs.get("targets"))
                validate_targets(spec.source_root, kwargs["targets"])
                confirmation = spec.confirmation()
                _validate_prompts(spec, max(spec.num_prompts, confirmation.num_prompts if confirmation else 0))
            else:
                run = run_yolo_loop
                spec = _options(YoloWorkloadSpec, kwargs, "spec")
                repo = spec.source_root
                validate_targets(repo, kwargs.get("targets", DEFAULT_TARGETS), "ultralytics")
                if not Path(spec.weights).is_file() or spec.images_dir and not Path(spec.images_dir).is_dir():
                    raise ValueError("invalid weights or images directory")
            if not kwargs.get("config_dir"):
                raise ValueError("missing config_dir")
            validate_provider_config(kwargs["config_dir"])
        if (not spec.devices or any(not d.isascii() or not d.isdecimal() or str(int(d)) != d
                                    for d in spec.devices) or len(set(spec.devices)) != len(spec.devices)):
            raise ValueError("invalid GPU indices")
        if kwargs.get("run_trial_fn") is None and not shutil.which(spec.python_bin):
            raise ValueError("missing Python executable")
        if work.is_relative_to(repo) or repo.is_relative_to(work):
            raise ValueError("keep run and checkout directories separate")
        kwargs.update(work_dir=work, task_id=task.task_id)
        inspect.signature(run).bind(spec, scheduler_queue=None, **kwargs)
        return run, spec, kwargs

    def _run_task(self, task):
        run, spec, kwargs = self._prepared[task.task_id]
        return run(spec, scheduler_queue=self.queue, **kwargs)

    def run(self):
        try:
            with ThreadPoolExecutor(max_workers=len(self.specs), thread_name_prefix="pilot") as pool:
                futures = {task.task_id: pool.submit(self._run_task, task) for task in self.specs}
                return {task: future.result() for task, future in futures.items()}
        finally:
            self.queue.shutdown()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--session-dir", type=Path)
    parser.add_argument("--duration")
    parser.add_argument("--max-rounds", type=parse_round_limit)
    parser.add_argument("--unlimited", action="store_true")
    args = parser.parse_args(argv)
    data = json.loads(args.manifest.read_bytes())
    if isinstance(data, list):
        data = {"tasks": data}
    directory = args.session_dir or data.get("session_dir") or time.strftime("session-%Y%m%d-%H%M%S")
    specs = [_task_spec(entry, data) for entry in data["tasks"]]
    for spec in specs:
        if args.duration is not None:
            spec.kwargs.update(duration_s=args.duration, unlimited=False)
        if args.max_rounds is not None:
            spec.kwargs["max_rounds"] = args.max_rounds
        if args.unlimited:
            spec.kwargs["unlimited"] = True
    results = MultiTaskScheduler(directory, specs).run()
    print(json.dumps({task: asdict(r) if is_dataclass(r) else r for task, r in results.items()},
                     allow_nan=False))


if __name__ == "__main__":
    main()
