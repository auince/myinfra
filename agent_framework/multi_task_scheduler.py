"""Run independent pilot threads with one serialized hardware worker.

A manifest contains {"session_dir": "...", "tasks": [{"task_id": "detect",
"pilot": "yolo", "kwargs": {"config_dir": "...", "ultralytics_repo": "...",
"weights": "...", "devices": ["0"]}}]}. Workload fields may also be nested
under "spec". GRPO loop settings may be nested under "config".
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import re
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
from .time_budget import parse_duration_s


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
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            timeout=5, text=True, stderr=subprocess.DEVNULL,
        )
        used = {}
        for line in output.splitlines():
            index, mib = line.split(",")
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
        self._last_picked = None
        self._previous = None
        self._sequence = 0
        self._stats = dict(queued=0, completed=0, failed=0, cooldowns=0, tasks={})
        self._journal = self.session_dir / "scheduler_journal.jsonl"
        self._journal.touch(mode=0o600, exist_ok=False)
        record_run_snapshot(self.session_dir, track="multi_task_scheduler",
                            workload={"hardware_workers": 1})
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
        if threading.current_thread() is self._worker:
            raise RuntimeError("nested hardware lease")
        return self.submit_async(experiment).result()

    def _pick_next(self):
        # A task can be back in the ready list before another task joins it.
        # Rotate even on failed cooldowns. Only actual dispatch changes hardware ownership.
        if self._last_picked in self._pending:
            self._pending.move_to_end(self._last_picked)
        task, pending = self._pending.popitem(last=False)
        self._last_picked = task
        _, _, queued, exp, future = heapq.heappop(pending)
        if pending:
            self._pending[task] = pending
        return queued, exp, future

    def _cooldown(self, exp):
        previous, devices = self._previous
        devices = tuple(dict.fromkeys((*devices, *exp.devices)))
        with self._condition:
            self._stats["cooldowns"] += 1
            self._log("cooldown", exp, previous_task_id=previous)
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
            if self._previous and self._previous[0] != exp.task_id:
                self._cooldown(exp)
            with self._condition:
                self._log("dispatched", exp)
            self._previous = exp.task_id, tuple(exp.devices)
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

    def _dispatch(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending)
                if not self._pending:
                    return
                queued, exp, future = self._pick_next()
            if future.set_running_or_notify_cancel():
                try:
                    outcome = self._execute(queued, exp)
                except BaseException as exc:
                    future.set_exception(exc)
                else:
                    future.set_result(outcome)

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
    if "duration_s" in options and options["duration_s"] is not None:
        options["duration_s"] = parse_duration_s(options["duration_s"])
    for name in ("devices", "target_files"):
        value = options.get(name)
        if value is not None:
            options[name] = tuple(str(v).strip() for v in (value.split(",") if isinstance(value, str) else value))
    return cls(**options)


class MultiTaskScheduler:
    def __init__(self, session_dir, specs, *, gpu_idle_checker=None):
        self.session_dir = Path(session_dir).resolve()
        self.specs = [s if isinstance(s, TaskSpec) else TaskSpec(**s) for s in specs]
        if not self.specs or len({s.task_id.casefold() for s in self.specs}) != len(self.specs):
            raise ValueError("expected nonempty tasks with distinct IDs")
        self.queue = HardwareLeaseQueue(self.session_dir, gpu_idle_checker=gpu_idle_checker)

    def _run_task(self, task):
        from .pilots.grpo_loop import GrpoLoopConfig, GrpoWorkloadSpec, astra_proposer, run_grpo_loop
        from .pilots.transformers_loop.evaluator import TransformersWorkloadSpec
        from .pilots.transformers_loop.loop import run_transformers_loop
        from .pilots.vision_pilot.yolo_loop import YoloWorkloadSpec, run_yolo_loop

        work = self.session_dir / task.task_id
        if work.is_symlink():
            raise ValueError("task work directory cannot be a symlink")
        kwargs = dict(task.kwargs)
        common = dict(work_dir=work, task_id=task.task_id, scheduler_queue=self.queue)
        if isinstance(kwargs.get("targets"), str):
            kwargs["targets"] = tuple(t.strip() for t in kwargs["targets"].split(","))
        if kwargs.get("duration_s") is not None:
            kwargs["duration_s"] = parse_duration_s(kwargs["duration_s"])
        if task.pilot == "grpo":
            if "targets" in kwargs:
                kwargs["target_files"] = kwargs.pop("targets")
            defaults = dict(model_dir="", train_file="", python_bin=sys.executable)
            raw = kwargs.get("spec")
            if isinstance(raw, dict) and "batch_size" in raw:
                kwargs["spec"] = raw.copy()
                kwargs.setdefault("batch_size", kwargs["spec"].pop("batch_size"))
            if "batch_size" in kwargs:
                # A canonical value at either manifest level takes precedence.
                defaults["per_device_batch_size"] = kwargs.pop("batch_size")
            spec = _options(GrpoWorkloadSpec, kwargs, "spec", **defaults)
            config = _options(GrpoLoopConfig, kwargs, "config",
                              max_rounds=200 if "duration_s" in kwargs else 6)
            propose = kwargs.pop("propose_fn", None)
            if propose is None:
                propose = astra_proposer(Path(kwargs.pop("config_dir")), Path(spec.trl_repo),
                                         trace_dir=work / "api-traces", workload_hint=f"mode={spec.mode}")
            return run_grpo_loop(spec, propose_fn=propose, config=config, **common, **kwargs)
        if task.pilot == "transformers":
            spec = _options(TransformersWorkloadSpec, kwargs, "spec")
            return run_transformers_loop(spec, **common, **kwargs)
        spec = _options(YoloWorkloadSpec, kwargs, "spec")
        return run_yolo_loop(spec, **common, **kwargs)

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
    parser.add_argument("--duration", type=parse_duration_s)
    args = parser.parse_args(argv)
    data = json.loads(args.manifest.read_bytes())
    if isinstance(data, list):
        data = {"tasks": data}
    directory = args.session_dir or data.get("session_dir") or time.strftime("session-%Y%m%d-%H%M%S")
    specs = [TaskSpec(**entry) for entry in data["tasks"]]
    duration = args.duration or data.get("duration_s")
    if duration is not None:
        for spec in specs:
            spec.kwargs["duration_s"] = parse_duration_s(duration)
    results = MultiTaskScheduler(directory, specs).run()
    print(json.dumps({task: asdict(r) if is_dataclass(r) else r for task, r in results.items()},
                     allow_nan=False))


if __name__ == "__main__":
    main()
