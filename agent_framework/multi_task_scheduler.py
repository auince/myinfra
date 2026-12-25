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
import os
import re
import subprocess
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .env_snapshot import record_run_snapshot, write_env_snapshot
from .gpu_leases import DeviceLocks, POLL_S, lease_timeout
from .task_registry import get_adapter, list_adapters
from .time_budget import parse_round_limit

_lease_thread = threading.local()


@dataclass
class ScheduledExperiment:
    task_id: str
    node_id: str
    parent_ids: tuple[str, ...]
    label: str
    run_fn: Callable[..., Any]
    devices: tuple[str, ...]
    priority: int = 0
    meta: dict = field(default_factory=dict)
    gpu_count: int | None = None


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
    devices: tuple[str, ...] = ()


def _invoke_run_fn(run_fn, leased_devices):
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD,
                  inspect.Parameter.VAR_POSITIONAL)
    try:
        parameters = inspect.signature(run_fn).parameters
    except (TypeError, ValueError):
        # Some builtins expose no signature. Preserve the original no-argument API.
        return run_fn()
    if any(p.kind in positional for p in parameters.values()):
        return run_fn(leased_devices)
    return run_fn()


def _lease_candidates(devices, count):
    devices = tuple(devices)
    if any(not re.fullmatch(r"[0-9]+", str(d)) for d in devices):
        raise ValueError("expected numeric GPU indices")
    candidates = tuple(dict.fromkeys(str(int(d)) for d in devices))
    if count is not None and (type(count) is not int or not 1 <= count <= len(candidates)):
        raise ValueError("invalid gpu_count for candidate devices")
    return candidates


def run_experiment(queue, task_id, node_id, parent_ids, label, devices, run_fn, *,
                   gpu_count=None, priority=0, lease_timeout_s=None):
    """Keep a complete B-C-B together, including rollback and admission checks."""
    if queue is None:
        candidates = _lease_candidates(devices, gpu_count)
        if not candidates:
            return _invoke_run_fn(run_fn, ())
        if getattr(_lease_thread, "owner", None) == os.getpid():
            raise RuntimeError("nested hardware lease")
        locks = DeviceLocks(candidates)
        lease = locks.acquire(candidates, gpu_count or len(candidates), lease_timeout(lease_timeout_s))
        try:
            _lease_thread.owner = os.getpid()
            return _invoke_run_fn(run_fn, lease.devices)
        finally:
            _lease_thread.owner = None
            lease.close()
    outcome = queue.submit(ScheduledExperiment(
        task_id, node_id, tuple(parent_ids), label, run_fn, tuple(devices),
        priority=priority, gpu_count=gpu_count,
    ))
    if (outcome.task_id, outcome.node_id) != (task_id, node_id):
        raise RuntimeError("mismatched hardware result")
    if outcome.error is not None:
        raise outcome.error
    return outcome.result


def run_on_devices(queue, task_id, node_id, parent_ids, label, spec, run_fn, device_pool=None):
    """Keep the workload width, binding its physical devices only after dispatch."""
    devices = tuple(spec.devices)
    pool = tuple(device_pool) if device_pool is not None and devices else devices

    def bound(leased):
        active = replace(spec, devices=tuple(leased)) if tuple(leased) != devices else spec
        return run_fn(active)

    return run_experiment(queue, task_id, node_id, parent_ids, label, pool, bound,
                          gpu_count=len(devices) if device_pool is not None and devices else None)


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


@dataclass
class _Request:
    queued: float
    experiment: ScheduledExperiment
    future: Future
    locks: DeviceLocks
    waiting_since: float | None = None
    external_busy_logged: bool = False
    external_busy_since: float | None = None
    external_busy_polls: int = 0
    next_external_probe_at: float = 0.0
    external_busy_devices: set[str] = field(default_factory=set)
    backfilled_devices: set[str] = field(default_factory=set)


class HardwareLeaseQueue:
    """Round-robin among ready tasks, then priority and FIFO within each task."""

    def __init__(self, session_dir, *, gpu_idle_checker=None, min_free_cooldown_s=0.0,
                 cooldown_timeout_s=60.0, lease_timeout_s=None, external_busy_timeout_s=None):
        if not all(math.isfinite(s) and s >= 0 for s in (min_free_cooldown_s, cooldown_timeout_s)):
            raise ValueError("invalid cooldown settings")
        if external_busy_timeout_s is None:
            external_busy_timeout_s = os.environ.get("MYINFRA_EXTERNAL_BUSY_TIMEOUT_S", str(cooldown_timeout_s))
        self._external_busy_timeout = float(external_busy_timeout_s)
        if not math.isfinite(self._external_busy_timeout) or self._external_busy_timeout < 0:
            raise ValueError("expected a finite nonnegative external GPU busy timeout")
        self._lease_timeout = lease_timeout(lease_timeout_s)
        self._condition = threading.Condition()
        self._busy = set()
        self.session_dir = Path(session_dir).resolve()
        self.session_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._checker = gpu_idle_checker or _gpu_idle
        self._minimum = min_free_cooldown_s
        self._timeout = cooldown_timeout_s
        self._pending = OrderedDict()
        self._closed = False
        self._workers = set()
        self._previous = {}
        self._sequence = 0
        timeouts = dict(lease_timeout_s=self._lease_timeout, external_busy_timeout_s=self._external_busy_timeout)
        self._stats = dict(queued=0, completed=0, failed=0, cooldowns=0, tasks={},
                           lease_waits=0, lease_timeouts=0, **timeouts)
        self._journal = self.session_dir / "scheduler_journal.jsonl"
        self._journal.touch(mode=0o600, exist_ok=False)
        record_run_snapshot(self.session_dir, track="multi_task_scheduler",
                            workload={"hardware_leases": "host", **timeouts})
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
        devices = _lease_candidates(experiment.devices, experiment.gpu_count)
        count = experiment.gpu_count
        details = {}
        if count is not None:
            details.update(candidate_devices=devices, gpu_count=count)
        experiment = replace(experiment, devices=devices)
        future = Future()
        # Resolve physical identity before taking the dispatcher lock. GPU
        # inventory commands must not delay other tasks releasing their leases.
        locks = DeviceLocks(devices)
        details["lease_scope"] = locks.scope
        with self._condition:
            if self._closed:
                raise RuntimeError("scheduler is shut down")
            self._log("queued", experiment, priority=experiment.priority, **details)
            self._sequence += 1
            self._stats["queued"] += 1
            pending = self._pending.setdefault(experiment.task_id, [])
            request = _Request(time.monotonic(), experiment, future, locks)
            heapq.heappush(pending, (-experiment.priority, self._sequence, request))
            self._condition.notify_all()
        return future

    def submit(self, experiment: ScheduledExperiment) -> ExperimentResult:
        if getattr(_lease_thread, "owner", None) == os.getpid():
            raise RuntimeError("nested hardware lease")
        return self.submit_async(experiment).result()

    def pool_status(self, devices) -> dict:
        pool = tuple(dict.fromkeys(str(d) for d in (devices or ())))
        with self._condition:
            busy_gpus = sum(d in self._busy for d in pool)
            queued_by_task = {task: len(queue) for task, queue in self._pending.items() if queue}
            return dict(
                total_gpus=len(pool),
                busy_gpus=busy_gpus,
                idle_gpus=len(pool) - busy_gpus,
                queued_experiments=sum(queued_by_task.values()),
                queued_by_task=queued_by_task,
            )

    def _mark_external_busy(self, request, exp, busy):
        if not request.external_busy_logged:
            self._log("gpu_busy_external", exp, busy_devices=tuple(dict.fromkeys(busy)))
            request.external_busy_logged = True
        now = time.monotonic()
        if request.external_busy_since is None:
            request.external_busy_since = now
        remaining = self._external_busy_timeout - (now - request.external_busy_since)
        if remaining <= 0:
            return TimeoutError("GPU occupancy timed out")
        request.external_busy_polls += 1
        if self._checker is _gpu_idle:
            delay = min(5.0, 0.5 * (2 ** min(request.external_busy_polls - 1, 4)))
        else:
            delay = min(0.2, POLL_S * (2 ** min(request.external_busy_polls - 1, 2)))
        request.next_external_probe_at = now + min(delay, remaining)
        self._poll_after = min(remaining, min(delay, remaining), self._poll_after or float("inf"))
        return None

    def _pick_next(self):
        reserved: set[str] = set()
        skipped_gang_waiters: list[_Request] = []
        self._poll_after = None
        for task, pending in list(self._pending.items()):
            entry = pending[0]
            _, _, request = entry
            exp = request.experiment
            needed = len(exp.devices) if exp.gpu_count is None else exp.gpu_count
            now = time.monotonic()
            ext_remaining = None
            if request.external_busy_since is not None and not request.future.cancelled():
                ext_remaining = self._external_busy_timeout - (now - request.external_busy_since)
                if ext_remaining <= 0:
                    error = TimeoutError("GPU occupancy timed out")
                    heapq.heappop(pending)
                    if pending:
                        self._pending.move_to_end(task)
                    else:
                        del self._pending[task]
                    return entry, task, request, replace(exp, devices=(), gpu_count=needed), None, error, ()
                if now >= request.next_external_probe_at:
                    request.external_busy_devices.clear()
            free = [d for d in exp.devices if d not in self._busy and d not in reserved]
            # Fixed leases must retain their device order (including the primary GPU).
            if exp.gpu_count is not None:
                free.sort(key=lambda d: 0 if self._previous.get(d) == task else
                          1 if d not in self._previous else 2)
            available = [d for d in free if d not in request.external_busy_devices]
            lease = error = None
            if not request.future.cancelled():
                if (request.waiting_since is not None
                        and now - request.waiting_since >= self._lease_timeout):
                    error = TimeoutError("GPU lease timed out")
                elif len(free) < needed:
                    # Only reserve for local contention, allowing at most one backfill wave on idle cards.
                    if needed > 1 and request.external_busy_since is None:
                        request.backfilled_devices.update(d for d in exp.devices if d in self._busy)
                        reserved.update(request.backfilled_devices)
                        skipped_gang_waiters.append(request)
                elif len(available) < needed:
                    if request.external_busy_since is not None and now < request.next_external_probe_at:
                        wait_s = min(ext_remaining, request.next_external_probe_at - now)
                        self._poll_after = min(wait_s, self._poll_after or float("inf"))
                        continue
                    error = self._mark_external_busy(request, exp, tuple(sorted(request.external_busy_devices)))
                    if error is None:
                        continue
                else:
                    try:
                        lease = request.locks.try_acquire(available, needed)
                    except OSError as exc:
                        error = exc
                    if lease is None and error is None and request.waiting_since is None:
                        request.waiting_since = time.monotonic()
                        self._stats["lease_waits"] += 1
                        self._log("lease_wait", exp, timeout_s=self._lease_timeout)
                if lease is None and error is None:
                    if request.waiting_since is None:
                        continue
                    # A different process owns at least one card. It cannot
                    # signal our condition. Do not pin the rest of the pool.
                    remaining = self._lease_timeout - (time.monotonic() - request.waiting_since)
                    if remaining > 0:
                        self._poll_after = min(remaining, self._poll_after or POLL_S)
                        continue
                    error = TimeoutError("GPU lease timed out")
                if isinstance(error, TimeoutError) and request.waiting_since is not None:
                    self._stats["lease_timeouts"] += 1
                    self._log("lease_timeout", exp, wait_s=time.monotonic() - request.waiting_since)
            heapq.heappop(pending)
            if not pending:
                del self._pending[task]
            devices = lease.devices if lease is not None else ()
            return entry, task, request, replace(exp, devices=devices, gpu_count=needed), lease, error, tuple(skipped_gang_waiters)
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

    def _execute(self, request, exp, error):
        result = None
        start = None
        wait = 0.0 if request.waiting_since is None else time.monotonic() - request.waiting_since
        try:
            if error is not None:
                raise error
            with self._condition:
                switched = tuple(d for d in exp.devices if self._previous.get(d, exp.task_id) != exp.task_id)
                owners = tuple(dict.fromkeys(self._previous[d] for d in switched))
            if switched:
                self._cooldown(exp, switched, owners[0] if len(owners) == 1 else owners)
            with self._condition:
                self._log("dispatched", exp, lease_scope=request.locks.scope, lease_wait_s=wait)
                self._previous.update(dict.fromkeys(exp.devices, exp.task_id))
            started_at, start = time.time(), time.monotonic()
            result = _invoke_run_fn(exp.run_fn, exp.devices)
        except Exception as exc:
            error = exc
        finished_at, finish = time.time(), time.monotonic()
        if start is None:
            started_at, start = finished_at, finish
        outcome = ExperimentResult(exp.task_id, exp.node_id, result, error, start - request.queued,
                                   finish - start, started_at, finished_at, devices=exp.devices)
        with self._condition:
            self._stats["completed"] += 1
            self._stats["failed"] += int(error is not None)
            task = self._stats["tasks"].setdefault(exp.task_id, dict(completed=0, failed=0))
            task["completed"] += 1
            task["failed"] += int(error is not None)
            self._log("completed", exp, duration_s=outcome.duration_s, queue_wait_s=outcome.queue_wait_s,
                      started_at=started_at, finished_at=finished_at, lease_wait_s=wait,
                      error=type(error).__name__ if error else None)
            self._summary()
        return outcome

    def _run_lease(self, request, exp, lease, error):
        _lease_thread.owner = os.getpid()
        try:
            try:
                outcome = self._execute(request, exp, error)
            finally:
                if lease is not None:
                    lease.close()
            request.future.set_result(outcome)
        except BaseException as exc:
            request.future.set_exception(exc)
        finally:
            _lease_thread.owner = None
            with self._condition:
                self._busy.difference_update(exp.devices)
                for queued_pending in self._pending.values():
                    for _, _, waiter in queued_pending:
                        if waiter.backfilled_devices and not any(
                            d in self._busy for d in waiter.experiment.devices
                        ):
                            waiter.backfilled_devices.clear()
                self._workers.remove(threading.current_thread())
                if exp.task_id in self._pending:
                    self._pending.move_to_end(exp.task_id)
                self._condition.notify_all()

    def _dispatch(self):
        with self._condition:
            while True:
                item = self._pick_next()
                if item is None:
                    if self._closed and not self._pending and not self._workers:
                        return
                    self._condition.wait(self._poll_after)
                    continue
                entry, task, request, exp, lease, error, skipped_gang_waiters = item
                if lease is not None and error is None and not request.future.cancelled():
                    # Release the dispatcher lock while probing nvidia-smi so queue
                    # submissions and worker releases never stall on slow NVML calls.
                    self._condition.release()
                    busy = []
                    try:
                        for device in lease.devices:
                            try:
                                idle = bool(self._checker((device,)))
                            except Exception:
                                idle = False
                            if not idle:
                                busy.append(device)
                    finally:
                        self._condition.acquire()
                    if busy:
                        lease.close()
                        if request.future.cancelled():
                            continue
                        orig_exp = request.experiment
                        request.external_busy_devices.update(busy)
                        remaining_free = [
                            d for d in orig_exp.devices
                            if d not in self._busy and d not in request.external_busy_devices
                        ]
                        needed = len(orig_exp.devices) if orig_exp.gpu_count is None else orig_exp.gpu_count
                        if len(remaining_free) >= needed:
                            heapq.heappush(self._pending.setdefault(task, []), entry)
                            continue
                        timeout_err = self._mark_external_busy(request, orig_exp, tuple(busy))
                        if timeout_err is None:
                            heapq.heappush(self._pending.setdefault(task, []), entry)
                            continue
                        error = timeout_err
                        lease = None
                        exp = replace(orig_exp, devices=(), gpu_count=needed)
                    else:
                        request.external_busy_devices.clear()
                        request.external_busy_polls = 0
                        request.next_external_probe_at = 0.0
                        for waiter in skipped_gang_waiters:
                            wexp = waiter.experiment
                            waiter.backfilled_devices.update(d for d in lease.devices if d in wexp.devices)
                if task in self._pending:
                    self._pending.move_to_end(task)
                if not request.future.set_running_or_notify_cancel():
                    if lease is not None:
                        lease.close()
                    continue
                run_item = (request, exp, lease, error)
                worker = threading.Thread(target=self._run_lease, args=run_item, name=f"lease-{exp.task_id}")
                self._busy.update(exp.devices)
                self._workers.add(worker)
                try:
                    worker.start()
                except RuntimeError as exc:
                    if lease is not None:
                        lease.close()
                    self._busy.difference_update(exp.devices)
                    self._workers.remove(worker)
                    self._condition.notify_all()
                    request.future.set_exception(exc)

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
    pilot: str | None = None
    kwargs: dict = field(default_factory=dict)
    workload_ref: str | None = None
    adapter: str | None = None

    def __post_init__(self):
        if not isinstance(self.task_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.task_id):
            raise ValueError("expected a task ID usable as one directory name")
        if self.pilot is None:
            self.pilot = self.adapter
        if (self.adapter or self.pilot) not in list_adapters():
            raise ValueError("unknown task adapter")
        if self.workload_ref is not None:
            from .schemas.contracts import validate_ref
            validate_ref(self.workload_ref, field="workload_ref")


_LIMITS = ("duration_s", "max_rounds", "unlimited", "grace_s")


def _task_spec(entry, defaults=None):
    """Flatten loop limits without changing a caller's manifest or nested dictionaries."""
    if isinstance(entry, TaskSpec):
        task_id, pilot, options = entry.task_id, entry.pilot, dict(entry.kwargs)
        adapter, ref = entry.adapter, entry.workload_ref
    else:
        raw = dict(entry)
        task_id, pilot = raw.pop("task_id"), raw.pop("pilot", None)
        adapter, ref = raw.pop("adapter", None), raw.pop("workload_ref", None)
        options = {**raw.pop("kwargs", {}), **raw}
    for key in ("config", "spec"):
        if isinstance(options.get(key), dict):
            nested = options[key] = options[key].copy()
            for name in (*_LIMITS, "targets", "config_dir", "device_pool"):
                if name in nested:
                    options.setdefault(name, nested.pop(name))
            if not nested:
                del options[key]
    for name in (*_LIMITS, "device_pool"):
        if defaults and name in defaults:
            options.setdefault(name, defaults[name])
    return TaskSpec(task_id, pilot, options, ref, adapter)


def _device_pool(value):
    if value is None or value == "auto":
        return value
    if isinstance(value, str):
        value = value.split(",")
    if not isinstance(value, (list, tuple)):
        raise ValueError("expected GPU indices or auto")
    pool = tuple(str(d).strip() for d in value)
    if (any(not d.isascii() or not d.isdecimal() or str(int(d)) != d for d in pool)
            or len(set(pool)) != len(pool)):
        raise ValueError("invalid device_pool indices")
    return pool


class MultiTaskScheduler:
    def __init__(self, session_dir, specs, *, gpu_idle_checker=None, device_pool=None,
                 resume_from=None, memory_dir=None, external_busy_timeout_s=None):
        self.session_dir = Path(session_dir).resolve()
        self.specs = [_task_spec(s, {"device_pool": device_pool}) for s in specs]
        for task in self.specs:
            task.kwargs.setdefault("memory_dir", memory_dir or self.session_dir.parent / ".myinfra_memory")
        if resume_from is not None:
            from .director_chat import run_populated
            source = Path(resume_from)
            if source.is_symlink() or not source.is_dir():
                raise ValueError("invalid resume session directory")
            for task in self.specs:
                candidate = source / task.task_id
                if "resume_from" not in task.kwargs and candidate.is_dir() and run_populated(candidate):
                    task.kwargs["resume_from"] = candidate
        if not self.specs or len({s.task_id.casefold() for s in self.specs}) != len(self.specs):
            raise ValueError("expected nonempty tasks with distinct IDs")
        # Resolve every pilot before creating a journal, starting workers or spending API budget.
        self._prepared = {}
        for task in self.specs:
            try:
                self._prepared[task.task_id] = self._prepare(task)
            except (TypeError, ValueError, AttributeError, KeyError, OSError) as exc:
                raise ValueError(f"invalid task {task.task_id}: {exc}") from None
        # Resolve auto only after adapters have parsed devices and applied defaults.
        if any(kwargs.get("device_pool") == "auto" for _, _, kwargs in self._prepared.values()):
            pool = _device_pool(list(dict.fromkeys(
                str(d) for _, spec, _ in self._prepared.values() for d in getattr(spec, "devices", ())
            )))
            for _, _, kwargs in self._prepared.values():
                if kwargs.get("device_pool") == "auto":
                    kwargs["device_pool"] = pool
        self.queue = HardwareLeaseQueue(
            self.session_dir, gpu_idle_checker=gpu_idle_checker,
            external_busy_timeout_s=external_busy_timeout_s,
        )

    def _prepare(self, task):
        from .director_chat import run_populated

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
        adapter = get_adapter(task.adapter or task.pilot)
        if task.workload_ref is not None:
            kwargs["workload_ref"] = task.workload_ref
        pool = _device_pool(kwargs.pop("device_pool", None))
        spec, kwargs = adapter.prepare(kwargs, work)
        if kwargs.get("resume_from") is not None:
            from .pilots.resume_state import validate_resume, load_history, restore_allocator
            prev = validate_resume(kwargs["resume_from"], work, adapter.checkout(spec), task.task_id)
            restore_allocator(prev, task.task_id, load_history(prev))
        if pool is not None:
            devices = tuple(str(d) for d in getattr(spec, "devices", ()))
            if pool != "auto" and len(pool) < len(devices):
                raise ValueError("device_pool too small for task")
            if "device_pool" in inspect.signature(getattr(adapter, "loop", adapter.run_loop)).parameters:
                kwargs["device_pool"] = pool
            elif pool != "auto" and not set(devices).issubset(pool):
                raise ValueError("fixed device assignment outside device_pool")
        kwargs.update(work_dir=work, task_id=task.task_id)
        inspect.signature(adapter.run_loop).bind(spec, scheduler_queue=None, **kwargs)
        return adapter.run_loop, spec, kwargs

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
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--memory-dir", type=Path)
    parser.add_argument("--device-pool", help="comma-separated GPU indices or auto")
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
        if args.device_pool is not None:
            spec.kwargs["device_pool"] = args.device_pool
        if args.duration is not None:
            spec.kwargs["duration_s"] = args.duration
        if args.max_rounds is not None:
            spec.kwargs["max_rounds"] = args.max_rounds
        # CLI budget options take precedence over an inherited global switch.
        # Keep both per-axis values raw until loop_budget resolves them together.
        if args.unlimited or args.duration is not None or args.max_rounds is not None:
            spec.kwargs["unlimited"] = args.unlimited
    results = MultiTaskScheduler(
        directory, specs,
        resume_from=args.resume_from or data.get("resume_from"),
        memory_dir=args.memory_dir or data.get("memory_dir"),
        external_busy_timeout_s=data.get("external_busy_timeout_s"),
    ).run()
    print(json.dumps({task: asdict(r) if is_dataclass(r) else r for task, r in results.items()},
                     allow_nan=False))


if __name__ == "__main__":
    main()
