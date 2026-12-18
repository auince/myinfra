"""Coordinate one in-process quota probe loop per pinned provider directory."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import tomllib

from .drivers.api import outage_probe_settings, probe_settings, validate_probe_policy
from .pilots.qwen3_loop import transport


def _settings(directory):
    path = directory / "config.toml"
    if not path.exists():
        return {}, {}
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    return settings, settings.get("model_providers", {}).get(settings.get("model_provider"), {})


@dataclass(frozen=True)
class QuotaFreezePolicy:
    initial_backoff_s: float = 60.0
    max_backoff_s: float = 3600.0
    multiplier: float = 2.0

    def __post_init__(self):
        validate_probe_policy(self.initial_backoff_s, self.max_backoff_s, self.multiplier)

    @classmethod
    def load(cls, directory):
        values = probe_settings(*_settings(directory))
        return cls(values["quota_probe_initial_s"], values["quota_probe_max_s"], values["quota_probe_multiplier"])


@dataclass(frozen=True)
class OutageFreezePolicy:
    initial_backoff_s: float = 15.0
    max_backoff_s: float = 300.0
    multiplier: float = 2.0

    def __post_init__(self):
        validate_probe_policy(self.initial_backoff_s, self.max_backoff_s, self.multiplier)

    @classmethod
    def load(cls, directory):
        values = outage_probe_settings(*_settings(Path(directory)))
        return cls(values["outage_probe_initial_s"], values["outage_probe_max_s"],
                   values["outage_probe_multiplier"])


def outage_freeze_enabled(directory):
    directory = Path(directory)
    return ((directory / "config.toml").exists()
            and outage_probe_settings(*_settings(directory))["outage_freeze"])


def outage_max_resumes(directory):
    return outage_probe_settings(*_settings(Path(directory)))["outage_max_resumes"]


def safe_result(value):
    if not isinstance(value, str):
        return None
    if (value in transport.QUOTA_ERRORS or value in transport.PERMANENT_ERRORS
            or value in transport.TRANSIENT_OUTAGE_ERRORS
            or value in {"insufficient", "recovered", "probe_failed", "unknown_transport_or_protocol",
                         "provider_failed_rate_limit_exceeded", "incomplete_stream", "provider_failed"}
            or re.fullmatch(r"http_[45][0-9]{2}", value)):
        return value
    return "probe_failed"


def _atomic(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(data, stream, allow_nan=False)
            stream.flush()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _task_state(directory, state):
    if directory is None:
        return
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    _atomic(directory / "quota_freeze.json", state)
    path = directory / "monitor.json"
    try:
        monitor = json.loads(path.read_bytes()) if not path.is_symlink() else {}
    except (FileNotFoundError, ValueError):
        monitor = {}
    if not isinstance(monitor, dict):
        monitor = {}
    status = "frozen" if state["frozen"] else "running"
    if not state["frozen"] and state["last_probe_result"] != "recovered":
        status = "failed"
    _atomic(path, dict(monitor, status=status, quota_freeze=state))


def _probe(directory, trace_root, count, freeze_kind="quota"):
    settings, provider = _settings(directory)
    if (freeze_kind == "quota" and settings.get("balance_url", provider.get("balance_url"))
            and transport.probe_balance(directory) == "insufficient"):
        return False, "insufficient"
    work = None
    if trace_root is not None:
        root = Path(trace_root) / ("outage_probes" if freeze_kind == "outage" else "quota_probes")
        while True:
            work = root / f"probe_{count:04d}"
            if not os.path.lexists(work):
                break
            count += 1
    return transport.probe_availability(directory, work)


class QuotaFreezeCoordinator:
    """Each episode has its own condition so late wakeups see the right outcome."""

    def __init__(self):
        self.lock = threading.Lock()
        self.active = {}

    def wait(self, directory, run_dir, controller, clock, lead=None):
        key = Path(directory).resolve()
        with self.lock:
            episode = self.active.get(key)
            leader = episode is None
            if leader:
                if lead is None:
                    return
                episode = self.active[key] = _Episode()
        start = clock()
        if leader:
            try:
                lead(key, episode, start)
                episode.resume(controller, episode.state["total_frozen_s"])
            except BaseException as exc:
                episode.error = exc
                raise
            finally:
                with self.lock:
                    del self.active[key]
                with episode.changed:
                    episode.done = True
                    episode.changed.notify_all()
        else:
            with episode.changed:
                while not episode.done:
                    if episode.state:
                        _task_state(run_dir, episode.state)
                    episode.changed.wait()
                if episode.state:
                    _task_state(run_dir, episode.state)
                if episode.error:
                    if isinstance(episode.error, transport.TransportError):
                        raise transport.TransportError(str(episode.error))
                    raise RuntimeError("quota probe aborted") from None
                episode.resume(controller, max(0.0, clock() - start))


class _Episode:
    def __init__(self):
        self.changed = threading.Condition()
        self.state = None
        self.error = None
        self.done = False
        self.resumed = set()

    def resume(self, controller, duration):
        # Multiple optimizer threads can share a single task budget.
        if controller is not None and id(controller) not in self.resumed:
            controller.add_paused_time(duration)
            self.resumed.add(id(controller))


_coordinator = QuotaFreezeCoordinator()


def wait_if_frozen(config_dir, *, run_dir=None, controller=None):
    _coordinator.wait(config_dir, run_dir, controller, time.monotonic)


def wait_for_quota_recovery(config_dir, reason, *, run_dir=None, trace_root=None, controller=None,
                            policy=None, sleep_fn=time.sleep, clock_fn=time.monotonic,
                            wall_clock_fn=time.time, probe_fn=None, freeze_kind="quota"):
    def lead(directory, episode, start):
        rules = policy or (OutageFreezePolicy if freeze_kind == "outage" else QuotaFreezePolicy).load(directory)
        delay = rules.initial_backoff_s
        now = wall_clock_fn()
        state = dict(frozen=True, freeze_kind=freeze_kind,
                     reason=(safe_result(str(reason)) or "provider_failed") if freeze_kind == "outage"
                     else str(reason) if transport.is_quota_error(reason) else "provider_failed_quota",
                     frozen_at=now, probe_count=0, backoff_s=delay, next_probe_at=now + delay,
                     last_probe_at=None, last_probe_result=None)

        def publish(**changes):
            state.update(changes)
            _atomic(directory / "quota_freeze.json", state)
            _task_state(run_dir, state)
            with episode.changed:
                episode.state = state.copy()
                episode.changed.notify_all()

        publish()
        while True:
            sleep_fn(delay)
            count = state["probe_count"] + 1
            publish(probe_count=count, last_probe_at=wall_clock_fn(), next_probe_at=None)
            try:
                ok, result = probe_fn() if probe_fn else _probe(directory, trace_root, count, freeze_kind)
            except transport.TransportError as exc:
                ok, result = False, str(exc)
                if result in transport.PERMANENT_ERRORS:
                    publish(frozen=False, last_probe_result=result)
                    raise
            except Exception:
                publish(frozen=False, last_probe_result="probe_failed")
                raise
            if ok:
                publish(frozen=False, resumed_at=wall_clock_fn(), total_frozen_s=max(0.0, clock_fn() - start),
                        last_probe_result="recovered")
                return
            delay = min(delay * rules.multiplier, rules.max_backoff_s)
            publish(backoff_s=delay, next_probe_at=wall_clock_fn() + delay, last_probe_result=safe_result(result))

    _coordinator.wait(config_dir, run_dir, controller, clock_fn, lead)


def wait_for_outage_recovery(config_dir, reason, *, run_dir=None, trace_root=None, controller=None,
                             policy=None, sleep_fn=time.sleep, clock_fn=time.monotonic,
                             wall_clock_fn=time.time, probe_fn=None):
    return wait_for_quota_recovery(config_dir, reason, run_dir=run_dir, trace_root=trace_root,
                                   controller=controller, policy=policy, sleep_fn=sleep_fn,
                                   clock_fn=clock_fn, wall_clock_fn=wall_clock_fn, probe_fn=probe_fn,
                                   freeze_kind="outage")
