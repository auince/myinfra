"""Grant-scoped NVML sampling. Importing this module does not load a device library."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import math
import os
from pathlib import Path
import re
from statistics import fmean
from threading import Event, Thread
import time


def profiling_capabilities(path="/proc/driver/nvidia/params", *, euid=None) -> dict:
    """Read the driver policy only. This is not proof of installed tools or capabilities."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        text = ""
    flag = re.search(r"(?m)^\s*RmProfilingAdminOnly\s*[:=]\s*([01])\s*$", text)
    admin_only = flag.group(1) == "1" if flag else None
    root = (os.geteuid() if euid is None else euid) == 0
    restricted = None if admin_only is None else admin_only and not root
    return {
        "rm_profiling_admin_only": admin_only, "restricted": restricted,
        "ncu_enabled": restricted is False,
        "fallback": [] if restricted is False else [
            "PyTorch Kineto", "nsys profile --cuda-graph-trace=node", "CUDA Event", "NVML",
        ],
    }


@contextmanager
def _nvml(uuids):
    import pynvml as nv

    nv.nvmlInit()
    try:
        handles = {}
        for uuid in uuids:
            handle = nv.nvmlDeviceGetHandleByUUID(uuid.encode("ascii"))
            found = nv.nvmlDeviceGetUUID(handle)
            if isinstance(found, bytes):
                found = found.decode("ascii")
            if found != uuid:
                raise PermissionError("device UUID mismatch")
            handles[uuid] = handle

        def optional(read):
            try:
                return read()
            except (nv.NVMLError, AttributeError):
                return None

        def sample(uuid):
            device = handles[uuid]
            reasons = getattr(nv, "nvmlDeviceGetCurrentClocksEventReasons", None)
            return {
                "power_w": optional(lambda: nv.nvmlDeviceGetPowerUsage(device) / 1000),
                "temperature_c": optional(
                    lambda: nv.nvmlDeviceGetTemperature(device, nv.NVML_TEMPERATURE_GPU)),
                "sm_clock_mhz": optional(lambda: nv.nvmlDeviceGetClockInfo(device, nv.NVML_CLOCK_SM)),
                "throttle_reasons": optional(
                    lambda: (reasons or nv.nvmlDeviceGetCurrentClocksThrottleReasons)(device)),
                "device_used_mib": optional(lambda: nv.nvmlDeviceGetMemoryInfo(device).used / 2**20),
            }

        yield sample
    finally:
        nv.nvmlShutdown()


_FIELDS = ("power_w", "temperature_c", "sm_clock_mhz", "throttle_reasons", "device_used_mib")
_PEAKS = ("torch_allocated_peak", "torch_reserved_peak", "activation_peak")


def _measurement(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("expected a finite nonnegative measurement")
    return value


def _point(reading, timestamp):
    point = {"t_s": _measurement(timestamp)}
    for key in _FIELDS:
        value = reading.get(key)
        if value is not None:
            _measurement(value)
            if key == "throttle_reasons" and type(value) is not int:
                raise ValueError("expected a throttle bitmask")
        point[key] = value
    return point


def _device_summary(trace, peaks, complete):
    memory = {"device_peak": max((p["device_used_mib"] for p in trace
                                  if p["device_used_mib"] is not None), default=None)}
    for key in _PEAKS:
        value = peaks.get(key)
        memory[key] = _measurement(value) if value is not None else None
    source = peaks.get("activation_source")
    if memory["activation_peak"] is not None and (not isinstance(source, str) or not source.strip()):
        raise ValueError("activation_peak requires activation_source")

    result = {
        "points": len(trace), "complete": complete and len(trace) > 1,
        "activation_source": source if memory["activation_peak"] is not None else None,
    }
    result["missing_points"] = {k: sum(p[k] is None for p in trace) for k in _FIELDS}
    for key in ("temperature_c", "power_w", "sm_clock_mhz"):
        values = [p[key] for p in trace if p[key] is not None]
        result[key + "_mean"] = fmean(values) if values else None
        result[key + "_max"] = max(values, default=None)
    result["throttle_reasons"] = sorted({p["throttle_reasons"] for p in trace
                                         if p["throttle_reasons"] is not None}) or None
    result["duration_s"] = trace[-1]["t_s"] - trace[0]["t_s"] if len(trace) > 1 else None
    result["energy_j"] = None
    if result["complete"] and not result["missing_points"]["power_w"]:
        result["energy_j"] = math.fsum(
            (a["power_w"] + b["power_w"]) / 2 * (b["t_s"] - a["t_s"])
            for a, b in zip(trace, trace[1:])
        )
    return memory, result


def _parity(baseline, candidate):
    """Report comparable deltas only. No power or clock acceptance tolerance is assumed."""
    same_devices = baseline.keys() == candidate.keys()
    changes = {}
    for uuid, row in candidate.items():
        ref = baseline.get(uuid)
        changes[uuid] = {}
        for key in ("power_w", "sm_clock_mhz"):
            name = key + "_mean"
            delta = None
            if (same_devices and ref["complete"] and row["complete"]
                    and ref[name] is not None and row[name] is not None
                    and not ref["missing_points"][key] and not row["missing_points"][key]):
                delta = row[name] - ref[name]
            changes[uuid][key + "_delta"] = delta
    return {"same_devices": same_devices, "by_gpu": changes}


class TelemetryAdapter:
    """One run per adapter. A sampler receives one explicitly granted UUID at a time."""

    def __init__(self, gpu_uuids, *, sampler=None, clock=time.monotonic, interval_s=0.2):
        if (not isinstance(gpu_uuids, (list, tuple)) or not gpu_uuids
                or not all(isinstance(u, str) and u.strip() for u in gpu_uuids)
                or len(set(gpu_uuids)) != len(gpu_uuids)):
            raise ValueError("an explicit nonempty list of distinct granted UUIDs is required")
        self.uuids = tuple(gpu_uuids)
        self.sampler = sampler
        self.clock = clock
        self.interval_s = _measurement(interval_s)
        if not self.interval_s:
            raise ValueError("invalid interval")
        self._stop = Event()
        self._ready = Event()
        self._thread = None
        self._trace = {uuid: [] for uuid in self.uuids}
        self._marks = []
        self._errors = []
        self._profile = None

    def discover(self, **policy):
        self._profile = profiling_capabilities(**policy)
        return {"gpu_uuids": list(self.uuids), "interval_s": self.interval_s,
                "profiling": self._profile}

    def _record(self, sample):
        for uuid, trace in self._trace.items():
            stamp = _measurement(self.clock())
            if trace and stamp <= trace[-1]["t_s"]:
                raise ValueError("non-increasing sample clock")
            try:
                point = _point(sample(uuid), stamp)
            except Exception as exc:
                self._errors.append({"uuid": uuid, "error": type(exc).__name__})
                point = _point({}, stamp)
            trace.append(point)

    def _loop(self):
        context = _nvml(self.uuids) if self.sampler is None else nullcontext(self.sampler)
        try:
            with context as sample:
                while True:
                    start = _measurement(self.clock())
                    self._record(sample)
                    if self._stop.is_set():
                        break
                    remaining = self.interval_s - (_measurement(self.clock()) - start)
                    self._ready.set()
                    if self._stop.wait(max(0, remaining)):
                        # Include the short final interval without extrapolating past stop.
                        self._record(sample)
                        break
        except Exception as exc:
            self._errors.append({"error": type(exc).__name__})
        finally:
            self._ready.set()

    def start(self, *, timeout_s=2.0):
        if self._thread is not None:
            raise RuntimeError("adapter already started")
        _measurement(timeout_s)
        if self._profile is None:
            self.discover()
        self._thread = Thread(target=self._loop, name="benchmark-nvml", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout_s):
            self._stop.set()
            self._errors.append({"error": "startup_timeout"})
            raise TimeoutError("telemetry startup blocked")
        return self

    def mark(self, phase: str):
        if self._thread is None or self._stop.is_set():
            raise RuntimeError("outside telemetry run")
        if not isinstance(phase, str) or not phase.strip():
            raise ValueError("empty phase")
        self._marks.append({"phase": phase, "t_s": _measurement(self.clock())})

    def stop(self, *, timeout_s=2.0):
        if self._thread is None:
            raise RuntimeError("adapter not started")
        self._stop.set()
        self._thread.join(_measurement(timeout_s))
        if self._thread.is_alive():
            self._errors.append({"error": "shutdown_timeout"})
            raise TimeoutError("telemetry shutdown blocked")

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def collect(self, *, sample_count=None, tokens=None, peaks=None, reference=None):
        """Summarize the stopped trace. Reference is a previous collect() result."""
        if self._thread is None or self._thread.is_alive() or not self._stop.is_set():
            raise RuntimeError("stop telemetry before collecting")
        for count in (sample_count, tokens):
            if count is not None and (type(count) is not int or count < 0):
                raise ValueError("invalid denominator")
        peaks = {} if peaks is None else peaks
        if not peaks.keys() <= self._trace.keys():
            raise ValueError("peak for ungranted UUID")
        devices, memory = {}, {}
        for uuid, trace in self._trace.items():
            failed = any(error.get("uuid", uuid) == uuid for error in self._errors)
            memory[uuid], devices[uuid] = _device_summary(
                trace, peaks.get(uuid, {}), not failed)
        energies = [r["energy_j"] for r in devices.values()]
        total = math.fsum(energies) if None not in energies else None
        parity = None
        if reference is not None:
            parity = _parity(reference["resource_usage"]["telemetry"]["by_gpu"], devices)
        usage = {
            "source": "nvml" if self.sampler is None else "injected",
            "interval_s": self.interval_s, "profiling": self._profile,
            "by_gpu": devices, "trace": self._trace, "marks": self._marks,
            "errors": self._errors, "power_clock_parity": parity,
            "energy_j": total, "sample_count": sample_count, "tokens": tokens,
            "j_per_sample": total / sample_count if total is not None and sample_count else None,
            "j_per_1k_tokens": total * 1000 / tokens if total is not None and tokens else None,
        }
        return {"memory_by_gpu_mib": memory, "resource_usage": {"telemetry": usage}}
