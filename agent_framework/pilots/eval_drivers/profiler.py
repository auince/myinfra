"""Optional worker diagnostics. Stage timers measure host wall time without CUDA fences."""

from contextlib import contextmanager
import math
from pathlib import Path
import time

from agent_framework.env_snapshot import write_env_snapshot


class StageTracer:
    """Accumulate repeated stages in milliseconds and retain the innermost failure."""

    def __init__(self):
        self._data = {"exception_stage": None}

    @contextmanager
    def stage(self, name):
        start = time.perf_counter()
        try:
            yield
        except BaseException as exc:
            self.set_exception(name, type(exc))
            raise
        finally:
            self.record(name, (time.perf_counter() - start) * 1000)

    def record(self, name, ms):
        if math.isfinite(ms) and ms >= 0:
            self._data[name] = self._data.get(name, 0.0) + ms

    def set_meta(self, k, v):
        self._data[k] = v

    def set_exception(self, stage, exc_type):
        if self._data["exception_stage"] is None:
            self._data.update(exception_stage=stage, exception_type=getattr(exc_type, "__name__", str(exc_type)))

    def to_dict(self):
        return self._data.copy()


def write_stage_trace(arm_dir: Path, payload: dict) -> Path:
    path = Path(arm_dir) / "stage_trace.json"
    try:
        write_env_snapshot(path, payload)
    except Exception:
        # I/O and serialization failures must not replace the worker's real outcome.
        pass
    return path


def _cuda_enabled(torch, device):
    return (device is None or isinstance(device, int) or str(device).startswith("cuda")) and torch.cuda.is_available()


def capture_memory_breakdown(device=None) -> dict:
    """Unavailable measurements stay null. Allocator slack is a fragmentation estimate."""
    values = dict.fromkeys(("allocated_mib", "reserved_mib", "max_allocated_mib",
                            "fragmentation_ratio", "free_mib", "total_mib"))
    try:
        if str(device).startswith("cpu"):
            return values
        import torch

        if not _cuda_enabled(torch, device):
            return values
        for key, method in (("allocated_mib", "memory_allocated"), ("reserved_mib", "memory_reserved"),
                            ("max_allocated_mib", "max_memory_allocated")):
            try:
                values[key] = int(getattr(torch.cuda, method)(device)) / (1 << 20)
            except Exception:
                pass
        allocated, reserved = values["allocated_mib"], values["reserved_mib"]
        if allocated is not None and reserved is not None:
            values["fragmentation_ratio"] = max(0.0, 1 - allocated / reserved) if reserved else 0.0
        free, total = torch.cuda.mem_get_info(device)
        values.update(free_mib=int(free) / (1 << 20), total_mib=int(total) / (1 << 20))
    except Exception:
        pass
    return values


def _roofline_tag(name, cuda_ms, count):
    # Short launches and bandwidth-heavy primitives are hints, not hardware counters.
    if cuda_ms / max(1, count) < 0.01:
        return "launch_bound"
    if any(op in name.lower() for op in ("copy", "mem", "contiguous", "cat", "index", "gather",
                                         "scatter", "fill", "elementwise", "norm", "softmax", "aten::add",
                                         "aten::mul", "aten::sub", "aten::div")):
        return "memory_bound"
    return "compute_bound"


def _milliseconds(us):
    value = float(us or 0) / 1000
    return value if math.isfinite(value) and value > 0 else 0.0


def profile_torch_step(fn, device=None, *, max_ops=15) -> dict:
    """Profile a disposable diagnostic call only. The callback may fail or never run."""
    try:
        import torch

        profiler = torch.profiler
        activities = [profiler.ProfilerActivity.CPU]
        cuda = _cuda_enabled(torch, device)
        if cuda:
            activities.append(profiler.ProfilerActivity.CUDA)
            torch.cuda.synchronize(device)
        with profiler.profile(activities=activities) as prof:
            start = time.perf_counter()
            fn()
        # Kineto drains pending device work on exit. An explicit device fence
        # inside the profiled region would show up as an extra sync stall.
        wall_ms = (time.perf_counter() - start) * 1000

        ops = []
        stalls = {name: dict(count=0, ms=0.0) for name in
                  ("cudaStreamSynchronize", "cudaDeviceSynchronize", "aten::_local_scalar_dense")}
        for event in prof.key_averages():
            name, count = str(event.key), int(event.count)
            # Newer PyTorch versions report self_device_time_total for all accelerators.
            device_us = getattr(event, "self_device_time_total", None)
            if device_us is None:
                device_us = getattr(event, "self_cuda_time_total", 0)
            cuda_ms = _milliseconds(device_us)
            cpu_ms = _milliseconds(event.self_cpu_time_total)
            if name in stalls:
                stalls[name]["count"] += count
                stalls[name]["ms"] += cpu_ms
            ops.append(dict(name=name, count=count, self_cuda_ms=cuda_ms, self_cpu_ms=cpu_ms,
                            roofline_tag=_roofline_tag(name, cuda_ms, count)))

        def top(field):
            return sorted((op for op in ops if op[field]), key=lambda op: -op[field])[:max(0, max_ops)]

        cuda_total = sum(op["self_cuda_ms"] for op in ops)
        active = min(100.0, 100 * cuda_total / wall_ms) if wall_ms > 0 else 0.0
        return dict(top_cuda_ops=top("self_cuda_ms"), top_cpu_ops=top("self_cpu_ms"), sync_stalls=stalls,
                    wall_ms=wall_ms, gpu_active_pct=active, host_or_launch_gap_pct=100 - active)
    except Exception:
        return {}
