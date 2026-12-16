"""Best-effort, device-scoped power and utilization measurements."""

import math
import os
import statistics
import subprocess
import threading

_FIELDS = ("power.draw", "power.limit", "utilization.gpu", "utilization.memory",
           "memory.used", "temperature.gpu")


def _reading(value):
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def _mean(values):
    return statistics.fmean(values) if values else None


def _p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1] if values else None


class GpuPowerMonitor:
    """Sample only during the measured arm. Missing counters never count as zero."""

    def __init__(self, devices, interval_s=0.5):
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("expected a positive sampling interval")
        self.devices = tuple(dict.fromkeys(map(str, devices)))
        self.interval_s = interval_s
        self._done = threading.Event()
        self._thread = None
        self._rows = []

    def _sample(self):
        output = subprocess.check_output(
            ["nvidia-smi", "-i", ",".join(self.devices), "--query-gpu=index," + ",".join(_FIELDS),
             "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
            env={k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ},
        )
        for line in output.splitlines():
            index, *values = line.split(",")
            if index.strip() not in self.devices or len(values) != len(_FIELDS):
                continue
            row = tuple(map(_reading, values))
            if any(v is not None for v in row):
                self._rows.append(row)

    def _poll(self):
        while True:
            try:
                self._sample()
            except FileNotFoundError:
                return
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            if self._done.wait(self.interval_s):
                return

    def start(self):
        if self.devices and self._thread is None:
            self._thread = threading.Thread(target=self._poll, daemon=True, name="gpu-power")
            self._thread.start()
        return self

    def stop(self):
        self._done.set()
        if self._thread:
            self._thread.join()
        return self.summary()

    def summary(self):
        rows = self._rows.copy()
        draw = [r[0] for r in rows if r[0] is not None]
        limits = [r[1] for r in rows if r[1]]
        # Pair readings on the same device and tick, even for heterogeneous GPU sets.
        ratios = [r[0] / r[1] for r in rows if r[0] is not None and r[1]]
        gpu = [r[2] for r in rows if r[2] is not None and r[2] <= 100]
        mem = [r[3] for r in rows if r[3] is not None and r[3] <= 100]
        return dict(power_draw_w_mean=_mean(draw), power_draw_w_p95=_p95(draw),
                    power_limit_w=_mean(limits), power_wall_ratio=_mean(ratios),
                    gpu_util_mean_pct=_mean(gpu), gpu_util_p95_pct=_p95(gpu),
                    mem_util_mean_pct=_mean(mem), samples=len(rows))

    __enter__ = start

    def __exit__(self, *exc):
        self.stop()
