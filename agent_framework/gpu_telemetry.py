"""Best-effort, device-scoped power and utilization measurements."""

import math
import os
import re
import statistics
import subprocess
import threading
import time

_FIELDS = ("power.draw", "power.limit", "utilization.gpu", "utilization.memory",
           "memory.used", "temperature.gpu", "memory.total", "clocks.current.sm",
           "clocks.max.sm", "clocks.current.memory", "pstate")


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


def classify_bottleneck(summary: dict) -> dict:
    """Heuristics from utilization counters, not measured bandwidth or FLOPs."""
    gpu, mem, wall, draw, limit, vram = (summary.get(key) for key in (
        "gpu_util_mean_pct", "mem_util_mean_pct", "power_wall_ratio",
        "power_draw_w_mean", "power_limit_w", "vram_utilization_pct"))
    ratio = mem / gpu if gpu and mem is not None else None
    spare = limit - draw if limit and draw is not None else None
    if wall is None and limit and draw is not None:
        wall = draw / limit
    evidence = [f"{name}={value:.3g}" for name, value in (
        ("gpu_pct", gpu), ("memory_busy_pct", mem), ("power_ratio", wall),
        ("vram_pct", vram)) if value is not None]
    if not summary.get("samples", 1) or gpu is None or mem is None:
        regime = "insufficient_samples"
    elif mem >= 65 and (mem >= gpu * 1.1 or (mem >= 85 and wall is not None and wall < .8)):
        regime = "memory_bandwidth_bound"
    elif gpu < 35 and mem < 35 and (wall is None or wall < .65):
        regime = "host_or_launch_bound"
    elif gpu >= 75 and mem < 25 and wall is not None and wall < 0.45:
        regime = "comm_or_launch_spin_bound"
    elif (gpu >= 85 and (wall is None or wall >= 0.65)) or (wall is not None and wall >= 0.85):
        regime = "compute_or_power_bound"
    else:
        regime = "latency_or_small_batch_bound"
    return dict(regime=regime, mem_to_sm_ratio=ratio, power_headroom_w=spare, evidence=evidence)


class GpuPowerMonitor:
    """Sample only during the measured arm. Missing counters never count as zero."""

    def __init__(self, devices, interval_s=0.5, *, on_sample=None, notify_interval_s=2.0):
        if not math.isfinite(interval_s) or interval_s <= 0:
            raise ValueError("expected a positive sampling interval")
        self.devices = tuple(dict.fromkeys(map(str, devices)))
        self.interval_s = interval_s
        self._done = threading.Event()
        self._thread = None
        self._rows = []
        self._lock = threading.Lock()
        self._origin = time.monotonic()
        self._fields = _FIELDS
        self.on_sample = on_sample
        self.notify_interval_s = notify_interval_s

    def _query(self):
        return subprocess.check_output(
            ["nvidia-smi", "-i", ",".join(self.devices), "--query-gpu=index," + ",".join(self._fields),
             "--format=csv,noheader,nounits"],
            text=True, timeout=3, stderr=subprocess.DEVNULL,
            env={k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ},
        )

    def _sample(self):
        try:
            output = self._query()
        except subprocess.CalledProcessError:
            if len(self._fields) == 6:
                raise
            self._fields = _FIELDS[:6]
            output = self._query()
        tick = time.monotonic() - self._origin
        batch = []
        for line in output.splitlines():
            index, *values = line.split(",")
            if index.strip() not in self.devices or len(values) not in (6, 11):
                continue
            state = values.pop().strip() if len(values) == 11 else ""
            row = tuple(map(_reading, values))
            if any(v is not None for v in row):
                batch.append((tick, row + (None,) * (10 - len(row)),
                              state if re.fullmatch(r"P[0-9]+", state) else None))
        with self._lock:
            self._rows.extend(batch)

    def _poll(self):
        due = 0
        while True:
            try:
                self._sample()
                if self.on_sample and time.monotonic() >= due:
                    due = time.monotonic() + self.notify_interval_s
                    try:
                        self.on_sample(self.live_snapshot())
                    except Exception:
                        pass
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
        return self._summary(self._records())

    def _records(self):
        with self._lock:
            records = self._rows.copy()
        # Older injected samplers append the original six counters directly.
        return [(0., tuple(r) + (None,) * 4, None) if len(r) == 6 else r for r in records]

    def live_snapshot(self, tail_samples=12) -> dict:
        records = self._records()
        points = [dict(t_rel_s=t, gpu_util=r[2], mem_util=r[3], power_w=r[0],
                       power_ratio=r[0] / r[1] if r[0] is not None and r[1] else None,
                       vram_mib=r[4], sm_mhz=r[7])
                  for t, r, _ in records[-max(1, tail_samples):]]
        return dict(summary=self._summary(records), latest=points[-1] if points else None,
                    timeline_tail=points if tail_samples > 0 else [])

    @staticmethod
    def _summary(records):
        rows = [r for _, r, _ in records]

        def column(index):
            return [r[index] for r in rows if r[index] is not None]

        draw = column(0)
        limits = [r[1] for r in rows if r[1]]
        # Pair readings on the same device and tick, even for heterogeneous GPU sets.
        ratios = [r[0] / r[1] for r in rows if r[0] is not None and r[1]]
        gpu = [r[2] for r in rows if r[2] is not None and r[2] <= 100]
        mem = [r[3] for r in rows if r[3] is not None and r[3] <= 100]
        result = dict(power_draw_w_mean=_mean(draw), power_draw_w_p95=_p95(draw),
                      power_limit_w=_mean(limits), power_wall_ratio=_mean(ratios),
                      gpu_util_mean_pct=_mean(gpu), gpu_util_p95_pct=_p95(gpu),
                      mem_util_mean_pct=_mean(mem), samples=len(rows))

        result.update(vram_used_mib_mean=_mean(column(4)), vram_used_mib_peak=max(column(4), default=None),
                      vram_total_mib=_mean(column(6)), temp_c_mean=_mean(column(5)),
                      vram_utilization_pct=_mean([100 * r[4] / r[6] for r in rows if r[6] and r[4] is not None]),
                      sm_clock_mhz_mean=_mean(column(7)), sm_clock_max_mhz=max(column(8), default=None),
                      mem_clock_mhz_mean=_mean(column(9)), pstate_latest=records[-1][2] if records else None)
        result["bottleneck_diagnosis"] = diagnosis = classify_bottleneck(result)
        result["bottleneck_hint"] = diagnosis["regime"]
        return result

    __enter__ = start

    def __exit__(self, *exc):
        self.stop()
