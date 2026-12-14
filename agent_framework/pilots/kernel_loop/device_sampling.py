"""Independent one-second, site-ordered GPU samples for utilization.report.

Only validated local timestamps, numeric site indexes, GPU percentages and MiB
reach the CSV. Missing rows are counted, never filled or inferred from a peer.
"""

import math
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from .resources import _LIMITS, _uuid


def _devices(sites):
    if type(sites) not in (list, tuple) or not 1 <= len(sites) <= 200:
        raise ValueError("invalid sampling sites")
    raw = [getattr(site, "device", None) for site in sites]
    if not all(type(value) is str for value in raw):
        raise ValueError("missing sampling device")
    devices = tuple(map(_uuid, raw))
    if len(set(devices)) != len(devices):
        raise ValueError("repeated sampling device")
    return devices


def _query(slots):
    result = subprocess.run(
        [
            "nvidia-smi",
            "--id=" + ",".join(slots),
            "--query-gpu=timestamp,uuid,utilization.gpu,memory.used",
            "--format=csv,noheader,nounits",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        encoding="ascii",
        env={"PATH": os.defpath, "LC_ALL": "C"},
        check=True,
        timeout=2,
    )
    rows, seen = {}, set()
    invalid = 0
    for line in result.stdout.splitlines():
        try:
            stamp, device, gpu, memory = (part.strip() for part in line.split(","))
            index = slots[_uuid(device)]
            if index in seen:
                # Conflicting rows leave this device entirely unobserved for this tick.
                rows.pop(index, None)
                raise ValueError("ambiguous sample")
            seen.add(index)
            datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f")
            if not (
                gpu.isdigit()
                and memory.isdigit()
                and int(gpu) <= 100
                and int(memory) <= _LIMITS["used_mib"]
            ):
                raise ValueError("bad sensor")
            rows[index] = f"{stamp},{index},{int(gpu)},{int(memory)}\n"
        except (KeyError, ValueError, OverflowError):
            invalid += 1
    return [rows[index] for index in sorted(rows)], invalid


class _Recorder:
    def __init__(self, devices):
        self._slots = {device: i for i, device in enumerate(devices)}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._polls = self._samples = self._failed = 0
        self._skipped = self._invalid = self._write_errors = 0

    def _sample(self, output):
        try:
            rows, invalid = _query(self._slots)
        except (OSError, ValueError, subprocess.SubprocessError):
            # Never retain or log command arguments, driver output or exceptions.
            rows, invalid = [], 0
        try:
            if rows:
                payload = "".join(rows).encode("ascii")
                if output.write(payload) != len(payload):
                    raise OSError("incomplete sample write")
        except OSError:
            rows = []
            self._stop.set()
            with self._lock:
                self._write_errors += 1
        with self._lock:
            self._polls += 1
            self._failed += not rows
            self._samples += len(rows)
            self._invalid += invalid

    def _loop(self, output, deadline, stop):
        while not self._stop.is_set():
            now = time.monotonic()
            if now > deadline:
                # No catch-up bursts or synthetic samples after a stalled driver.
                skipped = math.ceil(now - deadline)
                deadline += skipped
                with self._lock:
                    self._skipped += skipped
            if self._stop.wait(deadline - now) or os.path.lexists(stop):
                break
            self._sample(output)
            deadline += 1

    def summary(self):
        """Missed counts absent rows in attempted polls. Skipped ticks are separate."""
        with self._lock:
            return {
                "interval_s": 1,
                "devices": len(self._slots),
                "polls": self._polls,
                "samples": self._samples,
                "missed": self._polls * len(self._slots) - self._samples,
                "failed_polls": self._failed,
                "invalid_rows": self._invalid,
                "skipped_ticks": self._skipped,
                "write_errors": self._write_errors,
            }


def _exclusive(path, flags):
    return os.open(path, flags | os.O_NOFOLLOW, 0o600)


@contextmanager
def recording(sites, path, *, stop_file=None):
    """Flush the first poll before yielding and join the worker before closing."""
    sampler = _Recorder(_devices(sites))
    path = Path(path)
    stop = path.parent / "STOP" if stop_file is None else Path(stop_file)
    # No buffered rows can be flushed after a write failure or task exception.
    with open(path, "xb", buffering=0, opener=_exclusive) as output:
        os.fchmod(output.fileno(), 0o600)
        thread = None
        try:
            if not os.path.lexists(stop):
                deadline = time.monotonic() + 1
                sampler._sample(output)
                thread = threading.Thread(
                    target=sampler._loop,
                    args=(output, deadline, stop),
                    name="myinfra-device-sampling",
                    daemon=True,
                )
                thread.start()
            yield sampler
        finally:
            sampler._stop.set()
            if thread is not None and thread.ident is not None:
                thread.join()
