"""Nonblocking, all-or-none GPU leases shared by local MyInfra launchers.

All controllers resolve the same device UUIDs used by the worker. Lock files
contain no state. Never remove them on release: a competing open file descriptor
must continue to refer to the same inode after the current holder exits.
"""
from __future__ import annotations

import fcntl
import hashlib
import math
import os
from pathlib import Path
import shutil
import stat
import threading
import time

from .pilots.worker_launch import _leased_gpus

POLL_S = 0.05
_HOST_LOCK_DIR = Path("/tmp")
# CPU-only hosts can exercise simulated callbacks. GPU hosts always resolve
# UUIDs, including when a controller supplies a custom idle checker.
_SIMULATION_DIR = (None if Path("/dev/nvidiactl").exists() or shutil.which("nvidia-smi")
                   else Path("/tmp") / f"myinfra-sim-{os.getuid()}")
_guard = threading.Lock()
_open_fds = set()


def _after_fork():
    # O_CLOEXEC covers spawned workers. Plain fork() inherits a reference to
    # the same open file description and would otherwise prolong the lease.
    for fd in _open_fds:
        os.close(fd)
    _open_fds.clear()
    _guard.release()


os.register_at_fork(before=_guard.acquire, after_in_child=_after_fork, after_in_parent=_guard.release)


def lease_timeout(value):
    timeout = float(os.environ.get("MYINFRA_GPU_LEASE_TIMEOUT_S", "300") if value is None else value)
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("expected a finite nonnegative GPU lease timeout")
    return timeout


def _lock(path):
    # Read-only handles permit different controller accounts to coordinate.
    # Open an existing file without O_CREAT for sticky directories on Linux.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    with _guard:
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o444)
        except FileExistsError:
            fd = os.open(path, flags)
            created = False
        else:
            created = True
        try:
            if created:
                os.fchmod(fd, 0o444)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size:
                raise PermissionError("invalid GPU lock file")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return None
            if not os.path.samestat(info, path.lstat()):
                raise PermissionError("GPU lock identity changed")
            _open_fds.add(fd)
            return fd
        finally:
            if fd not in _open_fds:
                os.close(fd)


class Lease:
    def __init__(self):
        self._owner = os.getpid()
        self._locks = {}

    @property
    def devices(self):
        return tuple(self._locks)

    def close(self):
        if os.getpid() == self._owner:
            with _guard:
                while self._locks:
                    _, fd = self._locks.popitem()
                    _open_fds.remove(fd)
                    os.close(fd)


class DeviceLocks:
    """Resolve device keys outside the dispatcher condition. Never wait holding a subset."""

    def __init__(self, devices):
        self.paths = {}
        if not devices:
            self.scope = "cpu"
            return
        if _SIMULATION_DIR is not None:
            self.scope = "simulated"
            root = _SIMULATION_DIR
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            info = root.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise PermissionError("expected a private simulated lease directory")
            self.paths = {d: root.resolve() / f"gpu-{d}.lock" for d in devices}
        else:
            self.scope = "host_uuid"
            for device, (uuid, _) in zip(devices, _leased_gpus(devices), strict=True):
                key = hashlib.sha256(uuid.lower().encode()).hexdigest()
                self.paths[device] = _HOST_LOCK_DIR / f"myinfra-gpu-{key}.lock"
            if len(set(self.paths.values())) != len(devices):
                raise ValueError("duplicate physical GPU identity")

    def try_acquire(self, candidates, count):
        """Skip busy pool members, preserving the requested primary and device order."""
        lease = Lease()
        if count == 0:
            return lease
        # Global ordering avoids opposite-order retries on fixed sets.
        # Dynamic pools keep preference order and skip unavailable members.
        order = sorted(candidates, key=self.paths.get) if count == len(candidates) else candidates
        try:
            for device in order:
                fd = _lock(self.paths[device])
                if fd is not None:
                    lease._locks[device] = fd
                    if len(lease._locks) == count:
                        lease._locks = {d: lease._locks[d] for d in candidates if d in lease._locks}
                        return lease
        except BaseException:
            lease.close()
            raise
        lease.close()
        return None

    def acquire(self, candidates, count, timeout_s):
        deadline = time.monotonic() + timeout_s
        lease = self.try_acquire(candidates, count)
        while lease is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("GPU lease timed out")
            time.sleep(min(POLL_S, remaining))
            if time.monotonic() < deadline:
                lease = self.try_acquire(candidates, count)
        return lease
