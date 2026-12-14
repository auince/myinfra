"""Local build artifacts and a pool of persistent POSIX JSON workers."""

import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path


def compute_cache_key(sources: dict[str, bytes | str], toolchain: dict[str, str]) -> str:
    """Length-frame both mappings so field boundaries are unambiguous."""
    digest = hashlib.sha256()
    for mapping in (sources, toolchain):
        digest.update(len(mapping).to_bytes(8, "big"))
        for name, value in sorted(mapping.items()):
            for field in (name, value):
                data = field.encode() if isinstance(field, str) else field
                digest.update(len(data).to_bytes(8, "big"))
                digest.update(data)
    return digest.hexdigest()


def _size(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


class ContentAddressedBuildCache:
    """Share one instance per directory. Only entry contents and LRU persist."""

    def __init__(self, cache_dir: Path, *, max_entries: int = 64,
                 max_bytes: int = 512 * 1024 * 1024):
        if max_entries < 1 or max_bytes < 0:
            raise ValueError("invalid cache limits")
        self._root = Path(cache_dir).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._limits = max_entries, max_bytes
        self._lock = threading.Lock()
        self._hits = self._misses = self._evictions = 0
        entries = (p for p in self._root.glob("entry-*") if not p.is_symlink() and p.is_dir())
        self._sizes = OrderedDict(
            (p, _size(p)) for p in sorted(entries, key=lambda p: p.stat().st_mtime_ns)
        )
        self._evict()

    def _path(self, key):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
            raise ValueError("invalid cache key")
        return self._root / ("entry-" + key)

    def _touch(self, path):
        os.utime(path, None)
        self._sizes.move_to_end(path)

    def _evict(self):
        count, budget = self._limits
        while len(self._sizes) > count or sum(self._sizes.values()) > budget:
            oldest = next(iter(self._sizes))
            shutil.rmtree(oldest)
            del self._sizes[oldest]
            self._evictions += 1

    def put(self, key: str, src_dir: Path) -> Path:
        path = self._path(key)
        if self._root.is_relative_to(Path(src_dir).resolve()):
            raise ValueError("cache cannot be inside source tree")
        with self._lock:
            if path not in self._sizes:
                with tempfile.TemporaryDirectory(dir=self._root) as tmp:
                    stage = Path(tmp) / "tree"
                    shutil.copytree(src_dir, stage)
                    size = _size(stage)
                    if size > self._limits[1]:
                        raise ValueError("artifact exceeds cache byte limit")
                    os.replace(stage, path)
                    self._sizes[path] = size
            self._touch(path)
            self._evict()
            return path

    def export(self, key: str, dest_dir: Path) -> bool:
        path = self._path(key)
        with self._lock:
            if path not in self._sizes:
                self._misses += 1
                return False
            if Path(dest_dir).resolve().is_relative_to(self._root):
                raise ValueError("export outside the cache directory")
            shutil.copytree(path, dest_dir, dirs_exist_ok=True)
            self._touch(path)
            self._hits += 1
            return True

    def stats(self) -> dict:
        with self._lock:
            return dict(entries=len(self._sizes), total_bytes=sum(self._sizes.values()),
                        hits=self._hits, misses=self._misses, evictions=self._evictions)


def _exchange(proc, wire, deadline):
    """Bound writes and partial response reads by the same deadline."""
    pending = memoryview(wire)
    line = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdin, selectors.EVENT_WRITE)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                raise TimeoutError("worker timed out")
            try:
                if pending:
                    pending = pending[os.write(proc.stdin.fileno(), pending):]
                    if not pending:
                        selector.unregister(proc.stdin)
                        selector.register(proc.stdout, selectors.EVENT_READ)
                else:
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        raise BrokenPipeError("worker exited before replying")
                    line.extend(chunk)
                    if b"\n" in chunk:
                        return json.loads(line)
            except BlockingIOError:
                continue


def _stop(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (PermissionError, ProcessLookupError):
        proc.kill()
    proc.wait()
    proc.stdin.close()
    proc.stdout.close()


class PersistentWorkerPool:
    """Return the worker reply with timing fields. Transport failures set ok=False."""

    def __init__(self, worker_cmd: list[str], *, pool_size: int = 1,
                 default_timeout_s: float = 30.0):
        if pool_size < 1 or default_timeout_s <= 0:
            raise ValueError("pool size and timeout must be positive")
        self._cmd = list(worker_cmd)
        self._timeout = default_timeout_s
        self._condition = threading.Condition()
        self._idle = []
        self._busy = 0
        self._closed = False
        try:
            for _ in range(pool_size):
                self._idle.append(self._spawn())
        except BaseException:
            self.close()
            raise

    def _spawn(self):
        proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                bufsize=0, start_new_session=True)
        try:
            os.set_blocking(proc.stdin.fileno(), False)
            os.set_blocking(proc.stdout.fileno(), False)
            return proc
        except BaseException:
            _stop(proc)
            raise

    def run(self, payload: dict, *, timeout_s: float | None = None) -> dict:
        """Timeout covers execution after acquisition. close drains active requests."""
        timeout = self._timeout if timeout_s is None else timeout_s
        request_id = uuid.uuid4().hex
        wire = (json.dumps(dict(id=request_id, payload=payload)) + "\n").encode()
        queued = time.monotonic()
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._idle)
            if self._closed:
                raise RuntimeError("pool closed")
            proc = self._idle.pop()
            self._busy += 1

        started = time.monotonic()
        pid = proc.pid
        healthy = respawned = False
        try:
            if proc.poll() is not None:
                _stop(proc)
                proc = None
                proc = self._spawn()
                pid = proc.pid
                respawned = True
            reply = _exchange(proc, wire, started + timeout)
            if not isinstance(reply, dict) or reply.get("id") != request_id or "ok" not in reply:
                raise ValueError("invalid worker reply")
            healthy = True
        except (OSError, ValueError) as exc:
            reply = dict(id=request_id, ok=False, result=None, error=str(exc))
        finally:
            elapsed = time.monotonic() - started
            with self._condition:
                try:
                    if proc is not None and (not healthy or self._closed):
                        _stop(proc)
                        proc = None
                    if not self._closed:
                        if proc is None:
                            proc = self._spawn()
                            respawned = True
                        self._idle.append(proc)
                except BaseException:
                    self._shutdown()
                    raise
                finally:
                    self._busy -= 1
                    self._condition.notify_all()
        return dict(reply, worker_pid=pid, queue_ms=(started - queued) * 1000,
                    execute_ms=elapsed * 1000, respawned=respawned)

    def _shutdown(self):
        self._closed = True
        while self._idle:
            _stop(self._idle.pop())
        self._condition.notify_all()

    def close(self):
        with self._condition:
            self._shutdown()
            self._condition.wait_for(lambda: not self._busy)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
