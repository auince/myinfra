"""Optional CPU-only page-cache hints for existing coldstart sites.

A single resident thread reads a bounded prefix of the private import cache.
No Python object is loaded from it. A hint never authorizes an execution or
replaces the launcher's fresh deployment, cache and overlay checks.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import os
import re
import sys
import threading
import time
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from .coldstart import _EDITABLE, _source_layout

_MIB = 1 << 20
_HEADER = importlib.util.MAGIC_NUMBER + (3).to_bytes(4, "little")
_SLOTS = 8


def _small(path):
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_size > _MIB:
        raise ValueError("invalid site metadata")
    return path.read_bytes()


def _layout(root, observation):
    if not re.fullmatch("[A-Z][0-9]{1,8}", observation):
        raise ValueError("invalid observation")
    obs = json.loads(_small(root / observation / "observation.json"))
    launcher = _small(root / "bin/run.py")
    if (
        obs["baseline"] != "UB" + observation
        or hashlib.sha256(launcher).hexdigest() != obs["inputs"]["bin/run.py"]
    ):
        raise ValueError("launcher drift")
    # Parse only literal roots in a launcher pinned by an existing observation.
    tree = ast.parse(launcher)
    (attach,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_attach"
    ]
    cache, pin = (ast.literal_eval(value) for value in attach.args[:2])
    cache = Path(cache)
    if (
        cache.resolve(strict=True) != cache
        or cache.stat().st_uid != os.getuid()
        or cache.stat().st_mode & 0o077
        or not re.fullmatch("[a-f0-9]{64}", pin)
    ):
        raise ValueError("invalid private cache")
    manifest = _small(cache / "manifest.json")
    if hashlib.sha256(manifest).hexdigest() != pin:
        raise ValueError("cache pin changed")
    _, pkg, _ = _source_layout(launcher)
    runtime = json.loads(manifest)["runtime"]
    if (
        pkg.name != "site-packages"
        or runtime["pkg"] != str(pkg)
        or runtime["version"] != sys.version
    ):
        raise ValueError("different deployment")
    return cache / "pyc" / pkg.relative_to("/"), pin


def _files(prefix, check):
    """Consider shallow imports first. Never follow links into a checkout."""
    folders = deque(prefix / name for name in ("torch", "vllm") if (prefix / name).exists())
    scanned = 0
    while folders and scanned < 4096:
        check()
        folder = folders.popleft()
        if folder.resolve(strict=True) != folder or not folder.is_dir():
            raise ValueError("invalid cache directory")
        for child in sorted(islice(folder.iterdir(), 4096 - scanned)):
            if scanned % 64 == 0:
                check()
            scanned += 1
            if child.is_symlink():
                raise ValueError("linked cache entry")
            if child.is_dir():
                if not (child.relative_to(prefix).as_posix() + "/").startswith(_EDITABLE):
                    folders.append(child)
            elif child.name.endswith(f".{sys.implementation.cache_tag}.pyc"):
                if not child.is_file() or child.stat().st_nlink != 1:
                    raise ValueError("invalid import cache entry")
                yield child


class WarmPool:
    """One bounded queue per controller. Only the previous hint identity survives."""

    def __init__(self, *, mib=32, mib_per_second=8, stop_file=None):
        if any(type(i) is not int for i in (mib, mib_per_second)) or not (
            1 <= mib <= 128 and 1 <= mib_per_second <= 32
        ):
            raise ValueError("invalid prefetch bounds")
        self._limit = mib * _MIB
        self._rate = mib_per_second * _MIB
        self._stop = threading.Event()
        self._stop_file = stop_file
        self._slots = threading.BoundedSemaphore(_SLOTS)
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="myinfra-prefetch")
        self._last = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        """Interrupt rate limiting and join the reader before any device handoff."""
        self._stop.set()
        self._worker.shutdown(wait=True, cancel_futures=True)

    def _check_stop(self):
        if self._stop.is_set() or (
            self._stop_file is not None and os.path.lexists(self._stop_file)
        ):
            self._stop.set()
            raise CancelledError

    def submit(self, root, observation):
        if not self._slots.acquire(blocking=False):
            raise RuntimeError("prefetch queue full")
        try:
            future = self._worker.submit(self._prepare, Path(root).absolute(), observation)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def _prepare(self, root, observation):
        begin = time.monotonic_ns()
        try:
            self._check_stop()
            prefix, pin = _layout(root, observation)
            self._check_stop()
            duplicate = self._last == (prefix, pin)
            files, size = (0, 0) if duplicate else self._read(prefix)
        except (ValueError, TypeError, KeyError, OSError, SyntaxError, RecursionError):
            raise ValueError("unavailable import prefetch") from None
        self._last = prefix, pin
        return {
            "duplicate": duplicate,
            "files": files,
            "bytes_read": size,
            "elapsed_ms": round((time.monotonic_ns() - begin) / 1e6, 3),
        }

    def _read(self, prefix):
        size = files = 0
        for path in _files(prefix, self._check_stop):
            self._check_stop()
            length = path.stat().st_size
            if length > self._limit - size:
                continue
            with path.open("rb") as f:
                remaining = length
                if length < len(_HEADER):
                    raise ValueError("truncated bytecode")
                while remaining:
                    part = min(remaining, 128 * 1024)
                    if self._stop.wait(part / self._rate):
                        raise CancelledError
                    self._check_stop()
                    block = f.read(part)
                    if len(block) != part or (
                        remaining == length and not block.startswith(_HEADER)
                    ):
                        raise ValueError("unexpected bytecode")
                    remaining -= part
                    size += part
            files += 1
            if size == self._limit:
                break
        if not files:
            raise ValueError("no eligible dependencies")
        return files, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", nargs=2, action="append", required=True, metavar=("SITE", "OBS"))
    parser.add_argument("--mib", type=int, default=32)
    parser.add_argument("--mib-per-second", type=int, default=8)
    args = parser.parse_args()
    if len(args.site) > _SLOTS:
        parser.error("at most eight sites")
    try:
        with WarmPool(mib=args.mib, mib_per_second=args.mib_per_second) as pool:
            jobs = [pool.submit(site, obs) for site, obs in args.site]
            print(json.dumps([job.result() for job in jobs], sort_keys=True))
    except (OSError, ValueError):
        parser.error("site prefetch unavailable")


if __name__ == "__main__":
    main()
