"""Shared host API capacity and exclusive device queue."""

import fcntl
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

MAX_API = 200


@contextmanager
def capacity(directory: Path, *, timeout=300, maximum=MAX_API):
    if not 1 <= maximum <= MAX_API:
        raise ValueError("invalid API capacity")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (
        directory.is_symlink()
        or directory.stat().st_uid != os.getuid()
        or directory.stat().st_mode & 0o077
    ):
        raise PermissionError("unsafe quota directory")
    end = time.monotonic() + timeout
    start = (os.getpid() + threading.get_native_id()) % maximum
    while True:
        for i in range(maximum):
            slot = directory / str((i + start) % maximum)
            fd = os.open(slot, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                yield
                return
            finally:
                os.close(fd)
        if time.monotonic() >= end:
            raise TimeoutError("API capacity")
        time.sleep(0.1)


@dataclass
class Site:
    root: Path
    device: str
    observation: str
    first: str


def dispatch(items, sites, width, propose, evaluate, receive, queued=None):
    if not 1 <= width <= MAX_API or not sites or len({s.device for s in sites}) != len(sites):
        raise ValueError("invalid resource plan")
    if len({s.root for s in sites}) != len(sites):
        raise ValueError("shared site")
    available = queue.Queue()
    for site in sites:
        available.put(site)
    halt = threading.Event()

    def measure(request):
        site = available.get()
        try:
            if halt.is_set():
                raise RuntimeError("queue suspended")
            return evaluate(site, request)
        except BaseException:
            halt.set()
            raise
        finally:
            available.put(site)

    pending = []
    with (
        ThreadPoolExecutor(max_workers=len(sites)) as gpu,
        ThreadPoolExecutor(max_workers=width) as api,
    ):
        tasks = [api.submit(propose, job) for job in items]
        try:
            for task in as_completed(tasks):
                item = task.result()
                if queued:
                    queued(item)
                pending.append(gpu.submit(measure, item))
                for past in [p for p in pending if p.done()]:
                    receive(past.result())
                    pending.remove(past)
            for future in as_completed(pending):
                receive(future.result())
        except BaseException:
            halt.set()
            for future in tasks + pending:
                future.cancel()
            raise


class Seen:
    def __init__(self):
        self._digests = set()
        self._lock = threading.Lock()

    def reserve(self, digest):
        with self._lock:
            if digest in self._digests:
                raise ValueError("duplicate source")
            self._digests.add(digest)
