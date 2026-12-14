"""Shared host API capacity and exclusive device queue."""

import fcntl
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count, islice
from pathlib import Path

MAX_API = 200


class CapacityTimeout(TimeoutError):
    """No shared slot was available. No paid request was made."""


@contextmanager
def capacity(directory: Path, *, timeout=300, maximum=MAX_API, check=None):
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
        if check is not None:
            check()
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
            raise CapacityTimeout("API capacity")
        time.sleep(0.1)


@dataclass
class Site:
    root: Path
    device: str
    observation: str
    first: str


def dispatch(
    items, sites, width, propose, evaluate, receive, queued=None, *, refill=None, skip_device=None
):
    """Run one bounded wave. Only the caller thread touches ledger callbacks.

    With refill enabled, width bounds all outstanding jobs, including queued and
    running device work. Drain completions and hand off ready proposals before
    requesting replacement jobs. Empty refills wait for another completion.
    """
    if not 1 <= width <= MAX_API or not sites or len({s.device for s in sites}) != len(sites):
        raise ValueError("invalid resource plan")
    if len({s.root for s in sites}) != len(sites):
        raise ValueError("shared site")

    def bounded(jobs, room):
        batch = list(islice(jobs, room + 1))
        if len(batch) > room:
            raise ValueError("jobs exceed available slots")
        return batch

    failure, result, proposal = range(3)
    ready = queue.PriorityQueue()
    order = count()
    available = queue.SimpleQueue()
    for site in sites:
        available.put(site)
    halt = threading.Event()

    def post(kind, value):
        ready.put((kind, next(order), value))

    def worker(kind, item):
        site = available.get() if kind == result else None
        try:
            if not halt.is_set():
                value = propose(item) if kind == proposal else evaluate(site, item)
                # Publish before returning this site, preserving its rollback
                # chain even while the host is busy receiving or refilling.
                post(kind, value)
        except BaseException as error:
            halt.set()
            post(failure, error)
        finally:
            if site is not None:
                available.put(site)

    with (
        ThreadPoolExecutor(max_workers=len(sites)) as gpu,
        ThreadPoolExecutor(max_workers=width) as api,
    ):
        try:
            active = 0
            for job in bounded(items, width) if refill is not None else items:
                api.submit(worker, proposal, job)
                active += 1
            refill_due = False
            while active or refill_due:
                try:
                    kind, _, item = ready.get(block=not refill_due)
                except queue.Empty:
                    refill_due = False
                    if not halt.is_set():
                        room = width - active
                        for job in bounded(refill(room), room):
                            api.submit(worker, proposal, job)
                            active += 1
                    continue
                if kind == failure:
                    raise item
                if halt.is_set():
                    continue  # The first worker failure is being published.
                if kind == result:
                    receive(item)
                    active -= 1
                    refill_due = refill is not None and active < width
                else:
                    if queued is not None:
                        queued(item)
                    if skip_device is not None and skip_device(item):
                        post(result, item)
                    else:
                        gpu.submit(worker, result, item)
        except BaseException:
            halt.set()
            api.shutdown(wait=False, cancel_futures=True)
            gpu.shutdown(wait=False, cancel_futures=True)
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
