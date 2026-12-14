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
from typing import Callable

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


@dataclass(frozen=True)
class BackgroundRefill:
    """The API pool runs ask. Only the dispatcher may call admit and touch the ledger."""

    ask: Callable
    admit: Callable


def dispatch(
    items,
    sites,
    width,
    propose,
    evaluate,
    receive,
    queued=None,
    *,
    refill=None,
    skip_device=None,
    lookahead=0,
):
    """Run one bounded wave. Only the caller thread touches ledger callbacks.

    Width bounds concurrent planners. Once a proposal transfers to a device,
    lookahead extra jobs may enter, up to width + lookahead overall. The default
    retains the original all-in-flight bound. A single asynchronous director
    request may fill open slots without blocking device handoffs or receipts.
    """
    if not 1 <= width <= MAX_API or not sites or len({s.device for s in sites}) != len(sites):
        raise ValueError("invalid resource plan")
    if type(lookahead) is not int or not 0 <= lookahead <= MAX_API - width:
        raise ValueError("invalid lookahead")
    if lookahead and refill is None:
        raise ValueError("lookahead requires refill")
    if len({s.root for s in sites}) != len(sites):
        raise ValueError("shared site")

    def bounded(jobs, room):
        batch = list(islice(jobs, room + 1))
        if len(batch) > room:
            raise ValueError("jobs exceed available slots")
        return batch

    failure, result, proposal, director = range(4)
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
                if kind == director:
                    value = item.ask()
                elif kind == proposal:
                    value = propose(item)
                else:
                    value = evaluate(site, item)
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
            active = planning = 0
            pending = None

            def room():
                return min(width - planning, width + lookahead - active)

            def admit(jobs):
                nonlocal active, planning
                for job in bounded(jobs, room()) if refill is not None else jobs:
                    api.submit(worker, proposal, job)
                    active += 1
                    planning += 1

            admit(items)
            refill_due = False
            while active or refill_due or pending is not None:
                try:
                    kind, _, item = ready.get(block=not refill_due or pending is not None)
                except queue.Empty:
                    refill_due = False
                    if not halt.is_set() and room() > 0:
                        more = refill(room())
                        if isinstance(more, BackgroundRefill):
                            # No other refill may consume the reserved room while
                            # this is in flight. Results only increase free space.
                            pending = more
                            api.submit(worker, director, more)
                        else:
                            admit(more)
                    continue
                if kind == failure:
                    raise item
                if halt.is_set():
                    continue  # The first worker failure is being published.
                if kind == director:
                    admit(pending.admit(item))
                    pending = None
                elif kind == result:
                    receive(item)
                    active -= 1
                    refill_due = refill is not None
                else:
                    planning -= 1
                    if queued is not None:
                        queued(item)
                    if skip_device is not None and skip_device(item):
                        post(result, item)
                    else:
                        gpu.submit(worker, result, item)
                        if lookahead:
                            refill_due = True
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
