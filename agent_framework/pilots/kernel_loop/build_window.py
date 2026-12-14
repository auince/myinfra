"""Delay new disk-heavy clones during live measurements when every site has work.

This is a scheduling hint only. No candidate output, score or timing is accepted
from the marker. Only the frozen judge can establish usable measurements.
"""

import threading
from contextlib import contextmanager

_lock = threading.Condition()
_active = {}


@contextmanager
def launching(root, task):
    directory = root / "scratch" / task
    with _lock:
        if root in _active:
            raise RuntimeError("site is already in use")
        _active[root] = directory
    try:
        yield
    finally:
        with _lock:
            del _active[root]
            _lock.notify_all()


def wait_to_clone(roots, stop):
    """Let a free card pull work. Do not block a model call or a running device."""
    with _lock:
        while roots and all(root in _active for root in roots):
            timing = any(
                (_active[root] / "snapshot").is_file()
                and not (_active[root] / "process-end.json").is_file()
                for root in roots
            )
            if not timing or stop.exists():
                return
            # Launch has a bounded timeout and always notifies on exit. Poll to
            # observe process-end/STOP early, without holding the launch lock.
            _lock.wait(timeout=0.2)
