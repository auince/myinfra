"""Disk admission is independent of the execution and scoring protocol."""

import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import build_window as gate


class BuildWindow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.roots = [self.base / k for k in ("A", "B")]
        self.stop = self.base / "STOP"
        for root in self.roots:
            (root / "scratch" / "T1").mkdir(parents=True)

    def test_waits_only_when_all_sites_busy_and_at_least_one_measuring(self):
        a, b = self.roots
        (a / "scratch/T1/snapshot").touch()
        blocked = threading.Event()
        wait = gate._lock.wait

        def waiter(*args, **kw):
            blocked.set()
            return wait(*args, **kw)

        with (
            ThreadPoolExecutor(max_workers=1) as pool,
            gate.launching(a, "T1"),
            patch.object(gate._lock, "wait", side_effect=waiter),
        ):
            gate.wait_to_clone(self.roots, self.stop)
            self.assertFalse(blocked.is_set())
            with gate.launching(b, "T1"):
                job = pool.submit(gate.wait_to_clone, self.roots, self.stop)
                self.assertTrue(blocked.wait(3))
                self.assertFalse(job.done())
            job.result(3)

    def test_stop_and_measurement_end_and_exception(self):
        a, b = self.roots
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with (
                gate.launching(a, "T1"),
                gate.launching(b, "T1"),
                patch.object(gate._lock, "wait", side_effect=AssertionError),
            ):
                gate.wait_to_clone(self.roots, self.stop)
                (a / "scratch/T1/snapshot").touch()
                self.stop.touch()
                gate.wait_to_clone(self.roots, self.stop)
                self.stop.unlink()
                (a / "scratch/T1/process-end.json").touch()
                gate.wait_to_clone(self.roots, self.stop)
                raise RuntimeError("abort")
        self.assertFalse(gate._active)
