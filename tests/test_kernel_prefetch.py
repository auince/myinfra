"""Verify asynchronous cache hints with the real dispatcher and offline site doubles."""

import json
import shutil
import threading
import unittest
from concurrent.futures import CancelledError
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import test_kernel_adaptive as adaptive
import test_kernel_warm_pool as imports

from agent_framework.pilots.kernel_loop import council, warm_pool
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import sha
from agent_framework.pilots.kernel_loop.planner import load


class PrefetchTests(unittest.TestCase):
    def setUp(self):
        # The launcher fixture raises if executed. The council fixture replaces
        # paid requests and device evaluation, preserving queue and ledger logic.
        self.site = f = adaptive.AdaptiveCouncil()
        self.cache = c = imports.ImportHints()
        for fixture in (f, c):
            self.addCleanup(fixture.doCleanups)
            fixture.setUp()
        shutil.copytree(c.site / "bin", f.site.root / "bin")
        record = f.site.root / "F1/observation.json"
        data = load(record)
        data["inputs"]["bin/run.py"] = sha(f.site.root / "bin/run.py")
        record.write_text(json.dumps(data))
        self.started = threading.Event()
        self.finished = threading.Event()
        self.enterContext(redirect_stdout(StringIO()))

    def exercise(self, *, enabled=True, sites=None):
        f = self.site
        return council.run(
            f.path,
            sites or [f.site],
            f.root / "cfg",
            [],
            1,
            1,
            memory=False,
            reserve=0,
            lookahead=0,
            prefetch=enabled,
        )

    def events(self):
        rows = (self.site.path / "journal.jsonl").read_bytes().splitlines()
        return [json.loads(row) for row in rows]

    def hold_reader(self):
        def blocked(pool, prefix):
            self.assertEqual(prefix, self.cache.prefix)
            self.reader = threading.current_thread()
            self.started.set()
            try:
                if not pool._stop.wait(5):
                    raise AssertionError("director waited for prefetch")
                raise CancelledError
            finally:
                self.finished.set()

        self.enterContext(patch.object(warm_pool.WarmPool, "_read", blocked))

    def test_director_and_optimizer_proceed_but_device_waits_for_reader_exit(self):
        self.hold_reader()
        f = self.site

        def complete(config, prompt, out):
            self.assertTrue(self.started.wait(3))
            self.assertFalse(self.finished.is_set())
            return f.complete(config, prompt, out)

        def evaluate(site, job):
            self.assertTrue(self.finished.is_set())
            self.assertFalse(self.reader.is_alive())
            self.assertEqual(self.events()[-1]["event"], "queued")
            return f.evaluate(site, job)

        council.complete.side_effect = complete
        council.evaluate.side_effect = evaluate
        self.assertEqual(self.exercise(), "budget")
        self.assertEqual(len(f.workers), 2)
        self.assertEqual(f.finished, 1)
        events = [r["event"] for r in self.events()]
        self.assertEqual(events.count("cache.cancelled"), 1)
        self.assertLess(events.index("planning.end"), events.index("cache.cancelled"))
        self.assertLess(events.index("cache.cancelled"), events.index("queued"))
        self.assertEqual(events[-1], "director.finished")
        self.assertEqual(f.replay()[0]["used"], 1)

    def test_completed_hints_share_only_pages_and_record_one_receipt_per_site(self):
        f = self.site
        other = Site(f.site.root.parent / "two", "SECOND_DEVICE", "F1", "")
        shutil.copytree(f.site.root, other.root)
        before = {p: p.read_bytes() for p in self.cache.root.rglob("*") if p.is_file()}
        original = warm_pool.WarmPool.submit

        def submit(pool, root, observation):
            job = original(pool, root, observation)
            if root == other.root:
                job.add_done_callback(lambda _: self.finished.set())
            return job

        def complete(config, prompt, out):
            self.assertTrue(self.finished.wait(3))
            return f.complete(config, prompt, out)

        council.complete.side_effect = complete
        with patch.object(warm_pool.WarmPool, "submit", submit):
            self.assertEqual(self.exercise(sites=[f.site, other]), "budget")
        records = [r for r in self.events() if r["event"].startswith("cache.")]
        self.assertEqual(
            [(r["site"], r["duplicate"], r["bytes_read"]) for r in records],
            [(0, False, 28), (1, True, 0)],
        )
        self.assertNotIn(str(self.cache.root), json.dumps(records))
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.cache.root.rglob("*") if p.is_file()}
        )

    def test_stop_mid_consultation_cancels_blocked_read_before_sealing(self):
        self.hold_reader()
        f = self.site

        def stop(config, prompt, out):
            self.assertTrue(self.started.wait(3))
            (f.path / "STOP").touch()
            return f.complete(config, prompt, out)

        council.complete.side_effect = stop
        self.assertEqual(self.exercise(), "operator")
        self.assertFalse(self.reader.is_alive())
        council.evaluate.assert_not_called()
        self.assertEqual(
            [r["event"] for r in self.events()][-2:], ["cache.cancelled", "director.finished"]
        )

    def test_director_failure_preserves_sealed_replay_order(self):
        self.hold_reader()
        f = self.site

        def fail(*args):
            self.assertTrue(self.started.wait(3))
            raise council.TransportError("fixture-only-private-message")

        council.complete.side_effect = fail
        self.assertEqual(self.exercise(), "director_failed")
        self.assertFalse(self.reader.is_alive())
        council.evaluate.assert_not_called()
        self.assertEqual(
            [r["event"] for r in self.events()][-3:],
            ["cache.cancelled", "director.failed", "director.finished"],
        )
        self.assertNotIn("fixture-only-private-message", json.dumps(self.events()))
        self.assertEqual(f.replay()[0]["termination"], "director_failed")

    def test_exception_joins_running_reader_without_a_device_job(self):
        self.hold_reader()

        def fail(*args):
            self.assertTrue(self.started.wait(3))
            raise RuntimeError("fixture error")

        council.complete.side_effect = fail
        with self.assertRaisesRegex(RuntimeError, "fixture error"):
            self.exercise()
        self.assertFalse(self.reader.is_alive())
        council.evaluate.assert_not_called()

    def test_bad_pin_reports_only_unavailability(self):
        self.cache.meta.write_bytes(b"tampered")
        original = warm_pool.WarmPool.submit

        def submit(pool, root, observation):
            job = original(pool, root, observation)
            job.add_done_callback(lambda _: self.finished.set())
            return job

        def complete(config, prompt, out):
            self.assertTrue(self.finished.wait(3))
            return self.site.complete(config, prompt, out)

        council.complete.side_effect = complete
        with patch.object(warm_pool.WarmPool, "submit", submit):
            self.assertEqual(self.exercise(), "budget")
        records = [r for r in self.events() if r["event"].startswith("cache.")]
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["event"], "cache.unavailable")
        self.assertEqual(set(records[0]), {"ts_ns", "site", "event"})
        self.assertEqual(self.site.finished, 1)

    def test_disabled_creates_no_background_worker(self):
        with patch.object(warm_pool, "WarmPool", side_effect=AssertionError):
            self.assertEqual(self.exercise(enabled=False), "budget")
        self.assertFalse(any(r["event"].startswith("cache.") for r in self.events()))

    def test_stop_file_interrupts_chunk_and_queued_hint_during_a_long_call(self):
        # No dispatch callback or context exit can drive this cancellation.
        c = self.cache
        stop = c.root / "STOP"
        c.first.write_bytes(warm_pool._HEADER + b"x" * (1 << 19))

        def rate_limit(_seconds):
            self.started.set()
            self.assertTrue(self.finished.wait(3))
            return False

        with (
            warm_pool.WarmPool(stop_file=stop) as pool,
            patch.object(pool._stop, "wait", side_effect=rate_limit) as wait,
            patch.object(warm_pool, "_layout", wraps=warm_pool._layout) as layout,
        ):
            first = pool.submit(c.site, "F2")
            self.assertTrue(self.started.wait(3))
            second = pool.submit(c.site, "F2")
            stop.touch()
            self.finished.set()
            for future in (first, second):
                with self.assertRaises(CancelledError):
                    future.result(timeout=3)
            wait.assert_called_once()
            layout.assert_called_once()
            self.assertIsNone(pool._last)


if __name__ == "__main__":
    unittest.main()
