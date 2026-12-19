"""Exercise OS locks with independent spawned controllers and no CUDA access."""
import json
import multiprocessing
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from agent_framework import gpu_leases, multi_task_scheduler as scheduler


def _job(name, devices, fn, count=None):
    return scheduler.ScheduledExperiment(name, "A1", (), "screen", fn, devices, gpu_count=count)


def _controller(root, devices, queued, connection, physical):
    def trial(leased):
        connection.send(leased)
        if not connection.poll(10) or connection.recv() != "release":
            raise RuntimeError("test controller did not release")

    with (patch.object(gpu_leases, "_SIMULATION_DIR", None if physical else root / "locks"),
          patch.object(gpu_leases, "_HOST_LOCK_DIR", root),
          patch.object(gpu_leases, "_leased_gpus", return_value=[("GPU-abc", "8")]),
          patch.object(scheduler, "record_run_snapshot")):
        if queued:
            queue = scheduler.HardwareLeaseQueue(root / "owner", lease_timeout_s=2,
                                                 gpu_idle_checker=lambda _: True)
            try:
                outcome = queue.submit(_job("one", devices, trial))
                if outcome.error:
                    raise outcome.error
            finally:
                queue.shutdown()
        else:
            scheduler.run_experiment(None, "one", "A1", (), "screen", devices, trial)
    connection.close()


class HostLeases(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(gpu_leases, "_SIMULATION_DIR", self.root / "locks"))
        self.enterContext(patch.object(scheduler, "record_run_snapshot"))

    def owner(self, devices, *, queued=False, physical=False):
        ctx = multiprocessing.get_context("spawn")
        parent, child = ctx.Pipe()
        process = ctx.Process(target=_controller, args=(self.root, devices, queued, child, physical))
        process.start()
        child.close()

        def cleanup():
            if process.is_alive():
                process.kill()
            process.join(5)
            parent.close()

        self.addCleanup(cleanup)
        self.assertTrue(parent.poll(8))
        self.assertEqual(parent.recv(), devices)
        return process, parent

    def queue(self, timeout=2):
        queue = scheduler.HardwareLeaseQueue(
            self.root / "local", gpu_idle_checker=lambda _: True, lease_timeout_s=timeout)
        self.addCleanup(queue.shutdown)
        return queue

    def journal(self):
        return [json.loads(row) for row in (self.root / "local/scheduler_journal.jsonl").read_text().splitlines()]

    def test_standalone_blocks_overlapping_queue_but_no_partial_reservation(self):
        process, parent = self.owner(("1",))
        queue = self.queue()
        both = queue.submit_async(_job("both", ("0", "1"), lambda d: d))
        # A later pool request is allowed to skip the busy device and use 0.
        pool = queue.submit_async(_job("pool", ("1", "2", "0"), lambda d: d, 2))
        self.assertEqual(pool.result(2).result, ("2", "0"))
        self.assertFalse(both.running() or both.done())
        self.assertIn("lease_wait", [event["event"] for event in self.journal()])
        parent.send("release")
        self.assertEqual(both.result(3).result, ("0", "1"))
        process.join(5)
        self.assertEqual(process.exitcode, 0)
        events = [row for row in self.journal() if row["task_id"] == "both"]
        self.assertEqual([row["event"] for row in events], ["queued", "lease_wait", "cooldown", "dispatched", "completed"])
        self.assertGreater(events[-1]["lease_wait_s"], 0)

    def test_queue_and_standalone_recover_both_locks_after_sigkill(self):
        owner, _ = self.owner(("1", "0"), queued=True)
        for device in ("0", "1"):
            with self.assertRaises(TimeoutError):
                scheduler.run_experiment(None, "two", "A1", (), "screen", (device,), self.fail,
                                         lease_timeout_s=0)
        owner.kill()
        owner.join(5)
        self.assertFalse(owner.is_alive())
        got = scheduler.run_experiment(None, "two", "A1", (), "screen", ("0", "1"), lambda d: d,
                                       lease_timeout_s=1)
        self.assertEqual(got, ("0", "1"))

    def test_timeout_and_cancellation_do_not_dispatch(self):
        owner, parent = self.owner(("1",))
        queue = self.queue(.12)
        begin = time.monotonic()
        cancelled = queue.submit_async(_job("cancel", ("1",), self.fail))
        self.assertTrue(cancelled.cancel())
        outcome = queue.submit_async(_job("wait", ("0", "1"), self.fail)).result(2)
        self.assertIsInstance(outcome.error, TimeoutError)
        self.assertEqual(outcome.devices, ())
        self.assertGreaterEqual(time.monotonic() - begin, .1)
        self.assertEqual(queue.submit(_job("cpu", (), lambda d: d)).result, ())
        self.assertFalse(any(row["event"] == "dispatched" and row["task_id"] != "cpu"
                             for row in self.journal()))
        stats = json.loads((self.root / "local/scheduler_summary.json").read_bytes())
        self.assertEqual((stats["lease_timeouts"], stats["failed"]), (1, 1))
        parent.send("release")
        owner.join(5)
        self.assertEqual(owner.exitcode, 0)

    def test_uuid_identity_across_different_index_orders(self):
        owner, parent = self.owner(("0",), physical=True)
        with (patch.object(gpu_leases, "_SIMULATION_DIR", None),
              patch.object(gpu_leases, "_HOST_LOCK_DIR", self.root),
              patch.object(gpu_leases, "_leased_gpus", return_value=[("GPU-ABC", "8"), ("GPU-def", "9")])):
            got = scheduler.run_experiment(None, "reordered", "A1", (), "trial", ("2", "0"),
                                           lambda d: d, gpu_count=1, lease_timeout_s=0)
        self.assertEqual(got, ("0",))
        parent.send("release")
        owner.join(5)
        self.assertEqual(owner.exitcode, 0)

    def test_nested_submission_fails_immediately(self):
        queue = self.queue()

        def nested():
            return scheduler.run_experiment(None, "two", "A1", (), "screen", ("0",), self.fail)

        outcome = queue.submit_async(_job("outer", ("0",), nested)).result(2)
        self.assertIsInstance(outcome.error, RuntimeError)
        self.assertIn("nested", str(outcome.error))

    def test_invalid_file_or_failed_trial_releases_every_lock(self):
        locks = gpu_leases.DeviceLocks(("0", "1"))
        locks.paths["1"].symlink_to(self.root / "other")
        queue = self.queue()
        refusal = queue.submit_async(_job("pair", ("0", "1"), self.fail)).result(2)
        self.assertIsInstance(refusal.error, OSError)
        self.assertFalse((self.root / "other").exists())
        with self.assertRaisesRegex(ValueError, "trial"):
            scheduler.run_experiment(None, "one", "a", (), "trial", ("0",),
                                     lambda: (_ for _ in ()).throw(ValueError("trial")), lease_timeout_s=0)
        self.assertEqual(queue.submit(_job("again", ("0",), lambda d: d)).result, ("0",))

    @unittest.skipUnless(hasattr(os, "fork"), "requires POSIX fork")
    def test_fork_does_not_extend_the_parents_lease(self):
        locks = gpu_leases.DeviceLocks(("0",))
        lease = locks.acquire(("0",), 1, 0)
        reader, writer = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(writer)
            os.read(reader, 1)
            os._exit(0)
        os.close(reader)
        try:
            lease.close()
            next_lease = locks.acquire(("0",), 1, 1)
            next_lease.close()
        finally:
            os.close(writer)
            os.waitpid(pid, 0)
