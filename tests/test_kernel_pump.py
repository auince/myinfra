"""Replay rolling scheduling on CPU. No live devices or provider connections."""

import threading
import unittest
from itertools import islice, repeat
from pathlib import Path

from agent_framework.pilots.kernel_loop.dispatch import Site, dispatch


def identity(item):
    return item


class Pump(unittest.TestCase):
    def setUp(self):
        self.sites = [Site(Path("one"), "D1", "", "")]
        self.host = threading.get_ident()

    def host_only(self):
        self.assertEqual(threading.get_ident(), self.host)

    def test_result_and_refill_do_not_wait_for_last_proposal(self):
        # The second planner cannot finish until its *replacement peer* has run.
        release = threading.Event()
        rows = []
        slots = []

        def plan(item):
            if item == "slow":
                self.assertTrue(release.wait(5))
            return item

        def receive(item):
            self.host_only()
            rows.append(item)
            if item == "replacement":
                release.set()

        def refill(room):
            self.host_only()
            slots.append((room, len(rows)))
            if len(rows) == 1:
                return iter(["replacement"])
            return []

        dispatch(["first", "slow"], self.sites, 2, plan, lambda s, x: x, receive, refill=refill)
        self.assertEqual(rows, ["first", "replacement", "slow"])
        self.assertEqual(slots[0], (1, 1))
        self.assertEqual(slots[-1], (2, 3))
        self.assertEqual(len(slots), len(set(slots)))

    def test_rejected_job_needs_no_free_device_and_still_frees_a_slot(self):
        occupied, release = threading.Event(), threading.Event()
        real, received = [], []
        callbacks = []

        def plan(item):
            if item == "bad":
                self.assertTrue(occupied.wait(5))
            return item

        def run(site, item):
            real.append(item)
            if item == "first":
                occupied.set()
                self.assertTrue(release.wait(5))
            return item

        def queued(item):
            self.host_only()
            callbacks.append(("queued", item))
            if item == "new":
                release.set()

        def skip(item):
            self.host_only()
            callbacks.append(("skip", item))
            return item == "bad"

        def refill(room):
            self.host_only()
            if received == ["bad"]:
                self.assertEqual(room, 1)
                return ["new"]
            return []

        dispatch(
            ["first", "bad"],
            self.sites,
            2,
            plan,
            run,
            received.append,
            queued,
            skip_device=skip,
            refill=refill,
        )
        self.assertEqual(real, ["first", "new"])
        self.assertEqual(received, ["bad", "first", "new"])
        self.assertEqual(
            callbacks,
            [(kind, item) for item in ("first", "bad", "new") for kind in ("queued", "skip")],
        )

    def test_slow_refill_does_not_hold_device_or_reorder_rollbacks(self):
        all_queued, refilling, drained = (threading.Event() for _ in range(3))
        queued, actual, received = [], [], []

        def queue_item(item):
            self.host_only()
            queued.append(item)
            if len(queued) == 4:
                all_queued.set()

        def evaluate(site, item):
            actual.append(item)
            if len(actual) == 1:
                self.assertTrue(all_queued.wait(5))
            elif len(actual) == 2:
                self.assertTrue(refilling.wait(5))
            elif len(actual) == 4:
                drained.set()
            return item

        def refill(room):
            self.host_only()
            if not refilling.is_set():
                self.assertEqual(room, 1)
                refilling.set()
                self.assertTrue(drained.wait(5))
            return ()

        dispatch(
            range(4), self.sites, 4, identity, evaluate, received.append, queue_item, refill=refill
        )
        self.assertEqual(len(actual), 4)
        self.assertEqual(actual, queued)
        self.assertEqual(received, actual)

    def test_results_take_priority_over_a_backlog_of_plans(self):
        third, second_device_job = threading.Event(), threading.Event()
        queued, actual, received = [], [], []

        def queue_item(item):
            queued.append(item)
            if len(queued) == 3:
                third.set()
                # Job two starts only after the first one has posted its result.
                self.assertTrue(second_device_job.wait(5))
            if len(queued) > 3:
                self.assertTrue(received)

        def evaluate(site, item):
            actual.append(item)
            if len(actual) == 1:
                self.assertTrue(third.wait(5))
            elif len(actual) == 2:
                second_device_job.set()
            return item

        dispatch(range(32), self.sites, 4, identity, evaluate, received.append, queue_item)
        self.assertEqual(received, actual)
        self.assertEqual(sorted(received), list(range(32)))

    def test_idle_refill_retries_only_after_another_completion(self):
        release = threading.Event()
        rows, rooms = [], []

        def plan(item):
            if item == "slow":
                self.assertTrue(release.wait(5))
            return item

        def refill(room):
            rooms.append(room)
            release.set()
            return ()

        dispatch(["first", "slow"], self.sites, 4, plan, lambda s, x: x, rows.append, refill=refill)
        dispatch([], self.sites, 4, plan, lambda s, x: x, rows.append, refill=refill)
        self.assertEqual(rooms, [3, 4])
        self.assertEqual(rows, ["first", "slow"])

    def test_rolling_admission_is_bounded_and_exactly_once(self):
        sites = self.sites + [Site(Path("two"), "D2", "", "")]
        width = 9
        remaining = iter(range(width, 101))
        in_flight = width
        busy = set()
        lock = threading.Lock()
        rows = []

        def refill(room):
            nonlocal in_flight
            self.assertEqual(room, width - in_flight)
            self.assertTrue(1 <= room <= width)
            jobs = list(islice(remaining, room))
            in_flight += len(jobs)
            return jobs

        def measure(site, item):
            with lock:
                self.assertNotIn(site.device, busy)
                busy.add(site.device)
            site.first = item
            with lock:
                busy.remove(site.device)
            return item

        def receive(item):
            nonlocal in_flight
            self.host_only()
            in_flight -= 1
            rows.append(item)

        dispatch(range(width), sites, width, identity, measure, receive, refill=refill)
        self.assertEqual(sorted(rows), list(range(101)))
        self.assertEqual(in_flight, 0)

    def test_initial_and_replacement_overcommit_cannot_start_any_extra_job(self):
        started = []

        def proposed(job):
            started.append(job)
            return job

        for items in ([1, 2], [1]):
            started.clear()
            with self.assertRaisesRegex(ValueError, "available slots"):
                dispatch(
                    items,
                    self.sites,
                    1,
                    proposed,
                    lambda s, x: x,
                    lambda x: None,
                    refill=lambda n: repeat(2),
                )
            self.assertEqual(started, [1] if len(items) == 1 else [])

    def test_failure_before_device_release_fences_queued_work(self):
        planned, started = [], []
        queued = threading.Event()

        def queue_item(item):
            planned.append(item)
            if len(planned) == 4:
                queued.set()

        def fail(site, item):
            started.append(item)
            self.assertTrue(queued.wait(5))
            raise RuntimeError("site lost")

        with self.assertRaisesRegex(RuntimeError, "site lost"):
            dispatch(
                range(4), self.sites, 4, identity, fail, self.fail, queue_item, refill=self.fail
            )
        self.assertEqual(started, planned[:1])

    def test_worker_and_host_errors_propagate(self):
        def fail(*args):
            raise LookupError("upstream")

        for stage in ("propose", "queued", "receive", "refill", "skip_device"):
            with self.subTest(stage=stage), self.assertRaisesRegex(LookupError, "upstream"):
                options = dict(propose=identity, evaluate=lambda s, x: x, receive=identity)
                options[stage] = fail
                dispatch([1], self.sites, 1, **options)
