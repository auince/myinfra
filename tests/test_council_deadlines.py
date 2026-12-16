"""Offline regression tests for clock, replay and cross-run evidence checks."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import test_council_review_452 as review
import test_kernel_recall as archived
import test_persistent_duration as duration

from agent_framework.pilots.kernel_loop import council, learning, retest
from agent_framework.pilots.kernel_loop.resilience import save_checkpoint


class DeadlineTests(unittest.TestCase):
    setUp = duration.CouncilTests.setUp
    events = duration.CouncilTests.events
    exercise = duration.CouncilTests.exercise
    controlled_dispatch = duration.CouncilTests.controlled_dispatch

    def delay(self, request, until):
        original = council.complete.side_effect

        def delayed(config, prompt, out):
            reply = original(config, prompt, out)
            if out.name == request:
                self.clock.now = until
            return reply

        council.complete.side_effect = delayed

    def test_late_director_reply_kept_without_assignment(self):
        self.delay("director2", 32)
        self.assertEqual(self.exercise(adaptive=True), "time_budget")
        report = learning.report(self.f.root, [self.f.site])
        self.assertFalse(report["excluded"])
        self.assertEqual([len(w["samples"]) for w in report["waves"]], [1, 0])
        self.assertEqual(self.f.finished, 1)
        state, _ = self.f.replay()
        self.assertEqual((state["used"], state["state"]), (1, "stopped"))
        (refused,) = [e for e in self.events() if e["event"] == "director.unassigned"]
        self.assertEqual((refused["epoch"], refused["consultation"]), (2, 0))
        archived.change(self.f.path / "director2/proposal.json", text="[]")
        with self.assertRaises(ValueError):
            self.f.replay()

    def test_refill_expired_during_request_has_replayable_admission_time(self):
        self.seconds = 200
        self.delay("director1-extra", 550)
        with patch.object(council, "dispatch", side_effect=self.controlled_dispatch):
            self.assertEqual(self.exercise(600, width=2, reserve=1), "time_budget")
        self.assertEqual(self.f.finished, 2)  # third job already queued, never launched
        state, _ = self.f.replay()
        self.assertEqual(state["used"], 3)
        self.assertEqual(state["nodes"][-1]["reasons"], ["time_budget"])
        rows = self.events()
        (event,) = [e for e in rows if e["event"] == "director.unassigned"]
        self.assertEqual((event["epoch"], event["consultation"]), (1, 1))
        event["elapsed_s"] = 400
        review.write_events(self.f.path, rows)
        with self.assertRaises(ValueError):
            self.f.replay()

    def test_optimizer_read_cannot_trigger_a_late_edit_call(self):
        self.delay("round1-call1", 30)
        self.assertEqual(self.exercise(), "time_budget")
        state, _ = self.f.replay()
        self.assertEqual(self.f.finished, 0)
        self.assertEqual(state["costs"]["calls"], 2)
        self.assertEqual(state["nodes"][0]["reasons"], ["time_budget"])

    def test_unpaid_capacity_wait_cannot_start_a_late_request(self):
        @contextmanager
        def slow_wait(directory, *, check):
            self.clock.now = 31
            check()
            yield

        with patch.object(council, "capacity", side_effect=slow_wait):
            self.assertEqual(self.exercise(director_retries=1), "time_budget")
        self.assertFalse(self.f.directors)
        self.assertEqual(self.f.replay()[0]["costs"]["calls"], 0)
        self.assertFalse(learning.report(self.f.root, [self.f.site])["excluded"])

    def test_resume_keeps_timer_and_stagnation_across_downtime(self):
        self.f.failed.add("director2")
        self.assertEqual(self.exercise(90, max_stagnant_epochs=2), "director_failed")
        original = self.f.path
        self.f.path = self.f.root / "C9"
        self.clock.now += 1200
        result = self.exercise(None, resume_from=original, max_stagnant_epochs=2)
        self.assertEqual(result, "stagnation")
        snap = self.f.directors["director3"]["time_budget"]
        self.assertEqual((snap["remaining_s"], snap["avg_trial_s"]), (70, 20))
        self.assertEqual(self.f.replay()[0]["used"], 1)
        output = self.f.root / "reports"
        self.assertEqual(retest.backfill([self.f.path], {self.f.site.root: "F1"}, output), {})
        self.assertTrue((output / "planned.json").is_file())

    def test_bad_backfill_input_does_not_reserve_output(self):
        self.assertEqual(self.exercise(), "time_budget")
        archived.change(self.f.path / "checkpoint.json", used=0)
        output = self.f.root / "reports"
        with self.assertRaises(ValueError):
            retest.backfill([self.f.path], {self.f.site.root: "F1"}, output)
        self.assertFalse(output.exists())


class CheckpointParentTests(unittest.TestCase):
    def test_revalidate_live_controls_and_original_candidate(self):
        f = archived.Recall()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.seal(start_layer="hardware")
        (f.folder / "summary.json").unlink()
        save_checkpoint(f.folder, epoch=1, stage="hardware", used=2, budget=3, parents={f.key: {}})
        self.enterContext(patch.object(council, "catalog", return_value=f.index))
        self.enterContext(
            patch.object(council, "inspect_baseline", return_value=dict(status="READY", tps=100))
        )
        self.enterContext(patch.object(council, "complete", side_effect=AssertionError("no API")))
        for site in f.sites:
            profile = site.root / "F2/profile.json"
            archived.change(profile, pct={})
            archived.change(site.root / "F2/observation.json", profile_sha256=council.sha(profile))
        live = f.other.root / "scratch/UBF2/run-context.json"
        raw = f.other.root / "scratch/UCC200001R1/run-context.json"
        for name, path in (("C3", live), ("C4", raw)):
            original = path.read_bytes()
            if path == live:
                archived.change(path, workload_sha256="other")
            else:
                path.unlink()
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "parent evidence"):
                council.run(
                    f.root / name, f.sites, f.root / "cfg", [], 1, 1,
                    resume_from=f.folder, memory=False,
                )
            path.write_bytes(original)
