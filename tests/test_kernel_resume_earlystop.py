"""Offline checkpoint resume and stagnation controls."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework.pilots.kernel_loop import council
from agent_framework.pilots.kernel_loop.planner import load
from agent_framework.pilots.kernel_loop.resilience import (
    StagnationTracker, load_checkpoint, resume_plan, save_checkpoint,
)


class ResumeEarlyStopTest(unittest.TestCase):
    def test_stagnation_tracker_resets_on_pass_and_triggers(self):
        tracker = StagnationTracker(2)
        self.assertFalse(tracker.record_epoch(0))
        self.assertFalse(tracker.record_epoch(1))
        self.assertEqual(tracker.stagnant_epochs, 0)
        self.assertFalse(tracker.record_epoch(0))
        self.assertTrue(tracker.record_epoch(0))
        self.assertTrue(tracker.should_stop)
        self.assertEqual(tracker.stagnant_epochs, 2)
        self.assertFalse(tracker.record_epoch(1))
        self.assertFalse(StagnationTracker().record_epoch(0))

    def exercise(self, budget, *, reject=False, **options):
        f = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.dest = f.path
        if reject:
            f.measured = True
            f.queued.set()
            f.extra.set()
            self.enterContext(patch.object(
                council, "replay",
                side_effect=lambda root, key: load(root / f"proof-{key}" / "verdict.json"),
            ))
            self.enterContext(patch.object(council, "patch_record", return_value={"sha256": "d" * 64}))
        with redirect_stdout(StringIO()):
            reason = council.run(
                f.path, [f.site], f.root / "cfg", [], 1, budget, memory=False, **options,
            )
        self.events = [json.loads(line) for line in (f.path / "journal.jsonl").read_text().splitlines()]
        return reason

    def test_council_early_stops_on_stagnation(self):
        self.assertEqual(self.exercise(4, reject=True, max_stagnant_epochs=1), "stagnation")
        self.assertEqual([e["status"] for e in self.events if e["event"] == "node.finished"], ["REJECT"])
        stops = [e for e in self.events if e["event"] == "director.early_stop"]
        self.assertEqual([(e["epoch"], e["reason"], e["stagnant_epochs"]) for e in stops],
                         [(1, "stagnation", 1)])
        self.assertFalse((self.dest / "director2").exists())
        ckpt = load_checkpoint(self.dest)
        self.assertEqual(ckpt["termination"], "stagnation")
        self.assertEqual(ckpt["budget"] - ckpt["used"], 3)

    def test_resume_plan_reads_failed_checkpoint_and_rejects_finished(self):
        prev = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assertIsNone(resume_plan(prev))
        fields = dict(epoch=3, stage="compute", budget=16, parents={"a": {}})
        save_checkpoint(prev, **fields, used=14, termination="director_failed")
        self.assertEqual(resume_plan(prev), dict(
            start_epoch=4, remaining_budget=2, stage="compute", parent_ids=["a"], previous_used=14,
        ))
        for used, reason in [(16, "budget"), (16, "operator"), (14, "stagnation")]:
            save_checkpoint(prev, **fields, used=used, termination=reason)
            with self.assertRaises(ValueError):
                resume_plan(prev)

    def test_council_resume_from_caps_budget_and_emits_event(self):
        prev = Path(self.enterContext(tempfile.TemporaryDirectory()))
        save_checkpoint(prev, epoch=3, stage="hardware", used=14, budget=16,
                        parents={}, termination="director_failed")
        self.assertEqual(self.exercise(20, resume_from=prev), "budget")
        resumed = [e for e in self.events if e["event"] == "director.resumed"]
        self.assertEqual([(e["from_dir"], e["previous_epoch"], e["remaining_budget"]) for e in resumed],
                         [(str(prev), 3, 2)])
        self.assertEqual(load(self.dest / "director4/snapshot.json")["resumed_from"], "hardware")
        summary = load(self.dest / "summary.json")
        self.assertEqual((summary["used"], summary["scheduling"]["budget"]), (2, 2))
