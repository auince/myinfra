"""Offline council, dispatcher, sealed ledger and memory replay with an empty device queue."""

import json
import shutil
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import test_kernel_adaptive as fixtures
from test_kernel_pacing import sample

from agent_framework.pilots.kernel_loop import admission, council, feedback, recall
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import save
from agent_framework.pilots.kernel_loop.planner import load


class AdmissionIntegrationTest(unittest.TestCase):
    def setUp(self):
        # Reuse only the isolated site and simulated transports, not the old
        # exercise method or a patched dispatcher, ledger or recall function.
        f = self.fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.sensor = f.stats.return_value.__enter__.return_value.snapshot
        self.sensor.side_effect = lambda: sample(0)
        self.calls = Counter()

    def exercise(self, *, enabled=True, defer=False, partial=False):
        f = self.fixture
        failures = {"C800002"} if partial else {"C800002", "C800003"}
        f.failed.update(failures)

        def respond(config, prompt, out):
            self.calls[out.name if out.name.startswith("director") else out.parent.name] += 1
            if partial and out.name == "director1":
                text = json.dumps(
                    {
                        "action": "brainstorm",
                        "parents": ["root"],
                        "count": 2,
                        "instructions": "partial opening",
                        "reason": "fixture",
                    }
                )
                save(out / "proposal.json", {"text": text})
                return text
            if enabled and out.parent.name == "C800001" and out.name == "round1-call1":
                # Failed workers cannot turn into GPU jobs. The remaining
                # worker cannot complete until a real consultation has started.
                self.assertTrue(f.extra.wait(8), "no rescue while the last planner was active")
            if defer and out.name == "director1-extra":
                f.extra.set()
                save(out / "proposal.json", {"text": "[]"})
                return "[]"
            return f.complete(config, prompt, out)

        council.complete.side_effect = respond
        with redirect_stdout(StringIO()):
            council.run(
                f.path,
                [f.site],
                f.root / "cfg",
                [],
                2,
                7,
                reserve=1,
                lookahead=2,
                memory=False,
                adaptive=True,
                low_water=enabled,
            )
        summary = load(f.path / "summary.json")
        self.assertEqual(summary["termination"], "budget")
        self.assertEqual(summary["used"], 7)
        self.assertEqual(summary["costs"]["calls"], sum(self.calls.values()))
        for name in failures:
            self.assertEqual(self.calls[name], 1)
            self.assertEqual(
                load(f.path / name / "outcome.json")["reasons"], ["provider_request_failed"]
            )
        # Replay may only use archived telemetry and verified outcomes.
        self.sensor.side_effect = AssertionError("live sensor during replay")
        council.complete.side_effect = AssertionError("live API during replay")
        replayed, patches = f.replay()
        self.assertEqual(replayed["used"], 7)
        self.assertEqual(patches, {})
        return summary

    @patch.object(admission, "CURRENT_VERSION", 2)
    def test_starved_planner_is_not_a_barrier_to_a_new_direction(self):
        summary = self.exercise()
        f = self.fixture
        self.assertTrue(summary["scheduling"]["low_water"])
        self.assertEqual(self.calls["director1-extra"], 1)
        first = load(f.path / "director1" / "snapshot.json")
        extra = load(f.path / "director1-extra" / "snapshot.json")
        self.assertEqual(first["admission"], {"version": 2, "opening": first["queue"]})
        self.assertEqual(extra["admission"], dict(first["admission"], approved=3))
        self.assertEqual(extra["slots"], 1)
        pace = f.directors["director1-extra"]["pacing"]
        self.assertEqual(pace["reason"], "preflight_bridge")
        self.assertEqual((pace["assigned"], pace["completed"], pace["queued"]), (3, 2, 0))
        self.assertEqual((pace["device_results"], pace["valid"]), (0, 0))
        self.assertEqual(f.directors["director2"]["remaining"], 3)
        data, own = recall._sealed(f.path)
        self.assertIn("d1-x1", recall._orders(f.path, data, own, f.index))
        # Removing the marker would incorrectly switch this decision to the
        # legacy policy, in which an empty queue must drain.
        del extra["admission"]
        with self.assertRaises(ValueError):
            feedback.project(extra)
        (f.path / "director1-extra" / "snapshot.json").write_text(json.dumps(extra))
        with self.assertRaises(ValueError):
            recall._orders(f.path, data, own, f.index)
        with self.assertRaises(ValueError):
            f.replay()

    @patch.object(admission, "CURRENT_VERSION", 2)
    def test_partial_opening_uses_the_approved_count_and_replays_it(self):
        summary = self.exercise(partial=True)
        f = self.fixture
        self.assertEqual(summary["scheduling"]["admission_version"], 2)
        first = load(f.path / "director1" / "snapshot.json")
        path = f.path / "director1-extra" / "snapshot.json"
        extra = load(path)
        self.assertEqual(first["queue"]["target"], 3)
        self.assertEqual(extra["admission"], dict(first["admission"], approved=2))
        self.assertEqual(extra["pacing"]["opening_approved"], 2)
        self.assertEqual(extra["slots"], 1)
        self.assertEqual(f.directors["director2"]["remaining"], 4)
        data, own = recall._sealed(f.path)
        self.assertIn("d1-x1", recall._orders(f.path, data, own, f.index))
        extra["admission"]["approved"] = extra["pacing"]["opening_approved"] = 3
        path.write_text(json.dumps(extra))
        with self.assertRaises(ValueError):
            recall._orders(f.path, data, own, f.index)

    def test_version_one_without_a_summary_version_remains_replayable(self):
        with patch.object(admission, "CURRENT_VERSION", 1):
            summary = self.exercise()
        f = self.fixture
        first = load(f.path / "director1" / "snapshot.json")
        self.assertEqual(first["admission"], {"version": 1, "opening": first["queue"]})
        self.assertEqual(
            first["admission"], load(f.path / "director1-extra" / "snapshot.json")["admission"]
        )
        del summary["scheduling"]["admission_version"]
        (f.path / "summary.json").write_text(json.dumps(summary))
        self.assertEqual(f.replay()[0]["used"], 7)

    def test_strict_approval_and_version_binding(self):
        summary = self.exercise()
        f = self.fixture
        first = load(f.path / "director1" / "snapshot.json")
        extra = load(f.path / "director1-extra" / "snapshot.json")
        for version in (True, 1.0, 2.0, 3.0, 4.0, None, 5, "2"):
            with self.subTest(version=version), self.assertRaises(ValueError):
                feedback.project(dict(first, admission=dict(first["admission"], version=version)))
        for count in (None, True, 3.0, 4, 0):
            with self.subTest(count=count), self.assertRaises(ValueError):
                feedback.project(dict(extra, admission=dict(extra["admission"], approved=count)))
        for change in ({"admission_version": True}, {"admission_version": 1}, {"low_water": 1}):
            invalid = dict(summary, scheduling=summary["scheduling"] | change)
            (f.path / "summary.json").write_text(json.dumps(invalid))
            with self.subTest(change=change), self.assertRaises(ValueError):
                f.replay()

    def test_uninstrumented_history_cannot_claim_low_water(self):
        f = self.fixture
        summary = f.exercise(nsys=None)
        self.assertNotIn("guidance", summary)
        for flag in (True, 1, 0, None, "false"):
            summary["scheduling"]["low_water"] = flag
            (f.path / "summary.json").write_text(json.dumps(summary))
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                f.replay()

    def test_failed_recovery_consultation_is_not_retried(self):
        self.fixture.failed.add("director1-extra")
        self.exercise()
        self.assertEqual(self.calls["director1-extra"], 1)
        self.assertEqual(self.calls["director1-extra2"], 0)
        self.assertEqual(self.fixture.directors["director2"]["remaining"], 4)
        self.assertEqual(
            (self.fixture.path / "journal.jsonl").read_text().count("supplement.skipped"), 1
        )

    def test_director_can_decline_a_bridge_without_debiting_a_worker(self):
        self.exercise(defer=True)
        self.assertEqual(self.calls["director1-extra"], 1)
        self.assertEqual(self.calls["director1-extra2"], 0)
        self.assertEqual(self.fixture.directors["director2"]["remaining"], 4)
        self.assertEqual(
            (self.fixture.path / "journal.jsonl").read_text().count("supplement.deferred"), 1
        )

    def test_legacy_adaptive_history_keeps_its_drain_rule(self):
        summary = self.exercise(enabled=False)
        self.assertNotIn("low_water", summary["scheduling"])
        self.assertEqual(self.calls["director1-extra"], 0)
        self.assertNotIn("admission", load(self.fixture.path / "director1" / "snapshot.json"))
        self.assertEqual(self.fixture.directors["director2"]["remaining"], 4)

    def test_dual_devices_can_refill_with_one_strong_verdict_and_two_pending_planners(self):
        f = self.fixture
        second = Site(f.site.root.parent / "two", "SECOND_DEVICE", "F1", "")
        shutil.copytree(f.site.root, second.root)
        sites = [f.site, second]
        f.measured = True
        f.failed.update({"C800003", "C800004", "C800005"})
        # Force the first verdict to follow the three preflight losses.
        # Hardware starts busy. Only the sealed receipt sees the new idle sample.
        statuses = Counter()
        original = council.event

        def event(folder, name, **fields):
            original(folder, name, **fields)
            if name == "node.finished":
                statuses[fields["status"]] += 1
                if statuses["INVALID"] == 3:
                    f.queued.set()

        def respond(config, prompt, out):
            if out.parent.name in ("C800001", "C800002"):
                self.assertTrue(f.extra.wait(8))
            return f.complete(config, prompt, out)

        self.sensor.side_effect = lambda: sample(0, 0) if statuses["REJECT"] else sample(99, 99)
        council.complete.side_effect = respond
        with (
            redirect_stdout(StringIO()),
            patch.object(council, "event", side_effect=event),
            patch.object(
                council,
                "replay",
                side_effect=lambda root, key: load(root / ("proof-" + key) / "verdict.json"),
            ),
            patch.object(council, "patch_record", return_value={"sha256": "d" * 64}),
        ):
            council.run(
                f.path,
                sites,
                f.root / "cfg",
                [],
                4,
                15,
                reserve=2,
                lookahead=2,
                memory=False,
                adaptive=True,
                low_water=True,
            )
        extra = f.directors["director1-extra"]
        self.assertEqual(extra["slots"], 2)
        pace = extra["pacing"]
        self.assertEqual((pace["assigned"], pace["completed"], pace["queued"]), (6, 4, 0))
        self.assertEqual((pace["valid"], pace["device_results"]), (1, 1))
        self.assertEqual((pace["hardware_state"], pace["reason"]), ("light", "result_ready"))
        self.assertGreaterEqual(f.directors["director2"]["remaining"], 2)
        self.assertLessEqual(f.directors["director2"]["remaining"], 7)
        self.sensor.side_effect = AssertionError("live sensor during replay")
        data, own = recall._sealed(f.path)
        self.assertIsNone(recall._guidance(f.path, sites))
        self.assertIn("d1-x1", recall._orders(f.path, data, own, f.index))
