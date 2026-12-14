"""Rolling admission at a small budget ceiling using only synthetic device and API events."""

import json
import shutil
import unittest
from contextlib import redirect_stdout
from io import StringIO
from itertools import count
from unittest.mock import patch

import test_kernel_adaptive as fixtures
from test_kernel_pacing import sample

from agent_framework.pilots.kernel_loop import (
    admission,
    council,
    feedback,
    pacing,
    recall,
)
from agent_framework.pilots.kernel_loop.dispatch import MAX_API, Site
from agent_framework.pilots.kernel_loop.observe import save
from agent_framework.pilots.kernel_loop.planner import load

SETTINGS = {"width": 16, "reserve": 8, "devices": 2, "remaining": 16}
OPENING = pacing.window(**SETTINGS)["queue"]


def offer(**changes):
    state = {
        "policy_version":3,
        "opening": OPENING,
        "assigned": 8,
        "completed": 3,
        "device_results": 3,
        "valid": 3,
        "queued": 2,
        "hardware": sample(60, 50),
    }
    return admission.window(**(SETTINGS | state | changes))


class SmallBudget(unittest.TestCase):
    def test_same_opening_and_bounded_release_under_verified_pressure(self):
        first = pacing.window(**SETTINGS)
        for version in (1, 2, 3):
            self.assertEqual(
                admission.window(**SETTINGS, opening=OPENING, policy_version=version), first
            )
        for version in (1, 2):
            self.assertEqual(offer(policy_version=version)["slots"], 0)
        extra = offer()
        self.assertEqual(extra["reason"], "low_water_release")
        self.assertEqual((extra["wave_limit"], extra["held"], extra["slots"]), (10, 6, 2))
        self.assertEqual(extra["queue"], {"width": 2, "reserve": 0, "devices": 2, "target": 2})
        self.assertEqual(offer(previous_valid=2)["slots"], 1)
        self.assertEqual(offer(previous_valid=3)["slots"], 0)
        self.assertEqual(offer(approved=6)["slots"], 1)
        self.assertEqual(offer(approved=5)["slots"], 0)
        self.assertEqual(offer(assigned=9, previous_valid=2)["slots"], 1)
        self.assertEqual(offer(assigned=10, completed=5, device_results=5, valid=5)["slots"], 0)

    def test_no_release_on_stale_unhealthy_unverified_or_covered_prefix(self):
        for changes in (
            {"valid": 0, "device_results": 0},
            {"valid": 1, "device_results": 3},
            {"queued": 4},
            {"completed": 8, "queued": 0},
            {"valid": 2, "device_results": 3, "previous_valid": 2},
        ):
            with self.subTest(changes=changes):
                self.assertEqual(offer(**changes)["slots"], 0)
        stale = sample(0, 0)
        stale["sites"][1]["age_s"] = 20
        for hardware in (
            None,
            stale,
            sample(10, 10, samples=2),
            sample(10, 0, used=9600),
            sample(20, 20, missed=9),
            sample(95, 95),
        ):
            with self.subTest(hardware=hardware):
                self.assertEqual(offer(hardware=hardware)["slots"], 0)
        # A completed supplemental check on an invalid original is still a single invalid node.
        state = {
            "remaining": 8,
            "slots": 2,
            "queue": OPENING,
            "admission": {"version": 3, "approved": 8, "previous_valid": 0, "opening": OPENING},
            "progress": [],
            "consultation": 1,
        }
        initial = {"remaining": 16, "pacing": {"max_width": 16, "max_reserve": 8}}
        done = [
            {
                "status": "INVALID",
                "dimension_review": {"completed": True, "status": {"latency": "PASS"}},
            }
        ]
        self.assertIsNone(feedback.update(state, initial, done, sample(10, 10), 1, 1))

    def test_next_wave_reserve_total_cap_and_one_round_even_across_consultations(self):
        for devices in (1, 2, 3, 7, 50, 150):
            for budget in (*range(1, 52), 397, 398, 399, 400, 500):
                config = {"width": 150, "reserve": 50, "devices": devices, "remaining": budget}
                hw = sample(*([50] * devices))
                initial = pacing.window(**config, hardware=hw)
                cap = initial["wave_limit"]
                if cap < 2:
                    continue
                for issued in (cap, min(cap + devices, MAX_API, budget)):
                    plan = admission.window(
                        **config,
                        policy_version=3,
                        opening=initial["queue"],
                        assigned=issued,
                        completed=issued - 1,
                        device_results=issued - 1,
                        valid=issued - 1,
                        queued=1,
                        hardware=hw,
                    )
                    self.assertLessEqual(
                        issued + plan["slots"], min(cap + devices, MAX_API, budget)
                    )
                    if plan["slots"]:
                        self.assertGreaterEqual(plan["held"], devices)
                        self.assertGreaterEqual(budget - issued - plan["slots"], devices)
                        self.assertEqual(plan["wave_limit"] + plan["held"], budget)
        self.assertEqual(offer(remaining=15)["held"], 5)

    def test_versions_and_prior_count_cannot_be_floats_or_unbound(self):
        routing = {"version": 3, "approved": 8, "opening": OPENING}
        with self.assertRaises(ValueError):
            admission.version(routing, supplement=True)
        for previous in (None, 1.0, True, -1, 4):
            with self.subTest(previous=previous), self.assertRaises(ValueError):
                offer(previous_valid=previous)
        for value in (True, 3.0, "3", 5, 2):
            with self.assertRaises(ValueError):
                admission.version(
                    {**routing, "version": value, "previous_valid": 0}, supplement=True
                )

    @patch.object(admission,"CURRENT_VERSION",3)
    def test_dual_device_borrow_while_both_sites_are_running_and_replay_tamper(self):
        f = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        second = Site(f.site.root.parent / "two", "SECOND_DEVICE", "F1", "")
        shutil.copytree(f.site.root, second.root)
        sites = [f.site, second]
        f.failed.update({"C800002", "C800003"})
        sensor = f.stats.return_value.__enter__.return_value.snapshot
        sensor.side_effect = lambda: sample(55, 65)
        original = council.event
        queued = set()
        sequence = count()

        def event(folder, name, **fields):
            original(folder, name, **fields)
            if name == "queued":
                queued.add(fields["node"])
                if len(queued) == 8:
                    f.queued.set()

        def evaluate(site, job):
            index = next(sequence)
            self.assertTrue(f.queued.wait(5))
            if index >= 3:
                self.assertTrue(f.extra.wait(5), "API stayed idle at the half-budget cap")
            key, work, decision, _ = job
            proof = site.root / ("proof-" + key)
            proof.mkdir()
            row = {
                "status": "REJECT",
                "label": key,
                "reasons": ["insufficient_speedup"],
                "baseline_tps": 1,
                "candidate_tps": 1,
                "speedup": 1,
                "threshold": 1.02,
            }
            save(proof / "verdict.json", row)
            return key, work, decision, site.root, row

        council.evaluate.side_effect = evaluate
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
                16,
                16,
                reserve=8,
                lookahead=16,
                memory=False,
                adaptive=True,
                low_water=True,
            )
        summary = load(f.path / "summary.json")
        self.assertEqual(summary["used"], 16)
        self.assertEqual(summary["scheduling"]["admission_version"], 3)
        self.assertEqual(f.directors["director1"]["slots"], 8)
        self.assertEqual(f.directors["director2"]["remaining"], 6)
        extra_path = f.path / "director1-extra" / "snapshot.json"
        extra = load(extra_path)
        self.assertEqual(
            extra["admission"],
            {"version": 3, "opening": OPENING, "approved": 8, "previous_valid": 0},
        )
        self.assertEqual(extra["slots"], 2)
        pace = extra["pacing"]
        self.assertEqual((pace["valid"], pace["device_results"], pace["queued"]), (3, 3, 3))
        self.assertEqual((pace["reason"], pace["held"]), ("low_water_release", 6))
        self.assertFalse((f.path / "director1-extra2").exists())
        sensor.side_effect = AssertionError("live sample during replay")
        data, own = recall._sealed(f.path)
        self.assertIsNone(recall._guidance(f.path, sites))
        self.assertIn("d1-x1", recall._orders(f.path, data, own, f.index))
        journal = f.path / "journal.jsonl"
        saved = journal.read_bytes()
        rows = list(map(json.loads, saved.splitlines()))
        index = next(i for i, row in enumerate(rows) if row["event"] == "director.supplement")
        for forged in (
            {"event": "queued", "node": "extra"},
            {"event": "node.finished", "node": "unknown", "status": "PASS"},
        ):
            changed = [*rows[:index], forged, *rows[index:]]
            journal.write_text("".join(json.dumps(row) + "\n" for row in changed))
            with self.assertRaises(ValueError):
                recall._guidance(f.path, sites)
        journal.write_bytes(saved)
        # A fabricated prior count of one would give the same grant in
        # isolation. Rebuild the preceding prefix from the sealed archive.
        extra["admission"]["previous_valid"] = 1
        extra_path.write_text(json.dumps(extra))
        with self.assertRaises(ValueError):
            recall._orders(f.path, data, own, f.index)
