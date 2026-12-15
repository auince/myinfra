"""Offline quality aggregation against the repository's synthetic trial records."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from test_kernel_loop_verifier import PRIVATE, put, write_trial

from agent_framework.pilots.kernel_loop import quality

_NS = 1_000_000_000


class Quality(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        parent = Path(temporary.name)
        self.root = parent / "C7"
        (self.root / "director1").mkdir(parents=True)
        put(self.root / "director1/snapshot.json", {"remaining": 6, "notes": PRIVATE})
        self.site = parent / PRIVATE
        self.site.mkdir()
        self.event(0, "director.request")
        self.event(1, "api.start", request=PRIVATE)

    def event(self, t, event, folder=None, **data):
        with ((folder or self.root) / "journal.jsonl").open("a") as out:
            print(json.dumps({"ts_ns": t * _NS, "event": event, **data}), file=out)

    def node(self, i, t, status, reason=None, ids=None):
        work = self.root / f"C7{i:05d}"
        work.mkdir()
        node = work.name.lower() + "r1"
        self.event(t, "reserved", node=node)
        if status in ("PASS", "REJECT") or ids:
            self.event(t + 1, "device.start", node=node, device=PRIVATE)
            self.event(t + 9, "device.end", node=node, device=PRIVATE)
        if ids:
            self.event(t + 8, "verifier.start", work, ids=ids)
        put(work / "outcome.json", {"status": status, "reasons": [reason], "other": PRIVATE})
        self.event(t + 10, "node.finished", node=node, status=status)

    def batch(self):
        self.event(5, "api.end", request=PRIVATE)
        self.node(1, 10, "PASS")
        self.node(2, 20, "INVALID", "request_conservation", ["UBF2", "UCC700002R1", "URC700002R1"])
        self.node(
            3, 30, "INVALID", "request_conservation", ["URC700002R1", "UCC700003R1", "URC700003R1"]
        )
        self.node(4, 40, "BUILD_REJECT", PRIVATE)
        self.node(5, 50, "INVALID", "provider_request_failed")
        self.node(6, 60, "REJECT")
        self.event(3600, "director.finished", reason="budget")

    def test_anonymous_cli_frozen_window(self):
        self.batch()
        with patch("sys.argv", ["quality", str(self.root)]), redirect_stdout(StringIO()) as out:
            quality.main()
        text = out.getvalue()
        self.assertNotIn(PRIVATE, text)
        self.assertNotIn("c700002r1", text)
        q = json.loads(text)
        self.assertEqual(q["state"], "finished")
        self.assertEqual(q["issues"], {})
        self.assertEqual(
            q["nodes"],
            {
                "completed": 6,
                "passed": 1,
                "rejected": 1,
                "fast_rejected": 0,
                "build_rejected": 1,
                "invalid": 3,
                "valid": 2,
                "valid_per_hour": 2,
            },
        )
        self.assertEqual(
            q["devices"], {"completed": 4, "resolved": 4, "invalid": 2, "invalid_pct": 50}
        )
        self.assertEqual(
            q["budget"],
            {
                "limit": 6,
                "reserved": 6,
                "exhausted": True,
                "elapsed_s": 60,
                "valid_at_limit": 1,
                "devices_completed_at_limit": 3,
            },
        )
        self.assertEqual(q["request_conservation"]["affected"], 2)
        self.assertEqual(q["request_conservation"]["attributed"], 0)
        self.assertEqual(q["api"]["provider_failed"], 1)
        self.assertEqual(q["api"]["tail_idle_s"], 3595)

    def test_fast_reject_consumes_a_device_run_but_no_valid_budget_credit(self):
        put(self.root / "director1/snapshot.json", {"remaining": 3})
        self.event(5, "api.end", request=PRIVATE)
        self.node(1, 10, "REJECT")
        put(self.root / "C700001/outcome.json", {"status": "REJECT", "fast_rejected": True})
        self.node(2, 20, "REJECT")
        self.node(3, 30, "PASS")
        self.event(3600, "director.finished")
        live = quality.report(self.root, now_ns=20 * _NS)
        self.assertEqual(live["nodes"]["fast_rejected"], 1)
        self.assertEqual(live["nodes"]["valid"], 0)
        q = quality.report(self.root)
        self.assertEqual(q["issues"], {})
        self.assertEqual(q["nodes"]["completed"], 3)
        self.assertEqual(q["nodes"]["fast_rejected"], 1)
        self.assertEqual(q["nodes"]["rejected"], 1)
        self.assertEqual(q["nodes"]["valid"], 2)
        self.assertEqual(q["nodes"]["valid_per_hour"], 2)
        self.assertEqual(q["devices"]["resolved"], 3)
        self.assertEqual(q["devices"]["invalid"], 0)
        self.assertEqual(q["budget"]["devices_completed_at_limit"], 2)
        self.assertEqual(q["budget"]["valid_at_limit"], 1)

    def test_fast_markers_are_bound_to_finished_rejects_in_the_observation_window(self):
        review = dict(status="REJECT", fast_rejected=True, replayed=False)
        nodes = [
            dict(node_id=key, status="REJECT", review=review)
            for key in ("c700001r1", "c700003r1")
        ]
        put(self.root / "summary.json", {"nodes": nodes})
        self.event(10, "node.finished", node="c700001r1", status="REJECT")
        self.event(20, "node.finished", node="c700002r1", status="REJECT", fast_rejected=True)
        self.event(30, "node.finished", node="c700003r1", status="REJECT")
        q = quality.report(self.root, now_ns=25 * _NS)
        self.assertEqual(q["nodes"]["completed"], 2)
        self.assertEqual(q["nodes"]["fast_rejected"], 2)
        self.assertEqual(q["nodes"]["valid"], 0)
        self.assertNotIn("c700001r1", json.dumps(q))

    def test_real_inspector_crosses_prior_and_candidate_without_rejudging(self):
        self.batch()
        for n, task in enumerate(
            ("UBF2", "UCC700002R1", "URC700002R1", "UCC700003R1", "URC700003R1")
        ):
            trial = write_trial(self.site, task, (n + 1) * 10 * _NS, 1)
            if n in (2, 3):
                path = trial / "measure0.json"
                record = json.loads(path.read_bytes())
                record["matches"][0] = False
                put(path, record)
        before = {p: p.read_bytes() for p in self.root.parent.rglob("*") if p.is_file()}
        with patch("subprocess.Popen", side_effect=AssertionError):
            q = quality.report(self.root, sites=[self.site])
        self.assertEqual(q["issues"], {})
        self.assertEqual(
            q["request_conservation"],
            {
                "affected": 2,
                "attributed": 2,
                "phases": {"prior": 1, "candidate": 1, "rollback": 1},
                "combinations": {"prior+candidate": 1, "rollback": 1},
            },
        )
        self.assertNotIn(PRIVATE, json.dumps(q))
        self.assertEqual(
            before, {p: p.read_bytes() for p in self.root.parent.rglob("*") if p.is_file()}
        )

    def test_open_request_and_pending_outcome(self):
        self.batch()
        first = quality.report(self.root, now_ns=3 * _NS)
        self.assertEqual(first["state"], "unsealed")
        self.assertEqual(first["api"]["in_flight"], 1)
        self.assertIsNone(first["api"]["tail_idle_s"])
        self.assertIsNone(first["devices"]["invalid_pct"])
        q = quality.report(self.root, now_ns=29 * _NS)
        self.assertEqual(q["devices"]["completed"], 2)
        self.assertEqual(q["devices"]["resolved"], 1)
        self.assertEqual(q["devices"]["invalid_pct"], 0)
        self.assertFalse(q["budget"]["exhausted"])
        self.assertIsNone(q["budget"]["valid_at_limit"])

    def test_unknown_budget_duplicates_and_transport_classes(self):
        self.node(1, 10, "INVALID", "api_capacity_timeout")
        self.event(21, "node.finished", node="c700001r1", status="PASS")
        self.event(22, "node.finished", node="../" + PRIVATE, status="INVALID")
        self.event(23, "node.finished", node="c700002r1", status=PRIVATE)
        self.event(24, "supplement.skipped", reason="TransportError")
        self.event(25, "supplement.skipped", reason="ValueError")
        put(self.root / "summary.json", {"scheduling": {"budget": 7}})
        q = quality.report(self.root, now_ns=30 * _NS)
        self.assertEqual(q["nodes"]["valid"], 0)
        self.assertEqual(q["api"]["capacity_timeout"], 1)
        self.assertEqual(q["api"]["provider_failed"], 1)
        self.assertIsNone(q["budget"]["exhausted"])
        self.assertEqual(
            q["issues"],
            {
                "duplicate_event": 1,
                "invalid_identifier": 1,
                "unknown_status": 1,
                "unknown_or_inconsistent_budget": 1,
            },
        )
        self.assertNotIn(PRIVATE, json.dumps(q))

    def test_postseal_edits_and_invalid_api_ids(self):
        self.event(2, "api.start", request="../../" + PRIVATE)
        self.event(3, "api.end", request=PRIVATE)
        self.event(4, "director.finished")
        self.event(5, "node.finished", node="c700001r1", status="PASS")
        q = quality.report(self.root)
        self.assertEqual(q["issues"], {"events_after_finish": 1, "invalid_identifier": 1})
        self.assertEqual(q["api"]["tail_idle_s"], 1)
        self.assertEqual(q["nodes"]["valid"], 0)

    def test_untrusted_attempt_paths_and_symlinks(self):
        self.node(
            1,
            10,
            "INVALID",
            "request_conservation",
            ["../" + PRIVATE, "UCC700001R1", "URC700001R1"],
        )
        self.node(2, 20, "INVALID", "provider_request_failed")
        path = self.root / "C700002/outcome.json"
        path.unlink()
        path.symlink_to(self.root / "C700001/outcome.json")
        (self.site / "scratch/URC700001R1").mkdir(parents=True)
        with patch.object(quality, "inspect_baseline", side_effect=AssertionError):
            q = quality.report(self.root, sites=[self.site])
        self.assertEqual(q["request_conservation"]["attributed"], 0)
        self.assertEqual(
            q["issues"], {"incomplete_phase_evidence": 1, "unavailable_invalid_outcome": 1}
        )
        self.assertNotIn(PRIVATE, json.dumps(q))
