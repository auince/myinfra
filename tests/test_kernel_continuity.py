"""Interval accounting independent of physical GPUs, site binaries and API credentials."""

import json
import tempfile
import unittest
from pathlib import Path

from agent_framework.pilots.kernel_loop import continuity, utilization


class Continuity(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        sites = [{"device": "PRIVATE_1"}, {"device": "PRIVATE_2"}]
        (self.root / "sites.json").write_text(json.dumps(sites))

    def log(self, t, event, **fields):
        with (self.root / "journal.jsonl").open("a") as out:
            print(json.dumps({"ts_ns": t * 10**9, "event": event, **fields}), file=out)

    def call(self, name, start, end):
        self.log(start, "api.start", request=name)
        self.log(end, "api.end", request=name)

    def plan(self, node, reserve, begin, ready):
        self.log(reserve, "reserved", node=node)
        self.log(begin, "planning.start", node=node)
        self.log(ready, "planning.end", node=node)
        self.log(ready, "queued", node=node)

    def job(self, node, card, start, end, status="REJECT"):
        self.log(start, "device.start", node=node, device=f"PRIVATE_{card}")
        self.log(end, "device.end", node=node, device=f"PRIVATE_{card}")
        self.log(end, "node.finished", node=node, status=status)

    def test_interleaved_devices_coalesce_equal_endpoints_and_split_epochs(self):
        self.log(0, "director.request", epoch=1)
        self.call("director1", 0, 1)
        # Appends spanning multiple clocks need not arrive in timestamp order.
        for node, ready in zip("abcd", (2, 3, 6, 7), strict=True):
            self.plan(node, 1, 1, ready)
        self.job("a", 1, 2, 9)
        self.job("b", 2, 4, 10)
        self.job("c", 1, 9, 12, status="PASS")
        self.job("d", 2, 10, 14, status="INVALID")
        self.call("PRIVATE_WORKER", 3, 8)
        self.call("second", 6, 9)
        self.log(9, "director.supplement", epoch=1, consultation=1)
        self.call("director1-extra", 9, 10)
        self.log(16, "director.request", epoch=2)
        self.call("director2", 16, 17)
        self.plan("e", 17, 18, 19)
        self.job("e", 1, 20, 22)
        self.log(25, "director.finished")
        data = continuity.report(self.root)
        self.assertNotIn("PRIVATE", json.dumps(data))
        self.assertEqual(data["during_jobs"], utilization.report(self.root)["api"]["during_jobs"])
        all_jobs = data["overall"]
        self.assertEqual(all_jobs["device_wall_s"], 14)
        self.assertEqual(all_jobs["api_idle"]["intervals_s"], [[2, 3], [10, 14], [20, 22]])
        self.assertEqual(all_jobs["api_idle"]["max_s"], 4)
        self.assertEqual(all_jobs["api_idle"]["total_s"], 7)
        self.assertEqual(all_jobs["no_supply"]["intervals_s"], [[10, 14], [20, 22]])
        first, second = data["batches"]
        self.assertEqual(first["api_mean"], 0.75)
        self.assertEqual(first["api_peak"], 2)
        self.assertEqual(first["ready_coverage_pct"], 41.666667)
        self.assertEqual(first["below_one_ready_per_device_s"], 10)
        self.assertEqual(first["underfilled_s"], 4)
        self.assertEqual(second["previous_batch_gap_s"], 6)
        self.assertEqual(second["api_idle"]["max_s"], 2)
        self.assertEqual(data["feedback"]["valid"], 4)
        self.assertEqual(data["feedback"]["with_fresh_valid"], 2)
        self.assertEqual(data["feedback"]["max_wait_s"], 6)
        self.assertEqual(data["feedback"]["max_unseen"], 2)
        self.assertEqual(data["new_parents"]["max_unseen"], 3)
        self.assertEqual(data["new_parents"]["max_wait_s"], 7)
        self.assertEqual(data["feedback"]["pending"], 1)
        self.assertEqual(data["feedback"]["oldest_pending_s"], 3)

    def test_no_phantom_backlog_from_failed_build_or_cancelled_standby(self):
        self.plan("ok", 0, 0, 1)
        self.job("ok", 1, 1, 12)
        self.log(3, "reserved", node="approved")
        self.log(8, "queue.cancelled", nodes=["approved"])
        self.plan("bad", 5, 6, 9)
        self.log(11, "node.finished", node="bad", status="BUILD_REJECT")
        self.log(14, "director.finished")
        out = continuity.report(self.root)["overall"]
        self.assertEqual(out["ready_coverage_pct"], 0)
        self.assertEqual(out["no_supply"]["intervals_s"], [[1, 3], [9, 12]])
        self.assertEqual(out["api_idle"]["max_s"], 11)

    def test_live_snapshot_never_reads_future_completions(self):
        self.plan("one", 0, 0, 1)
        self.job("one", 1, 1, 9)
        self.plan("pending", 3, 4, 7)
        self.call("in-progress", 5, 10)
        self.job("pending", 1, 10, 12)
        self.log(13, "director.finished")
        data = continuity.report(self.root, now_ns=8 * 10**9)
        self.assertEqual(data["state"], "unsealed")
        self.assertEqual(data["provisional_queue"], 1)
        self.assertEqual(data["feedback"]["valid"], 0)
        self.assertEqual(data["overall"]["ready_coverage_pct"], 14.285714)
        self.assertEqual(data["overall"]["no_supply"]["intervals_s"], [[1, 3]])
        self.assertEqual(data["during_jobs"]["overlap_s"], 3)

    def test_stale_or_failed_consultations_cannot_credit_new_feedback(self):
        self.log(0, "director.request", epoch=1)
        self.call("director1", 0, 1)
        self.job("a", 1, 1, 4)
        self.log(3, "director.supplement", epoch=1, consultation=1)
        self.call("director1-extra", 3, 5)
        self.log(6, "director.supplement", epoch=1, consultation=2)
        self.call("director1-extra2", 6, 8)
        self.log(8, "supplement.skipped", epoch=1, consultation=2)
        self.log(9, "director.finished")
        data = continuity.report(self.root)
        self.assertEqual(data["feedback"]["consultations"], 2)
        self.assertEqual(data["feedback"]["pending"], 1)
        self.assertEqual(data["feedback"]["with_fresh_valid"], 0)
        self.assertIsNone(data["overall"]["no_supply"])
        self.assertIsNone(data["overall"]["ready_coverage_pct"])

    def test_incomplete_and_overlapping_intervals_are_not_a_valid_zero(self):
        self.job("a", 1, 1, 6)
        self.log(3, "api.start", request="unclosed")
        self.log(9, "director.finished")
        with self.assertRaises(ValueError):
            continuity.report(self.root)
        self.log(7, "api.end", request="unclosed")
        self.job("b", 1, 5, 8)
        with self.assertRaises(ValueError):
            continuity.report(self.root)

    def test_no_gpu_work_has_no_defined_overlap(self):
        self.log(1, "director.request", epoch=1)
        self.call("director1", 1, 2)
        self.log(3, "director.finished")
        report = continuity.report(self.root)
        self.assertIsNone(report["during_jobs"])
        self.assertIsNone(report["overall"]["api_mean"])
        self.assertEqual(report["overall"]["api_idle"]["count"], 0)
