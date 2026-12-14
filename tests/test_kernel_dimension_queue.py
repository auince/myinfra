"""Offline role coalescing, exclusive publication and one-shot evidence reconciliation."""

import hashlib
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from agent_framework.pilots.kernel_loop.dimension_queue import enqueue, merge, plan


def row(status, *roles):
    return {
        "status": status,
        "missing_roles": list(roles),
        "metrics": {"observed": status != "MISSING"},
        "reasons": [] if status == "PASS" else ["fixture"],
    }


def report():
    return {
        "dimensions": {
            "latency": row("MISSING", "b2", "c"),
            "correctness": row("PASS"),
            "throughput": row("MISSING", "c"),
        },
        "binding_sha256": "a" * 64,
        "evidence_sha256": "b" * 64,
        "task_sha256": {"b1": "1" * 64, "c": "2" * 64, "b2": "3" * 64},
        "formal": False,
        "acceptance_eligible": False,
        "retest": ["latency", "throughput"],
    }


def supplement(original):
    new = deepcopy(original)
    new["requested"] = plan(original)
    new["evidence_sha256"] = "c" * 64
    for role, digest in (("c", "4"), ("b2", "5")):
        if role in new["requested"]:
            new["task_sha256"][role] = digest * 64
    new["dimensions"] = {name: row("PASS") for name in new["dimensions"]}
    new["retest"] = []
    return new


class DimensionQueue(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.original = report()
        self.requested = {"c": ["throughput", "latency"], "b2": ["latency"]}
        self.summary = self.work / "dimensions.json"
        self.queue = self.work / "dimension-retest.json"

    def test_one_job_per_role_bound_to_the_unmodified_summary(self):
        self.assertEqual(plan(self.original), self.requested)
        self.assertEqual(enqueue(self.work, self.original), self.requested)
        self.assertEqual(json.loads(self.summary.read_bytes()), self.original)
        queued = json.loads(self.queue.read_bytes())
        self.assertEqual(queued["requested"], self.requested)
        self.assertEqual(queued["version"], 1)
        for key in ("binding_sha256", "evidence_sha256", "task_sha256"):
            self.assertEqual(queued[key], self.original[key])
        self.assertEqual(
            queued["dimensions_sha256"], hashlib.sha256(self.summary.read_bytes()).hexdigest()
        )
        for path in (self.queue, self.summary):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            enqueue(self.work, {**self.original, "evidence_sha256": "e" * 64})
        self.assertEqual(json.loads(self.summary.read_bytes()), self.original)
        self.assertEqual(json.loads(self.queue.read_bytes()), queued)

    def test_three_roles_ordered_once_and_optional_task_hashes_are_symmetric(self):
        self.original["dimensions"]["correctness"] = row("MISSING", "c", "b1")
        self.original["retest"].append("correctness")
        jobs = plan(self.original)
        self.assertEqual(list(jobs), ["b1", "c", "b2"])
        self.assertEqual(jobs["c"], ["correctness", "throughput", "latency"])
        new = supplement(self.original)
        del self.original["task_sha256"]
        with self.assertRaises(ValueError):
            merge(self.original, new, jobs)
        del new["task_sha256"]
        self.assertTrue(merge(self.original, new, jobs)["ready_for_judge"])

    def test_rejections_and_invalid_rows_never_schedule_even_if_legacy_roles_are_present(self):
        self.original["dimensions"].update(
            throughput=row("REJECT", "c"), latency=row("INVALID", "b1")
        )
        self.original["retest"] = []
        self.assertEqual(enqueue(self.work, self.original), {})
        self.assertEqual(list(self.work.iterdir()), [self.summary])
        self.assertEqual(json.loads(self.summary.read_bytes()), self.original)
        with self.assertRaises(FileExistsError):
            enqueue(self.work, report())
        self.assertFalse(self.queue.exists())

    def test_only_one_writer_can_publish_an_evidence_and_queue_pair(self):
        def attempt(digit):
            try:
                enqueue(self.work, {**self.original, "evidence_sha256": digit * 64})
                return digit * 64
            except FileExistsError:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            winners = [x for x in pool.map(attempt, "1234") if x]
        self.assertEqual(winners, [json.loads(self.queue.read_bytes())["evidence_sha256"]])
        self.assertEqual(winners, [json.loads(self.summary.read_bytes())["evidence_sha256"]])
        self.assertCountEqual(list(self.work.iterdir()), [self.summary, self.queue])

    def test_refuses_linked_destinations(self):
        root = self.work / "tree"
        root.mkdir()
        linked = self.work / "alias"
        linked.symlink_to(root, target_is_directory=True)
        with self.assertRaises(ValueError):
            enqueue(linked, self.original)
        for name in (self.queue.name, self.summary.name):
            path = root / name
            path.symlink_to(self.work / "unrelated")
            with self.assertRaises(FileExistsError):
                enqueue(root, self.original)
            self.assertFalse((self.work / "unrelated").exists())
            self.assertEqual(list(root.iterdir()), [path])
            path.unlink()

    def test_invalid_reports_write_nothing(self):
        for field, value in (
            ("formal", 0),
            ("acceptance_eligible", True),
            ("binding_sha256", None),
            ("evidence_sha256", "g" * 64),
            ("task_sha256", {"c": "a" * 64}),
            ("retest", ["latency", "latency"]),
            ("dimensions", {"latency": row("MISSING", "c")}),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                enqueue(self.work, {**self.original, field: value})
        for bad in (
            row("MISSING"),
            row("MISSING", "unknown"),
            row("MISSING", "c", "c"),
            row("UNKNOWN"),
            {**row("MISSING", "c"), "metrics": {"x": float("nan")}},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                data = report()
                data["dimensions"]["throughput"] = bad
                enqueue(self.work, data)
        self.assertEqual(list(self.work.iterdir()), [])

    def test_all_pass_only_allows_judge_entry_and_keeps_both_sources(self):
        new = supplement(self.original)
        new["dimensions"]["correctness"] = row("REJECT")
        snapshot = deepcopy((self.original, new))
        result = merge(self.original, new, self.requested)
        self.assertTrue(result["ready_for_judge"])
        self.assertNotIn("status", result)
        self.assertNotIn("passed", result)
        self.assertFalse(result["formal"])
        self.assertFalse(result["acceptance_eligible"])
        self.assertEqual(
            result["sources"],
            {"correctness": "b" * 64, "throughput": "c" * 64, "latency": "c" * 64},
        )
        self.assertEqual(result["original_evidence_sha256"], "b" * 64)
        self.assertEqual(result["supplemental_evidence_sha256"], "c" * 64)
        self.assertEqual(result["supplemental_unresolved"], [])
        self.assertEqual(result["retest"], [])
        self.assertEqual(plan(result), {})
        self.assertEqual(result, merge(self.original, new, self.requested))
        result["dimensions"]["throughput"]["metrics"].clear()
        result["dimensions"]["correctness"]["reasons"].append("changed")
        self.assertEqual((self.original, new), snapshot)

    def test_invalid_or_missing_supplement_remains_unresolved_without_requeue(self):
        for status in ("INVALID", "MISSING"):
            new = supplement(self.original)
            new["dimensions"]["throughput"] = row("REJECT")
            new["dimensions"]["latency"] = row(status, "c")
            if status == "MISSING":
                new["retest"] = ["latency"]
            merged = merge(self.original, new, self.requested)
            self.assertFalse(merged["ready_for_judge"])
            self.assertEqual(merged["supplemental_unresolved"], ["latency"])
            self.assertEqual(
                merged["dimensions"]["latency"], self.original["dimensions"]["latency"]
            )
            self.assertEqual(merged["dimensions"]["throughput"], row("REJECT"))
            self.assertEqual(merged["sources"]["latency"], self.original["evidence_sha256"])
            self.assertEqual(merged["retest"], [])
            self.assertEqual(plan(merged), {})
            with self.assertRaises(ValueError):
                merge(merged, new, self.requested)

    def test_preserve_every_nonmissing_status_and_reject_failed_supplement(self):
        for status in ("INVALID", "REJECT"):
            self.original["dimensions"]["correctness"] = row(status)
            merged = merge(self.original, supplement(self.original), self.requested)
            self.assertEqual(merged["dimensions"]["correctness"], row(status))
            self.assertFalse(merged["ready_for_judge"])
        new = supplement(report())
        new["dimensions"]["throughput"] = row("REJECT")
        self.assertFalse(merge(report(), new, self.requested)["ready_for_judge"])

    def test_wrong_or_partial_role_binding_fails_closed(self):
        new = supplement(self.original)
        for bad in (
            {},
            {"c": ["latency"]},
            {**self.requested, "b1": ["latency"]},
            {**self.requested, "b2": ["throughput"]},
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    merge(self.original, new, bad)
                with self.assertRaises(ValueError):
                    merge(self.original, {**new, "requested": bad}, self.requested)
        for bad in (
            {**new, "binding_sha256": "e" * 64},
            {**new, "evidence_sha256": self.original["evidence_sha256"]},
            {**new, "task_sha256": {**new["task_sha256"], "b1": "8" * 64}},
            {**new, "task_sha256": {**new["task_sha256"], "c": "2" * 64}},
            *(
                {k: v for k, v in new.items() if k != field}
                for field in ("task_sha256", "requested", "binding_sha256")
            ),
        ):
            with self.assertRaises(ValueError):
                merge(self.original, bad, self.requested)
