"""The live controller scores dimensions before making feedback available."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import dimension_review as review
from agent_framework.pilots.kernel_loop import retest, roles, runner
from agent_framework.pilots.kernel_loop.observe import SiteUnsafe, TrialFailed


def make(*, gap=False, failed=False, extra=False):
    rows = {}
    for k in review.dimensions.KEYS:
        status = (
            "MISSING"
            if gap and k == "latency"
            else "REJECT"
            if failed and k == "throughput"
            else "PASS"
        )
        rows[k] = dict(
            status=status,
            missing_roles=["c"] if status == "MISSING" else [],
            reasons=[],
            metrics={},
        )
    return dict(
        dimensions=rows,
        binding_sha256="a" * 64,
        evidence_sha256=("c" if extra else "b") * 64,
        task_sha256=dict(b1="1" * 64, c=("4" if extra else "2") * 64, b2="3" * 64),
        formal=False,
        acceptance_eligible=False,
        retest=["latency"] if gap else [],
    )


class LiveReview(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.work = self.root / "C100001"
        self.work.mkdir()
        self.device = "opaque"
        (self.root / "sites.json").write_text(
            json.dumps([dict(device=self.device, observation="F5")])
        )
        self.old = make(gap=True, failed=True)
        self.after = make(extra=True)
        self.tasks = ("UBF5", "UCC100001R1", "URC100001R1")
        self.enterContext(patch.object(review.dimensions, "assess", side_effect=self.assessment))
        self.enterContext(patch.object(retest, "_site"))
        self.enterContext(patch.object(review.dimensions, "_build"))
        self.calls = []
        self.consume = retest.consume
        self.enterContext(patch.object(retest, "consume", side_effect=self.mock_consume))
        self.enterContext(patch("builtins.print"))

    def assessment(self, *args, **kwargs):
        if "replacements" in kwargs:
            self.assertEqual(kwargs["replacements"], {"c": "UDCC100001R1"})
            return dict(self.after)
        return dict(self.old)

    def mock_consume(self, *args, **kwargs):
        return self.consume(*args, run=self.launch, **kwargs)

    def launch(self, root, task, *checkout):
        self.calls.append((task, *checkout))

    def trial(self, status="INVALID"):
        with patch.object(runner, "artifacts", return_value={}):
            row, last = runner.run_one(
                self.root,
                self.work,
                1,
                "UBF5",
                ("c100001r1", self.root / "checkout-c100001r1", {"source_sha256": "1" * 64}),
                self.device,
                run=self.launch,
                judge=lambda *_: dict(status=status, passed=status == "PASS", reasons=[]),
            )
        self.assertEqual(last, self.tasks[-1])
        return row

    def verify(self, row):
        review.verify_saved(self.root, self.work, row, 1, self.tasks[0], self.device)

    def test_only_candidate_latency_retested_and_not_promoted(self):
        row = self.trial()
        self.assertEqual([x[0] for x in self.calls], ["UCC100001R1", "URC100001R1", "UDCC100001R1"])
        self.assertEqual(row["status"], "INVALID")
        self.assertEqual(
            row["dimension_review"]["status"],
            dict(correctness="PASS", throughput="REJECT", latency="PASS"),
        )
        self.assertEqual(self.calls[0][1], self.calls[-1][1])
        self.verify(row)
        self.assertEqual(len(self.calls), 3)
        row["dimension_review"]["status"]["throughput"] = "PASS"
        with self.assertRaises(ValueError):
            self.verify(row)

    def test_all_complete_no_additional_work(self):
        self.old = make()
        row = self.trial("PASS")
        self.assertEqual(row["status"], "PASS")
        self.assertEqual(len(self.calls), 2)
        self.assertFalse((self.work / "dimension-retest.json").exists())
        self.verify(row)

    def test_partial_results_cannot_pass(self):
        (self.work.parent / "STOP").touch()
        row = self.trial("PASS")
        self.assertFalse(row["passed"])
        self.assertEqual(row["status"], "INVALID")
        self.assertEqual(len(self.calls), 2)
        self.verify(row)

    def test_failed_retest_keeps_original(self):
        def run(*args, **kwargs):
            raise TrialFailed("local failure")

        retest.consume.side_effect = lambda *a, **kw: self.consume(*a, **kw, run=run)
        row = self.trial()
        self.assertEqual(row["dimension_review"]["status"]["latency"], "MISSING")
        self.assertFalse(row["dimension_review"]["completed"])
        self.verify(row)

    def test_unreleased_device_is_never_suppressed(self):
        retest.consume.side_effect = SiteUnsafe("unconfirmed release")
        with self.assertRaises(SiteUnsafe):
            self.trial()

    def test_altered_ticket_stops_before_a_device_call(self):
        review.queue.enqueue(self.work, self.old)
        f = self.work / "dimension-retest.json"
        record = json.loads(f.read_bytes())
        record["requested"]["c"].append("correctness")
        f.write_text(json.dumps(record))
        with self.assertRaises(ValueError):
            self.consume(
                self.work, self.root, "c100001r1", self.tasks, self.device, "F5", run=self.launch
            )
        self.assertEqual(self.calls, [])

    def test_agent_status_projection(self):
        row = make()
        statuses = {k: v["status"] for k, v in row["dimensions"].items()}
        node = roles._node(dict(node_id="n1", dimension_status=statuses))
        self.assertEqual(node["dimension_status"], statuses)
        with self.assertRaises(ValueError):
            roles._node(dict(node_id="n1", dimension_status=dict(statuses, private=True)))
