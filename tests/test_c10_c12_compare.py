import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent_framework.pilots.kernel_loop.c10_c12_audit import audit_run, compare_runs


def journal(directory, *rows):
    (directory / "journal.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir=".")))
        self.before = self.root / "C93"
        self.before.mkdir()
        self.after = self.root / "C105"
        self.node = self.after / "C10500001"
        self.node.mkdir(parents=True)

    def test_fast_rejected_deduplicates_event_and_outcome_for_same_node(self):
        reject = dict(event="candidate.fast_reject", task=f"UC{self.node.name}R1")
        journal(self.after, reject)
        journal(self.node, reject, reject, dict(reject, task=f"UC{self.node.name}R2"))
        (self.node / "outcome.json").write_text('{"fast_rejected":true}')
        metrics = audit_run(self.after)["c10"]
        self.assertEqual(metrics["fast_rejected"], 1)
        self.assertGreaterEqual(metrics["total_trials"], 1)
        self.assertEqual(metrics["full_bcb_trials"], 0)

    def test_compare_runs_computes_c10_and_c12_deltas(self):
        journal(self.before, dict(event="directive", layer="logic", ts_ns=0),
                dict(event="node.finished", status="PASS", ts_ns=120_000_000_000),
                dict(event="node.finished", status="BUILD_REJECT", ts_ns=120_000_000_000))
        journal(self.after, dict(event="directive", layer="subgraph", ts_ns=0),
                dict(event="directive", layer="operator"),
                dict(event="directive", layer="hardware"),
                dict(event="node.finished", status="REJECT", ts_ns=30_000_000_000))
        journal(self.node, dict(event="candidate.fast_reject", task="UC1"))
        (self.node / "decision1.json").write_text('{"edits":[{"new":"@triton.jit"}]}')
        diff = compare_runs(self.before, self.after)
        self.assertEqual(diff["delta"], dict(
            effective_trials_per_hour=90.0, gpu_util_mean_pct=None,
            fast_rejected=1, build_rejects=-1, triton_or_cuda_candidates=1,
            l4_to_l6_directives=3,
        ))

    def test_cli_compare_markdown_and_json(self):
        journal(self.before, dict(event="candidate.start", task="UC1"))
        journal(self.node, dict(event="candidate.start", task="UC2"))
        (self.root / "UC1.mem").write_text("1 200 30\n")
        (self.root / "UC2.mem").write_text("2 200 55\n")
        cmd = [sys.executable, "-m", "agent_framework.pilots.kernel_loop.c10_c12_audit",
               "--compare", str(self.before), str(self.after), "--site", str(self.root)]
        markdown = subprocess.check_output(cmd, text=True)
        self.assertIn("| Metric | Before | After | Delta |", markdown)
        self.assertIn("| gpu_util_mean_pct | 30.00 | 55.00 | 25.00 |", markdown)
        diff = json.loads(subprocess.check_output([*cmd, "--json"], text=True))
        self.assertEqual(set(diff), {"before", "after", "delta"})
        self.assertEqual(diff["delta"]["gpu_util_mean_pct"], 25.0)
        self.assertEqual(diff["before"]["c10"]["gpu_util_mean_pct"], 30.0)
        self.assertIn("c12", diff["after"])
