"""CPU-only fixtures for council health checks and optimizer diagnostics."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent_framework.pilots.kernel_loop.live_monitor import inspect_live_run
from agent_framework.pilots.kernel_loop.materialize import explain_preflight


class LiveMonitorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name) / "C106"
        self.run_dir.mkdir()
        self.site = Path(tmp.name) / "site"
        self.site.mkdir()

    def event(self, event, **fields):
        with (self.run_dir / "journal.jsonl").open("a") as journal:
            print(json.dumps(dict(event=event, ts_ns=1_000_000_000, **fields)), file=journal)

    def sample(self, util):
        self.event("candidate.start", task="UC106R1")
        (self.site / "UC106R1.mem").write_text(f"1 1024 {util}\n")

    def inspect(self):
        return inspect_live_run(self.run_dir, site_dirs=[self.site], now_ns=2_000_000_000)

    def test_explain_preflight_identifies_del_unsafe_state_change(self):
        reason, hint = explain_preflight("x = 1", [{"old": "x = 1", "new": "x = 1\ndel x"}])
        self.assertEqual(reason, "unsafe state change")
        self.assertIn("del, global, or nonlocal", hint)

    def test_monitor_healthy_run_has_no_alerts(self):
        self.sample(72)
        self.event("node.finished", node="n1", layer="operator", status="PASS")
        report = self.inspect()
        self.assertEqual(report["metrics"]["c10"]["gpu_util_mean_pct"], 72)
        self.assertEqual(report["status"], "HEALTHY")
        self.assertEqual(report["alerts"], [])

    def test_monitor_detects_build_reject_spike_stagnation_and_gpu_underutil(self):
        self.sample(23)
        self.event("directive", layer="subgraph", decision="d1")
        for i in range(12):
            worker = self.run_dir / f"C106{i:05d}"
            worker.mkdir()
            node = worker.name.lower() + "r1"
            self.event("reserved", node=node, decision="d1")
            status = "REJECT" if i < 6 else "BUILD_REJECT"
            self.event("node.finished", node=node, status=status)
            outcome = dict(status=status, source_sha256="a" * 64)
            (worker / "outcome.json").write_text(json.dumps(outcome))
            if i < 3:
                decision = dict(action="edit", file="vllm/linear.py", edits=[])
                (worker / "decision1.json").write_text(json.dumps(dict(decision=decision)))
        report = self.inspect()
        self.assertEqual(report["status"], "WARN")
        self.assertEqual({a["code"] for a in report["alerts"]}, {
            "REPEATED_BUILD_REJECT", "LAYER_STAGNATION", "GPU_UNDERUTILIZED",
            "PROPOSAL_REPETITION",
        })

    def test_monitor_detects_stalled_run_and_api_failure_alert(self):
        self.event("director.failed")
        report = inspect_live_run(self.run_dir, now_ns=602_000_000_000)
        self.assertEqual(report["status"], "ALERT")
        self.assertEqual({a["code"] for a in report["alerts"]}, {
            "STALLED_RUN", "API_FAILURE_SPIKE",
        })
        output = subprocess.check_output([
            sys.executable, "-m", "agent_framework.pilots.kernel_loop.live_monitor",
            str(self.run_dir), "--json",
        ], text=True)
        self.assertEqual(json.loads(output)["status"], "ALERT")
        (self.run_dir / "summary.json").write_text("{}")
        completed = inspect_live_run(self.run_dir, now_ns=602_000_000_000)
        self.assertEqual([a["code"] for a in completed["alerts"]], ["API_FAILURE_SPIKE"])


if __name__ == "__main__":
    unittest.main()
