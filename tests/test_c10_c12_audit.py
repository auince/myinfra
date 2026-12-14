import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

from agent_framework.pilots.kernel_loop.c10_c12_audit import audit_run


def journal(directory, *rows):
    (directory / "journal.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="."))).resolve()
        self.run = self.root / "C1"
        self.worker = self.run / "C100001"
        self.worker.mkdir(parents=True)

    def test_audit_computes_c10_fast_reject_savings_and_gpu_util(self):
        journal(self.run, dict(event="directive", ts_ns=0), *[
            dict(event="node.finished", status=status, ts_ns=i * 15_000_000_000)
            for i, status in enumerate(("REJECT", "PASS", "INVALID", "BUILD_REJECT"), 1)
        ])
        journal(self.worker, dict(event="candidate.start", task="UC1"),
                dict(event="candidate.fast_reject"))
        (self.worker / "outcome.json").write_text(json.dumps(
            dict(status="REJECT", fast_rejected=True, speedup=0.8)
        ))
        other = self.run / "C100002"
        other.mkdir()
        journal(other, dict(event="rollback.start", task="UR2"))
        (other / "outcome.json").write_text('{"status":"PASS","speedup":1.2}')
        (self.root / "UC1.mem").write_text("1 200 60\n2 200 70\n")
        (self.root / "UR2.mem").write_text("3 200 80\n4 200")
        (self.root / "unused.mem").write_text("1 200 0\n")
        report = audit_run(self.run, site_dirs=[self.root])
        self.assertEqual(report["c10"], dict(
            total_trials=3, fast_rejected=1, full_bcb_trials=2, build_rejects=1,
            elapsed_s=60.0, effective_trials_per_hour=120.0, gpu_util_mean_pct=70.0,
        ))
        self.assertEqual(report["c12"]["passes"], 1)
        self.assertEqual(report["c12"]["best_speedup"], 1.2)
        journal(self.worker)
        self.assertEqual(audit_run(self.run)["c10"]["fast_rejected"], 1)

    def test_audit_computes_c12_layer_coverage_and_triton_count(self):
        journal(self.run, *[
            dict(event="directive", layer=layer)
            for layer in ("subgraph", "operator", "hardware", "operator")
        ])
        journal(self.worker, dict(event="agent.preflight_rejected", reason="syntax"))
        (self.worker / "decision1.json").write_text(json.dumps({
            "decision": {"action": "edit", "edits": [{"new": "@triton.jit\n"},
                                                     {"new": "import triton.language"}]}
        }))
        (self.worker / "decision2.json").write_text('{"edits":[{"old":"load_inline","new":"x"}]}')
        metrics = audit_run(self.run)["c12"]
        self.assertEqual(metrics["layers_dispatched"], dict(subgraph=1, operator=2, hardware=1))
        self.assertEqual(metrics["triton_or_cuda_candidates"], 1)
        self.assertEqual(metrics["preflight_rejections"], {"syntax": 1})

    def test_audit_cli_json_output(self):
        (self.run / "journal.jsonl").write_text('{"event":"directive"')
        output = subprocess.check_output([
            sys.executable, "-m", "agent_framework.pilots.kernel_loop.c10_c12_audit",
            str(self.run), "--json",
        ], text=True)
        report = json.loads(output)
        self.assertEqual(set(report), {"c10", "c12"})
        self.assertIsNone(report["c10"]["gpu_util_mean_pct"])
        self.assertIsNone(report["c12"]["best_speedup"])

    def test_continuous_script_skips_occupied_site_slot_and_passes_c10_c12_flags(self):
        for number in range(2, 101):
            (self.root / f"C{number}").mkdir()
        for i in (1, 2):
            site = self.root / "sites" / f"site {i}"
            site.mkdir(parents=True)
            (site / "UNSYSF1.control").write_text(f"GPU-00000000-0000-0000-0000-{i:012d}\n")
        (site / "build-c10100001r1").mkdir()
        env = dict(PATH=os.environ["PATH"], MYINFRA_SPRINT_DIR=str(self.root),
                   MYINFRA_START_LAYER="operator", MYINFRA_FAST_REJECT_MARGIN="0.005")
        script = Path(__file__).resolve().parents[1] / "scripts/run_continuous_l40.sh"
        args = shlex.split(subprocess.check_output([script, "--dry-run"], env=env, text=True))
        self.assertIn(str(self.root / "C102"), args)
        self.assertNotIn(str(self.root / "C101"), args)
        self.assertEqual(args[args.index("--start-layer") + 1], "operator")
        self.assertEqual(args[args.index("--fast-reject-margin") + 1], "0.005")
