import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_framework.pilots.grpo_loop import loop
from agent_framework.pilots.grpo_loop.monitor import inspect_grpo_run


class GrpoMonitorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.journal = self.work / "journal.jsonl"

    def test_healthy(self):
        self.assertEqual(inspect_grpo_run(self.work)["rounds"], 0)
        self.journal.write_text(json.dumps(dict(round=1, status="PASS", speedup=1.12)))
        self.assertEqual(inspect_grpo_run(self.work), dict(
            run="work", status="HEALTHY", rounds=1, passes=1, rejects=0, invalids=0,
            best_speedup=1.12, alerts=[], recommended_actions=[],
        ))

    def test_all_checks(self):
        trajectories = self.work / "trajectories"
        trajectories.mkdir()
        for idx, (status, reasons) in enumerate([
            ("PASS", []), ("INVALID", ["grad_mismatch"]),
            ("REJECT", ["memory_regression"]), ("INVALID", ["loss_mismatch"]),
        ], 1):
            proposal = dict(name=f"edit-{idx}", target_file="kernel.py",
                            edits=[dict(old="1", new="2")])
            verdict = dict(status=status, reasons=reasons, speedup=1.1 if idx == 1 else 2)
            (trajectories / f"round_{idx:02d}.json").write_text(
                json.dumps(dict(round=idx, proposal=proposal, verdict=verdict)))
        report = inspect_grpo_run(self.work)
        self.assertEqual(report["status"], "ALERT")
        self.assertEqual(report["best_speedup"], 1.1)
        self.assertEqual({a["code"]: a["severity"] for a in report["alerts"]}, dict(
            REPEATED_PROPOSAL="WARN", STAGNATION="WARN", HIGH_INVALID_RATE="ALERT",
            GRAD_DRIFT="WARN", MEMORY_REGRESSION="WARN", LOSS_DRIFT="WARN",
        ))

    def test_chain_best(self):
        repo = self.root / "repo"
        target = loop.GRPO_TARGET_FILES[0]
        source = repo / target
        source.parent.mkdir(parents=True)
        source.write_text("x = 1\n")
        spec = loop.GrpoWorkloadSpec("", "", str(repo), sys.executable)
        transport = Mock()
        transport.complete.side_effect = [
            json.dumps(dict(name=f"edit-{i}", target_file=target,
                            edits=[dict(old=str(i), new=str(i + 1))])) for i in (1, 2)
        ]
        with patch.dict(sys.modules, {"agent_framework.pilots.qwen3_loop.transport": transport}):
            propose = loop.astra_proposer(repo, repo)

        def trial(overlay):
            return loop.GrpoMeasurement(110 if overlay else 100, 10, 90 if overlay else 100,
                                        1, [1] * 4, 4)

        summary = loop.run_grpo_loop(
            spec, self.work, propose, run_trial_fn=trial,
            config=loop.GrpoLoopConfig(max_rounds=2, chain_best=True),
        )
        self.assertEqual(summary.passes, 2)
        self.assertEqual(source.read_text(), "x = 1\n")
        self.assertEqual((self.work / "round_02/overlay" / target).read_text(), "x = 3\n")
        prompt = json.loads(transport.complete.call_args.args[1].splitlines()[-1])
        self.assertEqual(prompt["sources"][target], "x = 2\n")
        self.assertEqual(prompt["history"][0]["candidate_peak_mem_mib"], 90)
        self.assertEqual(prompt["history"][0]["baseline_peak_mem_mib"], 100)
        self.assertEqual(list(map(json.loads, self.journal.read_text().splitlines())), summary.history)
        monitor = json.loads((self.work / "monitor.json").read_text())
        self.assertEqual(monitor, inspect_grpo_run(self.work))
        self.assertEqual((monitor["rounds"], monitor["status"]), (2, "HEALTHY"))

    def test_cli_json(self):
        self.journal.write_text("\n".join(
            json.dumps(dict(round=i, name="same", status="REJECT")) for i in (1, 2)))
        output = subprocess.check_output(
            [sys.executable, "-m", "agent_framework.pilots.grpo_loop.monitor",
             str(self.work), "--json"], text=True,
        )
        report = json.loads(output)
        self.assertEqual(report, inspect_grpo_run(self.work))
        self.assertEqual(report["status"], "WARN")
        self.assertEqual(report["alerts"][0]["code"], "REPEATED_PROPOSAL")
