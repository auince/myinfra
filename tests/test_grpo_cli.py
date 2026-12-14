import io
import json
import shlex
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_framework.pilots.grpo_loop import loop


class GrpoCliTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name)
        self.work = self.repo / "work"
        self.target, self.other = loop.GRPO_TARGET_FILES[:2]
        for name in (self.target, self.other):
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("tile = 1\n")
        self.data = dict(name="tile", target_file=self.target, edits=[dict(old="1", new="2")])

    def test_demo(self):
        with redirect_stdout(io.StringIO()) as out:
            loop.main(["--demo"])
        self.assertEqual(json.loads(out.getvalue())["passes"], 2)

    def test_target_subset(self):
        with self.assertRaises(ValueError):
            loop.GrpoLoopConfig(target_files=("unknown.py",))
        config = loop.GrpoLoopConfig(max_rounds=1, director_retries=0, target_files=(self.target,))
        spec = loop.GrpoWorkloadSpec("", "", str(self.repo), sys.executable)
        propose = Mock(return_value={**self.data, "target_file": self.other})
        trial = Mock()
        result = loop.run_grpo_loop(spec, self.work, propose, config=config, run_trial_fn=trial)
        self.assertEqual(propose.call_args.args[2], (self.target,))
        self.assertEqual(result.invalids, 1)
        trial.assert_not_called()

    def test_astra_trace(self):
        transport = Mock()
        complete = transport.complete
        answer = "```json\n" + json.dumps(self.data) + "\n```"
        complete.side_effect = [RuntimeError("Authorization: secret"), answer, answer]
        with patch.dict(sys.modules, {"agent_framework.pilots.qwen3_loop.transport": transport}):
            propose = loop.astra_proposer(
                self.repo, self.repo, trace_dir=self.work, workload_hint="kernel=chunked"
            )
        with self.assertRaises(RuntimeError):
            propose(1, [], (self.target,))
        self.assertEqual(propose(1, [], (self.target,)).name, "tile")
        propose(2, [], (self.target,))
        self.assertIn("kernel=chunked", complete.call_args.args[1])
        traces = [json.loads(p.read_text()) for p in sorted(self.work.glob("api_round_*.json"))]
        self.assertEqual([(t["round"], t["attempt"]) for t in traces], [(1, 1), (1, 2), (2, 1)])
        self.assertEqual(traces[0]["error_type"], "RuntimeError")
        self.assertNotIn("secret", json.dumps(traces))
        self.assertEqual(traces[1]["raw_response_len"], len(answer))
        self.assertEqual(traces[1]["parsed_proposal"]["edits"], self.data["edits"])

    @patch.object(loop, "run_trl_subprocess")
    @patch.object(loop, "astra_proposer")
    def test_run_and_l40_dry_run(self, astra, trial):
        astra.return_value.return_value = self.data
        trial.side_effect = [loop.GrpoMeasurement(r, 10, 0, 1, [1] * 4, 4) for r in (100, 110, 100)]
        with redirect_stdout(io.StringIO()) as out:
            loop.main(["--run", str(self.work), "--config", str(self.repo),
                       "--trl-repo", str(self.repo), "--targets", self.target, "--max-rounds", "1"])
        summary = json.loads((self.work / "summary.json").read_text())
        self.assertEqual(json.loads(out.getvalue()), summary)
        self.assertEqual(summary["passes"], 1)
        self.assertEqual(trial.call_count, 3)
        self.assertEqual(trial.call_args.args[0].devices, ("0", "1"))
        command = subprocess.check_output(
            ["scripts/run_grpo_l40.sh", "--dry-run", "work dir"], env={"PATH": "/usr/bin:/bin"},
            text=True,
        )
        args = shlex.split(command)
        self.assertEqual(args[:5], ["python3", "-m", loop.__name__, "--run", "work dir"])
        flags = dict(zip(args[5::2], args[6::2]))
        self.assertEqual(flags["--devices"], "0,1")
        self.assertEqual(flags["--mode"], "kernel-bench")
        self.assertEqual(flags["--targets"], f"{self.target},{self.other}")
        self.assertEqual(flags["--config"], "/home/user/.config/myinfra")
