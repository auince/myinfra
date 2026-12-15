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

from agent_framework import skills_loader
from agent_framework.pilots.grpo_loop import loop
from agent_framework.pilots.qwen3_loop import api_trace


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

    def test_astra_retains_private_receipts_across_failures_and_read_turns(self):
        replies = iter([
            None, "malformed",
            json.dumps({"action": "read", "requests": [{"file": self.target}]}),
            json.dumps(self.data),
        ])

        def complete(config, prompt, work):
            trace = api_trace.Trace(work / "api-trace", {"model": "offline", "input": prompt},
                                    "offline", prompt.encode())
            answer = next(replies)
            if answer is None:
                trace.finish(reason="timeout")
                raise RuntimeError("Authorization: private-credential")
            trace.finish(answer=answer)
            return answer

        with patch("agent_framework.pilots.qwen3_loop.transport.complete", side_effect=complete):
            propose = loop.astra_proposer(
                self.repo, self.repo, trace_dir=self.work, inline_source_limit_bytes=0,
            )
            with self.assertRaises(RuntimeError):
                propose(1, [], (self.target,))
            with self.assertRaises(json.JSONDecodeError):
                propose(1, [], (self.target,))
            self.assertEqual(propose(1, [], (self.target,)).name, "tile")

        for attempt, turn in ((1, 1), (2, 1), (3, 1), (3, 2)):
            work = self.work / f"round_01_attempt_{attempt:02d}_turn_{turn:02d}"
            self.assertEqual(work.stat().st_mode & 0o077, 0)
            for name in ("input.json", "events.jsonl", "summary.json"):
                self.assertTrue((work / "api-trace" / name).read_text())
        for path in self.work.rglob("*"):
            if path.is_file():
                self.assertNotIn("private-credential", path.read_text())

    def test_fast_path_guidance_uses_only_the_authorized_card(self):
        name = "l40-trl-grpo-fast-paths"
        with patch.object(skills_loader, "read_skill", wraps=skills_loader.read_skill) as read:
            self.assertIn(name, loop._load_grpo_fast_path_skill())
        read.assert_called_once()
        context = read.call_args.kwargs["context"]
        self.assertEqual(context.workload, "pilot-trl-grpo")
        grant = skills_loader.SkillGrant(context, frozenset({name}))
        self.assertEqual(read.call_args.kwargs["grant"], grant)
        for failure in (PermissionError, ValueError):
            with self.subTest(failure=failure), patch.object(
                skills_loader, "read_skill", side_effect=failure,
            ):
                self.assertEqual(loop._load_grpo_fast_path_skill(), "")

    @patch.object(loop, "run_trl_subprocess")
    @patch.object(loop, "astra_proposer")
    def test_run(self, astra, trial):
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

    def l40_dry_run(self, *args, **env):
        command = subprocess.check_output(
            ["scripts/run_grpo_l40.sh", "--dry-run", *args],
            env={"PATH": "/usr/bin:/bin", **env}, stderr=subprocess.PIPE, text=True, timeout=2,
        )
        return shlex.split(command)

    def test_l40_dry_run_defaults(self):
        args = self.l40_dry_run("work dir")
        self.assertEqual(args[:5], ["python3", "-m", loop.__name__, "--run", "work dir"])
        self.assertEqual(args.count("--chain-best"), 1)
        summary = loop.GrpoLoopSummary(0, 0, 0, 0, None, 0.0, "done", [])
        with (
            patch.object(loop, "astra_proposer") as astra,
            patch.object(loop, "run_grpo_loop", return_value=summary) as run,
            redirect_stdout(io.StringIO()),
        ):
            loop.main(args[3:])
        spec = run.call_args.args[0]
        config = run.call_args.kwargs["config"]
        self.assertEqual(spec.devices, ("0", "1"))
        self.assertEqual((spec.per_device_batch_size, spec.num_generations), (2, 4))
        self.assertEqual(spec.mode, "grpo-trainer")
        self.assertEqual(spec.min_free_mem_mib, 24000)
        self.assertTrue(config.chain_best)
        self.assertEqual(config.target_files, (self.target, self.other))
        self.assertEqual(astra.call_args.args[0], Path("/home/user/.config/myinfra"))

    def test_l40_batch_size_and_generations(self):
        for devices, generations, batch, expected in (
            ("0", "4", None, "4"),
            ("1", "6", None, "6"),
            ("1", "4", "8", "8"),
            ("0,1", "6", "3", "3"),
        ):
            with self.subTest(devices=devices, generations=generations, batch=batch):
                env = dict(MYINFRA_GRPO_DEVICES=devices, MYINFRA_GRPO_NUM_GENERATIONS=generations)
                if batch is not None:
                    env["MYINFRA_GRPO_BATCH_SIZE"] = batch
                args = self.l40_dry_run(**env)
                self.assertEqual(args[args.index("--batch-size") + 1], expected)
                self.assertEqual(args[args.index("--num-generations") + 1], generations)

    def test_l40_single_process_batches_ignore_device_count(self):
        for mode in ("kernel-bench", "synthetic"):
            for devices in ("0", "0,1", "2,3,4,5"):
                with self.subTest(mode=mode, devices=devices):
                    env = dict(MYINFRA_GRPO_DEVICES=devices)
                    if devices == "2,3,4,5":
                        env["MYINFRA_GRPO_ALLOW_ANY_DEVICES"] = "1"
                    args = self.l40_dry_run("--mode", mode, **env)
                    self.assertEqual(args[args.index("--batch-size") + 1], "2")
                    self.assertEqual(args[args.index("--num-generations") + 1], "4")
            args = self.l40_dry_run("--mode", mode, MYINFRA_GRPO_DEVICES="0",
                                    MYINFRA_GRPO_BATCH_SIZE="3")
            self.assertEqual(args[args.index("--batch-size") + 1], "3")

    def test_l40_rejects_invalid_batches_before_launch(self):
        for devices, batch, generations in (
            ("0", "2", "4"), ("0,1", "3", "4"), ("1", "4", "0"), ("0", "2+2", "4"),
        ):
            with self.subTest(devices=devices, batch=batch, generations=generations):
                with self.assertRaises(subprocess.CalledProcessError) as error:
                    self.l40_dry_run(MYINFRA_GRPO_DEVICES=devices, MYINFRA_GRPO_BATCH_SIZE=batch,
                                     MYINFRA_GRPO_NUM_GENERATIONS=generations)
                self.assertEqual(error.exception.returncode, 2)
                self.assertEqual(error.exception.output, "")

    def test_l40_dry_run_overrides(self):
        args = self.l40_dry_run(MYINFRA_GRPO_MODE="kernel-bench", MYINFRA_GRPO_CHAIN_BEST="0",
                                MYINFRA_MIN_FREE_MEM_MIB="16000")
        self.assertRegex(args[4], r"^artifacts/grpo_l40_\d{8}_\d{6}$")
        self.assertEqual(args[args.index("--mode") + 1], "kernel-bench")
        self.assertEqual(args[args.index("--min-free-mem-mib") + 1], "16000")
        self.assertNotIn("--chain-best", args)

        args = self.l40_dry_run("work dir", "--mode", "synthetic", "--no-chain-best",
                                MYINFRA_GRPO_MODE="kernel-bench")
        self.assertEqual(args.count("--mode"), 1)
        self.assertEqual(args[args.index("--mode") + 1], "synthetic")
        self.assertNotIn("--chain-best", args)
        self.assertNotIn("--no-chain-best", args)

        args = self.l40_dry_run("--mode=kernel-bench", "--chain-best", "work dir",
                                MYINFRA_GRPO_CHAIN_BEST="0")
        self.assertEqual(args[4], "work dir")
        self.assertEqual(args[args.index("--mode") + 1], "kernel-bench")
        self.assertEqual(args.count("--chain-best"), 1)

    def test_l40_rejects_invalid_arguments(self):
        for args in (("--mode",), ("--mode", "unknown"), ("work", "extra"), ("--devices", "2")):
            with self.subTest(args=args), self.assertRaises(subprocess.CalledProcessError) as error:
                self.l40_dry_run(*args)
            self.assertEqual(error.exception.returncode, 2)
