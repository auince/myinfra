import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.pilots.vision_pilot import (
    VisionLoopConfig,
    VisionLoopSummary,
    VisionProposal,
    VisionWorkloadSpec,
    run_vision_loop,
)
from agent_framework.pilots.vision_pilot.loop import main


class VisionLoopTest(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.enterContext(patch("time.perf_counter", new=lambda: self.now))
        directory = self.enterContext(TemporaryDirectory(dir=Path.cwd()))
        self.work_dir = Path(directory) / "run"

    def advance(self, seconds):
        self.now += seconds

    def model(self, ms):
        def infer(inputs):
            self.advance(ms / 1000)
            return inputs

        return infer

    def run_loop(self, propose, **config):
        return run_vision_loop(
            VisionWorkloadSpec("synthetic", warmup=1, repeats=3),
            self.model(15),
            [1],
            propose,
            self.work_dir,
            config=VisionLoopConfig(**config),
        )

    def test_loop_tracks_best_pass_and_writes_journal_and_summary(self):
        def propose(idx, history):
            ms = (20, 10, 6)[idx - 1]
            return VisionProposal(f"round{idx}", self.model(ms))

        result = self.run_loop(propose, max_rounds=3)
        self.assertIsInstance(result, VisionLoopSummary)
        self.assertEqual((result.rounds_run, result.passes, result.rejects), (3, 2, 1))
        self.assertEqual(result.termination, "max_rounds")
        self.assertEqual(result.best_name, "round3")
        self.assertGreaterEqual(result.best_speedup, 2.4)
        self.assertAlmostEqual(result.history[1]["speedup"], 1.5)
        self.assertEqual(json.loads((self.work_dir / "summary.json").read_text()), asdict(result))
        lines = (self.work_dir / "journal.jsonl").read_text().splitlines()
        events = [json.loads(line) for line in lines]
        self.assertEqual(
            [e["event"] for e in events],
            ["round.start", "round.verdict"] * 3 + ["loop.done"],
        )
        self.assertEqual([e["status"] for e in events[1::2]], ["REJECT", "PASS", "PASS"])

    def test_loop_early_stops_on_stagnation(self):
        result = self.run_loop(
            lambda idx, history: VisionProposal("slow", self.model(20)),
            max_rounds=6,
            max_stagnant_rounds=2,
        )
        self.assertEqual((result.rounds_run, result.rejects), (2, 2))
        self.assertEqual(result.termination, "stagnation")
        self.assertIsNone(result.best_name)
        self.assertEqual(result.best_speedup, 0.0)

    def test_loop_isolates_crashing_candidate_as_invalid(self):
        def crash(inputs):
            raise RuntimeError("candidate failed")

        for source in ("candidate", "proposer"):
            with self.subTest(source=source):
                def propose(idx, history):
                    if idx == 1:
                        if source == "proposer":
                            raise RuntimeError("proposer failed")
                        return VisionProposal("broken", crash)
                    if history[0]["status"] == "INVALID":
                        return VisionProposal("recovered", self.model(6))

                result = self.run_loop(propose, max_rounds=2)
                self.assertEqual((result.invalids, result.passes), (1, 1))
                self.assertIn(f"{source} failed", result.history[0]["reasons"][0])
                self.assertEqual(result.best_name, "recovered")

    def test_loop_stops_when_proposer_returns_none_and_demo_cli(self):
        result = self.run_loop(lambda idx, history: None)
        self.assertEqual(result.termination, "proposer_stop")
        self.assertEqual(result.rounds_run, 0)

        output = io.StringIO()
        with (
            patch("sys.argv", ["loop", "--demo-loop"]),
            patch("time.sleep", new=self.advance),
            patch("tempfile.tempdir", str(self.work_dir)),
            redirect_stdout(output),
        ):
            main()
        demo = json.loads(output.getvalue())
        self.assertEqual(demo["rounds_run"], 3)
        self.assertEqual(demo["best_name"], "round3")
