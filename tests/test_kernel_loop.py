"""Local supervisor and API protocol tests. Uses no device and makes no network requests."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import audit, observe, planner, runner
from agent_framework.pilots.kernel_loop.evidence import symbols


class Cycle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.work = self.root / "T1"
        self.work.mkdir()
        self.obs = self.work / "observation.json"
        observe.save(self.obs, dict(inputs={}, baseline="UBT1"))

    def cycle(self, **kwargs):
        return runner.cycle(self.root, self.root, "T1", None, "device", 4, 2, resume=True, **kwargs)

    def test_history_and_rollback(self):
        calls = []

        def propose(root, source, work, turn, config, history):
            calls.append([x["status"] for x in history])
            if turn == 1:
                raise ValueError("bad plan")
            return str(turn)

        def trial(root, work, turn, first, prepared, device):
            self.assertEqual(first, "UBT1" if turn == 2 else "URT1R2")
            return {
                "turn": turn,
                "status": "REJECT" if turn == 2 else "PASS",
                "passed": turn == 3,
                "speedup": 1.1,
                "launched": True,
                "reasons": [],
            }, "URT1R" + str(turn)

        with patch.object(runner, "prepare", propose), patch.object(runner, "run_one", trial):
            report = self.cycle()
        self.assertEqual(calls, [[], ["BUILD_REJECT"], ["BUILD_REJECT", "REJECT"]])
        self.assertEqual(report["best"]["turn"], 3)
        self.assertFalse(report["deployed"])
        with self.assertRaises(ValueError):
            self.cycle()

    def test_transport_interruption_is_not_rebilled(self):
        with patch.object(runner, "prepare", side_effect=RuntimeError("transport")) as ask:
            with self.assertRaises(RuntimeError):
                self.cycle()
            with self.assertRaises(FileExistsError):
                self.cycle()
            self.assertEqual(ask.call_count, 1)

    def test_stop(self):
        (self.work / "STOP").touch()
        with patch.object(runner, "prepare") as ask:
            self.assertEqual(self.cycle()["stop"], "operator_stop")
            ask.assert_not_called()

    def test_site_drift(self):
        self.obs.write_text(json.dumps({"inputs": {"observation": "bad"}, "baseline": "UBT1"}))
        (self.root / "observation").write_text("changed")
        with self.assertRaisesRegex(ValueError, "drift"):
            self.cycle()

    def test_fresh_observe(self):
        def fake(root, task):
            if task.startswith("UPROF"):
                d = root / "scratch" / task / "prof"
                d.mkdir(parents=True)
                events = [
                    {
                        "cat": "kernel",
                        "ph": "X",
                        "name": "gemm",
                        "dur": 12,
                        "args": {"grid": [1, 2, 3]},
                    },
                    {"cat": "cpu_op", "dur": 900},
                ]
                (d / "x.pt.trace.json.gz").write_bytes(
                    gzip.compress(json.dumps({"traceEvents": events}).encode())
                )

        for p in (
            "bin/requests.json",
            "bin/holdout.json",
            "bin/queue-plan.json",
            "bin/reference.json",
            "bin/run.py",
            "bin/trial.py",
            "bin/tracing.py",
            "judge.py",
            "extract.py",
        ):
            (self.root / p).parent.mkdir(exist_ok=True)
            (self.root / p).write_text("fixed")
        observe.collect(self.root, "T2", fake)
        trace = planner.load(self.root / "T2" / "profile.json")
        self.assertEqual(trace["num_kernels"], 1)
        self.assertEqual(trace["pct"], {"matmul": 100.0})
        with self.assertRaises(FileExistsError):
            observe.collect(self.root, "T2", fake)
        with self.assertRaises(ValueError):
            observe.collect(self.root, "../../x", fake)

    def test_decision_protocol(self):
        path = "source.py"
        (self.root / path).write_text("trusted text")
        index = {path: observe.sha(self.root / path)}
        prompts = []

        def ask(prompt, req):
            prompts.append(prompt)
            data = dict(
                action="read" if len(prompts) == 1 else "edit",
                files=[path],
                file=path,
                diagnosis="analysis",
                rationale="change",
            )
            observe.save(req / "proposal.json", data)
            return json.dumps(data)

        result, _ = planner.propose(self.work, self.root, index, {}, {"kernels": []}, [], 1, ask)
        self.assertEqual(result["action"], "edit")
        self.assertNotIn("trusted text", prompts[0])
        self.assertIn("trusted text", prompts[1])
        (self.root / path).write_text("changed")
        for requested in [[path], ["../source.py"], [".env"], []]:
            with self.assertRaises(ValueError):
                planner.fetch(self.root, index, requested)

    def test_sanitized_failure(self):
        (self.root / "UCT1R1.log").write_text("CompilationError: sensitive test fixture")

        def failed(*_):
            raise observe.TrialFailed()

        def never(*_):
            self.fail("should not use the judge")

        outcome, control = runner.run_one(
            self.root,
            self.work,
            1,
            "prior",
            ("t1r1", None, {"source_sha256": "0" * 64}),
            None,
            failed,
            never,
        )
        self.assertEqual(control, "prior")
        self.assertEqual(outcome["reasons"], ["CompilationError"])
        self.assertNotIn("sensitive", str(outcome))

    def test_changed_judge(self):
        (self.root / "judge.py").write_text("raise RuntimeError()")
        with self.assertRaisesRegex(ValueError, "changed judge"):
            audit.replay(self.root, "t1r1")

    def test_jit_symbols(self):
        self.assertEqual(symbols("@triton.jit\ndef mykernel(): pass"), {"mykernel"})
        self.assertEqual(symbols("x = '__global__ void k() {}'"), {"k"})

    def test_cleanup_is_required(self):
        task = "UCT1R1"
        d = self.root / "scratch" / task
        d.mkdir(parents=True)
        with self.assertRaises(observe.SiteUnsafe):
            observe.require_cleanup(self.root, task, 1)
        for post in (-1, 500, 9999, True):
            (d / "clean").write_text(json.dumps(dict(start=10, post=post, code=1)))
            with self.assertRaises(observe.SiteUnsafe):
                observe.require_cleanup(self.root, task, 1)
        (d / "clean").write_text(json.dumps(dict(start=10, post=10, code=1)))
        with self.assertRaises(observe.TrialFailed):
            observe.require_cleanup(self.root, task, 1)

    def test_cannot_resume_fake_pass(self):
        (self.work / "attempt1").write_text("UBT1")
        observe.save(
            self.work / "feedback1.json",
            dict(turn=1, status="PASS", passed=True, control="UBT1", launched=False, speedup=2.0),
        )
        with self.assertRaisesRegex(ValueError, "unmeasured"):
            self.cycle()

    def test_no_credentials_for_child_and_persistent_pause(self):
        with patch.object(
            observe.subprocess, "run", side_effect=observe.subprocess.TimeoutExpired(["test"], 420)
        ) as run:
            for task in ("UT1", "UT2"):
                with self.assertRaises(observe.SiteUnsafe):
                    observe.launch(self.root, task)
            self.assertEqual(run.call_count, 1)
            self.assertEqual(set(run.call_args.kwargs["env"]), {"HOME", "PATH"})
        self.assertTrue((self.root / "PAUSED.json").exists())
