"""Task-local planning, exclusive hardware leases and YOLO replay without ML dependencies."""

import json
import os
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent_framework import env_snapshot
from agent_framework.multi_task_scheduler import (
    HardwareLeaseQueue, MultiTaskScheduler, ScheduledExperiment, TaskSpec,
)
from agent_framework.node_naming import NodeIdAllocator, generation_label, is_canonical_node_id, parse_node_id
from agent_framework.pilots.grpo_loop import GrpoMeasurement
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.vision_pilot import yolo_driver, yolo_loop
from agent_framework.pilots.vision_pilot.prompts import YOLO_DIRECTOR_PROMPT, YOLO_OPTIMIZER_PROMPT


TARGET = "ultralytics/utils/ops.py"
SOURCE = "def step(x):\n    return x * 1\n"


def plan(parent, *names):
    return json.dumps(dict(action="branch", parent_id=parent, reason="compare branches",
                           branches=[dict(focus=name, hypothesis=name, instructions=name) for name in names]))


def proposal(name, old, new):
    return dict(name=name, file_edits={TARGET: [dict(old=f"x * {old}", new=f"x * {new}")]})


class MultiTaskTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(env_snapshot, "_probe", return_value=None))

    def yolo_checkout(self):
        repo = self.root / "repo"
        (repo / TARGET).parent.mkdir(parents=True)
        (repo / "ultralytics/__init__.py").touch()
        (repo / TARGET).write_text(SOURCE)
        return repo

    def test_canonical_node_naming_lineage(self):
        nodes = NodeIdAllocator("detect")
        self.assertEqual(parse_node_id("base"), (0, 0))
        self.assertEqual(generation_label(0), "base")
        self.assertEqual(nodes.allocate(count=3), ["A1", "A2", "A3"])
        self.assertEqual(nodes.allocate(("A1",), 3, {"focus": "layout"}), ["B1", "B2", "B3"])
        self.assertEqual(nodes.allocate(("A2",)), ["B4"])
        self.assertEqual(nodes.lineage("B2"), dict(task_id="detect", node_id="B2", generation="B",
                         parent_ids=["A1"], depth=2, branch_index=2, metadata={"focus": "layout"}))
        node, = nodes.allocate(("A3", "B1"))
        self.assertEqual(node, "C1")
        for depth in range(4, 27):
            node, = nodes.allocate((node,))
            self.assertEqual(parse_node_id(node), (depth, 1))
        self.assertEqual(node, "Z1")
        path = self.root / "lineage.json"
        nodes.write_lineage(path)
        restored = NodeIdAllocator.from_dict(json.loads(path.read_bytes()))
        self.assertEqual(restored.to_dict(), nodes.to_dict())
        self.assertEqual(restored.allocate(("Z1",)), ["AA1"])
        self.assertEqual(restored.allocate(("A1",)), ["B5"])
        self.assertTrue(is_canonical_node_id("AA1"))
        self.assertEqual(parse_node_id("AAA100"), (703, 100))
        self.assertEqual(generation_label(703), "AAA")
        for bad in (None, "", "base1", "a1", "A0", "A01", "AA", "1", "Z1\n", "A１"):
            self.assertFalse(is_canonical_node_id(bad))
            with self.assertRaises(ValueError):
                parse_node_id(bad)
        with self.assertRaises(ValueError):
            nodes.allocate(("AA1",))

    def test_multi_task_scheduler_serialized_execution_and_isolation(self):
        repo = self.yolo_checkout()
        trl = self.root / "trl-repo"
        target = "trl/kernels/logprob_entropy.py"
        (trl / target).parent.mkdir(parents=True)
        (trl / target).write_text("tile = 1\n")
        session = self.root / "session"
        planning = threading.Barrier(2, timeout=2)
        hardware, cooldowns = [], []

        def api(config, prompt, trace):
            body = json.loads(prompt.splitlines()[-1])
            if prompt.startswith(YOLO_DIRECTOR_PROMPT):
                planning.wait()
                return plan("base", "vision")
            if prompt.startswith(YOLO_OPTIMIZER_PROMPT):
                return json.dumps(proposal("vision", 1, 2))
            self.assertEqual(body["task_id"], "grpo")
            if body["node_id"] == "A1":
                planning.wait()
            self.assertTrue(all(row["task_id"] == "grpo" for row in body["history"]))
            old = 2 if body["parent_id"] == "A1" else 1
            return json.dumps(dict(name="train", target_file=target,
                                   edits=[dict(old=str(old), new=str(body["round"] + 1))]))

        def grpo_trial(path):
            hardware.append("grpo")
            return GrpoMeasurement(120 if path else 100, 10, 0, 1, [1] * 4, 4)

        def yolo_trial(spec, work, path, **kwargs):
            hardware.append("yolo")
            latency = 5 if path else 10
            return dict(fps=spec.batch_size * 1000 / latency, p50_ms=latency, p95_ms=latency,
                        sample_ms=[latency] * spec.repeats, device="cuda:0", dtype="fp16",
                        peak_mem_mib=100, num_images=1, input_sha256="0" * 64,
                        ultralytics_file=str((path or repo) / "ultralytics/__init__.py"),
                        steady_batches_observed=spec.repeats, early_stopped_steady=False,
                        detections=[[[]] * spec.batch_size] * spec.repeats)

        def idle(devices):
            cooldowns.append(devices)
            return True

        tasks = [
            TaskSpec("grpo", "grpo", dict(trl_repo=str(trl), config_dir=self.root, devices=["0"],
                     run_trial_fn=grpo_trial, mode="synthetic", max_rounds=3, branches_per_wave=2,
                     chain_best=True)),
            TaskSpec("yolo", "yolo", dict(ultralytics_repo=str(repo), weights="fake.pt",
                     config_dir=self.root, targets=[TARGET], max_rounds=1)),
        ]
        with (patch.object(transport, "complete", api),
              patch.object(yolo_loop, "run_yolo_subprocess", yolo_trial)):
            results = MultiTaskScheduler(session, tasks, gpu_idle_checker=idle).run()
        self.assertEqual([r["node_id"] for r in results["grpo"].history], ["A1", "A2", "B1"])
        self.assertEqual((results["grpo"].best_speedup, results["yolo"]["best_speedup"]), (1.2, 2))
        for task in ("grpo", "yolo"):
            work = session / task
            ledger = json.loads((work / "lineage.json").read_bytes())
            self.assertEqual(ledger["nodes"]["A1"]["task_id"], task)
            snapshot = json.loads((work / "env_snapshot.json").read_bytes())
            self.assertEqual(snapshot["workload"]["task_id"], task)
            history = [json.loads(line) for line in (work / "journal.jsonl").read_text().splitlines()]
            self.assertEqual({(r["task_id"], r["name"]) for r in history},
                             {(task, "train" if task == "grpo" else "vision")})
        for work in (session, session / "grpo", session / "yolo"):
            self.assertEqual((work / "env_snapshot.json").stat().st_mode & 0o777, 0o600)
        events = [json.loads(line) for line in (session / "scheduler_journal.jsonl").read_text().splitlines()]
        done = [e for e in events if e["event"] == "completed"]
        self.assertEqual(len(done), 5)
        self.assertEqual(hardware, [e["task_id"] for e in done for _ in range(3)])
        switches = 0
        for first, second in zip(done, done[1:]):
            self.assertLessEqual(first["finished_at"], second["started_at"])
            switches += first["task_id"] != second["task_id"]
        self.assertGreater(switches, 0)
        self.assertEqual(cooldowns, [("0",)] * switches)
        self.assertEqual(sum(e["event"] == "cooldown" for e in events), switches)
        self.assertEqual(json.loads((session / "scheduler_summary.json").read_bytes())["failed"], 0)

        # Hold the worker while enqueuing a backlog, then verify round-robin dispatch and routing.
        entered, release = threading.Event(), threading.Event()
        order = []
        queue = HardwareLeaseQueue(self.root / "async", gpu_idle_checker=lambda devices: True)
        self.addCleanup(queue.shutdown)

        def submit(task, node):
            def run():
                order.append(task)
                if node == "base":
                    entered.set()
                    self.assertTrue(release.wait(2))
                return (task, node)
            return queue.submit_async(ScheduledExperiment(task, node, (), "trial", run, ("0",)))

        try:
            items = [("a", "base"), ("a", "A1"), ("a", "A2"), ("b", "A1"), ("c", "A1")]
            futures = [submit(*items[0])]
            self.assertTrue(entered.wait(2))
            futures.extend(submit(*item) for item in items[1:])
        finally:
            release.set()
        self.assertEqual([f.result(timeout=2).result for f in futures], items)
        self.assertEqual(order, ["a", "b", "c", "a", "a"])

        blocked = HardwareLeaseQueue(self.root / "busy", cooldown_timeout_s=0)
        self.addCleanup(blocked.shutdown)
        with patch("subprocess.check_output", side_effect=["0, 500", "0, 499"]):
            blocked.submit(ScheduledExperiment("a", "A1", (), "trial", lambda: 1, ("0",)))
            refused = blocked.submit(ScheduledExperiment("b", "A1", (), "trial", self.fail, ("0",)))
            self.assertIsInstance(refused.error, TimeoutError)
            self.assertIsNone(refused.result)
            retried = blocked.submit(ScheduledExperiment("b", "A2", (), "trial", lambda: 2, ("0",)))
            self.assertEqual(retried.result, 2)

    def test_yolo_pilot_overlay_and_two_stage_verdict(self):
        repo, work = self.yolo_checkout(), self.root / "run"
        bad = dict(name="bad", file_edits={TARGET: [dict(old="step(x)", new="step(x, y)")]})
        with self.assertRaisesRegex(ValueError, "interface"):
            yolo_loop.apply_overlay(repo, bad, self.root / "bad", (TARGET,))
        launches, nodes = [], []

        def api(config, prompt, trace):
            self.assertTrue(trace.is_dir())
            body = json.loads(prompt.splitlines()[-1])
            if prompt.startswith(YOLO_DIRECTOR_PROMPT):
                if body["wave"] == 1:
                    return plan("base", "layout", "fusion")
                self.assertEqual(body["eligible_parents"], ["base", "A1"])
                return plan("A1", "decode")
            self.assertTrue(prompt.startswith(YOLO_OPTIMIZER_PROMPT))
            node = body["node_id"]
            if node == "A1" and not body["windows"]:
                return json.dumps(dict(action="read", file=TARGET, start_line=1, end_line=2))
            nodes.append((node, body["parent_ids"]))
            old = 2 if node == "B1" else 1
            self.assertIn(f"x * {old}", body["sources"][TARGET])
            return json.dumps(proposal(node, old, len(nodes) + 1))

        def driver(cmd, *, env, cwd, timeout, **kwargs):
            node = cwd.relative_to(work).parts[0]
            candidate = cwd.name == "c"
            source = Path(env["PYTHONPATH"].split(os.pathsep)[0])
            self.assertEqual(source, work / node / "overlay" if candidate else repo)
            self.assertEqual((repo / TARGET).read_text(), SOURCE)
            argv = cmd[cmd.index("--weights"):]
            args = yolo_driver.parse_args(argv)
            confirm = args.early_stop_steady
            launches.append((node, confirm, cwd.name))
            self.assertEqual((args.batch_size, args.repeats, args.min_steady_batches, timeout),
                             (4, 60, 6, 900) if confirm else (1, 15, 6, 420))
            ms = 10 if not candidate or node == "B1" and confirm else 7
            ticks = iter(t for i in range(args.repeats) for t in (i, i + ms / 1000))
            torch, ultralytics, result = MagicMock(), MagicMock(), MagicMock()
            torch.cuda.is_available.return_value = True
            torch.cuda.max_memory_allocated.return_value = 2**20
            ultralytics.__file__ = str(source / "ultralytics/__init__.py")
            result.orig_shape = (100, 100)
            # Within numeric tolerance, yet the IoU of a narrow box falls below 0.98.
            x = 10.5 if node == "A2" and candidate else 10
            result.boxes.data.detach().cpu().tolist.return_value = [[x, 0, 20, 20, 0.9, 1]]
            predict = ultralytics.YOLO.return_value.predict
            predict.return_value = [result] * args.batch_size
            images = [SimpleNamespace(shape=(100, 100, 3), tobytes=lambda: b"image")]
            with (patch.dict(sys.modules, torch=torch, ultralytics=ultralytics),
                  patch.object(yolo_driver, "_images", return_value=images),
                  patch.object(yolo_driver, "time", SimpleNamespace(perf_counter=ticks.__next__))):
                yolo_driver.main(argv)
            self.assertTrue(predict.call_args.kwargs["half"])
            self.assertEqual(predict.call_count, args.warmup + (6 if confirm else 15))

        spec = yolo_loop.YoloWorkloadSpec(str(repo), "fake.pt")
        with (patch.object(transport, "complete", api), patch.object(yolo_loop.subprocess, "run", driver)):
            summary = yolo_loop.run_yolo_loop(spec, work, self.root, targets=(TARGET,),
                                              max_rounds=3, branches_per_wave=2)
        self.assertEqual(nodes, [("A1", ["base"]), ("A2", ["base"]), ("B1", ["A1"])])
        self.assertEqual(launches, [(node, confirm, arm)
                         for node in ("A1", "A2", "B1") for confirm in ([False] if node == "A2" else [False, True])
                         for arm in ("b1", "c", "b2")])
        winner, mismatch, slow = summary["history"]
        self.assertTrue(winner["promoted"])
        self.assertTrue(winner["stage2_realistic"]["early_stopped_steady"])
        self.assertEqual(mismatch["reasons"], ["detection_iou_mismatch"])
        self.assertIsNone(mismatch["stage2_realistic"])
        self.assertEqual(slow["stage1_screen"]["status"], "PASS")
        self.assertEqual(slow["stage2_realistic"]["status"], "REJECT")
        self.assertEqual(slow["reasons"], ["stage2_confirm_failed", "insufficient_speedup"])
        self.assertFalse(slow["promoted"])
        self.assertEqual(summary["best_node_id"], "A1")
        self.assertIn("x * 2", (work / summary["best_overlay"] / TARGET).read_text())
        self.assertEqual((repo / TARGET).read_text(), SOURCE)
        self.assertEqual(json.loads((work / "summary.json").read_bytes()), summary)
        self.assertFalse(yolo_driver.steady([1, 1, 1, 1, 1, 2], 6))
