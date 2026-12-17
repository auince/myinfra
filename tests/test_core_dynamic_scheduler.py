"""Exercise real lease dispatch and pilot bookkeeping with offline YOLO arms."""

import json
import os
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework import env_snapshot, studio_data
from agent_framework.multi_task_scheduler import (
    HardwareLeaseQueue, MultiTaskScheduler, ScheduledExperiment, main,
)
from agent_framework.pilots.adapters.base import _short_tmpdir
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.vision_pilot import yolo_loop
from agent_framework.task_registry import YoloAdapter

if __package__:
    from .test_core_multitask import SOURCE, TARGET, plan, proposal, yolo_receipt
else:
    from test_core_multitask import SOURCE, TARGET, plan, proposal, yolo_receipt


POOL = ("0", "1")


def experiment(task, node, fn, devices=POOL, count=1):
    return ScheduledExperiment(task, node, (), "stage1_screen", fn, devices, gpu_count=count)


class ShortTmpdirTests(unittest.TestCase):
    def test_resolves_symlinked_tmpdir_parent(self):
        with TemporaryDirectory(dir="/tmp") as directory:
            root = Path(directory).resolve()
            target = root / "real"
            target.mkdir()
            link = root / "link"
            link.symlink_to(target, target_is_directory=True)
            with patch.dict(os.environ, TMPDIR=str(link)):
                returned = _short_tmpdir(root / ("w" * 80))
            self.assertIsNotNone(returned)
            self.assertEqual(returned, returned.resolve())
            self.assertEqual(returned.parent, target.resolve())
            self.assertNotEqual(returned.parent, link)


class DynamicSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(env_snapshot, "_probe", return_value=None))
        self.enterContext(patch("agent_framework.gpu_telemetry.GpuPowerMonitor._sample"))
        self.repo = self.root / "repo"
        (self.repo / TARGET).parent.mkdir(parents=True)
        (self.repo / TARGET).write_text(SOURCE)
        (self.repo / "ultralytics/__init__.py").touch()
        self.work = self.root / "I1"

    def queue(self, checker=lambda devices: True):
        queue = HardwareLeaseQueue(self.root, gpu_idle_checker=checker)
        self.addCleanup(queue.shutdown)
        return queue

    def wave(self, before_proposal, on_arm, *, confirm_repeats=0):
        def reply(config, prompt, trace):
            body = json.loads(prompt.splitlines()[-1])
            if "node_id" not in body:
                return plan("base", "layout", "fusion")
            node = body["node_id"]
            before_proposal(node)
            return json.dumps(proposal(node, 1, 2 if node == "A1" else 3))

        def arm(spec, directory, path, **kwargs):
            on_arm(directory.relative_to(self.work).parts[0], directory.name, spec.devices)
            return yolo_receipt(spec, path, 5 if path else 10)

        spec = yolo_loop.YoloWorkloadSpec(str(self.repo), "fake.pt", confirm_repeats=confirm_repeats)
        with (patch.object(transport, "complete", reply),
              patch.object(yolo_loop, "run_yolo_subprocess", arm)):
            return yolo_loop.run_yolo_loop(
                spec, self.work, self.root, task_id="I1", targets=(TARGET,), max_rounds=2,
                branches_per_wave=2, scheduler_queue=self.queue(), device_pool=POOL)

    def test_parallel_wave(self):
        started = threading.Event()
        barrier = threading.Barrier(2, timeout=5)
        arms = {"A1": [], "A2": []}

        def propose(node):
            if node == "A2":
                self.assertTrue(started.wait(5))

        def arm(node, name, devices):
            arms[node].append((name, devices))
            if name == "b1":
                if node == "A1":
                    started.set()
                barrier.wait()

        result = self.wave(propose, arm)
        monitor = json.loads((self.work / "monitor.json").read_bytes())
        self.assertEqual((monitor["rounds_run"], monitor["screen_only"]), (2, 2))
        lineage = json.loads((self.work / "lineage.json").read_bytes())["nodes"]
        journal = [json.loads(line) for line in (self.root / "scheduler_journal.jsonl").read_text().splitlines()]
        for node, gpu in zip(("A1", "A2"), POOL):
            self.assertEqual(arms[node], [(name, (gpu,)) for name in ("b1", "c", "b2")])
            events = [(r["event"], r["devices"]) for r in journal if r["node_id"] == node]
            self.assertEqual(events, [("queued", list(POOL)), ("dispatched", [gpu]), ("completed", [gpu])])
            verdict = json.loads((self.work / node / "verdict.json").read_bytes())
            self.assertIn(verdict, result["history"])
            self.assertEqual(verdict["stage1_screen"]["leased_devices"], [gpu])
            self.assertEqual(verdict["leased_devices"], [gpu])
            self.assertEqual(verdict["status"], "SCREEN_ONLY")
            for key in ("node_id", "parent_ids", "task_id"):
                self.assertEqual(verdict[key], lineage[node][key])

    def test_streaming_proposals(self):
        blocked, running = threading.Event(), threading.Event()

        def propose(node):
            if node == "A1":
                blocked.set()
                self.assertTrue(running.wait(5))
            else:
                self.assertTrue(blocked.wait(5))

        def arm(node, name, devices):
            if node == "A2":
                running.set()
            else:
                self.assertTrue(running.is_set())

        result = self.wave(propose, arm, confirm_repeats=6)
        self.assertEqual(result["passes"], 2)
        queued = [json.loads(line) for line in (self.root / "scheduler_journal.jsonl").read_text().splitlines()]
        self.assertCountEqual([(r["label"], r["priority"]) for r in queued if r["event"] == "queued"],
                              [("stage1_screen", 0), ("stage2_realistic", 1)] * 2)

    def test_affinity_and_fixed_order(self):
        switches = []
        queue = self.queue(lambda devices: switches.append(devices) or True)
        queue.submit(experiment("I1", "A1", lambda: None, ("1",)))
        outcome = queue.submit(experiment("I1", "A2", lambda devices: devices))
        self.assertEqual((outcome.devices, outcome.result), (("1",), ("1",)))
        self.assertEqual(switches, [])
        fixed = queue.submit(experiment("I1", "A3", lambda: None, count=None))
        self.assertEqual(fixed.devices, POOL)
        queue.submit(experiment("T1", "A1", lambda: None))
        self.assertEqual(switches, [("0",)])

    def test_reservation(self):
        queue = self.queue()
        first, second = threading.Event(), threading.Event()
        self.addCleanup(first.set)
        self.addCleanup(second.set)
        order = []

        def hold(node, release):
            started = threading.Event()

            def run(devices):
                started.set()
                self.assertTrue(release.wait(5))

            future = queue.submit_async(experiment("I1", node, run))
            self.assertTrue(started.wait(5))
            return future

        a1, a2 = hold("A1", first), hold("A2", second)
        both = queue.submit_async(experiment("T1", "A1", lambda d: order.append(("T1", d)), count=2))
        a3 = queue.submit_async(experiment("I1", "A3", lambda d: order.append(("A3", d))))
        first.set()
        self.assertEqual(a1.result(5).devices, ("0",))
        # A disjoint lease proves dispatch has scanned past the blocked requests.
        probe = queue.submit_async(experiment("P", "A1", lambda: None, ("2",)))
        self.assertIsNone(probe.result(5).error)
        self.assertFalse(a3.running() or a3.done())
        second.set()
        for future in (a1, a2, both, a3):
            self.assertIsNone(future.result(5).error)
        self.assertEqual(order, [("T1", POOL), ("A3", ("0",))])

    def test_manifest_and_cli(self):
        weights = self.root / "fake.pt"
        weights.touch()
        self.enterContext(patch.object(transport, "validate_provider_config"))
        tasks = [dict(task_id="I" + gpu, adapter="yolo", devices=[gpu], targets=[TARGET],
                      ultralytics_repo=str(self.repo), weights=str(weights),
                      config_dir=str(self.root), max_rounds=1) for gpu in POOL]
        manifest = self.root / "manifest.json"
        for i, (pool, cli, expected) in enumerate([
                (list(POOL), [], POOL), ("auto", [], POOL), ("1,0", [], ("1", "0")),
                ("auto", ["--device-pool", "3,2"], ("3", "2"))]):
            manifest.write_text(json.dumps(dict(tasks=tasks, device_pool=pool)))
            output = StringIO()
            with (patch.object(YoloAdapter, "run_loop", lambda self, spec, **kw: kw["device_pool"]),
                  redirect_stdout(output)):
                main(["--manifest", str(manifest), "--session-dir", str(self.root / str(i)), *cli])
            self.assertEqual(json.loads(output.getvalue()), {"I0": list(expected), "I1": list(expected)})
        with self.assertRaisesRegex(ValueError, "device_pool"):
            MultiTaskScheduler(self.root / "invalid", [dict(tasks[0], devices=list(POOL))], device_pool=["0"])

    def test_studio_concurrent_leases(self):
        self.work.mkdir()
        tasks = {"I1": (self.work, self.root, "I1")}
        rows = [dict(task_id="I1", node_id=node, label="stage1_screen", devices=[gpu],
                     event="dispatched", at=1) for node, gpu in zip(("A1", "A2"), POOL)]
        for expected in (["A1", "A2"], ["A2"]):
            (self.root / "scheduler_journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
            timeline = studio_data.leases(self.root, tasks)
            active = [r for r in timeline if r["active"]]
            self.assertEqual([r["node_id"] for r in active], expected)
            state = studio_data.detail("I1", self.work, self.root, timeline)["route_state"]
            self.assertEqual(state["active_leases"], active)
            self.assertEqual(state["active_lease"], active[0])
            rows.append(dict(rows[0], event="completed", at=2))
