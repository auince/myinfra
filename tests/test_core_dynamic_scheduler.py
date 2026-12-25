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
from agent_framework.pilots import unified_loop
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
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.enterContext(patch.object(env_snapshot, "_probe", return_value=None))
        self.enterContext(patch("agent_framework.gpu_telemetry.GpuPowerMonitor._sample"))
        self.repo = self.root / "repo"
        (self.repo / TARGET).parent.mkdir(parents=True)
        (self.repo / TARGET).write_text(SOURCE)
        (self.repo / "ultralytics/__init__.py").touch()
        self.work = self.root / "I1"

    def queue(self, checker=lambda devices: True, **kwargs):
        queue = HardwareLeaseQueue(self.root, gpu_idle_checker=checker, **kwargs)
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

    def run_coordinator(self, director, execute, *, optimize=lambda node: None, width=3, limit=5, live=False,
                        prefetch_waves=None):
        def reply(config, prompt, trace):
            body = json.loads(prompt.splitlines()[-1])
            if "node_id" not in body:
                return director(body)
            node = body["node_id"]
            return json.dumps(optimize(node) or proposal(node, 1, 2))

        def measure(adapter, settings, root, overlay, node, label, *args, live_tracker, **kwargs):
            name = node["node_id"]
            live_tracker.register_trial_start(name, task_id="I1", label=label, parent_ids=["base"],
                                              devices=settings.devices, root=root, overlay=overlay)
            try:
                execute(name, settings.devices)
                return dict(status="REJECT", reasons=["slow"], speedup=.8, device="cuda:0")
            finally:
                live_tracker.register_trial_end(name, status="REJECT")

        spec = yolo_loop.YoloWorkloadSpec(str(self.repo), "fake.pt", confirm_repeats=0)
        with patch.object(transport, "complete", reply):
            return unified_loop.run_unified_loop(
                spec, self.work, self.root, adapter=YoloAdapter(), task_id="I1", targets=(TARGET,),
                branches_per_wave=width, max_rounds=limit, device_pool=POOL, live_observe=True,
                live_observe_delay_s=0, max_live_consults_per_wave=int(live),
                prefetch_waves=prefetch_waves,
                measure_fn=measure, snapshot_fn=lambda *a, **kw: {})

    def test_rolling_replenish_overlaps_next_wave_before_straggler_finishes(self):
        started, release, refill = threading.Event(), threading.Event(), threading.Event()
        devices = {}

        def director(ctx):
            if ctx["wave"] == 1:
                self.assertNotIn("inflight_nodes", ctx)
                return plan("base", "first", "slow", "pending")
            self.assertEqual(ctx["wave"], 2)
            self.assertEqual(ctx["branches_per_wave"], 2)
            self.assertEqual({n["node_id"]: n["state"] for n in ctx["inflight_nodes"]},
                             {"A2": "running", "A3": "proposing"})
            self.assertFalse(refill.is_set())
            return plan("base", "refill", "extra")

        def optimize(node):
            if node in ("A3", "A5"):
                self.assertTrue(refill.wait(5))

        def execute(node, gpu):
            devices[node] = gpu
            if node == "A1":
                started.set()
                self.assertTrue(release.wait(5))
            elif node == "A2":
                self.assertTrue(started.wait(5))
                release.set()
                self.assertTrue(refill.wait(5))
            elif node == "A4":
                self.assertEqual(gpu, devices["A1"])
                refill.set()

        result = self.run_coordinator(director, execute, optimize=optimize)
        self.assertTrue(result["rolling_replenish"])
        self.assertEqual(result["rejects"], 5)
        self.assertCountEqual([r["round"] for r in result["history"]], range(1, 6))

    def test_rolling_replenish_refills_pre_gpu_invalid(self):
        running = threading.Barrier(3, timeout=5)
        planned, refill = threading.Event(), threading.Event()

        def director(ctx):
            if ctx["wave"] == 1:
                return plan("base", "one", "two", "invalid")
            self.assertEqual(ctx["history"][0]["reasons"], ["optimizer_abstained"])
            self.assertCountEqual([n["node_id"] for n in ctx["inflight_nodes"]], ["A1", "A2"])
            planned.set()
            return plan("base", "replacement")

        def optimize(node):
            if node == "A3":
                running.wait()
                return dict(action="skip", reason="no valid edit")

        def execute(node, gpu):
            if node == "A4":
                refill.set()
            else:
                running.wait()
                self.assertTrue((planned if node == "A1" else refill).wait(5))

        result = self.run_coordinator(director, execute, optimize=optimize, limit=4)
        self.assertEqual((result["abstentions"], result["rejects"]), (1, 3))
        self.assertTrue(refill.is_set())

    def test_rolling_replenish_backpressure_and_director_stop_drain(self):
        before = set(threading.enumerate())
        release = threading.Event()
        waves = []
        write_snapshot = unified_loop.write_env_snapshot

        def publish(path, data):
            write_snapshot(path, data)
            # Keep A2, A3 and A6 pending until A1, A4 and A5 are recorded.
            if path.name == "monitor.json" and data["rounds_run"] == 3:
                release.set()


        def director(ctx):
            waves.append(ctx["wave"])
            if ctx["wave"] == 3:
                self.assertLessEqual(len(ctx.get("inflight_nodes", [])), 2)
                self.assertEqual(ctx["branches_per_wave"], 1)
            return plan("base", "one", "two", "three")

        def optimize(node):
            if node in ("A2", "A3", "A6"):
                self.assertTrue(release.wait(5))

        with patch.object(unified_loop, "write_env_snapshot", publish):
            result = self.run_coordinator(director, lambda *args: None, optimize=optimize, limit=7)
        self.assertEqual(waves, [1, 2, 3])
        self.assertEqual(result["rounds_run"], 7)
        self.assertEqual(result["termination"], "max_rounds")

        self.work = self.root / "drain"
        started, stop = threading.Event(), threading.Event()

        def stopping(ctx):
            if ctx["wave"] == 1:
                return json.dumps(dict(json.loads(plan("base", "first", "slow")), layer="L4"))
            self.assertEqual([n["node_id"] for n in ctx["inflight_nodes"]], ["A2"])
            stop.set()
            return json.dumps(dict(action="stop", parent_id="base", branches=[], reason="A1 exhausted L4",
                                   stop_kind="screened", evidence_ids=["A1"]))

        def drain(node, gpu):
            if node == "A1":
                self.assertTrue(started.wait(5))
            else:
                started.set()
                self.assertTrue(stop.wait(5))

        result = self.run_coordinator(stopping, drain, width=2)
        self.assertEqual((result["termination"], result["rejects"]), ("screened", 2))
        self.assertFalse(set(threading.enumerate()) - before)

    def test_async_live_observe_does_not_block_trial_dispatch(self):
        observing, dispatched = threading.Event(), threading.Event()
        devices = {}

        def director(ctx):
            if ctx["mode"] == "live_observe":
                observing.set()
                self.assertTrue(dispatched.wait(5))
                return json.dumps(dict(action="continue", reason="both busy"))
            return plan("base", "first", "second")

        def optimize(node):
            if node == "A2":
                self.assertTrue(observing.wait(5))

        def execute(node, gpu):
            devices[node] = gpu
            if node == "A1":
                self.assertTrue(dispatched.wait(5))
            elif node == "A2":
                self.assertTrue(observing.is_set())
                dispatched.set()

        result = self.run_coordinator(director, execute, optimize=optimize, width=2, limit=3, live=True)
        self.assertNotEqual(devices["A1"], devices["A2"])
        self.assertEqual((result["live_consults"], result["rejects"]), (1, 3))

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
        self.assertEqual(switches, [("1",), ("1",)])
        fixed = queue.submit(experiment("I1", "A3", lambda: None, count=None))
        self.assertEqual(fixed.devices, POOL)
        queue.submit(experiment("T1", "A1", lambda: None))
        self.assertEqual(switches, [("1",), ("1",), ("0",), ("1",), ("0",), ("0",)])

    def test_external_busy_timeout_overrides_environment_and_cooldown(self):
        idle = iter((False, True))
        with patch.dict(os.environ, MYINFRA_EXTERNAL_BUSY_TIMEOUT_S="0"):
            queue = self.queue(lambda _: next(idle), cooldown_timeout_s=0, external_busy_timeout_s=2)
        outcome = queue.submit(experiment("I1", "A1", lambda d: d, ("0",)))
        self.assertEqual(outcome.result, ("0",))
        summary = json.loads((self.root / "scheduler_summary.json").read_text())
        self.assertEqual(summary["external_busy_timeout_s"], 2)

    def test_external_busy_timeout_from_environment(self):
        idle = iter((False, True))
        with patch.dict(os.environ, MYINFRA_EXTERNAL_BUSY_TIMEOUT_S="0"):
            queue = self.queue(lambda _: next(idle))
        outcome = queue.submit(experiment("I1", "A1", self.fail, ("0",)))
        self.assertIsInstance(outcome.error, TimeoutError)
        snapshot = json.loads((self.root / "env_snapshot.json").read_text())
        self.assertEqual(snapshot["workload"]["external_busy_timeout_s"], 0)

    def test_invalid_external_busy_timeout(self):
        for value in (-1, float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.queue(external_busy_timeout_s=value)
            with (self.subTest(env=value), patch.dict(os.environ, MYINFRA_EXTERNAL_BUSY_TIMEOUT_S=str(value)),
                  self.assertRaises(ValueError)):
                self.queue()

    def test_externally_blocked_gang_does_not_reserve_idle_gpu(self):
        # GPU 1 is externally busy for both requests on the first dispatch pass.
        idle = iter((False, False))
        queue = self.queue(lambda devices: devices != ("1",) or next(idle, True), external_busy_timeout_s=5)
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def hold():
            started.set()
            self.assertTrue(release.wait(5))

        # Enqueue both before polling so the gang observes contention before I1 runs.
        with queue._condition:
            first = queue.submit_async(experiment("I1", "A1", hold, ("1",)))
            both = queue.submit_async(experiment("C1", "A1", lambda d: d, count=2))
        self.assertTrue(started.wait(5))
        single = queue.submit_async(experiment("A47", "A1", lambda d: d, ("0",)))
        self.assertEqual(single.result(2).result, ("0",))
        self.assertFalse(both.done())
        release.set()
        self.assertIsNone(first.result(5).error)
        self.assertEqual(both.result(5).result, POOL)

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

    def test_gang_waiter_allows_single_backfill_on_idle_gpu_without_starvation(self):
        queue = self.queue()
        a1_started, a2_started = threading.Event(), threading.Event()
        release_a1, release_a2 = threading.Event(), threading.Event()
        self.addCleanup(release_a1.set)
        self.addCleanup(release_a2.set)
        events = []

        def hold(label, started, release):
            def run(devices):
                events.append((label, devices))
                started.set()
                self.assertTrue(release.wait(5))
            return run

        a1 = queue.submit_async(experiment("I1", "A1", hold("A1", a1_started, release_a1), ("0",)))
        self.assertTrue(a1_started.wait(5))
        t1 = queue.submit_async(experiment("T1", "G1", lambda d: events.append(("T1", d)), count=2))
        a2 = queue.submit_async(experiment("I1", "A2", hold("A2", a2_started, release_a2)))
        a3 = queue.submit_async(experiment("I1", "A3", lambda d: events.append(("A3", d))))
        # A2 backfills onto idle GPU 1 concurrently with A1 on GPU 0.
        self.assertTrue(a2_started.wait(5))
        self.assertFalse(t1.done())
        # Releasing A1 while A2 holds GPU 1 must NOT let A3 jump ahead of T1.
        release_a1.set()
        self.assertIsNone(a1.result(5).error)
        probe = queue.submit_async(experiment("P", "P1", lambda: None, ("2",)))
        self.assertIsNone(probe.result(5).error)
        self.assertFalse(a3.running() or a3.done())
        # Once A2 finishes, T1 runs on both cards before A3.
        release_a2.set()
        for future in (a2, t1, a3):
            self.assertIsNone(future.result(5).error)
        self.assertEqual(events[0], ("A1", ("0",)))
        self.assertEqual(events[1], ("A2", ("1",)))
        self.assertEqual(events[2][0], "T1")
        self.assertCountEqual(events[2][1], POOL)
        self.assertEqual(events[3][0], "A3")

    def test_gang_dispatch_does_not_poison_queued_gang_waiter_backfill(self):
        queue = self.queue()
        g1_started = threading.Event()
        s1_started, s2_started = threading.Event(), threading.Event()
        release_g1, release_s1, release_s2 = threading.Event(), threading.Event(), threading.Event()
        self.addCleanup(release_g1.set)
        self.addCleanup(release_s1.set)
        self.addCleanup(release_s2.set)
        events = []

        def hold(label, started, release):
            def run(devices):
                events.append((label, devices))
                started.set()
                self.assertTrue(release.wait(5))
            return run

        g1 = queue.submit_async(experiment("T1", "G1", hold("G1", g1_started, release_g1), count=2))
        self.assertTrue(g1_started.wait(5))
        g2 = queue.submit_async(experiment("T1", "G2", lambda d: events.append(("G2", d)), count=2))
        s1 = queue.submit_async(experiment("I1", "S1", hold("S1", s1_started, release_s1)))
        s2 = queue.submit_async(experiment("I1", "S2", hold("S2", s2_started, release_s2)))
        s3 = queue.submit_async(experiment("I1", "S3", lambda d: events.append(("S3", d))))
        # Guarantee _pick_next() scans G2 while G1 holds both cards.
        probe1 = queue.submit_async(experiment("P", "P1", lambda: None, ("2",)))
        self.assertIsNone(probe1.result(5).error)
        self.assertFalse(s1.running() or s1.done())
        # Release G1: S1 and S2 must both start concurrently on 0 and 1.
        release_g1.set()
        self.assertIsNone(g1.result(5).error)
        self.assertTrue(s1_started.wait(5))
        self.assertTrue(s2_started.wait(5))
        self.assertFalse(g2.done())
        # Releasing S1 while S2 still holds its GPU must NOT let S3 jump ahead of G2.
        release_s1.set()
        self.assertIsNone(s1.result(5).error)
        probe2 = queue.submit_async(experiment("P", "P2", lambda: None, ("2",)))
        self.assertIsNone(probe2.result(5).error)
        self.assertFalse(s3.running() or s3.done())
        # Once S2 finishes, G2 runs on both cards before S3.
        release_s2.set()
        for future in (s2, g2, s3):
            self.assertIsNone(future.result(5).error)
        self.assertEqual(events[0][0], "G1")
        self.assertCountEqual(events[0][1], POOL)
        self.assertEqual({events[1][0], events[2][0]}, {"S1", "S2"})
        self.assertCountEqual([events[1][1][0], events[2][1][0]], POOL)
        self.assertEqual(events[3][0], "G2")
        self.assertCountEqual(events[3][1], POOL)
        self.assertEqual(events[4][0], "S3")

    def test_pool_status(self):
        queue = self.queue()
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)
        self.assertEqual(
            queue.pool_status(POOL),
            dict(total_gpus=2, busy_gpus=0, idle_gpus=2, queued_experiments=0, queued_by_task={}),
        )
        running = queue.submit_async(experiment("I1", "A1", lambda d: (started.set(), release.wait(5)), ("0",)))
        self.assertTrue(started.wait(5))
        queued = queue.submit_async(experiment("T1", "G1", lambda d: d, count=2))
        self.assertEqual(
            queue.pool_status(("0", "1", "1")),
            dict(total_gpus=2, busy_gpus=1, idle_gpus=1, queued_experiments=1, queued_by_task={"T1": 1}),
        )
        release.set()
        self.assertIsNone(running.result(5).error)
        self.assertIsNone(queued.result(5).error)

    def test_proactive_prefetch_overlaps_next_wave_when_proposal_queue_empty(self):
        wave2_started = threading.Event()
        release_wave1 = threading.Event()
        waves = []

        def director(ctx):
            waves.append(ctx["wave"])
            if ctx["wave"] == 1:
                return plan("base", "one", "two")
            wave2_started.set()
            return plan("base", "three")

        def execute(node, gpu):
            if node in ("A1", "A2"):
                self.assertTrue(wave2_started.wait(5), "wave 2 should prefetch before wave 1 trials finish")
                release_wave1.set()

        result = self.run_coordinator(director, execute, width=2, limit=3, prefetch_waves=True)
        self.assertEqual(waves, [1, 2])
        self.assertEqual(result["rounds_run"], 3)
        self.assertEqual(result["rejects"], 3)
        self.assertTrue(release_wave1.is_set())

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
