import json
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework import studio_data
from agent_framework.gpu_telemetry import GpuPowerMonitor, classify_bottleneck
from agent_framework.live_telemetry import LiveInspector, LiveRunTracker
from agent_framework.pilots import stage_gate, unified_loop
from agent_framework.pilots.grpo_loop import loop as grpo
from agent_framework.task_registry import GenericWorkloadSpec


SAMPLE = "0,90,200,42,91,1000,61,2000,900,1800,6000,P0"
BRANCH = dict(focus="ops", hypothesis="less traffic", instructions="remove identity")
SOURCE = dict(tool="query_source_window", file="custom/ops.py")


def events(work):
    return [row["event"] for row in studio_data.journal(work / "director_events.jsonl")]


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.work = self.root / "work"
        self.repo = self.root / "repo"
        (self.repo / "custom").mkdir(parents=True)
        (self.repo / "custom/__init__.py").touch()
        (self.repo / SOURCE["file"]).write_text("def step(x):\n    return x * 1\n")

    def test_gpu(self):
        monitor = GpuPowerMonitor(["0"])
        with patch("subprocess.check_output", return_value=SAMPLE):
            monitor._sample()
        snap = monitor.live_snapshot()
        self.assertEqual(snap["latest"]["power_ratio"], .45)
        summary = snap["summary"]
        self.assertEqual(summary["vram_utilization_pct"], 50)
        self.assertEqual(summary["sm_clock_mhz_mean"], 900)
        self.assertEqual(summary["pstate_latest"], "P0")
        self.assertEqual(summary["bottleneck_hint"], "memory_bandwidth_bound")
        for gpu, mem, regime in [(15, 10, "host_or_launch_bound"), (99, 20, "compute_or_power_bound"),
                                 (50, 40, "latency_or_small_batch_bound")]:
            result = classify_bottleneck(dict(summary, gpu_util_mean_pct=gpu, mem_util_mean_pct=mem))
            self.assertEqual(result["regime"], regime)
        self.assertEqual(classify_bottleneck({})["regime"], "insufficient_samples")
        legacy = SAMPLE.rsplit(",", 5)[0]
        with patch("subprocess.check_output", side_effect=[subprocess.CalledProcessError(1, "smi"), legacy]) as smi:
            monitor._sample()
            self.assertNotIn("pstate", smi.call_args.args[0][3])
        self.assertEqual(monitor.summary()["samples"], 2)

    def test_poll(self):
        calls = []
        ready = threading.Event()

        def notify(snapshot):
            calls.append((time.monotonic(), snapshot["summary"]["samples"]))
            if len(calls) == 2:
                ready.set()
            raise RuntimeError("unavailable consumer")

        with patch("subprocess.check_output", return_value=SAMPLE):
            with GpuPowerMonitor(["0"], .002, on_sample=notify, notify_interval_s=.05) as monitor:
                deadline = time.monotonic() + 2
                while not ready.wait(.005):
                    self.assertLess(time.monotonic(), deadline)
                    self.assertLess(len(monitor.live_snapshot(2)["timeline_tail"]), 3)
                    self.assertTrue(monitor._thread.is_alive())
        self.assertGreaterEqual(calls[1][0]-calls[0][0], .045)
        self.assertGreater(calls[1][1], 2)

    def test_inspection_and_studio(self):
        tracker = LiveRunTracker(self.work)
        root = self.work / "A1"
        arm = root / "c"
        overlay = root / "overlay"
        (overlay / "custom").mkdir(parents=True)
        (overlay / SOURCE["file"]).write_text("DataLoader(x)\ntorch.cat(x).contiguous()\n")
        arm.mkdir()
        (arm / "driver.log").write_text("old\nstep 2ms\x00 /private/data")
        (arm / "metrics.json").write_text('{"step_ms":2}')
        tracker.register_trial_start("A1", task_id="t", label="screen", parent_ids=["base"],
                                     devices=["0"], root=root, overlay=overlay)
        monitor = GpuPowerMonitor(["0"])
        with patch("subprocess.check_output", return_value=SAMPLE):
            monitor._sample()
        tracker.update_arm("A1", "c", arm_dir=arm, monitor=monitor)
        inspector = LiveInspector(self.repo, "custom", target_files=[SOURCE["file"]], live_tracker=tracker)
        self.assertTrue(tracker.wait_for_active(0))
        self.assertEqual(studio_data.read(root / "live_state.json")["arm"], "c")
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            log = inspector.query_process_and_log("A1", 1)
            self.assertEqual(log["log_tail"], ["step 2ms [path]"])
            profile = inspector.query_memory_compute_profile("A1")
        self.assertEqual({h["kind"] for h in profile["hotspots"]}, {"DataLoader", "cat", "contiguous"})
        self.assertEqual(profile["roofline"]["sm_clock_ratio"], .5)
        self.assertIn("step_ms", str(profile["metrics"]))
        self.assertIn("cat", inspector.query_source_window(SOURCE["file"], node_id="A1")["text"])
        (self.repo / "custom/link.py").symlink_to(arm / "driver.log")
        bad = inspector.execute_queries([dict(SOURCE, file=f) for f in (
            "../bad.py", "custom/judge.py", "custom/link.py")])
        self.assertTrue(all("error" in row for row in bad))
        tracker.register_trial_end("A1", status="PASS", speedup=1.2)
        self.assertEqual(inspector.query_live_telemetry("A1")["latest"]["gpu_util"], 42)
        self.assertEqual(events(self.work), ["trial_started", "arm_started", "trial_completed"])
        trace = self.work / "api-traces/director_0001_live_01_turn_01"
        trace.mkdir(parents=True)
        reply = dict(action="inspect", queries=[SOURCE], reason="check")
        (trace / "proposal.json").write_text(json.dumps(dict(text=json.dumps(reply))))
        self.assertEqual(next(studio_data.traces(self.work, []))["details"]["queries"], [SOURCE])
        route = studio_data.detail("t", self.work, None, [])["route_state"]
        self.assertFalse(route["live_runs"]["active"])
        self.assertEqual(route["director_events"][-1]["event"], "trial_completed")

    def test_validation(self):
        for query in [dict(SOURCE, start_line=True), dict(tool="unknown"), dict(tool="query_live_telemetry")]:
            with self.assertRaises(ValueError):
                stage_gate.validate_inspect_action(dict(action="inspect", reason="test", queries=[query]))
        with self.assertRaises(ValueError):
            stage_gate.validate_live_observe_decision(
                dict(action="dispatch", parent_id="base", branches=[dict(BRANCH, edits=[])], reason="x"), ["base"])

    def test_midflight(self):
        before = set(threading.enumerate())
        release_a1, started_a2 = threading.Event(), threading.Event()
        traces = []
        devices = {}

        def complete(config, prompt, path, *args, **kwargs):
            if prompt.startswith(unified_loop.UNIFIED_OPTIMIZER_PROMPT):
                return json.dumps(dict(name="simplify", file_edits={SOURCE["file"]: [dict(old=" * 1", new="")]}))
            traces.append(path.name)
            ctx = json.loads(prompt.splitlines()[-1])
            live = ctx["mode"] == "live_observe"
            if live:
                self.assertIn("trial_started", events(self.work))
                self.assertEqual(ctx["inflight_runs"][0]["telemetry"]["latest"]["mem_util"], 91)
            if not ctx["inspect_results"]:
                queries = [SOURCE]
                if live:
                    queries.append(dict(tool="query_memory_compute_profile", node_id="A1"))
                return json.dumps(dict(action="inspect", queries=queries, reason="check"))
            self.assertEqual(ctx["inspect_turns_remaining"], 2)
            if live:
                self.assertEqual(ctx["inspect_results"][1]["result"]["roofline"]["regime"], "memory_bandwidth_bound")
            return json.dumps(dict(action="dispatch" if live else "branch", reason="traffic",
                                   parent_id="base", branches=[BRANCH]))

        def measure(adapter, settings, root, overlay, node, label, *args, live_tracker, **kwargs):
            name = node["node_id"]
            devices[name] = settings.devices
            live_tracker.register_trial_start(name, task_id="t", label=label, parent_ids=["base"],
                                              devices=settings.devices, root=root, overlay=overlay)
            try:
                callback = live_tracker.update_arm(name, "c", arm_dir=root / "c")
                callback(dict(summary=dict(gpu_util_mean_pct=42, mem_util_mean_pct=91, power_wall_ratio=.45),
                              latest=dict(gpu_util=42, mem_util=91)))
                if name == "A1":
                    self.assertTrue(release_a1.wait(4))
                    self.assertTrue(started_a2.is_set())
                else:
                    self.assertFalse(release_a1.is_set())
                    started_a2.set()
                    release_a1.set()
                return dict(status="REJECT", reasons=["slow"], speedup=.8, device="cuda:0")
            finally:
                live_tracker.register_trial_end(name, status="REJECT")

        with (patch.object(unified_loop, "complete_with_retry", complete),
              patch("agent_framework.live_telemetry._probe", return_value="")):
            result = unified_loop.run_unified_loop(
                GenericWorkloadSpec(self.repo, "custom", devices=("0",)), self.work, self.root,
                targets=(SOURCE["file"],), measure_fn=measure, snapshot_fn=lambda *a, **k: {},
                max_rounds=2, branches_per_wave=1, device_pool=("0", "1"),
                live_observe=True, live_observe_delay_s=.05)
        self.assertEqual(devices, {"A1": ("0",), "A2": ("1",)})
        self.assertEqual(result["rounds_run"], 2)
        self.assertEqual(traces, ["director_0001", "director_0001_turn_01",
                                  "director_0001_live_01_turn_01", "director_0001_live_01_turn_02"])
        for key in ("live_consults", "midflight_dispatches"):
            self.assertEqual(studio_data.read(self.work / "monitor.json")[key], 1)
        self.assertIn("director_midflight_dispatch", events(self.work))
        self.assertFalse(set(threading.enumerate()) - before)

    def test_grpo_dispatch(self):
        target = self.repo / grpo.GRPO_TARGET_FILES[0]
        target.parent.mkdir(parents=True)
        target.write_text("tile = 1\n")
        spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="synthetic")
        dispatched = threading.Event()
        original = LiveRunTracker.record_event

        def event(tracker, kind, **fields):
            original(tracker, kind, **fields)
            if kind == "director_midflight_dispatch":
                dispatched.set()

        def complete(config, prompt, *args):
            ctx = json.loads(prompt.splitlines()[-1])
            action = "dispatch" if ctx["mode"] == "live_observe" else "branch"
            return json.dumps(dict(action=action, parent_id="base", reason=action, branches=[BRANCH]))

        def trial(path):
            if path:
                self.assertTrue(dispatched.wait(2))
            return grpo.GrpoMeasurement(100, 10, 0, 1, [1]*4, 4)

        def propose(idx, history, files):
            return grpo.GrpoProposal("tile", files[0], [dict(old="1", new="2")])

        with (patch.object(unified_loop, "complete_with_retry", complete),
              patch.object(LiveRunTracker, "record_event", event),
              patch.object(grpo, "record_run_snapshot", return_value={}), patch.object(GpuPowerMonitor, "_sample")):
            result = grpo.run_grpo_loop(
                spec, self.work, propose, config_dir=self.root, run_trial_fn=trial,
                config=grpo.GrpoLoopConfig(max_rounds=2), live_observe=True, live_observe_delay_s=.01,
                max_live_consults_per_wave=1, branches_per_wave=1)
        self.assertEqual([r["wave"] for r in result.history], [1, 1])
        self.assertEqual(events(self.work).count("director_midflight_dispatch"), 1)
        self.assertFalse(any(thread.name == "grpo-live" for thread in threading.enumerate()))

    def test_grpo(self):
        target = self.repo / grpo.GRPO_TARGET_FILES[0]
        target.parent.mkdir(parents=True)
        target.write_text("tile = 1\n")
        spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="grpo-trainer")

        def propose(idx, history, files):
            return grpo.GrpoProposal("tile", files[0], [dict(old="1", new="2")])

        def run(spec, arm, path):
            return grpo.GrpoMeasurement(100, 10, 0, 1, [1]*4, 4)

        with (patch.object(grpo, "_run_driver", run), patch.object(grpo, "validate_baseline"),
              patch.object(grpo, "record_run_snapshot", return_value={}), patch.object(GpuPowerMonitor, "_sample")):
            grpo.run_grpo_loop(spec, self.work, propose, config=grpo.GrpoLoopConfig(max_rounds=1))
        rows = studio_data.journal(self.work / "director_events.jsonl")
        self.assertEqual([r["arm"] for r in rows if r["event"] == "arm_started"],
                         ["baseline_profile", "b1", "c", "b2"])
        self.assertEqual(events(self.work).count("trial_completed"), 2)


if __name__ == "__main__":
    unittest.main()
