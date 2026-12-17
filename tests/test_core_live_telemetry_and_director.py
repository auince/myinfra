import json
import os
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent_framework import studio_data
from agent_framework.gpu_telemetry import GpuPowerMonitor, classify_bottleneck
from agent_framework.live_telemetry import LiveInspector, LiveRunTracker
from agent_framework.pilots import stage_gate, unified_loop
from agent_framework.pilots.grpo_loop import bench_driver, loop as grpo
from agent_framework.pilots.proposal_api import parse_json_reply
from agent_framework.task_registry import GenericWorkloadSpec


SAMPLE = "0,90,200,42,91,1000,61,2000,900,1800,6000,P0"
BRANCH = dict(focus="ops", hypothesis="less traffic", instructions="remove identity")
SOURCE = dict(tool="query_source_window", file="custom/ops.py")


def events(work):
    return [row["event"] for row in studio_data.journal(work / "director_events.jsonl")]


class LiveTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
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
        for gpu, mem, regime in [(15, 10, "host_or_launch_bound"), (99, 20, "latency_or_small_batch_bound"),
                                 (50, 40, "latency_or_small_batch_bound")]:
            result = classify_bottleneck(dict(summary, gpu_util_mean_pct=gpu, mem_util_mean_pct=mem))
            self.assertEqual(result["regime"], regime)
        self.assertEqual(classify_bottleneck({})["regime"], "insufficient_samples")
        for gpu, wall, expected in [(95, .22, "comm_or_launch_spin_bound"),
                                    (95, .65, "compute_or_power_bound"),
                                    (50, .85, "compute_or_power_bound")]:
            diagnosis = classify_bottleneck(dict(gpu_util_mean_pct=gpu, mem_util_mean_pct=9,
                                                  power_wall_ratio=wall))
            self.assertEqual(diagnosis["regime"], expected)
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

    def test_rank_logs_and_probes(self):
        tracker = LiveRunTracker(self.work)
        arm = self.work / "A1" / "c"
        arm.mkdir(parents=True)
        tracker.register_trial_start("A1", task_id="t", label="screen", parent_ids=["base"],
                                     devices=["0"], root=arm.parent, overlay=None)
        tracker.update_arm("A1", "c", arm_dir=arm)
        inspector = LiveInspector(self.repo, "custom", live_tracker=tracker)
        (arm / "driver_rank0.log").write_text("Traceback (most recent call last):\nValueError: crash\nstep 2ms")
        (arm / "driver_rank1.log").write_text("step 3ms\n" * 20)
        (arm / "driver_rank2.log").symlink_to(arm / "driver_rank0.log")
        env = dict(WORLD_SIZE="2", API_SECRET="hidden", PATH="bin", LD_LIBRARY_PATH="libs")
        with patch.dict(os.environ, env, clear=True), patch("subprocess.check_output", return_value="") as probe:
            tail = inspector.query_process_and_log("A1", 2)["log_tail"]
            self.assertCountEqual(tail, ["[driver_rank0.log] step 2ms", "[driver_rank1.log] step 3ms"])
            profile = inspector.query_memory_compute_profile("A1")
            self.assertEqual(profile["runtime_config"], {})
            (arm / "launch.json").write_text(json.dumps({"runtime_config": {"WORLD_SIZE": "3", "SECRET": "x"}}))
            self.assertEqual({t["value"] for t in profile["timings"]}, {2, 3})
            self.assertEqual([c.kwargs["timeout"] for c in probe.call_args_list], [1.5, 1.5, 2.5])
            self.assertEqual(probe.call_args.args[0][1], "dmon")
            self.assertEqual(probe.call_args.kwargs["env"], dict(PATH="bin", LD_LIBRARY_PATH="libs"))
            self.assertEqual(inspector.query_memory_compute_profile("A1")["runtime_config"], {"WORLD_SIZE": "3"})
            (arm / "driver.log").write_text("step 4ms")
            (arm / "stderr.log").write_text("step 5ms")
            profile = inspector.query_memory_compute_profile("A1")
            self.assertEqual({t["value"] for t in profile["timings"]}, {2, 3, 4, 5})
        exc = subprocess.CalledProcessError(1, "driver")
        self.assertIn("ValueError: crash", unified_loop._traceback_excerpt(arm.parent, exc))

    def test_symbols_and_annotations(self):
        (self.repo / SOURCE["file"]).write_text(
            "a: X | Y | Z\nclass Trainer:\n    async def _generate_single_turn(self, x: X | Y | Z) -> A | B | C:\n"
            "        return x * 2 + 1\n    def other(self): pass\n")
        inspector = LiveInspector(self.repo, "custom", target_files=[SOURCE["file"]])
        for symbol in ("_generate_single_turn", "Trainer._generate_single_turn"):
            query = dict(SOURCE, symbol=symbol)
            stage_gate.validate_inspect_action(dict(action="inspect", reason="test", queries=[query]))
            result = inspector.execute_queries([query])[0]["result"]
            self.assertEqual(result["matched_symbol"], symbol)
            self.assertEqual((result["start_line"], result["end_line"]), (3, 4))
            self.assertNotIn("other", result["text"])
        self.assertEqual([h["line"] for h in inspector._hotspots({})], [4])
        with self.assertRaisesRegex(ValueError, "unknown symbol"):
            inspector.query_source_window(SOURCE["file"], symbol="Unknown.other")
        for symbol in ("", "a..b", "f()", "x"*129, None):
            with self.assertRaises(ValueError):
                stage_gate.validate_inspect_action(dict(action="inspect", reason="test",
                                                        queries=[dict(SOURCE, symbol=symbol)]))

    def test_inspect_batch(self):
        first = json.dumps(dict(action="inspect", queries=[SOURCE], reason="one"))
        second = json.dumps(dict(action="inspect", queries=[SOURCE], reason="two"))
        branch = json.dumps(dict(action="branch", branches=[BRANCH]))
        self.assertEqual(parse_json_reply(first + second + first, allow_inspects=True),
                         dict(action="inspect", queries=[SOURCE]*3, reason="one；two"))
        for reply in (branch*2, first+branch, branch+first, first*5, first+'{"action":"inspect"}'):
            with self.assertRaises(ValueError):
                parse_json_reply(reply, allow_inspects=True)
        with self.assertRaises(ValueError):
            parse_json_reply(first*2)

    def test_generation_profile(self):
        class Trainer:
            def __init__(self, **kwargs):
                self.model = SimpleNamespace(config=SimpleNamespace(use_cache=False))
                self.accelerator = MagicMock(device="cuda")
                self.state = SimpleNamespace(global_step=3, log_history=[dict(loss=1, num_tokens=3)]*3)

            def is_world_process_zero(self):
                return True

            def train(self):
                for _ in range(3):
                    self.training_step()

            def training_step(self):
                self._generate_and_score_completions()

            def _generate_and_score_completions(self):
                getattr(self, "_generate", self.turns)()

            def _generate(self):
                self.turns()

            def turns(self):
                self._generate_single_turn()
                self._generate_single_turn()

            def _generate_single_turn(self):
                pass

        args = MagicMock(train_file="data", dtype="auto", early_stop_steady=False,
                         max_steps=3, batch_size=1, gradient_accumulation_steps=1)
        torch = MagicMock()
        torch.cuda.max_memory_allocated.return_value = 0
        trl = SimpleNamespace(GRPOTrainer=Trainer, GRPOConfig=SimpleNamespace, __file__="trl.py")
        with (patch.dict(sys.modules, torch=torch, trl=trl, datasets=MagicMock()),
              patch.dict(os.environ, WORLD_SIZE="2", ACCELERATE_USE_FSDP="true"),
              patch.object(bench_driver, "load_training_columns", return_value={}),
              patch.object(bench_driver, "resolve_reward"),
              patch.object(bench_driver, "time", perf_counter=MagicMock(side_effect=range(100)))):
            for expected in (5, 2):
                profile = bench_driver._train_grpo(args, "out")["profile"]
                self.assertEqual(profile["steady_generate_s"], expected)
                self.assertEqual(profile["steady_post_rollout_s"], profile["steady_rollout_s"] - expected)
                settings = profile["distributed_config"]
                self.assertEqual(settings["world_size"], 2)
                self.assertTrue(settings["fsdp_enabled"])
                self.assertIs(settings["use_cache"], False)
                json.dumps(profile, allow_nan=False)
                if expected == 5:
                    del Trainer._generate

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
                if "attempt" not in ctx:
                    return '{"action":"bad","reason":"retry"}'
                self.assertEqual(ctx["attempt"], 2)
                self.assertIn("invalid live decision", ctx["retry_feedback"])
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
                    time.sleep(.04)  # Keep both trials active past the next check.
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
                live_observe=True, live_observe_delay_s=.05, live_observe_interval_s=.005)
        self.assertEqual(devices, {"A1": ("0",), "A2": ("1",)})
        self.assertEqual(result["rounds_run"], 2)
        self.assertEqual(traces, ["director_0001", "director_0001_turn_01",
                                  "director_0001_live_01_turn_01", "director_0001_live_01_turn_02",
                                  "director_0001_live_01_turn_02_attempt_2"])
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
                time.sleep(.03)
            return grpo.GrpoMeasurement(100, 10, 0, 1, [1]*4, 4)

        def propose(idx, history, files):
            return grpo.GrpoProposal("tile", files[0], [dict(old="1", new="2")])

        with (patch.object(unified_loop, "complete_with_retry", complete),
              patch.object(LiveRunTracker, "record_event", event),
              patch.object(grpo, "record_run_snapshot", return_value={}), patch.object(GpuPowerMonitor, "_sample")):
            result = grpo.run_grpo_loop(
                spec, self.work, propose, config_dir=self.root, run_trial_fn=trial,
                config=grpo.GrpoLoopConfig(max_rounds=2), live_observe=True, live_observe_delay_s=.01,
                max_live_consults_per_wave=2, live_observe_interval_s=.005, branches_per_wave=1)
        self.assertEqual([r["wave"] for r in result.history], [1, 1])
        self.assertEqual(events(self.work).count("director_live_check"), 1)
        dispatch, = [r for r in studio_data.journal(self.work / "director_events.jsonl")
                     if r["event"] == "director_midflight_dispatch"]
        self.assertEqual((dispatch["branch_focus"], dispatch["dispatch_index"]), ("ops", 1))
        self.assertIn("layer", dispatch)
        self.assertFalse(any(thread.name == "grpo-live" for thread in threading.enumerate()))

    def test_failed_candidate_keeps_samples(self):
        target = self.repo / grpo.GRPO_TARGET_FILES[0]
        target.parent.mkdir(parents=True)
        target.write_text("tile = 1\n")
        spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="synthetic")

        def propose(idx, history, files):
            return grpo.GrpoProposal("tile", files[0], [dict(old="1", new="2")])

        def trial(path):
            if path is not None:
                raise subprocess.CalledProcessError(1, "driver")
            return grpo.GrpoMeasurement(100, 10, 0, 1, [1]*4, 4)

        with (patch.object(grpo, "record_run_snapshot", return_value={}),
              patch.object(GpuPowerMonitor, "_sample"),
              patch.object(GpuPowerMonitor, "summary", return_value=dict(samples=3))):
            result = grpo.run_grpo_loop(spec, self.work, propose, run_trial_fn=trial,
                                        config=grpo.GrpoLoopConfig(max_rounds=1))
        self.assertEqual(result.history[0]["status"], "INVALID")
        self.assertEqual(result.history[0]["gpu_telemetry"]["samples"], 3)

    def test_grpo(self):
        target = self.repo / grpo.GRPO_TARGET_FILES[0]
        target.parent.mkdir(parents=True)
        target.write_text("tile = 1\n")
        spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="grpo-trainer")

        def propose(idx, history, files):
            return grpo.GrpoProposal("tile", files[0], [dict(old="1", new="2")])

        def run(spec, arm, path):
            return grpo.GrpoMeasurement(100, 10, 0, 1, [1]*4, 4, device="cuda:0", dtype="torch.bfloat16")

        with (patch.object(grpo, "_run_driver", run), patch.object(grpo, "validate_baseline"),
              patch.object(grpo, "record_run_snapshot", return_value={}), patch.object(GpuPowerMonitor, "_sample")):
            grpo.run_grpo_loop(spec, self.work, propose, config=grpo.GrpoLoopConfig(max_rounds=1))
        rows = studio_data.journal(self.work / "director_events.jsonl")
        self.assertEqual([r["arm"] for r in rows if r["event"] == "arm_started"],
                         ["baseline_profile", "b1", "c", "b2"])
        self.assertEqual(events(self.work).count("trial_completed"), 2)


if __name__ == "__main__":
    unittest.main()
