"""Regression tests for shared planning, provenance and actual dispatch."""
import json
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework import multi_task_scheduler as scheduler
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.pilots import unified_loop as loop
from agent_framework.pilots.grpo_loop import loop as grpo
from agent_framework.pilots.stage_gate import PrematureStop, validate_stop_evidence
from agent_framework.pilots.transformers_loop import evaluator, loop as transformers
from agent_framework.task_registry import GenericWorkloadSpec


def plan(*labels, action="branch", parent="base"):
    return dict(action=action, parent_id=parent, reason="test", layer="L4",
                branches=[dict(focus=x, hypothesis=x, instructions=x) for x in labels])


def edit(file, old="x * 1", new="x"):
    return dict(name="identity", file_edits={file: [dict(old=old, new=new)]})


def trial(path):
    return grpo.GrpoMeasurement(110 if path else 100, 10, 0, 1, [1] * 4, 4)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.repo = self.root / "sources"
        for mod in (scheduler, grpo, transformers):
            self.enterContext(patch.object(mod, "record_run_snapshot", return_value={}))
        self.enterContext(patch.object(GpuPowerMonitor, "_sample", return_value=None))
        for package in ("trl", "transformers", "sample"):
            folder = self.repo / package
            folder.mkdir(parents=True)
            (folder / "__init__.py").touch()
            for leaf in ("a", "b", "c"):
                (folder / (leaf + ".py")).write_text("def step(x):\n    return x * 1\n")
        self.spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="synthetic", devices=("0",))
        self.generic = GenericWorkloadSpec(self.repo, "sample", devices=("0",))
        self.tf = evaluator.TransformersWorkloadSpec("", "", str(self.repo), min_free_mem_mib=0)

    def test_stop_requires_receipt_not_heuristic(self):
        for layer in ("L1", "L4", None):
            for reason in ("A1 exhausted", "没有更多收益", "stop"):
                stop = dict(action="stop", reason=reason, stop_kind="screened", evidence_ids=["A1"])
                row = dict(node_id="A1", layer=layer, gpu_attempted=True, stage1_screen=None)
                with self.assertRaises(PrematureStop):
                    validate_stop_evidence(stop, [row])
                row["stage1_screen"] = dict(status="REJECT")
                validate_stop_evidence(stop, [row])
                self.assertEqual(stop["evidence_ids"], ["A1"])

    def test_invalid_confirmation_cannot_reuse_passing_screen(self):
        failed = dict(node_id="A1", stage1_screen=dict(status="PASS"),
                      stage2_realistic=dict(status="INVALID"))
        single = dict(node_id="A2", stage1_screen=dict(status="PASS"), stage2_realistic=None)
        with self.assertRaises(PrematureStop):
            validate_stop_evidence({}, [failed])
        with self.assertRaises(PrematureStop):
            validate_stop_evidence({"evidence_ids": ["A1"]}, [single, failed])
        with self.assertRaises(PrematureStop):
            validate_stop_evidence({"evidence_ids": ["A2"]}, [single, failed])
        blocked = {"stop_kind": "blocked", "evidence_ids": ["A1"]}
        validate_stop_evidence(blocked, [failed])
        self.assertEqual(blocked["evidence_ids"], ["A1"])

    def test_explicit_files_bound_both_reads_and_edits(self):
        replies = []

        def complete(config, prompt, *args, **kwargs):
            ctx = json.loads(prompt.splitlines()[-1])
            replies.append(ctx)
            return json.dumps(edit("trl/b.py"))

        with patch.object(grpo, "complete_with_retry", complete):
            result = grpo.run_grpo_loop(
                self.spec, self.root / "scope", grpo.astra_proposer(self.root, self.repo),
                run_trial_fn=trial,
                config=grpo.GrpoLoopConfig(max_rounds=1, target_files=("trl/a.py",), director_retries=0))
        self.assertEqual(len(replies), 1)
        ctx = replies[0]
        self.assertEqual(list(ctx["sources"]), ["trl/a.py"])
        self.assertEqual(ctx["package_files"], ["trl/a.py"])
        self.assertNotIn("allowed_new_file_prefix", ctx)
        self.assertEqual(ctx["workload"]["gradient_accumulation_steps"], self.spec.gradient_accumulation_steps)
        self.assertEqual(result.invalids, 1)
        self.assertIn("outside available targets", result.history[0]["diagnostic"])

    def test_reads_and_skip_in_all_serial_loops(self):
        for package, mod in (("trl", grpo), ("transformers", transformers)):
            target = f"{package}/a.py"
            read = dict(action="read", requests=[dict(file=target, start_line=1, end_line=2)])
            skip = dict(action="skip", reason="no method")
            with self.subTest(package=package), patch.object(
                    loop.transport, "complete", side_effect=map(json.dumps, (plan("a"), read, skip))) as api:
                work = self.root / package
                if mod is grpo:
                    result = grpo.run_grpo_loop(self.spec, work, config_dir=self.root, run_trial_fn=trial,
                                               config=grpo.GrpoLoopConfig(max_rounds=1))
                    rows = result.history
                else:
                    rows = transformers.run_transformers_loop(
                        self.tf, work, self.root, targets=(target,), max_rounds=1)["history"]
                self.assertEqual(api.call_count, 3)
                self.assertEqual(rows[0]["reasons"], ["optimizer_abstained"])
                self.assertIsNone(rows[0]["stage1_screen"])

    def test_serial_multi_parent_lineage_matches_executed_files(self):
        traces, measured = [], []
        files = ("trl/a.py", "trl/b.py", "trl/c.py")
        merge = plan("combine", "single")
        merge.pop("parent_id")
        merge["parent_ids"] = ["A1", "A2"]
        merge["branches"][1]["parent_id"] = "A2"
        plans = iter((plan("first", "second"), merge))

        def consult(context, *args):
            traces.append(context)
            return next(plans)

        def evaluate(path):
            if path is not None:
                measured.append([name for name in files if "* 1" not in (path / name).read_text()])
            return grpo.GrpoMeasurement(100 + (10 * len(measured) if path else 0), 10, 0, 1, [1] * 4, 4)

        work = self.root / "multi"
        with patch.object(grpo.WavePlanner, "_consult", side_effect=consult):
            result = grpo.run_grpo_loop(
                self.spec, work, lambda i, *_: edit(files[min(i-1, 2)]), config_dir=self.root,
                run_trial_fn=evaluate, branches_per_wave=2, config=grpo.GrpoLoopConfig(max_rounds=4))
        expected = [["A1", "A2"], ["A2"]]
        self.assertEqual([r["parent_ids"] for r in result.history[2:]], expected)
        ledger = json.loads((work / "lineage.json").read_text())["nodes"]
        self.assertEqual([ledger[r["node_id"]]["parent_ids"] for r in result.history[2:]], expected)
        self.assertEqual(measured[4:], [list(files), list(files), list(files[1:]), list(files[1:])])
        self.assertEqual(traces[1]["layer_state"]["layers_evaluated"]["L4"], 2)
        self.assertEqual(traces[1]["layer_state"]["layers_passed"]["L4"], 2)
        self.assertEqual(traces[1]["convergence_state"]["waves_since_promotion"], 0)

    def test_scheduler_keeps_serial_lease_inside_pool(self):
        session = self.root / "session"
        spec = dict(task_id="train", pilot="grpo", mode="synthetic", trl_repo=str(self.repo),
                    devices=["0"], propose_fn=lambda *_: edit("trl/a.py"), run_trial_fn=trial, max_rounds=1)
        task = scheduler.MultiTaskScheduler(session, [spec], device_pool=["1"], gpu_idle_checker=lambda _: True)
        result = task.run()["train"]
        journal = [json.loads(s) for s in (session / "scheduler_journal.jsonl").read_text().splitlines()]
        self.assertEqual([r["devices"] for r in journal if r["event"] == "dispatched"], [["1"], ["1"]])
        self.assertEqual(result.history[0]["leased_devices"], ["1"])

    def test_observer_cannot_hold_hardware(self):
        queue = scheduler.HardwareLeaseQueue(self.root / "lease", gpu_idle_checker=lambda _: True)
        self.addCleanup(queue.shutdown)
        started, release, measured, other = [threading.Event() for _ in range(4)]
        judge = grpo.evaluate_grpo_bcb

        def consult(context, *args):
            if "check_index" in context:
                started.set()
                self.assertTrue(release.wait(10))
                return dict(action="continue", reason="done")
            return plan("one")

        def finish(*args):
            result = judge(*args)
            self.assertTrue(started.wait(5))
            measured.set()
            return result

        with (patch.object(grpo.WavePlanner, "_consult", side_effect=consult),
              patch.object(grpo, "evaluate_grpo_bcb", finish),
              ThreadPoolExecutor(1) as worker):
            first = worker.submit(grpo.run_grpo_loop, self.spec, self.root / "run",
                                  lambda *_: edit("trl/a.py"), config_dir=self.root, run_trial_fn=trial,
                                  config=grpo.GrpoLoopConfig(max_rounds=2), live_observe=True, live_observe_delay_s=0,
                                  max_live_consults_per_wave=1, branches_per_wave=1, scheduler_queue=queue)
            try:
                self.assertTrue(measured.wait(5))
                second = scheduler.ScheduledExperiment("other", "A1", (), "screen", other.set, ("0",))
                self.assertIsNone(queue.submit_async(second).result(5).error)
                self.assertTrue(other.is_set())
            finally:
                release.set()
            self.assertEqual(first.result(5).rounds_run, 2)

    def test_switch_timeout_is_not_an_evaluation(self):
        work = self.root / "cooldown"
        queue = scheduler.HardwareLeaseQueue(work, gpu_idle_checker=lambda _: False, cooldown_timeout_s=0)
        self.addCleanup(queue.shutdown)
        queue.submit(scheduler.ScheduledExperiment("prior", "A1", (), "screen", lambda: None, ("0",)))

        def complete(config, prompt, *args, **kwargs):
            body = json.loads(prompt.splitlines()[-1])
            if "node_id" in body:
                return json.dumps(edit("sample/a.py"))
            if body["wave"] == 1:
                return json.dumps(plan("first"))
            stop = plan(action="stop")
            if "attempt" in body:
                stop.update(stop_kind="blocked", evidence_ids=["A1"])
            return json.dumps(stop)

        with patch.object(loop, "complete_with_retry", complete):
            result = loop.run_unified_loop(
                self.generic, work / "sample", self.root, targets=("sample/a.py",), task_id="sample",
                branches_per_wave=1, max_rounds=4, scheduler_queue=queue, snapshot_fn=lambda *a, **kw: {})
        self.assertEqual(result["gpu_attempted_nodes"], 0)
        self.assertEqual(result["termination"], "blocked")
        self.assertEqual(result["history"][0]["reasons"], ["TimeoutError"])
        self.assertIsNone(result["history"][0]["stage1_screen"])

    def test_rolling_stop_reconsidered_after_late_promotion(self):
        started, stopping = threading.Event(), threading.Event()
        decisions = []

        def complete(config, prompt, *args, **kwargs):
            body = json.loads(prompt.splitlines()[-1])
            if "node_id" in body:
                return json.dumps(edit("sample/a.py"))
            decisions.append((body["best_node_id"], [r["node_id"] for r in body["history"]]))
            if body["wave"] == 1:
                return json.dumps(plan("fast", "slow"))
            stopping.set()
            measured = body["history"][-1]
            return json.dumps(dict(plan(action="stop"), evidence_ids=[measured["node_id"]],
                                   stop_kind="converged" if measured.get("stage2_realistic") else "screened"))

        def measure(adapter, settings, root, overlay, node, label, *args, **kwargs):
            if node["node_id"] == "A1":
                self.assertTrue(started.wait(5))
                return dict(status="REJECT", device="cuda:0", speedup=.9, correctness_ok=True, reasons=["slow"])
            started.set()
            self.assertTrue(stopping.wait(5))
            return dict(status="PASS", device="cuda:0", speedup=1.2, correctness_ok=True, reasons=[])

        with patch.object(loop, "complete_with_retry", complete):
            result = loop.run_unified_loop(
                self.generic, self.root / "rolling", self.root, targets=("sample/a.py",), task_id="sample",
                branches_per_wave=2, max_rounds=6, device_pool=("0", "1"), live_observe=True,
                max_live_consults_per_wave=0, measure_fn=measure, snapshot_fn=lambda *a, **kw: {})
        self.assertEqual(decisions, [("base", []), ("base", ["A1"]), ("A2", ["A1", "A2"])])
        self.assertEqual(result["termination"], "director")
        self.assertEqual(result["stop_evidence"], ["A2"])
        self.assertEqual(result["rounds_run"], 2)
        self.assertEqual(result["gpu_attempted_nodes"], 2)

    def test_chain_best_requires_a_gain_over_the_confirmed_parent(self):
        def complete(config, prompt, *args, **kwargs):
            body = json.loads(prompt.splitlines()[-1])
            if "node_id" in body:
                file = "a" if body["parent_ids"] == ["base"] else "b"
                return json.dumps(edit(f"sample/{file}.py"))
            return json.dumps(plan("child", parent=body["best_node_id"]))

        gains = iter([1.20, 1.20, 1.24, 1.21, 1.30, 1.26])

        def measure(*args, **kwargs):
            return dict(status="PASS", speedup=next(gains), device="cuda:0", correctness_ok=True, reasons=[])

        with patch.object(loop, "complete_with_retry", complete):
            result = loop.run_unified_loop(
                self.generic, self.root / "chain", self.root, targets=("sample/a.py", "sample/b.py"),
                branches_per_wave=1, max_rounds=3, chain_best=True, measure_fn=measure,
                snapshot_fn=lambda *a, **kw: {})
        parent, marginal, winner = result["history"]
        self.assertEqual((parent["promoted"], marginal["promoted"], winner["promoted"]), (True, False, True))
        self.assertEqual(marginal["stage2_realistic"]["status"], "PASS")
        self.assertEqual(marginal["reasons"], ["no_gain_over_parent"])
        self.assertEqual(marginal["speedup_vs_parent"], 1.0083)
        self.assertEqual(winner["parent_ids"], ["A1"])
        self.assertEqual(winner["speedup_vs_parent"], 1.05)

    def test_live_chain_best_uses_same_parent_as_director(self):
        promoted, refill = threading.Event(), threading.Event()
        write_snapshot = loop.write_env_snapshot
        observed = {}

        def write(path, data):
            write_snapshot(path, data)
            if path.name == "monitor.json" and data.get("best_node_id") == "A1":
                promoted.set()

        def complete(config, prompt, *args, **kwargs):
            body = json.loads(prompt.splitlines()[-1])
            if "node_id" in body:
                if body["branch"]["focus"] == "refill":
                    observed.update(body)
                    refill.set()
                    return json.dumps(dict(action="skip", reason="done"))
                return json.dumps(edit("sample/a.py"))
            if body["mode"] == "live_observe":
                self.assertEqual(body["eligible_parents"], ["A1"])
                return json.dumps(plan("refill", action="dispatch", parent=body["best_node_id"]))
            return json.dumps(plan("fast", "slow"))

        def measure(adapter, settings, root, overlay, node, label, *args, live_tracker, **kwargs):
            name = node["node_id"]
            if name == "A1":
                return dict(status="PASS", device="cuda:0", speedup=1.1, correctness_ok=True, reasons=[])
            self.assertTrue(promoted.wait(5))
            live_tracker.register_trial_start(name, task_id="sample", label=label, parent_ids=node["parent_ids"],
                                              devices=settings.devices, root=root, overlay=overlay)
            try:
                self.assertTrue(refill.wait(5))
            finally:
                live_tracker.register_trial_end(name, status="REJECT")
            return dict(status="REJECT", device="cuda:0", speedup=.9, correctness_ok=True, reasons=["slow"])

        work = self.root / "live"
        with (patch.object(loop, "complete_with_retry", complete), patch.object(loop, "write_env_snapshot", write)):
            result = loop.run_unified_loop(
                self.generic, work, self.root, targets=("sample/a.py",), task_id="sample",
                branches_per_wave=2, max_rounds=3, live_observe=True, chain_best=True,
                live_observe_delay_s=0, max_live_consults_per_wave=1,
                measure_fn=measure, snapshot_fn=lambda *a, **kw: {})
        ledger = json.loads((work / "lineage.json").read_text())["nodes"]
        self.assertEqual(result["midflight_dispatches"], 1)
        self.assertEqual(observed["parent_ids"], ["A1"])
        self.assertIn("return x\n", observed["sources"]["sample/a.py"])
        self.assertEqual(ledger[observed["node_id"]]["parent_ids"], ["A1"])
