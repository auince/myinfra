"""Task-local planning, exclusive hardware leases and YOLO replay without ML dependencies."""

import hashlib
import json
import os
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent_framework import env_snapshot
from agent_framework.drivers.api import load_target
from agent_framework.multi_task_scheduler import (
    HardwareLeaseQueue, MultiTaskScheduler, ScheduledExperiment, TaskSpec,
)
from agent_framework.node_naming import NodeIdAllocator, generation_label, is_canonical_node_id, parse_node_id
from agent_framework.pilots.grpo_loop import GrpoMeasurement, GrpoWorkloadSpec, loop as grpo
from agent_framework.pilots.kernel_loop import council, layers, recall
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import save, sha
from agent_framework.pilots.kernel_loop.planner import load
from agent_framework.pilots.proposal_api import parse_json_reply
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.transformers_loop import evaluator, loop as transformers
from agent_framework.pilots.vision_pilot import yolo_driver, yolo_loop
from agent_framework.pilots.vision_pilot.prompts import YOLO_DIRECTOR_PROMPT, YOLO_OPTIMIZER_PROMPT


TARGET = "ultralytics/utils/ops.py"
SOURCE = "def step(x):\n    return x * 1\n"


def plan(parent, *names):
    return json.dumps(dict(action="branch", parent_id=parent, reason="compare branches",
                           branches=[dict(focus=name, hypothesis=name, instructions=name) for name in names]))


def proposal(name, old, new):
    return dict(name=name, file_edits={TARGET: [dict(old=f"x * {old}", new=f"x * {new}")]})


def yolo_receipt(spec, path, latency):
    return dict(fps=spec.batch_size * 1000 / latency, p50_ms=latency, p95_ms=latency,
                sample_ms=[latency] * spec.repeats, device="cuda:0", dtype="fp16",
                peak_mem_mib=100, num_images=spec.num_images, unique_images_verified=spec.num_images,
                input_sha256="0" * 64,
                ultralytics_file=str((path or spec.source_root) / "ultralytics/__init__.py"),
                steady_batches_observed=spec.repeats, early_stopped_steady=False,
                detections=[[[[0, 0, 1, 1, 0.9, 0]]] * spec.batch_size] * spec.repeats)


class MultiTaskTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("agent_framework.pilots.worker_launch._gpu_inventory",
                                return_value=[(f"GPU-abc{i}", str(i)) for i in range(8)]))
        self.enterContext(patch("agent_framework.gpu_telemetry.GpuPowerMonitor._sample"))
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.enterContext(patch.object(env_snapshot, "_probe", return_value=None))

    def yolo_checkout(self):
        repo = self.root / "repo"
        (repo / TARGET).parent.mkdir(parents=True)
        (repo / "ultralytics/__init__.py").touch()
        (repo / TARGET).write_text(SOURCE)
        return repo

    def test_dynamic_layer_advance_low_headroom(self):
        site = Site(self.root / "sites/one", "GPU-one", "F1", "UBF1")
        observation, context = site.root / "F1", site.root / "scratch/UBF1"
        observation.mkdir(parents=True)
        context.mkdir(parents=True)
        save(context / "run-context.json", dict(attempt_id=site.first, target="fixture",
             framework_commit="base", workload_sha256="a" * 64))
        save(observation / "profile.json", dict(kernels=[], pct={}))
        digest = sha(observation / "profile.json")
        save(observation / "observation.json", dict(baseline=site.first, profile_sha256=digest,
             inputs={"F1/profile.json": digest}))
        index = {"vllm/v1/worker/demo.py": "a" * 64, "vllm/v1/sample/demo.py": "b" * 64}
        work = self.root / "C1"
        advance = dict(action="advance", evidence=["low_headroom"], reason="little scheduling cost",
                       count=0, parents=[], instructions="")
        stop = dict(advance, action="stop", evidence=["time_budget"], reason="too little time")

        def reply(config, prompt, trace):
            answer = json.dumps(advance if trace.name == "director1" else stop)
            save(trace / "proposal.json", dict(text=answer))
            return answer

        baseline = dict(status="READY", tps=100)
        with (redirect_stdout(StringIO()), patch.object(council, "inspect_baseline", return_value=baseline),
              patch.object(recall, "inspect_baseline", return_value=baseline),
              patch.object(council, "catalog", return_value=index),
              patch.object(council, "complete", reply)):
            self.assertEqual(council.run(work, [site], self.root / "config", [], 1, 1,
                                         duration_s=30, _clock=lambda: 0), "director")
            state, patches = recall.read_council(work, [site], index)
        opening = load(work / "director1/snapshot.json")["stage"]
        self.assertEqual((opening["key"], opening["measured"]), ("logic", []))
        self.assertEqual((state["current_layer"], state["used"], patches), ("semantics", 0, {}))
        transition = dict(run="C1", layer="logic", action="advance", basis="low_headroom")
        self.assertEqual(state["transitions"][0], transition)
        self.assertEqual(load(work / "director2/memory.json")["transitions"], [transition])
        for stage, action in ((dict(opening, eligible_files=[]), advance), (dict(opening, next=""), advance),
                              (opening, dict(advance, action="stop")),
                              (opening, dict(advance, evidence=["low_headroom", "unknown"]))):
            with self.assertRaises(ValueError):
                layers.gate(stage, action, allow_early_stop=True)

    def test_dynamic_stage1_threshold_and_no_round1_stop(self):
        stop = dict(action="stop", reason="A1 measured", evidence_ids=["A1"])
        options = dict(screen_min_speedup=1.005, escalate_to_stage2=True)
        repo = self.yolo_checkout()

        def check(api, history, verdict):
            retry = json.loads(api.call_args_list[1].args[1].splitlines()[-1])
            self.assertIn("cannot stop before evaluating at least one real candidate", retry["retry_feedback"])
            self.assertEqual(retry["history"], [])
            row, = history
            self.assertEqual((row["round"], row["node_id"], row["status"], row["promoted"]),
                             (1, "A1", "PASS", True))
            self.assertEqual(row["stage1_screen"]["status"], "PASS")
            self.assertAlmostEqual(row["stage1_screen"]["speedup"], 1.012)
            self.assertAlmostEqual(row["stage2_realistic"]["speedup"], 1.05)
            for record in (row, load(verdict)):
                self.assertEqual(record["screen_threshold_used"], 1.005)
                self.assertTrue(record["escalated_reason"])

        target = "trl/kernels/logprob_entropy.py"
        (repo / target).parent.mkdir(parents=True)
        (repo / target).write_text("tile = 1\n")
        edit = dict(name="tile", target_file=target, edits=[dict(old="1", new="2")], **options)
        work = self.root / "grpo"
        spec = GrpoWorkloadSpec("", "", str(repo), sys.executable, mode="grpo-trainer", min_speedup=1.02)
        trials = [GrpoMeasurement(rate, 10, 0, 1, [1] * n, n, device="cuda", dtype="torch.bfloat16")
                  for n, candidate in ((4, 101.2), (8, 105)) for rate in (100, candidate, 100)]
        with patch.object(transport, "complete", side_effect=map(json.dumps, (stop, edit, stop))) as api:
            summary = grpo.run_grpo_loop(spec, work, grpo.astra_proposer(self.root, repo),
                                         run_trial_fn=MagicMock(side_effect=trials),
                                         config=grpo.GrpoLoopConfig(max_rounds=2, screen_min_speedup=1.02))
        self.assertEqual(summary.termination, "director")
        check(api, summary.history, work / "round_01/verdict.json")

        def decode(spec, directory, path, **kwargs):
            rate = 105 if spec.min_new_tokens == 512 else 101.2
            return evaluator.TransformersMeasurement(
                rate if path else 100, [[1] * spec.max_new_tokens] * spec.num_prompts,
                5, 2, 800, "torch.float16", "a" * 64, str((path or repo) / "transformers/__init__.py"),
                peak_by_device_mib={"cuda:0": 800}, placement={"": "cuda:0"},
                from_driver=True, device="cuda:0",
            )

        work = self.root / "transformers"
        target = "transformers/cache_utils.py"
        (repo / "transformers").mkdir()
        (repo / "transformers/__init__.py").touch()
        (repo / target).write_text(SOURCE)
        spec = evaluator.TransformersWorkloadSpec("", "", str(repo), min_free_mem_mib=0)
        edit = dict(name="cache", file_edits={target: [dict(old="x * 1", new="x")]})
        halt = dict(stop, parent_id="base", branches=[])
        replies = (halt, json.loads(plan("base", "cache")), edit, halt)
        with (patch.object(transport, "complete", side_effect=map(json.dumps, replies)) as api,
              patch.object(transformers, "run_transformers_subprocess", decode)):
            result = transformers.run_transformers_loop(spec, work, self.root, targets=(target,), max_rounds=2)
        self.assertEqual(result["termination"], "director")
        check(api, result["history"], work / "round_0001/verdict.json")

        # A forced screen may waive only the speed shortfall. Confirmation keeps the full threshold.
        for case, rate, bar, expected, confirmed in (
            ("floor", 99, 2.0, "PASS", True),
            ("slow", 98, 0.5, "REJECT", False),
            ("drift", 120, 1.02, "INVALID", False),
            ("wrong_ids", 120, 1.02, "REJECT", False),
            ("weak_confirmation", 101.2, 1.02, "REJECT", True),
            ("disabled", 101.2, 0.99, "REJECT", False),
        ):
            def trial(stage, directory, path, **kwargs):
                receipt = decode(stage, directory, path)
                if stage.min_new_tokens == 512:
                    if path and case == "weak_confirmation":
                        receipt.tokens_per_s = 101.2
                elif path:
                    receipt.tokens_per_s = rate
                    if case == "wrong_ids":
                        receipt.token_ids[0][0] = 2
                elif directory.name == "b2" and case == "drift":
                    receipt.tokens_per_s = 116
                return receipt

            candidate = dict(edit, screen_min_speedup=bar, escalate_to_stage2=True)
            workload = replace(spec, confirm_max_new_tokens=0) if case == "disabled" else spec
            with (self.subTest(case=case), patch.object(transformers, "run_transformers_subprocess", trial),
                  patch.object(transport, "complete", side_effect=[plan("base", "cache"), json.dumps(candidate)])):
                result = transformers.run_transformers_loop(
                    workload, self.root / case, self.root, targets=(target,), max_rounds=1)
                row, = result["history"]
                self.assertEqual(row["screen_threshold_used"], 0.99 if case == "slow" else 1.02)
                self.assertEqual(row["stage2_realistic"] is not None, confirmed)
                self.assertEqual((row["status"], row["promoted"]), (expected, expected == "PASS"))

        def detect(spec, directory, path, **kwargs):
            speedup = 1.05 if spec.batch_size == 4 else 1.012
            return yolo_receipt(spec, path, 10 / speedup if path else 10)

        work = self.root / "yolo"
        spec = yolo_loop.YoloWorkloadSpec(str(repo), "fake.pt", screen_min_speedup=1.02)
        halt = dict(stop, parent_id="base", branches=[])
        branch = dict(json.loads(plan("base", "layout")), **options)
        replies = (halt, branch, proposal("layout", 1, 2), halt)
        with (patch.object(transport, "complete", side_effect=map(json.dumps, replies)) as api,
              patch.object(yolo_loop, "run_yolo_subprocess", detect)):
            result = yolo_loop.run_yolo_loop(spec, work, self.root, targets=(TARGET,), max_rounds=2)
        self.assertEqual(result["termination"], "director")
        check(api, result["history"], work / "A1/verdict.json")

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
                if body["wave"] == 1:
                    planning.wait()
                if body["task_id"] == "yolo":
                    return plan("base", "vision")
                return plan(body["best_node_id"], "train", "train2")
            self.assertTrue(prompt.startswith(YOLO_OPTIMIZER_PROMPT))
            if body["task_id"] == "yolo":
                return json.dumps(proposal("vision", 1, 2))
            self.assertEqual(body["task_id"], "grpo")
            self.assertTrue(all(row["task_id"] == "grpo" for row in body["history"]))
            old = 2 if body["parent_id"] == "A1" else 1
            return json.dumps(dict(name="train", target_file=target,
                                   edits=[dict(old=str(old), new=str(body["round"] + 1))]))

        def grpo_trial(path):
            hardware.append("grpo")
            return GrpoMeasurement(120 if path else 100, 10, 0, 1, [1] * 4, 4)

        def yolo_trial(spec, work, path, **kwargs):
            hardware.append("yolo")
            return yolo_receipt(spec, path, 5 if path else 10)

        def idle(devices):
            cooldowns.append(devices)
            return True

        weights = self.root / "fixture.pt"
        weights.touch()
        self.enterContext(patch.object(transport, "validate_provider_config"))
        tasks = [
            TaskSpec("grpo", "grpo", dict(trl_repo=str(trl), config_dir=self.root, devices=["0"],
                     run_trial_fn=grpo_trial, mode="synthetic", max_rounds=3, branches_per_wave=2,
                     chain_best=True)),
            TaskSpec("yolo", "yolo", dict(ultralytics_repo=str(repo), weights=str(weights),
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
        # Independent siblings can both qualify for confirmation against their selected parent.
        self.assertEqual(len(done), 7)
        self.assertEqual(hardware, [e["task_id"] for e in done for _ in range(3)])
        switches = 0
        for first, second in zip(done, done[1:]):
            self.assertLessEqual(first["finished_at"], second["started_at"])
            switches += first["task_id"] != second["task_id"]
        self.assertGreater(switches, 0)
        # Occupancy probes run for every trial; task switches add their cooldown probe.
        self.assertEqual(cooldowns, [("0",)] * (len(done) + switches))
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

        external_busy = {"value": False}
        blocked = HardwareLeaseQueue(self.root / "busy", cooldown_timeout_s=0,
                                     gpu_idle_checker=lambda devices: external_busy["value"])
        self.addCleanup(blocked.shutdown)
        refused = blocked.submit(ScheduledExperiment("a", "A1", (), "trial", lambda: 1, ("0",)))
        self.assertIsInstance(refused.error, TimeoutError)
        self.assertIsNone(refused.result)
        external_busy["value"] = True
        retried = blocked.submit(ScheduledExperiment("b", "A2", (), "trial", lambda: 2, ("0",)))
        self.assertEqual(retried.result, 2)

    def test_same_task_dispatch_waits_for_external_gpu_occupancy(self):
        idle = {"value": True}
        second_started = threading.Event()

        def checker(devices):
            return idle["value"]

        queue = HardwareLeaseQueue(self.root / "occupancy", gpu_idle_checker=checker,
                                   lease_timeout_s=2)
        self.addCleanup(queue.shutdown)
        first = queue.submit_async(ScheduledExperiment(
            "same", "base", (), "trial", lambda: 1, ("0",)))
        self.assertEqual(first.result(2).result, 1)

        idle["value"] = False
        second = queue.submit_async(ScheduledExperiment(
            "same", "A1", (), "trial", lambda: second_started.set() or 2, ("0",)))
        time.sleep(0.15)
        self.assertFalse(second_started.is_set())
        events = [json.loads(row) for row in
                  (self.root / "occupancy/scheduler_journal.jsonl").read_text().splitlines()]
        self.assertEqual(sum(event["event"] == "gpu_busy_external" for event in events), 1)

        idle["value"] = True
        self.assertEqual(second.result(2).result, 2)
        self.assertTrue(second_started.is_set())

    def test_allowed_response_models_and_fenced_multiread_reply(self):
        model, alias = "deepseek-v4.1-flash", "deepseek-v4.1-flash-1017-nvfp4"
        config = self.root / "config.toml"
        settings = (f'model="{model}"\nmodel_provider="fixture"\n[model_providers.fixture]\n'
                    'base_url="https://fixture.invalid"\nwire_api="responses"')
        config.write_text(f'allowed_response_models=[" {alias} ", "{alias}", "{model}"]\n' + settings)
        (self.root / "api.key").write_text(os.urandom(16).hex())
        (self.root / "allowed_endpoint.sha256").write_text(
            hashlib.sha256(b"https://fixture.invalid/responses").hexdigest())
        for path in (config, self.root / "api.key", self.root / "allowed_endpoint.sha256"):
            path.chmod(0o600)

        def complete(label, response_model):
            work = self.root / label
            work.mkdir()
            response = dict(id="fixture", model=response_model, status="completed", output=[
                dict(type="message", role="assistant", content=[dict(type="output_text", text="{}")]),
            ])
            with patch.object(transport, "build_opener") as opener:
                stream = opener.return_value.open.return_value.__enter__.return_value
                stream.headers.get_content_type.return_value = "application/json"
                stream.read.return_value = json.dumps(response).encode()
                self.assertEqual(transport.complete(self.root, "propose", work), "{}")
                self.assertEqual(json.loads(opener.return_value.open.call_args.args[0].data)["model"], model)
            return load(work / "proposal.json")

        self.assertEqual(load_target(None, config).allowed_response_models, (model, alias))
        receipt = complete("alias", alias)
        self.assertEqual((receipt["model"], receipt["response_model"]), (model, alias))
        with self.assertRaisesRegex(transport.TransportError, "^model_mismatch$"):
            complete("unlisted", "other")
        config.write_text(settings)
        self.assertEqual(load_target(None, config).allowed_response_models, ())
        self.assertEqual(complete("exact", model)["response_model"], model)
        self.assertEqual(complete("unpinned", alias)["response_model"], alias)
        config.write_text("strict_model_match=true\n" + settings)
        with self.assertRaisesRegex(transport.TransportError, "^model_mismatch$"):
            complete("strict", alias)
        for invalid in ('"alias"', '[]', '[""]', '["alias", "  "]', '["alias", 1]'):
            config.write_text(f"allowed_response_models={invalid}\n" + settings)
            with self.assertRaisesRegex(ValueError, "^Invalid allowed_response_models$"):
                load_target(None, config)

        edit = proposal("layout", 1, 2)
        bare = json.dumps(edit)
        fenced = f"```json\n{bare}\n```"
        self.assertEqual(parse_json_reply(bare), edit)
        self.assertEqual(parse_json_reply(fenced), edit)
        with self.assertRaises(ValueError):
            parse_json_reply(f"{fenced}\n{fenced}")

        repo = self.yolo_checkout()
        (repo / TARGET).write_text(SOURCE + "#" * 45_000)  # Trigger outline mode in both pilots.
        windows = [dict(file=TARGET, start_line=i, end_line=i) for i in (1, 2)]
        batch = json.dumps(dict(action="read", requests=windows))
        joined = "\n".join(json.dumps(dict(action="read", **w)) for w in windows)
        for propose in (yolo_loop._optimize, transformers._propose):
            context = dict(node_id="A1", round=1)
            replies = [f"```json\n{batch}\n```", f"```\n{joined}\n```", fenced]
            with patch.object(transport, "complete", side_effect=replies):
                self.assertEqual(propose(self.root, self.root, repo, (TARGET,), context, None, 0), edit)
            self.assertEqual([w["lines"] for w in context["windows"]],
                             ["1: def step(x):", "2:     return x * 1"] * 2)

    def test_yolo_multiread_transport_retry_and_manifest_compat(self):
        self.enterContext(patch("time.sleep", side_effect=AssertionError("unexpected sleep")))
        repo, work = self.yolo_checkout(), self.root / "detect"
        fault = transport.TransportError("provider_failed_upstream_timeout")
        windows = [dict(file=TARGET, start_line=i, end_line=i) for i in (1, 2)]
        first, second = [json.dumps(dict(action="read", **w)) for w in windows]
        batch = json.dumps(dict(action="read", requests=windows))
        joined = f" \n{first}\t{second}\n {batch}  "
        edit = json.dumps(proposal("layout", 1, 2))
        for invalid in (f"{joined} {first}", f"{first} {edit}", f"{edit} {edit}",
                        '{"action":"read","requests":[]}'):
            with self.assertRaises(ValueError):
                yolo_loop._parse_reply(invalid, allow_reads=True)

        def detect(spec, directory, path, **kwargs):
            return yolo_receipt(spec, path, 5 if path else 10)

        # Exhaust one plan and one branch, then recover mid-read without losing windows.
        replies = [fault, fault, fault,                         # first plan
                   fault, plan("base", "offline", "layout"),    # second plan
                   fault, fault, fault,                         # A1
                   first, batch, fault, joined, edit,           # A2
                   plan("base", "chain"), json.dumps(proposal("chain", 2, 3))]
        with (patch.object(transport, "complete", side_effect=replies) as api,
              patch.object(yolo_loop, "run_yolo_subprocess", detect), redirect_stdout(StringIO()) as output):
            yolo_loop.main(["--run", str(work), "--config", str(self.root), "--ultralytics-repo", str(repo),
                            "--weights", "fake.pt", "--targets", TARGET, "--max-rounds", "4", "--chain-best"])
        result = json.loads(output.getvalue())
        self.assertEqual((result["termination"], result["invalids"], result["passes"], result["rejects"]),
                         ("max_rounds", 2, 1, 1))
        # The second valid patch ties A2. A chained search requires an incremental gain.
        last = result["history"][-1]
        self.assertEqual((last["speedup_vs_parent"], last["reasons"]), (1.0, ["no_gain_over_parent"]))
        self.assertIsNone(last["stage2_realistic"])
        self.assertEqual(result["best_node_id"], "A2")
        self.assertEqual([row["reasons"] for row in result["history"][:2]], [["provider_failed"]] * 2)
        self.assertEqual(result["history"][-1]["parent_id"], "A2")
        self.assertTrue(load(work / "env_snapshot.json")["workload"]["chain_best"])
        self.assertEqual(len({call.args[2] for call in api.call_args_list}), len(replies))
        context = json.loads(api.call_args_list[-3].args[1].splitlines()[-1])
        self.assertEqual([w["lines"] for w in context["windows"]],
                         ["1: def step(x):"] + ["1: def step(x):", "2:     return x * 1"] * 3)

        spec = yolo_loop.YoloWorkloadSpec(str(repo), "fake.pt")
        with patch.object(transport, "complete", side_effect=fault) as api:
            result = yolo_loop.run_yolo_loop(spec, self.root / "offline", self.root, targets=(TARGET,),
                                              api_retries=0, max_rounds=6)
        self.assertEqual((result["termination"], result["invalids"], api.call_count),
                         ("provider_failed", 3, 3))
        with patch.object(transport, "complete", side_effect=transport.TransportError("model_mismatch")) as api:
            yolo_loop.run_yolo_loop(spec, self.root / "mismatch", self.root, targets=(TARGET,), max_rounds=1)
        api.assert_called_once()

        target = "transformers/cache_utils.py"
        (repo / "transformers").mkdir()
        (repo / "transformers/__init__.py").touch()
        (repo / target).write_text(SOURCE)
        spec = evaluator.TransformersWorkloadSpec("", "", str(repo), min_free_mem_mib=0,
                                                  confirm_max_new_tokens=0)

        def decode(spec, directory, path, **kwargs):
            return evaluator.TransformersMeasurement(
                120 if path else 100, [[1] * spec.max_new_tokens] * spec.num_prompts,
                5, 2, 800, "torch.float16", "a" * 64, str((path or repo) / "transformers/__init__.py"),
                peak_by_device_mib={"cuda:0": 800}, placement={"": "cuda:0"},
                from_driver=True, device="cuda:0",
            )

        # A successful proposal resets the failure streak even if it needed a retry.
        replies = [fault] * 3 + [plan("base", "cache"), edit.replace(TARGET, target)] + [fault] * 6
        with (patch.object(transport, "complete", side_effect=replies) as api,
              patch.object(transformers, "run_transformers_subprocess", decode)):
            result = transformers.run_transformers_loop(
                spec, self.root / "decode", self.root, targets=(target,), api_retries=1, max_rounds=6)
        self.assertEqual((result["termination"], api.call_count), ("provider_failed", 11))
        self.assertEqual([r["status"] for r in result["history"]], ["INVALID", "SCREEN_ONLY"] + ["INVALID"] * 3)
        self.assertEqual(load(self.root / "decode/round_0005/verdict.json")["reasons"], ["provider_failed"])

        def train(spec, **kwargs):
            self.assertNotIn("batch_size", kwargs)
            return spec.per_device_batch_size

        (repo / "trl/kernels").mkdir(parents=True)
        (repo / "trl/kernels/logprob_entropy.py").touch()
        tasks = [TaskSpec(name, "grpo", dict(trl_repo=str(repo), propose_fn=self.fail, **options))
                 for name, options in (
                     ("flat", dict(batch_size=8)), ("nested", dict(spec=dict(batch_size=4))),
                     ("explicit", dict(batch_size=8, spec=dict(per_device_batch_size=16))),
                     ("override", dict(spec=dict(batch_size=8), per_device_batch_size=32)),
                 )]
        with patch("agent_framework.pilots.grpo_loop.run_grpo_loop", train):
            results = MultiTaskScheduler(self.root / "session", tasks).run()
        self.assertEqual(results, dict(flat=8, nested=4, explicit=16, override=32))
        self.assertEqual(tasks[1].kwargs["spec"], dict(batch_size=4))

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
            confirm = cwd.parent.name == "stage2_realistic"
            self.assertEqual(args.early_stop_steady, confirm and cwd.name == "b1")
            launches.append((node, confirm, cwd.name))
            self.assertEqual((args.batch_size, args.repeats, args.min_steady_batches, timeout),
                             (4, 60 if cwd.name == "b1" else 6, 6, 900) if confirm else (1, 15, 6, 420))
            ms = 10 if not candidate or node == "B1" and confirm else 7
            ticks = iter(t for i in range(args.repeats) for t in (i, i + ms / 1000))
            torch, ultralytics, result = MagicMock(), MagicMock(), MagicMock()
            torch.cuda.is_available.return_value = True
            ultralytics.YOLO.return_value.predictor.device = "cuda:0"
            torch.cuda.max_memory_allocated.return_value = 2**20
            ultralytics.__file__ = str(source / "ultralytics/__init__.py")
            result.orig_shape = (100, 100)
            # Within numeric tolerance, yet the IoU of a narrow box falls below 0.98.
            x = 10.5 if node == "A2" and candidate else 10
            result.boxes.data.detach().cpu().tolist.return_value = [[x, 0, 20, 20, 0.9, 1]]
            predict = ultralytics.YOLO.return_value.predict
            predict.return_value = [result] * args.batch_size
            images = [SimpleNamespace(shape=(100, 100, 3), tobytes=lambda i=i: bytes([i]))
                      for i in range(args.num_images)]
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
        self.assertEqual(winner["gpu_telemetry"], winner["stage2_realistic"]["gpu_telemetry"])
        self.assertIn("samples", winner["gpu_telemetry"])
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
