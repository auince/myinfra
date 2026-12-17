"""End-to-end offline Director protocol, task admission and isolation."""

import json
import os
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework import director_chat as chat, multi_task_scheduler as scheduler, task_registry, task_skills
from agent_framework.pilots import unified_loop
from agent_framework.pilots.grpo_loop import evaluator as training, loop as grpo
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.stage_gate import validate_director_plan
from agent_framework.pilots.transformers_loop import evaluator as inference, loop as transformers
from agent_framework.pilots.unified_prompts import UNIFIED_DIRECTOR_PROMPT, UNIFIED_OPTIMIZER_PROMPT
from agent_framework.pilots.vision_pilot import yolo_loop as yolo
from agent_framework.schemas.contracts import ContractError, _validate_workload_section, validate_workload_spec

POWER = "gpu-power-utilization-diagnosis"
SOURCE = "def step(x):\n    return x * 1\n"


def plan():
    return dict(action="branch", parent_id="base", reason="measure",
                director_skills=[POWER], optimizer_skills=["action-ladder", "unknown"],
                branches=[dict(focus="ops", hypothesis=f"option {i}", instructions="test",
                               skill_ids=[name]) for i, name in enumerate(
                                   ("llm-inference", "rl-grpo-training", "vision-detection-yolo"))])


def judge(spec, trial, overlay):
    assert [trial(None), trial(overlay), trial(None)] == [100, 110, 100]
    return dict(status="PASS", reasons=[], speedup=1.1, correctness_ok=True)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.repo = self.root / "repo"
        self.enterContext(patch("agent_framework.gpu_telemetry.GpuPowerMonitor._sample"))
        for module in (unified_loop, yolo, transformers, grpo, scheduler):
            self.enterContext(patch.object(module, "record_run_snapshot", return_value={}))
        self.enterContext(patch.object(transport, "validate_provider_config"))

    def source(self, target):
        (self.repo / target).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / target.split("/")[0] / "__init__.py").touch()
        (self.repo / target).write_text(SOURCE)

    def test_catalog_and_bounds(self):
        catalog = {s["name"]: s for s in task_skills.list_skill_catalog()}
        self.assertIn("director", catalog[POWER]["roles"])
        self.assertIn("gpu", catalog[POWER]["tags"])
        self.assertEqual(catalog["rl-grpo-training"]["category"], "task")
        self.assertEqual(catalog["action-ladder"]["category"], "generic")
        self.assertFalse(any(k.startswith("l40-") for k in catalog))
        bodies, unknown = task_skills.load_skills([POWER, POWER, "action-ladder", "../private"], max_chars=47)
        self.assertEqual(bodies, {})
        self.assertEqual(unknown, [POWER, "action-ladder", "../private"])
        self.assertFalse(task_skills.load_skills([POWER])[0][POWER].startswith("---"))
        self.assertEqual(len(task_skills.load_skills(list(catalog), max_skills=2)[0]), 2)
        (self.root / "tasks").symlink_to(task_skills.SKILLS_ROOT / "tasks")
        (self.root / "action-ladder").symlink_to(task_skills.SKILLS_ROOT / "action-ladder")
        with patch.object(task_skills, "SKILLS_ROOT", self.root):
            self.assertEqual(task_skills.list_skill_catalog(), [])
            self.assertEqual(task_skills.load_skills([POWER]), ({}, [POWER]))

    def test_invalid_selections_do_not_consume_guidance(self):
        work = self.root / "queued"
        traces = work / "traces"
        traces.mkdir(parents=True)
        chat.append_message(work, "user", "keep this")
        for key in ("director_skills", "optimizer_skills", "skills"):
            bad = plan()
            (bad["branches"][0] if key == "skills" else bad)[key] = [False]
            with self.assertRaises(ValueError):
                validate_director_plan(bad, ["base"])
        planner = unified_loop.WavePlanner(self.root, traces, None, 0)
        with patch.object(transport, "complete", return_value=json.dumps(bad)), self.assertRaises(ValueError):
            planner.plan(task_id="task", history=[], hardware=[], workload={}, best_id="base",
                         parents=["base"], slots=3)
        self.assertEqual(len(chat.pending_guidance(work)), 1)

    def test_director_and_all_three_siblings_on_every_route(self):
        for pilot, target in (("transformers", "transformers/cache_utils.py"),
                              ("grpo", "trl/kernels/logprob_entropy.py"),
                              ("yolo", "ultralytics/ops.py"), ("generic", "custom/ops.py")):
            with self.subTest(pilot=pilot):
                self.source(target)
                work = self.root / pilot
                chat.append_message(work, "user", "every sibling")
                calls, directors = [], []

                def complete(config, prompt, trace):
                    body = json.loads(prompt.splitlines()[-1])
                    if prompt.startswith(UNIFIED_DIRECTOR_PROMPT):
                        directors.append(body)
                        if len(directors) == 1:
                            self.assertTrue(chat.pending_guidance(work))
                            self.assertIn("every sibling", prompt)
                            self.assertIn("hardware", body)
                            self.assertIn("workload", body)
                            self.assertIn(POWER, [s["name"] for s in body["available_skills"]])
                            self.assertEqual(body["loaded_director_skills"], {})
                            return json.dumps(dict(action="load_skills", director_skills=[POWER]))
                        if len(directors) == 2:
                            self.assertIn(POWER, body["loaded_director_skills"])
                            return json.dumps(plan())
                        self.assertIn(POWER, body["loaded_director_skills"])
                        self.assertEqual(len(body["history"]), 3)
                        return json.dumps(dict(action="stop", parent_id="base", branches=[],
                                               reason="A1 measured at 1.1x", evidence_ids=["A1"]))
                    self.assertTrue(prompt.startswith(UNIFIED_OPTIMIZER_PROMPT))
                    self.assertIn("every sibling", body["user_guidance"][0]["text"])
                    self.assertFalse(chat.pending_guidance(work))
                    self.assertIn("unknown", body["unknown_skills"])
                    names = plan()["branches"][len(calls)]["skill_ids"] + ["action-ladder"]
                    self.assertEqual(body["assigned_skills"], task_skills.load_skills(names)[0])
                    calls.append(body["node_id"])
                    return json.dumps(dict(name="identity", diagnosis="copy", rationale="test",
                                           file_edits={target: [dict(old="x * 1", new="x")]}))

                def decode(spec, directory, overlay, **kwargs):
                    return inference.TransformersMeasurement(
                        110 if overlay else 100, [[1] * spec.max_new_tokens] * spec.num_prompts,
                        1, 2, 10, "torch.float16", "0" * 64, str((overlay or self.repo) / "transformers/__init__.py"),
                        peak_by_device_mib={"cuda:0": 10}, placement={"": "cuda:0"},
                        from_driver=True, device="cuda:0")

                def trial(path):
                    return training.GrpoMeasurement(110 if path else 100, 10, 10, 1, [1] * 4, 4,
                                                    device="cuda:0", dtype="torch.bfloat16", grad_norm=1)

                options = dict(targets=(target,), branches_per_wave=3, max_rounds=4)
                measured = dict(status="PASS", reasons=[], speedup=1.1, correctness_ok=True,
                                device="cuda:0", unique_images_verified=8)
                with (patch.object(transport, "complete", complete),
                      patch.object(transformers, "run_transformers_subprocess", decode),
                      patch.object(yolo, "_measure", return_value=measured)):
                    if pilot == "transformers":
                        spec = inference.TransformersWorkloadSpec("", "", str(self.repo), min_free_mem_mib=0)
                        transformers.run_transformers_loop(spec, work, self.root, **options)
                    elif pilot == "grpo":
                        spec = training.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="grpo-trainer")
                        config = grpo.GrpoLoopConfig(max_rounds=4, confirm_steps=4, director_retries=0,
                                                     max_stagnant_rounds=5)
                        grpo.run_grpo_loop(spec, work, config_dir=self.root, config=config, run_trial_fn=trial,
                                           branches_per_wave=3)
                    elif pilot == "yolo":
                        spec = yolo.YoloWorkloadSpec(str(self.repo), "weights")
                        yolo.run_yolo_loop(spec, work, self.root, **options)
                    else:
                        spec = task_registry.GenericWorkloadSpec(
                            self.repo, "custom", lambda spec, arm, overlay: 110 if overlay else 100, judge)
                        unified_loop.run_unified_loop(spec, work, self.root, **options)
                self.assertEqual(calls, ["A1", "A2", "A3"])
                self.assertEqual(len(directors), 3)
                ledger = json.loads((work / "lineage.json").read_bytes())["nodes"]
                journal = (work / "journal.jsonl").read_text()
                self.assertNotIn("every sibling", journal)
                rows = list(map(json.loads, journal.splitlines()))
                self.assertTrue(rows[0]["promoted"], rows[0].get("reasons"))
                for row in rows:
                    meta = ledger[row["node_id"]]["metadata"]
                    self.assertEqual(row["selected_skills"], meta["selected_skills"])
                    self.assertIn(POWER, row["selected_skills"]["director_skills"])
                    self.assertIn("action-ladder", row["selected_skills"]["optimizer_skills"])

    def test_shared_proposer_starts_from_pristine_sources(self):
        target = "trl/kernels/logprob_entropy.py"
        self.source(target)
        spec = training.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="synthetic")
        requests = []

        def complete(config, prompt, trace):
            body = json.loads(prompt.splitlines()[-1])
            old = body["sources"][target].split()[-1]
            requests.append((body["node_id"], body["attempt"], old))
            return json.dumps(dict(name="increment", target_file=target, edits=[dict(old=old, new=str(int(old)+1))]))

        def trial(path):
            return training.GrpoMeasurement(120 if path else 100, 10, 0, 1, [1] * 4, 4)

        with patch.object(transport, "complete", complete):
            proposer = grpo.astra_proposer(self.root, self.repo, trace_dir=self.root / "traces")
            for run, rounds in (("one", 2), ("two", 1)):
                result = grpo.run_grpo_loop(spec, self.root / run, proposer, run_trial_fn=trial,
                                             config=grpo.GrpoLoopConfig(max_rounds=rounds, chain_best=True))
                self.assertFalse(result.invalids)
        self.assertEqual(requests, [("A1", 1, "1"), ("B1", 1, "2"), ("A1", 1, "1")])
        self.assertEqual((self.repo / target).read_text(), SOURCE)

    def test_registry_and_manifest_dispatch(self):
        class Audio(task_registry.TaskAdapter):
            name = "asr"
            default_targets = ("custom/ops.py",)

        self.source(Audio.default_targets[0])
        with patch.dict(task_registry._ADAPTERS):
            task_registry.register_adapter("asr", Audio)
            with self.assertRaises(ValueError):
                task_registry.register_adapter("asr", Audio)
            task_registry.register_adapter("asr", Audio, overwrite=True)
            self.assertIsInstance(task_registry.get_adapter("asr"), Audio)
            self.assertTrue({"generic", "yolo", "grpo", "transformers", "asr"} <= set(task_registry.list_adapters()))
            self.assertEqual(scheduler.TaskSpec("a", "asr").pilot, "asr")
            config = dict(task_id="audio", adapter="asr", workload_ref="audio@r1", config_dir=self.root,
                          source_root=self.repo, package_name="custom", max_rounds=1,
                          run_arm_fn=lambda spec, arm, overlay: 110 if overlay else 100, judge_bcb_fn=judge)
            proposal = dict(name="identity", file_edits={"custom/ops.py": [dict(old="x * 1", new="x")]})
            with patch.object(transport, "complete", side_effect=map(json.dumps, (plan(), plan(), proposal))) as api:
                result = scheduler.MultiTaskScheduler(self.root / "scheduled", [config]).run()
            self.assertEqual(result["audio"]["passes"], 1)
            ctx = json.loads(api.call_args_list[0].args[1].splitlines()[-1])
            self.assertEqual(ctx["workload"]["workload_ref"], "audio@r1")

    def test_parallel_topology(self):
        doc = dict(workload_id="test", revision="r1", kind="inference", engine_refs={"lm": "engine@r1"},
                   model_ref="local", replay_ref="inputs", precision_policy="fp16", target_world_size=8,
                   per_rank_batch=4, global_batch_size=24, gradient_accumulation_steps=3, site_ref="local@r1",
                   primary_metric="p95_ms", timing_boundary="full", task_profile=dict(
                       task="text", model_source="local", inputs={"n": 4}, weights_sha256="0"*64,
                       deployment=dict(tp=2, pp=2, dp=2)))
        for validate in (validate_workload_spec, _validate_workload_section):
            validate(doc)
            for bad in (dict(global_batch_size=96), dict(target_world_size=7), dict(dp_size=4),
                        dict(gradient_accumulation_steps=0), dict(tp_size=True)):
                with self.assertRaises(ContractError):
                    validate(dict(doc, **bad))

    def test_grpo_environment_and_device_normalization(self):
        self.source("trl/kernels/logprob_entropy.py")
        spec = training.GrpoWorkloadSpec("model", "train", str(self.repo), sys.executable, mode="grpo-trainer")
        settings = dict(NCCL_IB_DISABLE="0", NCCL_CUMEM_ENABLE="1",
                        PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64")
        for source in (spec, vars(spec)):
            options = dict(spec=source, devices="0,1", propose_fn=self.fail, run_trial_fn=self.fail)
            resolved, _ = task_registry.get_adapter("grpo").prepare(options, self.root / "run")
            self.assertEqual(resolved.devices, ("0", "1"))
            with (patch.dict(os.environ, settings, MYINFRA_EXECUTION_MODE="trusted"),
                  patch.object(training, "_run_local_ranks", side_effect=StopIteration) as launch,
                  self.assertRaises(StopIteration)):
                training.run_trl_subprocess(resolved, self.root / "arm")
            _, env, _, ranks, _ = launch.call_args.args
            self.assertEqual((env["CUDA_VISIBLE_DEVICES"], ranks), ("0,1", 2))
            self.assertTrue(all(env[k] == v for k, v in settings.items()))

    def test_lease_exclusion_across_sessions(self):
        first, second, release = (threading.Event() for _ in range(3))
        queues = [scheduler.HardwareLeaseQueue(self.root / n, gpu_idle_checker=lambda _: True)
                  for n in ("one", "two")]
        for q in queues:
            self.addCleanup(q.shutdown)

        def hold():
            first.set()
            release.wait(2)

        try:
            a = queues[0].submit_async(scheduler.ScheduledExperiment("a", "A1", (), "run", hold, ("0",)))
            self.assertTrue(first.wait(1))
            b = queues[1].submit_async(scheduler.ScheduledExperiment("b", "A1", (), "run", second.set, ("0",)))
            self.assertFalse(second.wait(.03))
        finally:
            release.set()
        self.assertLessEqual(a.result(1).finished_at, b.result(1).started_at)
