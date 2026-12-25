"""Offline regressions for pilot admission, source guards and GPU scheduling."""

import json
import sys
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, call, patch

from agent_framework import director_chat as chat, env_snapshot, gpu_telemetry, studio_data
from agent_framework import multi_task_scheduler as scheduler
from agent_framework.pilots import proposal_api
from agent_framework.pilots.grpo_loop import bench_driver, evaluator as training, loop as grpo
from agent_framework.pilots.kernel_loop.materialize import _apply, _guard
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.transformers_loop import evaluator as inference, loop as transformers
from agent_framework.pilots.vision_pilot import yolo_loop as yolo
from agent_framework.time_budget import loop_budget, parse_duration_s


class GuardTests(unittest.TestCase):
    def test_builtin_calls_and_ordinary_tensor_variables(self):
        source = "def step(input, dir, open):\n    return input\n"
        _guard(source, source.replace("return input", "return input.flatten() + dir.norm() + open.sum()"))
        _guard("", "def step(x):\n    input = x\n    return input.flatten()")
        _guard("", "dir_vec = open_mask = 3")
        for name in ("eval exec compile open input globals locals vars dir getattr setattr delattr "
                     "breakpoint __import__ exit quit").split():
            with self.subTest(name=name), self.assertRaises(ValueError):
                _guard(source, source.replace("return input", f"return {name}()"))
        for expr in ("f = eval\nf()", "import os as m\nm.getcwd()", "f = open\nf('x')"):
            with self.assertRaises(ValueError):
                _guard("", expr)

    def test_lexical_triton_bindings(self):
        before = (
            "import triton\nimport triton.language as tl\n"
            "def other(tl): return tl\n"
            "async def another(tl): return tl\n"
            "class C:\n    tl = 3\n    def method(self, x): return x\n"
            "a = [tl for tl in xs]\nb = lambda tl: tl\n"
            "@triton.jit\ndef kernel(x): return x\n"
        )
        _guard(before, before.replace("return x", "return tl.load(x)"))
        _guard(before, before + "def nested(x):\n    import triton.language as t\n    return t.load(x)\n")
        _guard(before, before + "y = [tl for tl in tl.load(x)]\n")
        for extra in ("def bad(tl): return tl.load(x)", "async def bad(tl): return tl.load(x)",
                      "y = [tl.load(x) for tl in xs]", "y = (lambda tl: tl.load(x))",
                      "def bad():\n    tl = x\n    return tl.load(x)",
                      "class D:\n    tl = x\n    y = tl.load(x)"):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                _guard(before, before + extra + "\n")
        kernel = before.replace("def kernel(x): return x", "def kernel(x): return tl.load(x)")
        unrelated = kernel.replace("def other(tl): return tl", "def other(tl): return tl.load(x)")
        _guard(unrelated, unrelated.replace("kernel(x): return tl.load(x)", "kernel(x): return tl.load(x+1)"))
        with self.assertRaises(ValueError):
            _guard(kernel, kernel.replace("kernel(x)", "kernel(x, tl)"))

    def test_patch_order_deletion_overlap_and_no_op(self):
        edits = [dict(old="a = 1", new="b = 2"), dict(old="b = 2", new="a = 1"),
                 dict(old="discard = 0\n", new="")]
        source = "a = 1\nb = 2\ndiscard = 0\n"
        with TemporaryDirectory() as tmp:
            repo = Path(tmp)
            target = grpo.GRPO_TARGET_FILES[0]
            (repo / target).parent.mkdir(parents=True)
            (repo / target).write_text(source)
            for order in (edits, edits[::-1]):
                proposal = grpo.GrpoProposal("swap", target, order)
                path = grpo.apply_overlay(repo, proposal, repo / "overlay")
                self.assertEqual(path.read_text(), "b = 2\na = 1\n")
                self.assertEqual((repo / target).read_text(), source)
        for old, new in ((" ", ""), ("", "x"), ("a", "a"), ("a", None)):
            for apply in (grpo._validate_edit_list, lambda edits: _apply(source, edits)):
                with self.assertRaises(ValueError):
                    apply([dict(old=old, new=new)])
        with self.assertRaisesRegex(ValueError, "overlap"):
            _apply(source, [edits[0], dict(old="a =", new="")])
        with self.assertRaisesRegex(ValueError, "effective"):
            _apply("abc", [dict(old="a", new="ab"), dict(old="bc", new="c")])


class DataTests(unittest.TestCase):
    def test_public_names_and_credential_boundaries(self):
        safe = dict(token=1, min_new_tokens=512, max_new_tokens=2048, mask_size=4,
                    filename="attention_mask_utils.py", task="task-yolo", label="task-4090",
                    path_hint="task-" + "x" * 30)
        for key in ("api_key", "access_token", "auth_token", "refresh_token", "bearer_token",
                    "secret_key", "private_key", "password", "passwd", "authorization", "cookie"):
            data = {**safe, key: "fixture"}
            self.assertEqual(chat.public_data(data), safe)
            self.assertEqual(env_snapshot._safe(data), safe)
        for prefix in ("sk-", "sh_", "ghp_", "AKIA", "eyJ"):
            short = prefix + "x" * 15
            self.assertEqual(chat.clean_text(short), short)
            self.assertEqual(env_snapshot._safe(short), short)
            long = short + "x"
            self.assertEqual(chat.clean_text(long), "[redacted]")
            self.assertIsNone(env_snapshot._safe(long))
            self.assertEqual(chat.public_data({long: 1, **safe}), safe)
        self.assertEqual(chat.clean_text("token=4 max_new_tokens=512"), "token=4 max_new_tokens=512")

    def test_classification_and_shared_fences(self):
        for message in ("请求被拒绝", "different"):
            raw = json.dumps(dict(error=dict(type="upstream_error", message=message)))
            self.assertEqual(transport._classify(400, raw), "http_400_upstream_error")
        self.assertEqual(transport._classify(429, json.dumps(dict(error=dict(code="quota")))),
                         "provider_failed_quota")
        self.assertEqual(transport._classify(400, b'{"error":{"type":"invalid_request_error"}}'),
                         "provider_failed_invalid_request_error")
        self.assertEqual(transport._terminal_failure(dict(message="quota")), "provider_failed")
        for lang in ("JSON", "jSoN", "json", ""):
            answer = "```" + lang + '\n{"name":"ok"}\n```'
            for parse in (proposal_api.parse_json_reply, studio_data.parse_trace):
                self.assertEqual(parse(answer), {"name": "ok"})

    def test_prompt_formats_and_explicit_repetition(self):
        rows = [dict(messages=[{"role": "user", "content": "a"}]),
                dict(conversations=[{"from": "human", "value": "b"}]),
                dict(instruction="c"), dict(text="d"), dict(text=" d "), {},
                dict(prompt="e"), dict(question="f"), dict(problem="g")]
        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "train"
            dataset.write_text("\n".join(map(json.dumps, rows)))
            load = bench_driver.load_deterministic_prompts
            self.assertEqual(load(dataset, 7), list("abcdefg"))
            with self.assertRaisesRegex(ValueError, "unique"):
                load(dataset, 8)
            self.assertEqual(load(dataset, 9, allow_repeat=True), list("abcdefgab"))

    def test_selected_gpu_readings(self):
        with patch("subprocess.check_output", return_value="1, N/A\nbroken\n0, 499") as smi:
            self.assertTrue(scheduler._gpu_idle(("0",)))
            self.assertIn("0", smi.call_args.args[0])
            self.assertFalse(scheduler._gpu_idle(("1",)))
            smi.return_value = "1, N/A, 1\n0, 5000, N/A"
            self.assertIsNone(training.check_gpus_free(("0",), 4000))
            self.assertIn("GPU 1", training.check_gpus_free(("1",), 4000))
        with patch.object(env_snapshot, "_probe", return_value=
                          '1, other, id, N/A, 1, N/A\n"bad\n0, target, id, 4000, 1, 8.6'):
            rows = env_snapshot._gpus(("0",), True)["devices"]
            self.assertEqual([r["name"] for r in rows], ["target"])

    def test_power_sampling_filters_and_missing_counters(self):
        sample = ("2, 300, 300, 100, 90, 33, 66\n0, 100, 200, 75, N/A, 200, 40\n"
                  "0, 200, 200, 95, 30, 300, 41\n0, NaN, 0, N/A, N/A, N/A, N/A")
        with patch("subprocess.check_output", return_value=sample) as smi:
            monitor = gpu_telemetry.GpuPowerMonitor(("0",))
            monitor._sample()
            command = smi.call_args.args[0]
            self.assertEqual(command[command.index("-i") + 1], "0")
            expected = dict(
                power_draw_w_mean=150, power_draw_w_p95=200, power_limit_w=200, power_wall_ratio=0.75,
                gpu_util_mean_pct=85, gpu_util_p95_pct=95, mem_util_mean_pct=30, samples=3)
            summary = monitor.summary()
            self.assertEqual({k: summary[k] for k in expected}, expected)
        with patch("subprocess.check_output", side_effect=FileNotFoundError):
            with gpu_telemetry.GpuPowerMonitor(("1",)) as monitor:
                pass
            self.assertEqual(monitor.summary()["samples"], 0)
            self.assertIsNone(monitor.summary()["power_wall_ratio"])

    def test_stop_requires_a_complete_stage_and_exact_id(self):
        from agent_framework.pilots.stage_gate import PrematureStop, validate_stop_evidence

        for status in ("PASS", "REJECT", "INVALID"):
            history = [dict(node_id="A1", stage1_screen=dict(status="PASS"), stage2_realistic=dict(status=status))]
            for node in ("A1", "A10", "AA1", "A1_test", "abA1"):
                decision = dict(reason="节点 A1.", evidence_ids=[node])
                if node == "A1" and status != "INVALID":
                    validate_stop_evidence(decision, history)
                else:
                    with self.assertRaises(PrematureStop):
                        validate_stop_evidence(decision, history)
        with self.assertRaises(PrematureStop):
            validate_stop_evidence({"evidence_ids": ["A1"]}, [dict(stage2_realistic="PASS")])


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.enterContext(patch.object(env_snapshot, "_probe", return_value=None))
        self.repo = self.root / "repo"
        self.target = "transformers/cache_utils.py"
        self.ytarget = "ultralytics/utils/ops.py"
        self.gtarget = grpo.GRPO_TARGET_FILES[0]
        for target in (self.target, self.ytarget, self.gtarget):
            (self.repo / target).parent.mkdir(parents=True)
            (self.repo / target.split("/")[0] / "__init__.py").touch()
            (self.repo / target).write_text("def step(input):\n    return input * 1\n")
        self.spec = inference.TransformersWorkloadSpec("model", "train", str(self.repo), min_free_mem_mib=0)
        self.yolo = yolo.YoloWorkloadSpec(str(self.repo), "fake.pt")
        self.grpo = training.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="synthetic")
        self.plan = dict(action="branch", parent_id="base", reason="measure",
                         branches=[dict(focus="test", hypothesis="test", instructions="test")])

    def test_concurrent_disjoint_devices_serialize_all_intersections(self):
        idle = Mock(return_value=True)
        queue = scheduler.HardwareLeaseQueue(self.root / "scheduler", gpu_idle_checker=idle)
        self.addCleanup(queue.shutdown)
        release, zero, one, both = (threading.Event() for _ in range(4))

        def submit(task, devices, started):
            def run():
                started.set()
                self.assertTrue(release.wait(2))
                return task
            return queue.submit_async(scheduler.ScheduledExperiment(task, "A1", (), "trial", run, devices))

        try:
            a = submit("a", ("0",), zero)
            self.assertTrue(zero.wait(2))
            b = submit("b", ("1",), one)
            self.assertTrue(one.wait(2))
            c = submit("c", ("0", "1"), both)
            self.assertFalse(both.is_set())
        finally:
            release.set()
        results = [f.result(2) for f in (a, b, c)]
        self.assertEqual([r.result for r in results], list("abc"))
        self.assertGreaterEqual(results[2].started_at, max(r.finished_at for r in results[:2]))
        self.assertEqual(idle.call_args_list[:5],
                         [call(("0",)), call(("1",)), call(("0",)),
                          call(("1",)), call(("0", "1"))])
        submit("d", ("1", "2"), both).result(2)
        self.assertEqual(idle.call_args.args[0], ("1",))

    def test_fail_fast_before_any_task_or_lease(self):
        ok = dict(task_id="ok", pilot="grpo", kwargs=dict(propose_fn=self.fail, spec=self.grpo))
        for kwargs in (dict(config_dir=self.root), dict(propose_fn=self.fail, targets=["missing.py"]),
                       dict(propose_fn=self.fail, max_steps=0), dict(propose_fn=self.fail, devices=["0", "0"])):
            bad = dict(task_id="bad", pilot="grpo", kwargs=dict(trl_repo=str(self.repo), **kwargs))
            with self.assertRaisesRegex(ValueError, "invalid task bad"):
                scheduler.MultiTaskScheduler(self.root / "session", [ok, bad])
            self.assertFalse((self.root / "session").exists())

    def test_budget_normalization_and_scheduler_nesting(self):
        self.assertIsNone(parse_duration_s("unlimited"))
        self.assertEqual(loop_budget(), (None, 6, False))
        self.assertEqual(loop_budget("2m"), (120, None, False))
        self.assertEqual(loop_budget("unlimited"), (None, None, True))
        self.assertEqual(loop_budget("2m", 4), (120, 4, False))
        self.assertIsNone(grpo.GrpoLoopConfig(duration_s=60).max_rounds)
        self.assertEqual(loop_budget(max_rounds="unlimited"), (None, None, True))
        tasks = []
        for key in ("spec", "config", "kwargs", "task"):
            options = dict(trl_repo=str(self.repo), propose_fn=self.fail)
            entry = dict(task_id=key, pilot="grpo", kwargs=options)
            if key == "task":
                entry.update(duration_s="1m", max_rounds=9)
            elif key == "kwargs":
                options.update(duration_s="1m", max_rounds=9)
            else:
                options[key] = dict(duration_s="1m", max_rounds=9)
            tasks.append(entry)
        tasks.append(dict(task_id="free", pilot="grpo", kwargs=dict(
            trl_repo=str(self.repo), propose_fn=self.fail, config=dict(duration_s="unlimited"))))
        with patch("agent_framework.pilots.grpo_loop.run_grpo_loop",
                   side_effect=lambda spec, config, **kw: (config.duration_s, config.max_rounds, config.unlimited)):
            results = scheduler.MultiTaskScheduler(self.root / "session", tasks).run()
        self.assertEqual(results.pop("free"), (None, None, True))
        self.assertEqual(set(results.values()), {(60, 9, False)})

    def test_permanent_failures_never_retry_or_consume_guidance(self):
        for reason in sorted(transport.PERMANENT_ERRORS - transport.NODE_LOCAL_PERMANENT_ERRORS):
            for pilot in ("transformers", "yolo", "grpo"):
                work = self.root / f"{pilot}-{reason}"
                chat.append_message(work, "user", "keep queued")
                with (self.subTest(pilot=pilot, reason=reason),
                      patch.object(transport, "complete", side_effect=transport.TransportError(reason)) as api):
                    if pilot == "transformers":
                        result = transformers.run_transformers_loop(
                            self.spec, work, self.root, targets=(self.target,), unlimited=True)
                    elif pilot == "yolo":
                        result = yolo.run_yolo_loop(
                            self.yolo, work, self.root, targets=(self.ytarget,), duration_s="unlimited")
                    else:
                        result = vars(grpo.run_grpo_loop(self.grpo, work, grpo.astra_proposer(self.root, self.repo),
                                                          config=grpo.GrpoLoopConfig(unlimited=True)))
                    self.assertEqual((result["termination"], result["rounds_run"]), ("provider_failed", 1))
                    self.assertEqual(result["history"][0]["reasons"], ["provider_failed"])
                    api.assert_called_once()
                    self.assertEqual(len(chat.pending_guidance(work)), 1)

    def test_failed_round_then_success_acknowledges_only_sent_ids(self):
        work = self.root / "mail"
        chat.append_message(work, "user", "first")

        def send(config, prompt, trace):
            self.assertIn("first", prompt)
            if trace.name.startswith("director_"):
                self.assertTrue(chat.pending_guidance(work))
                if "0002" in trace.name:
                    return json.dumps(self.plan)
            if "0001" in trace.name:
                raise transport.TransportError("http_503")
            chat.append_message(work, "user", "next")
            return "{}"

        with patch.object(transport, "complete", send):
            transformers.run_transformers_loop(self.spec, work, self.root, targets=(self.target,),
                                                max_rounds=2, api_retries=0)
        first, second = chat.list_messages(work)
        self.assertEqual((first["applied_round"], first["applied_node"]), (2, None))
        self.assertEqual(second["status"], "queued")

    def test_nondefault_yolo_model_and_fatal_optimizer_error(self):
        (self.root / "config.toml").write_text('model = "fixture"')
        replies = [json.dumps(self.plan), transport.TransportError("http_403")]
        with patch.object(transport, "complete", side_effect=replies) as api:
            result = yolo.run_yolo_loop(self.yolo, self.root / "detect", self.root,
                                        targets=(self.ytarget,), max_rounds=2)
        self.assertEqual(api.call_count, 2)
        self.assertEqual((result["termination"], result["rounds_run"]), ("provider_failed", 1))

    def test_preflight_history_and_private_diagnostics(self):
        for pilot, target in (("transformers", self.target), ("yolo", self.ytarget)):
            work = self.root / pilot
            bad = json.dumps(dict(name="bad", file_edits={target: [dict(old="absent", new="x")]}))
            replies = [json.dumps(self.plan), bad, bad, bad, json.dumps(self.plan), bad, bad, bad]
            if pilot == "transformers":
                with patch.object(transport, "complete", side_effect=replies) as api:
                    result = transformers.run_transformers_loop(self.spec, work, self.root,
                                                                targets=(target,), max_rounds=2)
                next_prompt = api.call_args.args[1]
            else:
                with patch.object(transport, "complete", side_effect=replies) as api:
                    result = yolo.run_yolo_loop(self.yolo, work, self.root, targets=(target,), max_rounds=2)
                next_prompt = api.call_args_list[4].args[1]
            journal = json.loads((work / "journal.jsonl").read_text().splitlines()[0])
            self.assertIn("anchor must occur exactly once", journal["diagnostic"])
            self.assertEqual(journal, result["history"][0])
            self.assertIn("anchor must occur exactly once", next_prompt)
        with (patch.object(transport, "complete", side_effect=[json.dumps(self.plan), "{}"]),
              patch.object(transformers, "apply_overlay", side_effect=ValueError("password=fixture /private/file"))):
            row, = transformers.run_transformers_loop(self.spec, self.root / "sanitize", self.root,
                                                       targets=(self.target,), max_rounds=1)["history"]
            self.assertNotIn("fixture", row["diagnostic"])
            self.assertNotIn("/private", row["diagnostic"])

    def test_long_gate_and_model_target_resolution(self):
        for length in (64, 512, 2048):
            stage = replace(self.spec, max_new_tokens=length, max_input_tokens=4096).confirmation()
            self.assertEqual((stage.min_new_tokens, stage.max_input_tokens), (512, 4096))
        long = replace(self.spec, min_new_tokens=512, max_new_tokens=2048).confirmation()
        self.assertEqual((long.min_new_tokens, long.max_new_tokens), (512, 2048))
        with self.assertRaises(ValueError):
            replace(self.spec, max_input_tokens=0)
        spec = replace(self.spec, model_dir=str(self.root))
        config = self.root / "config.json"
        self.assertEqual(transformers.resolve_targets(spec), transformers.DEFAULT_TARGETS)
        for m in ("decoder", "outer"):
            path = self.repo / f"transformers/models/{m}/modeling_{m}.py"
            path.parent.mkdir(parents=True)
            path.touch()
        config.write_text(json.dumps(dict(model_type="outer", text_config=dict(model_type="decoder"))))
        self.assertEqual(transformers.resolve_targets(spec)[0], "transformers/models/decoder/modeling_decoder.py")
        config.write_text(json.dumps(dict(model_type="outer")))
        self.assertEqual(transformers.resolve_targets(spec)[0], "transformers/models/outer/modeling_outer.py")
        self.assertEqual(transformers.resolve_targets(spec, (self.target,)), (self.target,))

    def test_stage_ordering_and_power_in_history(self):
        work = self.root / "compare"
        rates = iter((130, 110, 115, 125))
        proposal = dict(name="test", file_edits={self.target: [dict(old=" * 1", new="")]})

        def measure(spec, directory, path, **kwargs):
            return inference.TransformersMeasurement(
                next(rates) if path else 100, [[1] * spec.max_new_tokens] * spec.num_prompts,
                5, 2, 800, "torch.float16", "a" * 64, str((path or self.repo) / "transformers/__init__.py"),
                peak_by_device_mib={"cuda:0": 800}, placement={"": "cuda:0"},
                from_driver=True, device="cuda:0",
            )

        def sample(monitor):
            monitor._rows.append((150, 200, 90, 65, 550, 60))

        with (patch.object(transport, "complete", side_effect=[json.dumps(self.plan), json.dumps(proposal)] * 2) as api,
              patch.object(transformers, "run_transformers_subprocess", measure),
              patch.object(gpu_telemetry.GpuPowerMonitor, "_sample", sample)):
            result = transformers.run_transformers_loop(self.spec, work, self.root, targets=(self.target,),
                                                        max_rounds=2)
        self.assertEqual(result["best_speedup"], 1.25)
        self.assertIn("gpu_telemetry", api.call_args.args[1])
        for row in result["history"]:
            self.assertTrue(row["promoted"])
            self.assertEqual(row["gpu_telemetry"]["power_wall_ratio"], 0.75)
            self.assertEqual(row["stage1_screen"]["gpu_telemetry"]["gpu_util_mean_pct"], 90)
        verdict = json.loads((work / "round_0002/verdict.json").read_bytes())
        self.assertEqual(verdict["gpu_telemetry"], result["history"][-1]["gpu_telemetry"])

    def test_unlimited_grpo_can_pass_six_rounds(self):
        def propose(idx, history, available):
            if idx == 8:
                return dict(action="stop", reason="A7 measured", stop_kind="screened", evidence_ids=[history[-1]["node_id"]])
            return grpo.GrpoProposal("test", self.gtarget, [dict(old=" * 1", new="")])

        with patch.object(gpu_telemetry.GpuPowerMonitor, "_sample"):
            result = grpo.run_grpo_loop(
                self.grpo, self.root / "free", propose,
                config=grpo.GrpoLoopConfig(unlimited=True),
                run_trial_fn=lambda path: training.GrpoMeasurement(100, 10, 0, 1, [1] * 4, 4),
            )
        self.assertEqual((result.termination, result.rounds_run), ("screened", 7))
        self.assertIn("gpu_telemetry", result.history[0])
