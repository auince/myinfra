import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from agent_framework.task_registry import GenericWorkloadSpec
from agent_framework.pilots import unified_loop
from agent_framework.pilots.adapters.open_eval import SFT
from agent_framework.pilots.adapters.base import DriverAdapter, Workload
from agent_framework.pilots.grpo_loop import bench_driver
from agent_framework.pilots.grpo_loop.evaluator import GrpoMeasurement, GrpoWorkloadSpec, validate_baseline
from agent_framework.pilots.grpo_loop.bench_driver import format_reward, resolve_reward


class OpenEvalFixes(unittest.TestCase):
    def test_final_patch_after_four_reads(self):
        turns = []
        proposal = {"name": "patch", "file_edits": {"a.py": [{"old": "x", "new": "y"}]}}

        def complete(config, traces, label, prompt, context, controller, retries, *, allow_reads):
            turns.append((context["read_turns_remaining"], allow_reads))
            if len(turns) == 7:
                return proposal
            return {"action": "read", "requests": [dict(file="a.py", start_line=1, end_line=1)]}

        with TemporaryDirectory() as tmp, patch.object(unified_loop, "_complete", complete):
            source = Path(tmp)
            (source / "a.py").write_text("x")
            result = unified_loop._optimize(None, None, source, ["a.py"], {"node_id": 1}, None, 0)
        self.assertEqual(turns, [(6, True), (5, True), (4, True), (3, True), (2, True), (1, True), (0, False)])
        self.assertEqual(result, proposal)

    def test_arm_environment_without_ninja(self):
        self.enterContext(patch("agent_framework.pilots.worker_launch._gpu_inventory",
                                return_value=[(f"GPU-abc{i}", str(i)) for i in range(8)]))
        adapter = DriverAdapter()
        adapter.driver, adapter.default_targets = "test", ("pkg/a.py",)

        def run(cmd, *, cwd, env, **kwargs):
            self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"], "expandable_segments:True")
            self.assertEqual(env["CUBLAS_WORKSPACE_CONFIG"], ":4096:8")
            self.assertEqual(env["HOME"], str(work))
            self.assertEqual(env["XDG_CACHE_HOME"], str(work / "xdg"))
            self.assertEqual(env["TRITON_CACHE_DIR"], str(work / "triton"))
            self.assertEqual(env["VLLM_USE_FLASHINFER_SAMPLER"], "0")
            (cwd / "metrics.json").write_text("{}")

        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"HOME": "/parent"}, clear=True), \
                patch("shutil.which", return_value=None), patch("subprocess.run", run):
            work = Path(tmp).resolve() / "arm"
            source = Path(tmp) / "inputs"
            source.mkdir()
            adapter.run_arm(Workload(source, source, source), work, None)

    def test_fsdp2_effective_dtype(self):
        trl = MagicMock()
        trl.__file__ = "trl/__init__.py"
        trainer = trl.GRPOTrainer.return_value
        trainer.model.module.dtype = "torch.float32"
        trainer.accelerator.device = "cuda:0"
        trainer.state.global_step = 1
        trainer.state.log_history = [dict(loss=1, num_tokens=32, grad_norm=1)]
        args = bench_driver.parse_args(["--out", "out", "--mode", "grpo-trainer", "--max-steps", "1",
                                        "--model-dir", "model", "--train-file", "train"])
        with patch.dict(sys.modules, torch=MagicMock(), trl=trl, datasets=MagicMock(), transformers=MagicMock()), \
                patch.dict(os.environ, WORLD_SIZE="2"), \
                patch.object(bench_driver, "load_training_columns", return_value={"prompt": ["test"]}):
            for dtype, mp, bf16, expected in (
                ("bf16", "bf16", True, "torch.bfloat16"),
                ("bf16", "bf16", False, "torch.bfloat16"),
                ("bf16", None, True, "torch.bfloat16"),
                ("fp32", MagicMock(), MagicMock(), "torch.float32"),
            ):
                with self.subTest(dtype=dtype, mp=mp):
                    args.dtype = dtype
                    trainer.accelerator.mixed_precision = mp
                    trainer.args.bf16 = bf16
                    payload = bench_driver._train_grpo(args, "out")
                    self.assertEqual(payload["dtype"], expected)
                    self.assertEqual(payload["param_dtype"], "torch.float32")
                    spec = GrpoWorkloadSpec("model", "train", "", "python", mode=args.mode,
                                            max_steps=1, dtype=dtype)
                    from agent_framework.pilots.grpo_loop.evaluator import _measurement_errors
                    errors = _measurement_errors(spec, GrpoMeasurement(mode=args.mode, from_driver=True, **payload))
                    self.assertNotIn("dtype_mismatch", errors)

    def test_shaped_reward_requires_ground_truth(self):
        reward = resolve_reward("ground_truth_shaped", ["answer"])
        completions = [r"\boxed{42}", "wrong"]
        a, b = format_reward(completions)
        self.assertEqual(reward(completions, answer=["42", "42"]), [1 + 0.05 * a, 0.05 * b])
        with self.assertRaisesRegex(ValueError, "missing ground truth"):
            reward(completions)


class EvaluationTests(unittest.TestCase):
    def test_sft_controls_and_drift(self):
        adapter = SFT()
        spec = Workload(Path.cwd(), ".", ".", devices=())
        base = dict(adapter.expected(1), device="cpu", inputs="a", input_tokens=120,
                    supervised_tokens=100, supervised_tokens_per_s=100, elapsed_s=1,
                    loss=[1.] * 16, grad_norm=[1.] * 16, held_out_nll=1.)

        def judge(rollback=base, **changes):
            candidate = dict(base, elapsed_s=0.5, supervised_tokens_per_s=200, **changes)
            rows = iter([base, candidate, rollback])
            result = adapter.judge_bcb(spec, lambda _: next(rows), "overlay")
            return result["status"], result["reasons"]

        self.assertEqual(judge(dict(base, inputs="b"), inputs="b"), ("INVALID", ["unstable_baseline"]))
        self.assertEqual(judge(inputs="b"), ("REJECT", ["inputs_mismatch"]))
        self.assertEqual(judge(grad_norm=[1.03] * 16), ("PASS", []))
        self.assertEqual(judge(grad_norm=[1.06] * 16), ("REJECT", ["grad_norm_regression"]))
        self.assertEqual(judge(loss=[1.011] * 16), ("REJECT", ["loss_regression"]))


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        repo = self.root / "repo"
        (repo / "custom").mkdir(parents=True)
        (repo / "custom/__init__.py").touch()
        (repo / "custom/ops.py").write_text("def step(x):\n    return x * 1\n")
        self.spec = GenericWorkloadSpec(repo, "custom")
        self.contexts = []

    def simulate(self, proposals, *, width=1, limit=12, stop_at=None):
        replies = iter(proposals)

        def complete(config, prompt, *args, **kwargs):
            if prompt.startswith(unified_loop.UNIFIED_OPTIMIZER_PROMPT):
                return json.dumps(next(replies))
            ctx = json.loads(prompt.splitlines()[-1])
            self.contexts.append(ctx)
            if stop_at and len(ctx["history"]) >= stop_at and "attempt" not in ctx:
                return json.dumps(dict(action="stop", parent_id="base", reason="too slow", branches=[],
                                       stop_kind="screened", evidence_ids=[ctx["history"][-1]["node_id"]]))
            branch = dict(focus="ops", hypothesis="faster", instructions="try")
            return json.dumps(dict(action="branch", parent_id="base", reason="test", branches=[branch] * width))

        def measure(*args):
            return dict(status="REJECT", reasons=["insufficient_speedup"], speedup=1., correctness_ok=True)

        with patch.object(unified_loop, "complete_with_retry", complete):
            return unified_loop.run_unified_loop(
                self.spec, self.root / "work", self.root, targets=("custom/ops.py",),
                branches_per_wave=width, max_rounds=10, max_stagnant_waves=limit,
                snapshot_fn=lambda *a, **kw: {}, measure_fn=measure)

    def test_abstention_and_wave_limit(self):
        with patch.object(unified_loop, "apply_proposal") as apply:
            result = self.simulate([dict(action="skip", reason="unsafe"),
                                    dict(file_edits={}, diagnosis="empty")] * 2, width=2, limit=2)
            apply.assert_not_called()
        self.assertEqual(result["termination"], "stagnation")
        self.assertEqual(result["abstentions"], 4)
        self.assertEqual([r["diagnostic"] for r in result["history"]], ["unsafe", "empty"] * 2)
        for row in result["history"]:
            self.assertEqual((row["status"], row["reasons"]), ("INVALID", ["optimizer_abstained"]))
        self.assertEqual(self.contexts[-1]["convergence_state"], dict(
            waves_since_promotion=1, same_parent_waves=1, recent_abstentions=2, total_rounds=2))

    def test_stage1_stop_uses_real_rejections_without_layer_quota(self):
        edit = dict(name="change", file_edits={"custom/ops.py": [dict(old="return x * 1", new="return x")]})
        result = self.simulate([edit] * 6, stop_at=5)
        self.assertEqual(result["termination"], "screened")
        self.assertEqual(result["rounds_run"], 5)
        self.assertTrue(all(r["stage1_screen"] and not r["stage2_realistic"] for r in result["history"]))
        self.assertNotIn("attempt", self.contexts[-1])
        self.assertEqual(result["stop_evidence"], ["A5"])

    def test_completed_stage2_takes_priority_over_six_screens(self):
        planner = unified_loop.WavePlanner(self.root, self.root / "traces", None, 0)
        history = [dict(node_id=f"A{i}", stage1_screen=dict(status="REJECT")) for i in range(1, 7)]
        history[-1]["stage2_realistic"] = dict(status="REJECT")
        replies = [json.dumps(dict(action="stop", parent_id="base", branches=[], reason="done",
                                   evidence_ids=[node])) for node in ("A1", "A6")]
        with patch.object(unified_loop, "complete_with_retry", side_effect=replies) as complete:
            self.assertFalse(planner.plan(task_id="task", history=history, hardware=[], workload={},
                                          best_id="base", parents=["base"], slots=1))
        self.assertEqual(complete.call_count, 2)

    def test_invalid_wave_limit(self):
        for value in (0, True, 1.5):
            with self.assertRaisesRegex(ValueError, "max_stagnant_waves"):
                self.simulate([], limit=value)
