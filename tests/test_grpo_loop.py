import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_framework.pilots.grpo_loop import (
    GRPO_TARGET_FILES, GrpoLoopConfig, GrpoMeasurement, GrpoProposal,
    GrpoWorkloadSpec, apply_overlay, evaluate_grpo_bcb, loop, run_grpo_loop,
)


def measure(rate=100, loss=1.0, steps=4):
    return GrpoMeasurement(rate, 10, 100, loss, [1.0, loss], steps)


def propose(idx, history, files):
    return GrpoProposal(f"round-{idx}", files[0], [{"old": "x = 1", "new": f"x = {idx + 1}"}])


class GrpoLoopTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo"
        self.work = Path(tmp.name) / "work"
        self.source = self.repo / GRPO_TARGET_FILES[0]
        self.source.parent.mkdir(parents=True)
        self.source.write_text("x = 1\n")
        (self.repo / "trl/__init__.py").touch()
        self.spec = GrpoWorkloadSpec("model", "train", str(self.repo), sys.executable)

    def evaluate(self, candidate, rollback=100):
        measurements = iter([measure(), candidate, measure(rollback)])
        calls = []

        def trial(overlay):
            calls.append(overlay)
            return next(measurements)

        result = evaluate_grpo_bcb(self.spec, trial, self.work)
        self.assertEqual(calls, [None, self.work, None])
        return result

    def test_evaluate_grpo_bcb_pass_and_reject_speedup(self):
        verdict = self.evaluate(measure(112), 110)
        self.assertEqual(verdict.status, "PASS")
        self.assertAlmostEqual(verdict.speedup, 112 / 105)
        slow = self.evaluate(measure(102))
        self.assertEqual(slow.status, "REJECT")
        self.assertTrue(slow.correctness_ok)

    def test_evaluate_grpo_bcb_rejects_loss_drift_and_marks_baseline_drift_invalid(self):
        mismatch = self.evaluate(measure(150, 1.06))
        self.assertEqual(mismatch.status, "REJECT")
        self.assertIn("loss_mismatch", mismatch.reasons)
        drift = self.evaluate(measure(150), 116)
        self.assertEqual(drift.status, "INVALID")
        self.assertIn("baseline_drift", drift.reasons)
        self.assertIn("incomplete_steps", self.evaluate(measure(150, steps=3)).reasons)
        bad = measure(150)
        bad.loss_curve[0] = float("inf")
        self.assertEqual(self.evaluate(bad).status, "REJECT")
        self.assertFalse(self.evaluate(measure(150, float("nan"))).correctness_ok)

    def test_apply_overlay_validates_target_and_never_mutates_trl_repo(self):
        proposal = propose(1, [], GRPO_TARGET_FILES)
        output = apply_overlay(self.repo, proposal, self.work)
        self.assertEqual(output, self.work / proposal.target_file)
        self.assertEqual(output.read_text(), "x = 2\n")
        compile(output.read_text(), str(output), "exec")
        self.assertTrue((self.work / "trl/__init__.py").exists())
        proposal.edits[0]["new"] = "x = ("
        with self.assertRaises(SyntaxError):
            apply_overlay(self.repo, proposal, self.work)
        proposal.target_file = "../outside.py"
        with self.assertRaises(ValueError):
            apply_overlay(self.repo, proposal, self.work)
        self.assertEqual(self.source.read_text(), "x = 1\n")

    def test_new_files_cannot_replace_edited_or_excluded_targets(self):
        target, excluded = GRPO_TARGET_FILES[:2]
        (self.repo / excluded).write_text("x = 2\n")
        for path, edits in ((target, {target: [{"old": "1", "new": "3"}]}), (excluded, {})):
            with self.subTest(path=path):
                data = dict(name="overwrite", target_file="", edits=[], file_edits=edits,
                            new_files={path: "x = 4\n"})
                with self.assertRaisesRegex(ValueError, "new file"):
                    loop._parse_proposal_payload(data, self.repo)
                with self.assertRaisesRegex(ValueError, "new file"):
                    apply_overlay(self.repo, GrpoProposal(**data), self.work)
                self.assertFalse(self.work.exists())

        overwrite = GrpoProposal("overwrite", "", [], new_files={excluded: "x = 4\n"})
        trial = Mock()
        summary = run_grpo_loop(
            self.spec, self.work, Mock(return_value=overwrite), run_trial_fn=trial,
            config=GrpoLoopConfig(max_rounds=1, director_retries=0, target_files=(target,)),
        )
        trial.assert_not_called()
        self.assertEqual(summary.invalids, 1)

    def test_new_files_cannot_replace_a_promoted_parent_helper(self):
        helper = "trl/kernels/helper.py"
        proposals = [GrpoProposal(f"p{i}", "", [], new_files={helper: f"x = {i}\n"}) for i in (1, 2)]
        trial = Mock(side_effect=lambda overlay: measure(110 if overlay else 100))
        summary = run_grpo_loop(
            self.spec, self.work, Mock(side_effect=proposals), run_trial_fn=trial,
            config=GrpoLoopConfig(max_rounds=2, director_retries=0, chain_best=True),
        )
        self.assertEqual(trial.call_count, 3)
        self.assertEqual([row["status"] for row in summary.history], ["PASS", "INVALID"])
        self.assertIn("already exists", summary.history[-1]["diagnostic"])
        self.assertEqual((self.work / "round_01/overlay" / helper).read_text(), "x = 1\n")

    @patch.object(loop, "run_trl_subprocess")
    def test_failed_initial_baseline_stops_before_proposal_and_redacts_output(self, driver):
        self.spec.mode = "grpo-trainer"
        driver.side_effect = subprocess.CalledProcessError(
            1, ["driver"], output=b"RuntimeError: training failed Authorization: Bearer private-key",
        )
        proposer = Mock()
        result = run_grpo_loop(self.spec, self.work, proposer)
        driver.assert_called_once_with(self.spec, self.work / "baseline_profile", None)
        proposer.assert_not_called()
        self.assertEqual(result.termination, "baseline_failed")
        self.assertEqual((result.rounds_run, result.history), (0, []))
        saved = json.loads((self.work / "summary.json").read_text())
        self.assertEqual(saved["termination"], result.termination)
        self.assertIn("training failed", saved["diagnostic"])
        self.assertNotIn("private-key", json.dumps(saved))

    def test_equal_scores_keep_first_winner_and_count_toward_stagnation(self):
        summary = run_grpo_loop(
            self.spec, self.work, propose, run_trial_fn=lambda overlay: measure(110 if overlay else 100),
            config=GrpoLoopConfig(max_rounds=6, max_stagnant_rounds=3),
        )
        self.assertEqual((summary.rounds_run, summary.best_name), (4, "round-1"))
        self.assertEqual(summary.termination, "max_stagnant_rounds")
        self.assertEqual([r["promoted"] for r in summary.history], [True, False, False, False])
        self.assertEqual(loop.inspect_grpo_run(self.work)["stagnant_rounds"], 3)

    def test_monitor_distinguishes_passing_candidates_from_promoted_parent(self):
        def chained(idx, history, files):
            old = "1" if idx == 1 else "2"
            return GrpoProposal(f"p{idx}", files[0], [{"old": old, "new": str(idx + 1)}])

        rates = iter([110, 112, 112, 112])
        summary = run_grpo_loop(
            self.spec, self.work, chained,
            run_trial_fn=lambda overlay: measure(next(rates) if overlay else 100),
            config=GrpoLoopConfig(max_rounds=4, chain_best=True),
        )
        self.assertEqual((summary.passes, summary.best_speedup), (4, 1.1))
        monitor = json.loads((self.work / "monitor.json").read_text())
        self.assertEqual(monitor["promoted_speedup"], summary.best_speedup)
        self.assertEqual(monitor["observed_best_speedup"], 1.12)
        self.assertEqual(monitor["best_speedup"], 1.12)
        self.assertEqual(monitor["stagnant_rounds"], 3)
        self.assertIn("STAGNATION", [a["code"] for a in monitor["alerts"]])
        (self.work / "journal.jsonl").unlink()
        self.assertEqual(loop.inspect_grpo_run(self.work), monitor)

    def test_monitor_recovers_promotions_from_legacy_journal_reasons(self):
        self.work.mkdir()
        rows = [
            dict(status="PASS", speedup=1.10),
            dict(status="PASS", speedup=1.12, reasons=["no_gain_over_parent"]),
        ]
        (self.work / "journal.jsonl").write_text("\n".join(map(json.dumps, rows)))
        report = loop.inspect_grpo_run(self.work)
        self.assertEqual(report["promoted_speedup"], 1.10)
        self.assertEqual(report["observed_best_speedup"], 1.12)
        self.assertEqual(report["stagnant_rounds"], 1)

    def test_run_grpo_loop_saves_trajectories_and_early_stops(self):
        candidates = iter([measure(110), measure(200, 2), measure(105)])

        def trial(overlay):
            return next(candidates) if overlay else measure()

        result = run_grpo_loop(self.spec, self.work, propose, run_trial_fn=trial,
                               config=GrpoLoopConfig(max_stagnant_rounds=2))
        self.assertEqual((result.rounds_run, result.passes, result.rejects), (3, 2, 1))
        self.assertEqual(result.termination, "max_stagnant_rounds")
        self.assertEqual(result.best_name, "round-1")
        self.assertAlmostEqual(result.best_speedup, 1.1)
        journal = (self.work / "journal.jsonl").read_text().splitlines()
        self.assertEqual(list(map(json.loads, journal)), result.history)
        trajectory = json.loads((self.work / "trajectories/round_01.json").read_text())
        self.assertEqual(trajectory["verdict"]["candidate"]["tokens_per_s"], 110)
        self.assertTrue(Path(trajectory["overlay_path"]).is_file())
        self.assertEqual(json.loads((self.work / "summary.json").read_text())["history"],
                         result.history)

    def test_run_grpo_loop_isolates_trial_crash_and_demo_cli(self):
        def trial(overlay):
            if overlay and "round_01" in overlay.parts:
                raise RuntimeError("trial crashed")
            return measure(120 if overlay else 100)

        result = run_grpo_loop(self.spec, self.work, propose, run_trial_fn=trial,
                               config=GrpoLoopConfig(max_rounds=2))
        self.assertEqual([r["status"] for r in result.history], ["INVALID", "PASS"])
        self.assertEqual(result.invalids, 1)
        self.assertEqual(result.best_name, "round-2")
        self.assertTrue(result.history[0]["error"])
        output = subprocess.check_output(
            [sys.executable, "-B", "-m", "agent_framework.pilots.grpo_loop.loop", "--demo"],
            env=dict(os.environ, TMPDIR=str(self.work)), text=True,
        )
        demo = json.loads(output)
        self.assertEqual((demo["rounds_run"], demo["passes"], demo["invalids"]), (3, 2, 0))

    def test_multifile_overlay_and_new_kernel_helper(self):
        models_utils = self.repo / "trl/models/utils.py"
        models_utils.parent.mkdir(parents=True, exist_ok=True)
        models_utils.write_text("gc_flag = True\n", encoding="utf-8")

        proposal = GrpoProposal(
            name="coordinated-fix",
            target_file="",
            edits=[],
            file_edits={
                GRPO_TARGET_FILES[0]: [{"old": "x = 1", "new": "x = 42"}],
                "trl/models/utils.py": [{"old": "gc_flag = True", "new": "gc_flag = False"}],
            },
            new_files={"trl/kernels/fused_helper.py": "def helper(v):\n    return v + 1\n"},
        )
        out = apply_overlay(self.repo, proposal, self.work)
        self.assertTrue(out.is_file())
        self.assertEqual((self.work / GRPO_TARGET_FILES[0]).read_text(), "x = 42\n")
        self.assertEqual((self.work / "trl/models/utils.py").read_text(), "gc_flag = False\n")
        self.assertIn("def helper", (self.work / "trl/kernels/fused_helper.py").read_text())

        # Disallowed new file outside trl/kernels/ must fail
        bad = GrpoProposal(
            name="bad-new", target_file="", edits=[],
            new_files={"trl/trainer/evil.py": "x = 1\n"},
        )
        with self.assertRaises(ValueError):
            apply_overlay(self.repo, bad, self.work / "bad")

    def test_steady_state_gate_and_compile_overhead_guard(self):
        trainer_spec = GrpoWorkloadSpec("model", "train", str(self.repo), sys.executable, mode="grpo-trainer")
        base = GrpoMeasurement(100.0, 100.0, 20000.0, 0.0, [0.0, 0.0], 4, grad_norm=4.0, steady_tokens_per_s=100.0)
        # Candidate has 1.9x steady-state speedup even though step-0 compile lowers total TPS slightly
        cand_good = GrpoMeasurement(85.0, 118.0, 18000.0, 0.0, [0.0, 0.0], 4, grad_norm=4.5, steady_tokens_per_s=190.0)
        trials = iter([base, cand_good, base])
        v_good = evaluate_grpo_bcb(trainer_spec, lambda _: next(trials))
        self.assertEqual(v_good.status, "PASS")
        self.assertAlmostEqual(v_good.steady_speedup, 1.9)
        self.assertAlmostEqual(v_good.speedup, 1.9)

        # Pathological compile overhead (< 0.45x total) is rejected even if steady_tokens_per_s is high
        cand_bad = GrpoMeasurement(35.0, 285.0, 18000.0, 0.0, [0.0, 0.0], 4, grad_norm=4.2, steady_tokens_per_s=190.0)
        trials2 = iter([base, cand_bad, base])
        v_bad = evaluate_grpo_bcb(trainer_spec, lambda _: next(trials2))
        self.assertEqual(v_bad.status, "REJECT")
        self.assertIn("compile_overhead_regression", v_bad.reasons)

    def test_retry_feedback_and_sanitized_crash_diagnostic(self):
        from agent_framework.pilots.grpo_loop.evaluator import sanitize_diagnostic

        self.assertNotIn("sk-secret1234567890", sanitize_diagnostic("Error: sk-secret1234567890 failed"))
        seen_feedback = []

        def self_correcting_propose(idx, history, files):
            if not seen_feedback:
                return GrpoProposal("bad-match", files[0], [{"old": "NON_EXISTENT", "new": "x = 2"}])
            return GrpoProposal("fixed", files[0], [{"old": "x = 1", "new": "x = 2"}])

        self_correcting_propose.set_retry_feedback = lambda msg: seen_feedback.append(msg) if msg else None
        res = run_grpo_loop(
            self.spec, self.work, self_correcting_propose,
            run_trial_fn=lambda ov: measure(120 if ov else 100),
            config=GrpoLoopConfig(max_rounds=1, director_retries=2),
        )
        self.assertEqual(res.passes, 1)
        self.assertEqual(res.best_name, "fixed")
        self.assertTrue(any("match exactly once" in fb for fb in seen_feedback))

    def test_astra_proposer_two_turn_read_and_propose(self):
        from agent_framework.pilots.grpo_loop.loop import astra_proposer

        big_file = self.repo / "trl/trainer/grpo_trainer.py"
        big_file.parent.mkdir(parents=True, exist_ok=True)
        body = "class GRPOTrainer:\n    def _generate_single_turn(self):\n        x = 1\n        return x\n"
        big_file.write_text(body + ("# padding\n" * 6000), encoding="utf-8")

        prompts_seen = []
        replies = iter([
            json.dumps({"action": "read", "requests": [{"file": "trl/trainer/grpo_trainer.py", "start_line": 1, "end_line": 10}]}),
            json.dumps({
                "name": "opt-rollout",
                "diagnosis": "rollout bottleneck",
                "rationale": "update x",
                "file_edits": {"trl/trainer/grpo_trainer.py": [{"old": "        x = 1", "new": "        x = 2"}]},
            }),
        ])

        def fake_complete(cfg, prompt, scratch):
            prompts_seen.append(prompt)
            return next(replies)

        with patch("agent_framework.pilots.qwen3_loop.transport.complete", side_effect=fake_complete):
            prop_fn = astra_proposer(self.work, self.repo, trace_dir=self.work / "traces")
            prop_fn.set_baseline_profile({"profile": {"rollout_pct": 82.0}})
            proposal = prop_fn(1, [], ("trl/trainer/grpo_trainer.py",))

        self.assertEqual(proposal.name, "opt-rollout")
        self.assertEqual(len(prompts_seen), 2)
        self.assertIn("outlines", prompts_seen[0])
        self.assertIn("GRPOTrainer", prompts_seen[0])
        self.assertIn("opened_windows", prompts_seen[1])
        self.assertIn("3:         x = 1", prompts_seen[1])

    def test_build_grpo_profile(self):
        from agent_framework.pilots.grpo_loop.bench_driver import _build_grpo_profile

        timings = {
            "rollout": [20.0, 4.0, 4.0, 4.0],
            "train_step": [21.0, 4.8, 4.8, 4.8],
            "logps": [0.2, 0.1, 0.1, 0.1],
            "optim": [0.2, 0.2, 0.2, 0.2],
        }
        history = [{"reward": 1.2, "entropy": 0.3, "completions/mean_length": 256.0}]
        prof, steady = _build_grpo_profile(timings, history, "Adafactor", [1, 3, 5, 7])
        self.assertEqual(len(steady), 3)
        self.assertAlmostEqual(prof["steady_rollout_s"], 4.0)
        self.assertAlmostEqual(prof["steady_fwd_bwd_s"], 0.8)
        self.assertAlmostEqual(prof["steady_optim_s"], 0.2)
        self.assertAlmostEqual(prof["rollout_pct"], 80.0)
        self.assertEqual(prof["embed_hooks_per_step"], [1, 3, 5, 7])

    def test_parse_proposal_accepts_null_single_file_fields_and_wrapped_payload(self):
        from agent_framework.pilots.grpo_loop.loop import _parse_proposal_payload

        p1 = _parse_proposal_payload({
            "action": "propose",
            "proposal": {
                "name": "multi-null",
                "target_file": None,
                "edits": None,
                "diagnosis": None,
                "rationale": None,
                "file_edits": {"trl/models/utils.py": [{"old": "a", "new": "b"}]},
            },
        })
        self.assertEqual(p1.name, "multi-null")
        self.assertEqual(p1.target_file, "")
        self.assertEqual(p1.edits, [])
        self.assertEqual(list(p1.normalized_file_edits().keys()), ["trl/models/utils.py"])

    def test_gpu_free_memory_guard_stops_before_api_spend(self):
        from agent_framework.pilots.grpo_loop.evaluator import check_gpus_free

        nvidia_out = "0, 7722, 37736\n1, 12830, 32628\n"
        with patch("subprocess.check_output", return_value=nvidia_out):
            busy = check_gpus_free(("0", "1"), 24000.0)
            self.assertIsNotNone(busy)
            self.assertIn("GPU 0", busy)
            self.assertIn("GPU 1", busy)
            self.assertIsNone(check_gpus_free(("1",), 10000.0))

        called = []
        busy_spec = GrpoWorkloadSpec(
            "model", "train", str(self.repo), sys.executable,
            mode="grpo-trainer", devices=("0",), min_free_mem_mib=24000.0,
        )
        with patch("subprocess.check_output", return_value=nvidia_out):
            res = run_grpo_loop(
                busy_spec, self.work / "busy",
                lambda *a: called.append(a),
                config=GrpoLoopConfig(max_rounds=2),
            )
        self.assertEqual(called, [])
        self.assertEqual(res.rounds_run, 0)
        self.assertTrue(res.termination.startswith("gpu_busy_external:"))
