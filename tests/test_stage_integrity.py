"""Confirmation is a separate measurement, independent of screen workload size."""

from dataclasses import replace
import unittest

from agent_framework.pilots.grpo_loop.evaluator import GrpoWorkloadSpec
from agent_framework.pilots.grpo_loop.loop import GrpoLoopConfig
from agent_framework.pilots.transformers_loop.evaluator import TransformersWorkloadSpec
from agent_framework.pilots import stage_gate


class StageIntegrity(unittest.TestCase):
    def test_generation_size_does_not_disable_confirmation(self):
        for length in (511, 512, 2048):
            with self.subTest(length=length):
                inference = TransformersWorkloadSpec(
                    "model", "prompts", "source", min_new_tokens=length, max_new_tokens=length,
                    num_prompts=4, confirm_num_prompts=128)
                stage = inference.confirmation()
                self.assertIsNotNone(stage)
                self.assertEqual(stage.num_prompts, 128)
                self.assertGreaterEqual(stage.max_new_tokens, length)
                self.assertGreaterEqual(stage.min_new_tokens, length)
                self.assertFalse(stage.early_stop_steady)
                self.assertIsNone(replace(inference, confirm_max_new_tokens=0).confirmation())

    def test_training_independently_confirms_all_updates(self):
        for length in (128, 512, 2048):
            with self.subTest(length=length):
                training = GrpoWorkloadSpec("m", "d", "p", "python", mode="grpo-trainer",
                                            max_completion_length=length)
                config = GrpoLoopConfig(confirm_steps=16)
                stage = config.confirmation(training)
                self.assertIsNotNone(stage)
                self.assertEqual(stage.max_steps, 16)
                self.assertGreaterEqual(stage.max_completion_length, length)
                self.assertFalse(stage.early_stop_steady)
                self.assertIsNone(replace(config, confirm_completion_length=0).confirmation(training))

    def test_screen_alone_never_grants_promotion(self):
        screen = dict(status="PASS", correctness_ok=True, reasons=[], speedup=1.2)
        row = dict(**screen, stage1_screen=screen, stage2_realistic=None)
        self.assertFalse(stage_gate.confirmed_pass(row))
        self.assertEqual(row["status"], "SCREEN_ONLY")
        self.assertEqual(screen["status"], "PASS")
        for invalid in (dict(status="INVALID"), dict(status="REJECT"), dict(correctness_ok=False)):
            row = dict(**screen, stage1_screen=screen, stage2_realistic={**screen, **invalid})
            self.assertFalse(stage_gate.confirmed_pass(row))
        self.assertTrue(stage_gate.confirmed_pass(dict(
            **screen, stage1_screen=screen, stage2_realistic=screen.copy())))

    def test_stop_retry_lists_only_eligible_nodes_in_order(self):
        history = [dict(node_id=node, status="INVALID", reasons=["failed"]) for node in ("B", "A")]
        history.append(dict(node_id="C", status="PASS"))
        for plan in ({}, {"evidence_ids": ["A", "C"]}):
            with self.subTest(plan=plan), self.assertRaises(stage_gate.PrematureStop) as error:
                stage_gate.validate_stop_evidence(dict(plan, stop_kind="blocked"), history)
            self.assertEqual(str(error.exception),
                             "blocked requires explicit evidence_ids from eligible measurements or failures"
                             "; set \"evidence_ids\" to a non-empty subset of ['A', 'B']")
        with self.assertRaisesRegex(stage_gate.PrematureStop, "no eligible nodes for blocked yet"):
            stage_gate.validate_stop_evidence(dict(stop_kind="blocked"), [])

    def test_convergence_requires_explicit_confirmation(self):
        completed = dict(node_id="A2", stage1_screen=dict(status="PASS"), stage2_realistic=dict(status="PASS"))
        screened = dict(node_id="A1", stage1_screen=dict(status="REJECT"))
        for ids in (None, [], ["A1"], ["A1", "A2"]):
            with self.assertRaises(stage_gate.PrematureStop):
                stage_gate.validate_stop_evidence(dict(evidence_ids=ids), [screened, completed])
        stage_gate.validate_stop_evidence(dict(evidence_ids=["A2"]), [screened, completed])
        stage_gate.validate_stop_evidence(dict(stop_kind="screened", evidence_ids=["A1"]), [screened])
