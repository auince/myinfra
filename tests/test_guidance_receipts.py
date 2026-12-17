"""Delivery, adoption and measured outcomes have independent evidence."""

import json
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework import director_chat as chat, studio_data
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.pilots import unified_loop as loop
from agent_framework.pilots.grpo_loop import loop as grpo
from agent_framework.pilots.proposal_api import request_patch
from agent_framework.pilots.transformers_loop import evaluator, loop as tf
from agent_framework.task_registry import GenericWorkloadSpec


class GuidanceEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.work = self.root / "task"

    def test_invalid_or_unseen_guidance_never_consumes_queued_messages(self):
        first = chat.append_message(self.work, "user", "ready")
        context = dict(round=1, node_id="A1")
        chat.peek_guidance(self.work, context)
        late = chat.append_message(self.work, "user", "not delivered yet")
        for bad in (first["id"], [late["id"]], [first["id"]] * 2, [None], None):
            with self.subTest(selection=bad), self.assertRaises(ValueError):
                chat.guidance_receipt(context, bad)
        attempts = iter([dict(adopted_guidance_ids=[late["id"]]), dict(name="ok")])
        proposal, receipt = request_patch(lambda ctx: next(attempts), context, [])
        self.assertEqual(proposal, {"name": "ok"})
        self.assertEqual(receipt.adopted, ())
        with self.assertRaises(ValueError):
            chat.commit_guidance(self.work, dict(round=1, node_id="A2"), receipt)
        self.assertEqual(chat.pending_guidance(self.work), [first, late])

    def test_concurrent_siblings_preserve_distinct_adoptions_and_receipts(self):
        message = chat.append_message(self.work, "user", "one suggestion")
        key = message["id"]
        rows = [dict(node_id=f"A{idx}", round=idx) for idx in range(1, 4)]
        receipts = [chat.guidance_receipt(dict(row, user_guidance=[message]), [key]) for row in rows]
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda i: chat.commit_guidance(self.work, rows[i], receipts[i]), (2, 0, 1, 1)))
        self.assertFalse(chat.pending_guidance(self.work))
        self.assertEqual(len(chat.list_messages(self.work)[0]["adoptions"]), 3)
        self.assertEqual(studio_data.task_chat(self.work)[0]["status"], "adopted")
        passed = dict(status="PASS", correctness_ok=True, speedup=1.25)
        rows[0].update(status="PASS", stage1_screen=passed, stage2_realistic=passed)
        rows[1].update(status="REJECT", stage1_screen=passed, stage2_realistic=dict(status="REJECT"))
        rows[2].update(status="INVALID", gpu_attempted=True, stage1_screen=None)
        result, = studio_data.task_chat(self.work, rows)
        self.assertEqual(result["status"], "verified")
        self.assertEqual([(ref["node_id"], ref["status"]) for ref in result["guidance_branches"]],
                         [("A1", "verified"), ("A2", "executed"), ("A3", "adopted")])
        for mismatch in (dict(node_id="A4"), dict(round=8), dict(adopted_guidance_ids=["someone_else"]),
                         dict(adopted_guidance_ids=None)):
            stale = dict(rows[0], **mismatch)
            self.assertEqual(studio_data.task_chat(self.work, [stale])[0]["status"], "adopted")
        for result in (None, dict(status="INVALID"), dict(status="PASS", correctness_ok=False)):
            stage = dict(rows[0], stage2_realistic=result)
            self.assertEqual(studio_data.task_chat(self.work, [stage])[0]["status"], "executed")

    def test_legacy_application_is_only_delivery(self):
        message = chat.append_message(self.work, "user", "old suggestion")
        chat.mark_guidance_applied(self.work, [message["id"]], round_idx=1, node_id="A1")
        passed = dict(status="PASS", correctness_ok=True)
        row = dict(node_id="A1", round=1, status="PASS", stage1_screen=passed, stage2_realistic=passed,
                   adopted_guidance_ids=[message["id"]])
        output, = studio_data.task_chat(self.work, [row])
        self.assertEqual(output["status"], "delivered")
        self.assertNotIn("guidance_branches", output)


class PilotGuidanceTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.repo = self.root / "repo"
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.enterContext(patch.object(GpuPowerMonitor, "_sample", return_value=None))
        for mod in (tf, grpo):
            self.enterContext(patch.object(mod, "record_run_snapshot", return_value={}))
        for package in ("sample", "transformers", "trl"):
            directory = self.repo / package
            directory.mkdir(parents=True)
            (directory / "__init__.py").touch()
            (directory / "step.py").write_text("def step(x):\n    return x * 1\n")

    def run_pilot(self, package, failure=None):
        work = self.root / f"{package}-{failure}"
        target = f"{package}/step.py"
        first = chat.append_message(work, "user", "first guidance")
        chat.append_message(work, "user", "delivery only")
        late = None

        def respond(config, prompt, trace):
            nonlocal late
            ctx = json.loads(prompt.splitlines()[-1])
            if "node_id" not in ctx:
                late = chat.append_message(work, "user", "arrived during planning")
                return json.dumps(dict(action="branch", parent_id="base", reason="test",
                                       branches=[dict(focus="step", hypothesis="copy", instructions="reduce")]))
            self.assertEqual([m["id"] for m in ctx["user_guidance"]][::2], [first["id"], late["id"]])
            if failure == "json":
                return "{"
            old = "not an anchor" if failure == "overlay" else "x * 1"
            return json.dumps(dict(name="copy", adopted_guidance_ids=[first["id"], late["id"]],
                                   file_edits={target: [dict(old=old, new="x")]}))

        def decode(settings, directory, overlay, **kwargs):
            return evaluator.TransformersMeasurement(
                110 if overlay else 100, [[1] * settings.max_new_tokens] * settings.num_prompts,
                1, 2, 10, "torch.float16", "0" * 64, str((overlay or self.repo) / "transformers/__init__.py"),
                peak_by_device_mib={"cuda:0": 10}, placement={"": "cuda:0"}, from_driver=True, device="cuda:0")

        def train(path):
            return grpo.GrpoMeasurement(110 if path else 100, 10, 10, 1, [1] * 4, 4,
                                        device="cuda:0", dtype="torch.bfloat16", grad_norm=1)

        with patch.object(loop.transport, "complete", respond), patch.object(tf, "run_transformers_subprocess", decode):
            if package == "sample":
                loop.run_unified_loop(
                    GenericWorkloadSpec(self.repo, package), work, self.root, max_rounds=1, targets=(target,),
                    snapshot_fn=lambda *args, **kw: {}, measure_fn=lambda *args, **kw: dict(
                        status="PASS", reasons=[], correctness_ok=True, speedup=1.1))
            elif package == "transformers":
                spec = evaluator.TransformersWorkloadSpec("", "", str(self.repo), min_free_mem_mib=0)
                tf.run_transformers_loop(spec, work, self.root, max_rounds=1, targets=(target,))
            else:
                spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="grpo-trainer")
                config = grpo.GrpoLoopConfig(max_rounds=1, confirm_steps=4, director_retries=0, target_files=(target,))
                grpo.run_grpo_loop(spec, work, config_dir=self.root, config=config, run_trial_fn=train)
        raw = (work / "journal.jsonl").read_text()
        self.assertNotIn("first guidance", raw)
        self.assertNotIn("arrived during planning", raw)
        detail = studio_data.detail(package, work, None, [])
        return json.loads(raw), detail["chat"]

    def test_all_pilots_bind_only_explicit_ids_to_the_evaluated_branch(self):
        for package in ("sample", "transformers", "trl"):
            with self.subTest(package=package):
                row, messages = self.run_pilot(package)
                self.assertEqual(row["adopted_guidance_ids"], [messages[0]["id"], messages[2]["id"]])
                self.assertEqual([m["status"] for m in messages], ["verified", "delivered", "verified"])
                for msg in messages[::2]:
                    branch, = msg["guidance_branches"]
                    self.assertEqual((branch["node_id"], branch["round"]), (row["node_id"], row["round"]))

    def test_bad_responses_and_failed_overlays_do_not_claim_adoption(self):
        for package in ("sample", "transformers", "trl"):
            for failure in ("json", "overlay"):
                with self.subTest(package=package, failure=failure):
                    row, messages = self.run_pilot(package, failure)
                    self.assertNotIn("adopted_guidance_ids", row)
                    self.assertEqual([m["status"] for m in messages], ["delivered", "delivered", "queued"])
