"""CPU-only checks for preflight diagnostics and retry prompts."""

import json
import tempfile
import unittest
from pathlib import Path

from agent_framework.pilots.kernel_loop import observe, planner
from agent_framework.pilots.kernel_loop.materialize import explain_preflight


class PreflightHints(unittest.TestCase):
    def test_explain_preflight_identifies_forbidden_symbol(self):
        reason, hint = explain_preflight("x", [{"old": "x", "new": 'hasattr(x, "a")'}])
        self.assertEqual(reason, "unsupported symbol")
        self.assertIn("hasattr", hint)

    def test_explain_preflight_identifies_forbidden_import(self):
        reason, hint = explain_preflight("x", [{"old": "x", "new": "import os"}])
        self.assertEqual(reason, "unsupported import")
        self.assertIn("'os'", hint)

    def test_explain_preflight_allows_vllm_dispatch_types(self):
        imports = (
            "from vllm.model_executor.layers.rotary_embedding.base import RotaryEmbedding\n"
            "from vllm.model_executor.layers.linear import UnquantizedLinearMethod"
        )
        self.assertIsNone(explain_preflight("x", [{"old": "x", "new": imports}]))

    def test_explain_preflight_rejects_unsafe_imports(self):
        for statement, expected in (
            ("import os", "unsupported import"),
            ("from vllm.model_executor.layers.linear import eval", "unsafe imported name"),
        ):
            with self.subTest(statement=statement):
                reason, hint = explain_preflight("x", [{"old": "x", "new": statement}])
                self.assertEqual(reason, expected)
                self.assertIn(expected, hint)

    def test_explain_preflight_identifies_ambiguous_anchor(self):
        reason, hint = explain_preflight("x + x", [{"old": "x", "new": "y"}])
        self.assertEqual(reason, "anchor must occur exactly once")
        self.assertIn("surrounding", hint)

    def test_propose_logs_canonical_reason_and_passes_hint_to_next_step(self):
        name = "model.py"
        plan = dict(action="read", files=[name], diagnosis="inspect", rationale="read")
        edit = dict(action="edit", file=name, diagnosis="change", rationale="simplify")
        replies = iter([
            plan,
            dict(edit, edits=[dict(old="x", new='hasattr(x, "a")')]),
            dict(edit, edits=[dict(old="x", new="x + 1")]),
        ])
        prompts = []

        def ask(prompt, req):
            prompts.append(prompt)
            raw = json.dumps(next(replies))
            observe.save(req / "proposal.json", dict(text=raw))
            return raw

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            (work / name).write_text("x")
            planner.propose(
                work, work, {name: observe.sha(work / name)}, {}, {"kernels": []},
                [], 1, ask, staged=True, adaptive=True,
            )
            events = map(json.loads, (work / "journal.jsonl").read_text().splitlines())
            rejected, = [e for e in events if e["event"] == "agent.preflight_rejected"]
        self.assertEqual(rejected["reason"], "unsupported symbol")
        self.assertEqual(rejected["step"], 2)
        self.assertNotIn("hasattr", json.dumps(rejected))
        self.assertIn("hasattr", json.loads(prompts[2].splitlines()[-1])["error"])
