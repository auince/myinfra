"""Offline proposal budget, static checks and diagnostic privacy."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import observe, planner


class Feedback(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "model.py"
        self.source.write_text("a")
        self.read = dict(action="read", diagnosis="one", rationale="inspect", files=["model.py"])
        self.edit = dict(
            action="edit",
            diagnosis="two",
            rationale="change",
            file="model.py",
            edits=[dict(old="a", new="b")],
        )
        self.prompts = []

    def run_agent(self, *replies, adaptive=True):
        def ask(prompt, req):
            raw = json.dumps(replies[len(self.prompts)])
            self.prompts.append(prompt)
            observe.save(req / "proposal.json", dict(text=raw))
            return raw

        return planner.propose(
            self.root,
            self.root,
            {"model.py": observe.sha(self.source)},
            {},
            {"kernels": []},
            [],
            1,
            ask,
            staged=True,
            adaptive=adaptive,
        )

    def states(self):
        return [json.loads(p.splitlines()[-1]) for p in self.prompts]

    def test_repairs_invalid_edit_against_pristine_source(self):
        first = dict(self.edit, edits=[dict(old="a", new="import os # CANARY")])
        second = dict(self.edit, edits=[dict(old="a", new="CANARY = (")])
        decision, req = self.run_agent(self.read, first, second, self.edit)
        self.assertEqual(decision, self.edit)
        self.assertEqual(req.name, "round1-call4")
        states = self.states()
        self.assertEqual(
            [(s["step"], s["calls_left"]) for s in states], [(1, 4), (2, 3), (3, 2), (4, 1)]
        )
        self.assertEqual(states[2]["error"], "unsupported import")
        self.assertEqual(states[3]["error"], "invalid Python syntax")
        self.assertEqual(states[3]["source"], {"model.py": "a"})
        self.assertNotIn(
            "CANARY", "".join(self.prompts) + (self.root / "journal.jsonl").read_text()
        )
        self.assertEqual(self.source.read_text(), "a")

    def test_final_call_cannot_fetch_more_or_extend_budget(self):
        with patch.object(planner, "fetch", wraps=planner.fetch) as fetch:
            with self.assertRaises(planner.PreflightError) as caught:
                self.run_agent(*[self.read] * 4)
            self.assertEqual(caught.exception.reason, "agent decision budget exhausted")
            self.assertEqual(fetch.call_count, 3)
        self.assertIn("Final call", self.prompts[-1])
        self.assertNotIn("Request other files via read", self.prompts[-1])
        self.assertFalse((self.root / "round1-call5").exists())

    def test_no_pointless_final_call_without_attested_source(self):
        with self.assertRaisesRegex(ValueError, "budget exhausted"):
            self.run_agent(*[self.edit] * 3)
        self.assertEqual(len(self.prompts), 3)

    def test_bad_anchor_never_escapes_preflight(self):
        bad = dict(self.edit, edits=[dict(old="missing", new="x")])
        with self.assertRaises(planner.PreflightError) as caught:
            self.run_agent(self.read, bad, bad, bad)
        self.assertEqual(caught.exception.reason, "anchor must occur exactly once")
        self.assertEqual(self.states()[-1]["error"], "anchor must occur exactly once")

    def test_final_static_diagnostic_survives_memory_projection(self):
        syntax = dict(self.edit, edits=[dict(old="a", new="PRIVATE_CANARY = (")])
        blocked = dict(self.edit, edits=[dict(old="a", new="import os # PRIVATE_CANARY")])
        with self.assertRaises(planner.PreflightError) as caught:
            self.run_agent(self.read, syntax, syntax, blocked)
        self.assertEqual(caught.exception.reason, "unsupported import")
        reasons = [caught.exception.reason, "invalid Python syntax", "static validation failed"]
        row = planner._feedback(
            dict(status="BUILD_REJECT", reasons=reasons + ["PRIVATE_CANARY"]), {}
        )
        self.assertEqual(row["reasons"], reasons)
        self.assertNotIn("PRIVATE_CANARY", str(caught.exception) + "".join(self.prompts))

    def test_final_unknown_failure_never_enters_ledger_or_prompt(self):
        with patch.object(planner, "_guard", side_effect=ValueError("SENSITIVE_CANARY")):
            with self.assertRaises(planner.PreflightError) as caught:
                self.run_agent(self.read, self.edit, self.edit, self.edit)
        self.assertEqual(caught.exception.reason, "static validation failed")
        self.assertNotIn(
            "SENSITIVE_CANARY",
            str(caught.exception)
            + "".join(self.prompts)
            + (self.root / "journal.jsonl").read_text(),
        )
        for untrusted in ("SENSITIVE_CANARY", "output_mismatch", None, {}):
            self.assertEqual(planner.PreflightError(untrusted).reason, "static validation failed")

    def test_unrecognized_failure_is_redacted(self):
        with patch.object(planner, "_guard", side_effect=[ValueError("SENSITIVE_CANARY"), None]):
            self.run_agent(self.read, self.edit, self.edit)
        self.assertEqual(self.states()[2]["error"], "static validation failed")
        self.assertNotIn(
            "SENSITIVE_CANARY", "".join(self.prompts) + (self.root / "journal.jsonl").read_text()
        )

    def test_legacy_mode_preserves_original_protocol_and_build_check(self):
        with patch.object(planner, "_guard", side_effect=AssertionError("not expected")):
            self.run_agent(self.read, self.edit, adaptive=False)
        self.assertNotIn("calls_left", self.states()[0])
        self.assertNotIn("step", self.states()[1])
