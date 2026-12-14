"""Inspect the actual planner-to-transport boundary without network access."""

import json
import tempfile
import unittest
from pathlib import Path

from agent_framework.pilots.kernel_loop import observe, planner


class PlannerPrivacy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.name = "vllm/model_executor/layers/example.py"
        self.file = self.root / self.name
        self.file.parent.mkdir(parents=True)
        self.file.write_text("def f(hf_quantization_config):\n    return 1\n")
        self.prompts = []
        self.read = dict(action="read", diagnosis="诊断", rationale="理由", files=[self.name])
        self.edit = dict(
            action="edit",
            diagnosis="修改",
            rationale="理由",
            file=self.name,
            edits=[dict(old="return 1", new="return 2")],
        )

    def propose(self, *, base=None, trace=None, history=None, first=None):
        def ask(prompt, req):
            self.prompts.append(prompt)
            response = (first or self.read) if len(self.prompts) == 1 else self.edit
            observe.save(req / "proposal.json", response)
            return json.dumps(response)

        return planner.propose(
            self.root,
            self.root,
            {self.name: observe.sha(self.file)},
            base or {},
            trace or {"kernels": []},
            history or [],
            1,
            ask,
        )

    def state(self, step):
        prefix = planner.GOAL + (planner.PLAN if step == 0 else planner.EDIT)
        return json.loads(self.prompts[step].removeprefix(prefix))

    def test_unknown_fields_and_private_history_never_leave(self):
        private = "LOCAL_CANARY"
        base = dict(
            tps=198,
            private=private,
            ttft_p95_ms=2.1,
            server_mean_ms=dict(request_queue_time=1, raw=private),
        )
        kernel = dict(
            name="void ns::kernel<int, 2>(float*)", grid=[8, 1, 1], n=5, share=10.2, raw=private
        )
        trace = dict(
            kernels=[kernel] * 40,
            total_us=30,
            num_kernels=40,
            pct={"matmul": 66, private: 7},
            prompts=[private],
        )
        prior = dict(
            self.edit, diagnosis=private, rationale=private, edits=[dict(old=private, new=private)]
        )
        entry = dict(
            status="REJECT",
            launched=True,
            candidate_tps=190,
            reasons=["insufficient_speedup", private],
            prior_proposal=prior,
            runs={"c": {"tps": 190, "ids": [private]}, private: {"tps": 1}},
            artifacts={"new_symbols": [private]},
            paths=private,
        )
        history = [dict(entry, turn=n) for n in range(1, 5)]
        decision, _ = self.propose(
            base=base, trace=trace, history=history, first=dict(self.read, extra=private)
        )
        self.assertEqual(decision, self.edit)
        self.assertEqual(len(self.prompts), 2)
        self.assertNotIn(private, "".join(self.prompts))
        state = self.state(0)
        self.assertEqual(state["baseline"]["server_mean_ms"], {"request_queue_time": 1})
        self.assertEqual(state["baseline"]["ttft_p95_ms"], 2.1)
        self.assertEqual(state["profile"]["pct"], {"matmul": 66})
        self.assertEqual(len(state["profile"]["kernels"]), 36)
        self.assertEqual(state["profile"]["kernels"][0]["name"], kernel["name"])
        self.assertEqual([r["turn"] for r in state["feedback"]], [2, 3, 4])
        row = state["feedback"][0]
        self.assertEqual(row["reasons"], ["insufficient_speedup"])
        self.assertEqual(row["runs"], {"c": {"tps": 190}})
        self.assertEqual(row["file"], self.name)
        self.assertEqual(row["edit_count"], 1)
        self.assertNotIn("source", state)
        self.assertEqual(self.state(1)["source"][self.name], self.file.read_text())
        self.assertEqual(self.state(1)["plan"], self.read)
        self.assertEqual(history[0]["prior_proposal"]["diagnosis"], private)

    def test_nested_values_cannot_masquerade_as_metrics(self):
        secret = "LOCAL_CANARY"
        base = dict(tps={"text": secret}, requests=True, spread=float("nan"))
        trace = dict(
            num_kernels=secret,
            pct={"sampler": secret},
            kernels=[dict(grid=[secret], name="/home/" + secret, share={"x": secret}, n=2)],
        )
        entry = dict(
            turn=secret,
            launched=secret,
            status=secret,
            reasons=[{"secret": secret}],
            prior_proposal={"file": secret},
            runs={"c": {"tps": secret}},
        )
        self.propose(base=base, trace=trace, history=[entry])
        self.assertNotIn(secret, "".join(self.prompts))
        self.assertEqual(self.state(0)["profile"]["kernels"], [{"n": 2}])
        self.assertNotIn("requests", self.state(0)["baseline"])

    def test_attested_source_is_scanned_before_sending(self):
        self.file.write_text('password = "LOCAL_CANARY"\n')
        with self.assertRaisesRegex(PermissionError, "^sensitive prompt content$"):
            self.propose()
        self.assertEqual(len(self.prompts), 1)
        self.assertNotIn("LOCAL_CANARY", self.prompts[0])
        self.assertNotIn("LOCAL_CANARY", (self.root / "journal.jsonl").read_text())
        self.assertFalse((self.root / "round1-call2").exists())

    def test_provider_prose_checked_before_reuse(self):
        with self.assertRaises(PermissionError):
            self.propose(first=dict(self.read, rationale="Bearer LOCAL_CANARY"))
        self.assertEqual(len(self.prompts), 1)

    def test_sensitive_symbol_blocked_before_first_request(self):
        with self.assertRaises(PermissionError):
            self.propose(trace={"kernels": [{"name": "sk-" + "a" * 40}]})
        self.assertFalse(self.prompts)

    def test_secret_and_private_path_patterns(self):
        for item in (
            '"OPENAI_API_KEY": "LOCAL_CANARY"',
            "-----BEGIN OPENSSH PRIVATE KEY-----",
            "https://user:password@example.org",
            "/data/user/private",
            "/Users/owner/.ssh/id_rsa",
            "github_pat_" + "1" * 32,
            "hf_" + "a" * 32,
        ):
            with self.subTest(item=item), self.assertRaises(PermissionError):
                planner._check_disclosure(item)
