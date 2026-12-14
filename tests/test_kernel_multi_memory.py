"""Replay synthetic joint measurements and keep one lesson per complete candidate."""

import copy
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import council, memory, recall
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.materialize import materialize_many
from agent_framework.pilots.kernel_loop.observe import save, sha

A, B = "vllm/compilation/first.py", "vllm/v1/worker/second.py"
LABEL = "c100001r1"
EMPTY = {"run_id": "C2", "decisions": [], "nodes": []}


class JointMemory(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.home / "vllm"
        self.root = self.home / "artifacts" / "site"
        self.root.mkdir(parents=True)
        self.site = Site(self.root, "fixture", "F1", "UBF1")
        self.reply = self.root / (LABEL + ".json")
        self.work = self.home / "C1/C100001"
        self.build = self.root / ("build-" + LABEL)
        self.proof = self.root / ("proof-" + LABEL)
        self.decision = {
            "action": "edit",
            "diagnosis": "optimizer only",
            "rationale": "joint change",
            "changes": [
                {"file": B, "edits": [{"old": "second(x)", "new": "reshape(x)"}]},
                {"file": A, "edits": [{"old": "first(x)", "new": "pack(x)"}]},
            ],
        }
        self.index = {}
        for name, op in ((A, "first"), (B, "second")):
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"def compute(x):\n    return {op}(x)  # NEVER_CODE\n")
            self.index[name] = sha(path)
        checkout = self.root / ("checkout-" + LABEL)
        for args in (
            ["init", "-q"],
            ["add", "vllm"],
            ["commit", "-qm", "base"],
            ["clone", "-q", "--local", "--no-hardlinks", ".", str(checkout)],
        ):
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=Fixture",
                    "-c",
                    "user.email=fixture@localhost",
                    "-c",
                    "commit.gpgSign=false",
                    "-c",
                    "core.hooksPath=/dev/null",
                    *args,
                ],
                cwd=self.source,
                check=True,
            )
        self.meta = materialize_many(
            checkout, self.decision["changes"], self.build, index=self.index
        )
        self.bind_response()

    def bind_response(self):
        req = self.work / "round1-call2"
        req.mkdir(parents=True, exist_ok=True)
        self.reply.write_text(json.dumps({"text": json.dumps(self.decision)}))
        (req / "proposal.json").write_bytes(self.reply.read_bytes())
        self.meta["response_sha256"] = sha(self.reply)
        (self.build / "build.json").write_text(json.dumps(self.meta))
        (self.work / "decision1.json").write_text(
            json.dumps(
                {
                    "request": req.name,
                    "decision": self.decision,
                    "response_sha256": sha(self.reply),
                }
            )
        )

    def packet(self, status="REJECT", proof="a" * 64):
        verdict = {"replayed": True, "status": status, "verdict_sha256": proof}
        node = {
            "node_id": LABEL,
            "decision_id": "d1-1",
            "parents": ["root"],
            "history": False,
            "status": status,
            "review": verdict,
            "files": [A, B],
            "metrics": {"speedup": 1.01, "threshold": 1.02},
            "reasons": ["insufficient_speedup"] if status == "REJECT" else [],
        }
        state = {
            "run_id": "C1",
            "decisions": [{"decision_id": "d1-1", "layer": "graph", "action": "continue"}],
            "nodes": [node],
        }
        record = {
            "revision": LABEL,
            "files": [A, B],
            "source_sha256": self.meta["source_sha256"],
            "sha256": self.meta["patch_sha256"],
            "diff": "NEVER_PATCH",
            "technique": memory.bound_change(self.root, LABEL, self.meta),
        }
        return state, {LABEL: record}

    def deliver(self, *packets, index=None):
        index = self.index if index is None else index
        stage = {"key": "graph", "eligible_files": sorted(index)}
        return memory.deliveries(EMPTY, {}, packets, stage, index)

    def test_whole_bundle_has_one_proof_and_no_per_file_speedup(self):
        packet = self.packet()
        director, worker = self.deliver(packet, packet)
        self.assertEqual(director.read("director")["lessons"][0]["measured"], 1)
        self.assertNotIn("optimizer only", director.payload)
        self.assertNotIn("reshape", director.payload)
        self.assertNotIn("NEVER_", director.payload + worker.payload)
        (lesson,) = worker.read("optimizer")["lessons"]
        self.assertEqual(lesson["files"], [A, B])
        self.assertEqual(lesson["use"], "counterexample")
        self.assertEqual(lesson["observations"], 1)
        self.assertEqual(lesson["edits"], 2)
        self.assertEqual(
            lesson["parts"],
            [
                {"file": A, "edits": 1, "added": {"pack": 1}, "removed": {"first": 1}},
                {"file": B, "edits": 1, "added": {"reshape": 1}, "removed": {"second": 1}},
            ],
        )
        _, conflicting = self.deliver(packet, self.packet(status="PASS", proof="b" * 64))
        (lesson,) = conflicting.read("optimizer")["lessons"]
        self.assertEqual((lesson["use"], lesson["observations"]), ("conflicting", 2))

    def test_no_partial_delivery_after_scope_or_digest_drift(self):
        packet = self.packet()
        for index in ({A: self.index[A]}, {**self.index, B: "f" * 64}):
            _, worker = self.deliver(packet, index=index)
            self.assertEqual(worker.receipt()["records"], 0)
        for case in ("source", "partial", "wrong_layer", "unreviewed", "ordering", "malformed"):
            state, records = copy.deepcopy(packet)
            record = records[LABEL]
            if case == "source":
                record["technique"]["parts"][1]["source_sha256"] = "f" * 64
            if case == "malformed":
                record["technique"]["parts"][1]["source_sha256"] = "invalid"
            if case == "partial":
                record["technique"]["parts"].pop()
            if case == "wrong_layer":
                state["decisions"][0]["layer"] = "subgraph"
            if case == "unreviewed":
                state["nodes"][0]["review"]["replayed"] = False
            if case == "ordering":
                record["files"].reverse()
            with self.subTest(case=case):
                _, worker = self.deliver((state, records))
                self.assertEqual(worker.receipt()["records"], 0)

    def test_sealed_joint_rows_require_explicit_file_limit_and_layered_mode(self):
        folder = self.work.parent
        with recall.Ledger(
            folder / "tree.db", "C1", limits={"calls": 5 + len(recall.LAYERS)}
        ) as ledger:
            shared = {"optimizer": "fixture", "principle": "fixture", "summary": "fixture"}
            ledger.add("root", parents=[], files=[], **shared)
            ledger.finish("root", status="BASELINE", metrics={"tps": 100})
            ledger.decide(
                "d1-1",
                {
                    "parents": ["root"],
                    "count": 1,
                    "action": "brainstorm",
                    "instructions": "fixture",
                    "reason": "fixture",
                },
            )
            ledger.add(LABEL, parents=["root"], files=[A, B], decision_id="d1-1", **shared)
            ledger.finish(LABEL, status="BUILD_REJECT", metrics={}, reasons=["unsupported import"])
            snapshot = ledger.snapshot()
        save(
            folder / "journal.jsonl", {"event": "director.finished", "reason": "budget", "jobs": 1}
        )
        path = folder / "summary.json"
        layered = recall.annotate(copy.deepcopy(snapshot))
        for state, settings in (
            (layered, {}),
            (layered, {"max_files": 1}),
            (layered, {"max_files": 4}),
            (layered, {"max_files": True}),
            (snapshot, {"max_files": 2}),
        ):
            path.write_text(
                json.dumps(dict(state, used=1, termination="budget", scheduling=settings))
            )
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                recall._sealed(folder)
        path.write_text(
            json.dumps(dict(layered, used=1, termination="budget", scheduling={"max_files": 2}))
        )
        _, rows = recall._sealed(folder)
        self.assertEqual(rows[0]["files"], [A, B])

    def test_rehashed_proposal_does_not_rewrite_a_previous_build(self):
        self.decision["changes"][0]["edits"][0]["new"] = "different(x)"
        self.bind_response()
        with self.assertRaises(ValueError):
            memory.bound_change(self.root, LABEL, self.meta)
        self.decision["changes"][0]["file"] = "vllm/v1/worker/different.py"
        self.bind_response()
        with self.assertRaises(ValueError):
            memory.bound_change(self.root, LABEL, self.meta)

    def test_missing_response_and_changed_second_file_rejected(self):
        damaged = dict(self.meta)
        del damaged["response_sha256"]
        with self.assertRaises(ValueError):
            memory.bound_change(self.root, LABEL, damaged)
        for path in (self.source / B, self.build / "edited" / B, self.reply):
            with self.subTest(path=path):
                data = path.read_bytes()
                path.write_bytes(data + b" ")
                with self.assertRaises(ValueError):
                    memory.bound_change(self.root, LABEL, self.meta)
                path.write_bytes(data)

    def evidence(self):
        self.proof.mkdir()
        (self.root / "judge.py").write_text("fixture")
        save(
            self.proof / "plan.json",
            {
                "base_sha256": self.meta["base_sha256"],
                "candidate_sha256": self.meta["source_sha256"],
                "workload_sha256": "work",
                "gpu_uuid": self.site.device,
                "judge_sha256": recall.JUDGE_SHA256,
            },
        )
        for role, task in zip(recall.ROLES, ("UBF1", "UCC100001R1", "URC100001R1"), strict=True):
            folder = self.root / "scratch" / task
            folder.mkdir(parents=True)
            save(folder / "run-context.json", {"attempt_id": task, "run_id": task})
            source = self.meta["source_sha256" if role == "c" else "base_sha256"]
            save(
                self.proof / (role + ".json"),
                {
                    "commit": self.meta["commit" if role == "c" else "base"],
                    "gpu_uuid": self.site.device,
                    "workload_sha256": "work",
                    "run_id": task,
                    "source_sha256": source,
                    "loaded_sha256": source,
                    "raw_sha256": {"run-context.json": sha(folder / "run-context.json")},
                },
            )
        metrics = {"candidate_tps": 101, "baseline_tps": 100, "speedup": 1.01, "threshold": 1.02}
        verdict = {
            **metrics,
            "status": "REJECT",
            "judge_sha256": recall.JUDGE_SHA256,
            "formal": False,
            "acceptance_eligible": False,
            "reasons": ["noise-adjusted threshold"],
            "evidence_sha256": {
                k: sha(self.proof / (k + ".json")) for k in ("plan", *recall.ROLES)
            },
        }
        save(self.proof / "verdict.json", verdict)
        self.enterContext(patch.object(council, "replay", return_value=verdict))
        self.row = {
            **metrics,
            "label": LABEL,
            "reasons": ["insufficient_speedup"],
            "turn": 1,
            "launched": True,
            "source_sha256": self.meta["source_sha256"],
            "status": "REJECT",
        }
        self.node = {
            "node_id": LABEL,
            "files": [A, B],
            "layer": "graph",
            "summary": "joint change",
            "principle": "optimizer only",
            **council.checked_trial(self.root, self.row),
        }

    def measured(self):
        return recall._measured(self.site, "UBF1", self.work, self.row, self.node, self.index)

    def test_replay_requires_every_file_on_current_layer_and_attested(self):
        self.evidence()
        result = self.measured()
        self.assertEqual(result["files"], [A, B])
        self.assertEqual(result["technique"]["edits"], 2)
        # In subgraph only the first file is eligible. In hardware only the second.
        for layer in ("subgraph", "hardware", "flat"):
            self.node["layer"] = layer
            with self.assertRaises(ValueError):
                self.measured()
        self.node["layer"] = "graph"
        self.index[B] = "f" * 64
        with self.assertRaises(ValueError):
            self.measured()
        del self.index[B]
        with self.assertRaises(ValueError):
            self.measured()

    def test_replay_rejects_rehashed_wrong_edits_and_collapsed_ledger(self):
        self.evidence()
        self.node["files"] = [A]
        with self.assertRaises(ValueError):
            self.measured()
        self.node["files"] = [A, B]
        self.decision["changes"][0]["edits"][0]["new"] = "first(x)"
        self.bind_response()
        with self.assertRaises(ValueError):
            self.measured()
