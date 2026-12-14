"""Offline layer traversal. No provider connection, candidate import or device execution."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import audit, council, layers
from agent_framework.pilots.kernel_loop.coordinator import Ledger
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import save, sha

KEYS = ["logic", "semantics", "graph", "subgraph", "operator", "hardware"]
TARGETS = [
    "vllm/v1/core/sched/scheduler.py",
    "vllm/model_executor/models/model.py",
    "vllm/compilation/plan.py",
    "vllm/model_executor/layers/fused.py",
    "vllm/model_executor/layers/activation.py",
    "vllm/v1/worker/device.py",
]


def order(action, *evidence):
    control = action in ("stop", "advance")
    item = {
        "action": action,
        "parents": [] if control else ["root"],
        "count": 0 if control else 1,
        "reason": "synthetic observations",
        "instructions": "" if control else "inspect this layer",
    }
    if evidence:
        item["evidence"] = list(evidence)
    return item


def node(key, decision, status, replayed=True):
    return {
        "node_id": key,
        "decision_id": decision,
        "status": status,
        "review": {"status": status, "replayed": replayed} if replayed is not None else None,
    }


class LayerGates(unittest.TestCase):
    def setUp(self):
        self.data = {
            "decisions": [
                {"decision_id": "d1", "action": "continue"},
                {"decision_id": "d2", "action": "advance", "evidence": ["prior"]},
                {"decision_id": "d3", "action": "brainstorm"},
            ],
            "nodes": [
                node("root", None, "BASELINE", None),
                node("old", None, "PASS"),
                node("prior", "d1", "REJECT"),
            ],
        }

    def test_cli_has_enough_default_budget_to_traverse_every_layer(self):
        base = ["council", "C4", "--site", "site", "dev", "F1", "--config", "cfg"]
        for flags, expected in [
            ([], 8 * len(KEYS)),
            (["--flat"], 4),
            (["--budget", "3"], 3),
            (["--budget", "0"], 0),
        ]:
            with (
                self.subTest(flags=flags),
                patch("sys.argv", base + flags),
                patch.object(council.os, "umask"),
                patch.object(council, "run") as run,
            ):
                council.main()
                self.assertEqual(run.call_args.args[5], expected)
                self.assertEqual(run.call_args.kwargs["layered"], "--flat" not in flags)

    def test_history_and_earlier_layers_cannot_close_this_layer(self):
        stage = layers.stage_view(self.data, TARGETS)
        self.assertEqual(
            (stage["position"], stage["key"], stage["closed"]), (2, "semantics", ["logic"])
        )
        self.assertEqual(stage["streak"], 0)
        self.assertEqual(stage["measured"], [])
        state = layers.annotate(self.data)
        self.assertEqual([n["layer"] for n in state["nodes"]], ["baseline", "history", "logic"])
        for key in ("root", "old", "prior", "unknown", "scope"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                layers.gate(stage, order("advance", key))

    def test_only_current_replays_count_and_pass_resets_streak(self):
        self.data["nodes"].extend(
            [
                node("first", "d3", "REJECT"),
                node("passed", "d3", "PASS"),
                node("second", "d3", "REJECT"),
                node("bad", "d3", "INVALID", None),
                node("build", "d3", "BUILD_REJECT", None),
                node("unconfirmed", "d3", "PASS", False),
                node("missing", "d3", "REJECT", None),
            ]
        )
        stage = layers.stage_view(self.data, TARGETS)
        self.assertEqual(stage["measured"], ["first", "passed", "second"])
        self.assertEqual(stage["failed"], ["bad", "build", "unconfirmed", "missing"])
        self.assertEqual(stage["streak"], 1)
        layers.gate(stage, order("advance", "passed", "second"))
        for proof in ([], ["prior", "passed"], ["scope"], *([k] for k in stage["failed"])):
            with self.subTest(proof=proof), self.assertRaises(ValueError):
                layers.gate(stage, order("advance", *proof))
        with self.assertRaises(ValueError):
            layers.gate(stage, order("stop", "passed"))

    def test_completion_order_not_dispatch_order(self):
        self.data["nodes"].extend(
            [
                dict(node("slower", "d3", "PASS"), outcome_seq=4),
                dict(node("faster", "d3", "REJECT"), outcome_seq=3),
            ]
        )
        stage = layers.stage_view(self.data, TARGETS)
        self.assertEqual(stage["measured"], ["faster", "slower"])
        self.assertEqual(stage["streak"], 0)

    def test_pending_trial_blocks_a_new_round(self):
        self.data["nodes"].extend(
            [node("ok", "d3", "PASS"), node("pending", "d3", "UNTESTED", None)]
        )
        with self.assertRaisesRegex(ValueError, "pending"):
            layers.stage_view(self.data, TARGETS)

    def test_empty_scope_must_be_explicit_and_cannot_dispatch(self):
        stage = layers.stage_view(self.data, [TARGETS[0]])
        self.assertEqual(stage["eligible_files"], [])
        layers.gate(stage, order("advance", "scope"))
        for directive in (
            order("advance"),
            order("advance", "old"),
            order("continue"),
            order("stop", "scope"),
            order("advance", "scope", "prior"),
        ):
            with self.subTest(action=directive), self.assertRaises(ValueError):
                layers.gate(stage, directive)

    def test_final_layer_cannot_advance(self):
        data = {
            "decisions": [{"action": "advance", "decision_id": f"d{i}"} for i in range(5)],
            "nodes": [],
        }
        stage = layers.stage_view(data, [])
        self.assertEqual((stage["key"], stage["next"]), ("hardware", ""))
        layers.gate(stage, order("stop", "scope"))
        with self.assertRaises(ValueError):
            layers.gate(stage, order("advance", "scope"))
        data["decisions"].append({"action": "advance", "decision_id": "extra"})
        with self.assertRaises(ValueError):
            layers.annotate(data)


# Replay in a fresh Python process, using the test's plan as the sole verdict input.
CHECKER = """
import json, sys
from pathlib import Path
assert len(sys.argv) == 5
data = json.loads(Path(sys.argv[1]).read_bytes())["fixture"]
print(json.dumps(data))
sys.exit(0 if data["status"] == "PASS" else 1)
"""


class LayeredCouncil(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.dest = self.root / "D1"
        self.site = Site(self.root / "sites" / "one", "one", "B1", "")
        folder = self.site.root / self.site.observation
        folder.mkdir(parents=True)
        save(folder / "profile.json", {"kernels": [], "pct": {}})
        save(
            folder / "observation.json",
            {
                "inputs": {},
                "profile_sha256": sha(folder / "profile.json"),
                "baseline": "UB1",
            },
        )
        self.judge = self.site.root / "judge.py"
        self.judge.write_text(CHECKER)
        self.index = {}
        for file in TARGETS:
            location = self.root / "vllm" / file
            location.parent.mkdir(parents=True, exist_ok=True)
            location.write_text("a")
            self.index[file] = sha(location)
        self.stages = []
        self.jobs = []

    def respond(self, config, prompt, out):
        role = json.loads((out / "role.json").read_bytes())["role"]
        state = json.loads(prompt.strip().splitlines()[-1])
        if role == "director":
            stage = state["stage"]
            self.stages.append(stage)
            if not stage["eligible_files"]:
                return json.dumps(order("advance" if stage["next"] else "stop", "scope"))
            if stage["measured"]:
                return json.dumps(order("advance" if stage["next"] else "stop", *stage["measured"]))
            return json.dumps(order("continue"))
        self.assertEqual(role, "optimizer")
        stage = self.stages[-1]
        brief = json.loads((out.parent / "lineage.json").read_bytes())["brief"]
        self.assertEqual(brief["stage"], stage)
        self.assertEqual(state["catalog"], stage["eligible_files"])
        name = TARGETS[stage["position"] - 1]
        self.assertIn(name, state["catalog"])
        if "source" in state:
            self.assertEqual(state["source"], {name: "a"})
            data = {"action": "edit", "file": name, "edits": [{"old": "a", "new": "b"}]}
        else:
            data = {"action": "read", "files": [name]}
        data.update(diagnosis="fixture observation", rationale="fixture change")
        save(out / "proposal.json", {"text": json.dumps(data)})
        return json.dumps(data)

    def evaluate(self, site, job):
        key, work, decision = job
        self.jobs.append(key)
        # Supply synthetic site artifacts. The production replay and patch binding still run.
        build, proof = site.root / ("build-" + key), site.root / ("proof-" + key)
        build.mkdir()
        proof.mkdir()
        (build / "edited.py").write_text("b")
        (build / "candidate.patch").write_text("synthetic " + key)
        source = sha(build / "edited.py")
        save(
            build / "build.json",
            {
                "source_sha256": source,
                "file": decision["file"],
                "patch_sha256": sha(build / "candidate.patch"),
            },
        )
        passed = len(self.jobs) % 2 == 0
        status = "PASS" if passed else "REJECT"
        verdict = {
            "status": status,
            "baseline_tps": 100,
            "candidate_tps": 110 if passed else 100,
            "speedup": 1.1 if passed else 1,
            "threshold": 1.02,
            "fixture_id": key,
        }
        save(proof / "plan.json", {"candidate_sha256": source, "fixture": verdict})
        for role in ("b1", "c", "b2"):
            save(proof / (role + ".json"), {})
        save(proof / "verdict.json", verdict)
        row = {
            "label": key,
            "status": status,
            "reasons": [] if passed else ["insufficient_speedup"],
        }
        return key, work, decision, site.root, row

    def exercise(self, *, budget=7):
        with (
            redirect_stdout(StringIO()),
            patch.object(council, "complete", side_effect=self.respond),
            patch.object(council, "inspect_baseline", return_value={"status": "READY", "tps": 100}),
            patch.object(council, "catalog", return_value=self.index),
            patch.object(council, "prebuild", side_effect=lambda item, *a: item),
            patch.object(council, "evaluate", side_effect=self.evaluate),
            patch.object(audit, "JUDGE_SHA256", sha(self.judge)),
        ):
            council.run(self.dest, [self.site], self.root / "config", [], 1, budget, layered=True)
        return json.loads((self.dest / "summary.json").read_bytes())

    def test_all_six_layers_dispatch_replay_advance_and_stop(self):
        summary = self.exercise()
        self.assertEqual([s["key"] for s in self.stages], [k for k in KEYS for _ in range(2)])
        self.assertEqual((summary["state"], summary["termination"]), ("stopped", "director"))
        self.assertEqual(summary["used"], 6)
        self.assertEqual(summary["costs"]["calls"], 24)
        self.assertEqual(summary["closed_layers"], KEYS[:-1])
        self.assertEqual(summary["current_layer"], KEYS[-1])
        self.assertEqual([n["layer"] for n in summary["nodes"]], ["baseline", *KEYS])
        for i, node_row in enumerate(summary["nodes"][1:]):
            before, after = self.stages[2 * i : 2 * i + 2]
            self.assertEqual(before["position"], i + 1)
            self.assertEqual(before["closed"], KEYS[:i])
            self.assertEqual(before["measured"], [])
            self.assertEqual(after["measured"], [self.jobs[i]])
            self.assertEqual(node_row["files"], [TARGETS[i]])
            self.assertEqual(node_row["status"], "REJECT" if i % 2 == 0 else "PASS")
            self.assertTrue(node_row["review"]["replayed"])
            self.assertEqual(
                node_row["review"]["verdict_sha256"],
                sha(self.site.root / ("proof-" + self.jobs[i]) / "verdict.json"),
            )
            transition = summary["decisions"][2 * i + 1]
            self.assertEqual(transition["evidence"], [self.jobs[i]])
            self.assertEqual(transition["action"], "advance" if i < 5 else "stop")
        with Ledger(self.dest / "tree.db", self.dest.name) as reopened:
            state = layers.annotate(reopened.snapshot())
        for key in ("closed_layers", "current_layer", "nodes", "decisions"):
            self.assertEqual(state[key], summary[key])

    def test_empty_catalog_walks_scope_without_fabricating_results(self):
        self.index.clear()
        summary = self.exercise(budget=1)
        self.assertEqual([stage["key"] for stage in self.stages], KEYS)
        self.assertEqual((summary["used"], self.jobs), (0, []))
        self.assertEqual(len(summary["nodes"]), 1)
        self.assertTrue(all(d["evidence"] == ["scope"] for d in summary["decisions"]))
        self.assertEqual(summary["state"], "stopped")

    def test_invalid_replay_does_not_advance(self):
        self.judge.write_text(
            CHECKER.replace(
                "print(json.dumps(data))", "print(json.dumps(dict(data, fixture_id='drift')))"
            )
        )
        with self.assertRaisesRegex(ValueError, "verdict drift"):
            self.exercise()
        with Ledger(self.dest / "tree.db", self.dest.name) as reopened:
            state = layers.annotate(reopened.snapshot())
        self.assertEqual(state["closed_layers"], [])
        self.assertEqual(state["nodes"][-1]["status"], "UNTESTED")
        with self.assertRaisesRegex(ValueError, "pending"):
            layers.stage_view(state, self.index)
