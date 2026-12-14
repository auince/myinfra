"""Offline coordinator tests. All results and proof references are synthetic."""

import json
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

from agent_framework.pilots.kernel_loop.coordinator import Ledger


def directive(*parents, action="continue", count=1):
    return {
        "action": action,
        "parents": list(parents),
        "reason": "测试分支",
        "instructions": "" if action == "stop" else "Verify the new candidate",
        "count": count,
    }


def definition(*parents):
    return {
        "optimizer": "agent-1",
        "parents": list(parents),
        "principle": "独立测量",
        "files": ["vllm/fixture.py"] if parents else [],
        "summary": "synthetic trial",
    }


def measured(index, *, status="PASS", speedup=1.1):
    return {
        "status": status,
        "metrics": {
            "baseline_tps": 100,
            "candidate_tps": 100 * speedup,
            "threshold": 1.02,
            "speedup": speedup,
        },
        "reasons": [] if status == "PASS" else ["ttft_budget_exceeded"],
        "review": {"status": status, "replayed": True, "verdict_sha256": f"{index:064x}"},
    }


def failure(status="BUILD_REJECT"):
    return {"status": status, "metrics": {}, "reasons": ["fixture failure"], "review": None}


class CoordinatorTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ledger.sqlite"
        self.db = Ledger(self.path, "test", limits={"calls": 2, "gpu_ms": 200})
        self.addCleanup(self.db.close)
        self.db.add("root", **definition())
        self.db.finish("root", status="BASELINE", metrics={"tps": 100})

    def test_import_restart_and_stable_replay(self):
        for n in range(10):
            result = measured(n, status="REJECT") if n < 6 else failure()
            self.db.import_trial(f"past{n}", **definition("root"), **result)
        view = self.db.snapshot()
        self.assertEqual(len(view["nodes"]), 11)
        self.assertEqual(view["no_gain_streak"], 10)
        self.assertEqual(view["state"], "running")
        self.assertTrue(all(node["history"] for node in view["nodes"][1:]))
        self.assertEqual(view["costs"]["calls"], 0)
        self.assertEqual(view["charge_count"], 0)
        self.assertEqual(self.path.stat().st_mode & 0o077, 0)
        self.db.close()
        with Ledger(self.path, "test") as reopened:
            result = measured(0, status="REJECT")
            result["metrics"] = dict(reversed(list(result["metrics"].items())))
            reopened.import_trial("past0", **definition("root"), **result)
            self.assertEqual(reopened.snapshot(), json.loads(json.dumps(view)))
            with self.assertRaises(ValueError):
                reopened.finish("past0", **measured(0))
            with self.assertRaises(ValueError):
                reopened.add("past0", **definition("root"))
            reopened.decide("resume", directive("past0"))
            with self.assertRaises(ValueError):
                reopened.import_trial("injected", **definition("root"), **measured(31))

    def test_merge_requires_its_own_measurement_and_replay(self):
        self.db.import_trial("a", **definition("root"), **measured(1))
        self.db.import_trial("b", **definition("root"), **measured(2, status="REJECT"))
        self.db.decide("mix", directive("a", "b", action="merge"))
        self.assertEqual(len(self.db.snapshot()["nodes"]), 3)
        with self.assertRaises(ValueError):
            self.db.add("child", **definition("b", "a"), decision_id="mix")
        self.db.add("child", **definition("a", "b"), decision_id="mix")
        node = self.db.snapshot()["nodes"][-1]
        self.assertEqual(node["status"], "UNTESTED")
        self.assertEqual(node["parents"], ["a", "b"])
        self.assertIsNone(node["review"])
        self.assertFalse(node["metrics"])
        self.assertFalse(node["history"])
        with self.assertRaises(ValueError):
            self.db.decide("reuse-child", directive("child"))
        with self.assertRaises(ValueError):
            self.db.finish("child", **measured(1))
        self.db.finish("child", **measured(3))
        self.db.decide("next", directive("child"))
        snapshot = self.db.snapshot()
        self.assertEqual(snapshot["nodes"][-1]["review"], measured(3)["review"])
        self.assertFalse(snapshot["formal"])
        self.assertFalse(snapshot["deployed"])

    def test_history_transaction_rolls_back_on_proof_reuse(self):
        self.db.import_trial("a", **definition("root"), **measured(1))
        with self.assertRaises(ValueError):
            self.db.import_trial("b", **definition("root"), **measured(1))
        self.assertEqual([n["node_id"] for n in self.db.snapshot()["nodes"]], ["root", "a"])

    def test_no_unknown_unfinished_failed_or_duplicate_parent(self):
        self.db.import_trial("build", **definition("root"), **failure())
        self.db.import_trial("bad", **definition("root"), **failure("INVALID"))
        self.db.decide("ok", directive("root"))
        self.db.add("pending", **definition("root"))
        for name in ("missing", "build", "bad", "pending"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.db.decide("bad-parent", directive("root", name, action="merge"))
        with self.assertRaises(ValueError):
            self.db.decide("duplicate", directive("root", "root", action="merge"))
        self.assertEqual(len(self.db.snapshot()["decisions"]), 1)

    def test_strict_decision_shape_and_authority(self):
        good = directive("root")
        for change in (
            {"action": "promote"},
            {"action": "merge"},
            {"parents": ["root", "other"]},
            {"parents": []},
            {"count": True},
            {"count": 0},
            {"count": 201},
            {"count": 1.0},
            {"instructions": " "},
            {"reason": None},
            {"score": 1},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.decide("invalid", good | change)
        with self.assertRaises(ValueError):
            self.db.add("unapproved", **definition("root"))
        self.db.decide("valid", directive("root", action="brainstorm", count=200))
        self.assertEqual(len(self.db.snapshot()["decisions"]), 1)

    def test_replays_do_not_increase_assignment_count(self):
        choice = directive("root", action="brainstorm", count=2)
        self.db.decide("ideas", choice)
        self.db.add("a", **definition("root"))
        self.db.decide("ideas", dict(reversed(list(choice.items()))))
        self.db.add("a", **definition("root"))
        self.db.add("b", **definition("root"))
        with self.assertRaises(ValueError):
            self.db.add("c", **definition("root"))
        with self.assertRaises(ValueError):
            self.db.decide("ideas", choice | {"count": 3})
        with self.assertRaises(ValueError):
            self.db.add("b", **(definition("root") | {"summary": "changed"}))
        self.assertEqual(
            [n["decision_id"] for n in self.db.snapshot()["nodes"]], [None, "ideas", "ideas"]
        )

    def test_stop_is_durable_but_outstanding_results_can_settle(self):
        self.db.decide("work", directive("root", count=2))
        self.db.add("a", **definition("root"))
        stop = directive(action="stop", count=0)
        self.db.decide("halt", stop)
        with Ledger(self.path, "test") as reopened:
            reopened.decide("halt", stop)
            reopened.finish("a", **failure())
            reopened.finish("a", **failure())
            self.assertEqual(reopened.snapshot()["state"], "stopped")
            with self.assertRaises(ValueError):
                reopened.add("b", **definition("root"))
            with self.assertRaises(ValueError):
                reopened.decide("again", directive("root"))

    def test_stagnation_uses_completion_order_without_stopping(self):
        self.db.decide("work", directive("root", count=4))
        for name in "abcd":
            self.db.add(name, **definition("root"))
        self.db.finish("d", **measured(4, speedup=1.3))
        self.db.finish("a", **failure())
        self.db.finish("b", **measured(2, speedup=1.2))
        self.db.finish("c", **measured(3, status="REJECT", speedup=1.5))
        view = self.db.snapshot()
        self.assertEqual(view["since_best"], 3)
        self.assertEqual(view["no_gain_streak"], 1)
        self.assertEqual(view["state"], "running")

    def test_no_synthetic_pass_or_untyped_numeric_evidence(self):
        self.db.decide("work", directive("root"))
        self.db.add("a", **definition("root"))
        good = measured(1)
        for change in (
            {"status": "BASELINE"},
            {"metrics": {}},
            {"reasons": ["failed"]},
            {"review": None},
            {"review": good["review"] | {"replayed": 1}},
            {"review": good["review"] | {"verdict_sha256": "unverified"}},
            {"review": good["review"] | {"status": "REJECT"}},
            *(
                {"metrics": good["metrics"] | {"speedup": v}}
                for v in (True, 0, float("nan"), float("inf"), -1)
            ),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.finish("a", **(good | change))
        with self.assertRaises(ValueError):
            self.db.finish("missing", **good)
        self.assertEqual(self.db.snapshot()["nodes"][-1]["status"], "UNTESTED")

    def test_invalid_source_paths_and_bad_ancestry(self):
        self.db.decide("work", directive("root"))
        for change in (
            {"files": ["../a"]},
            {"files": ["/a"]},
            {"files": ["a", "a"]},
            {"parents": ["a"]},
            {"parents": []},
            {"optimizer": ""},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.db.add("a", **(definition("root") | change))
        self.assertEqual(len(self.db.snapshot()["nodes"]), 1)

    def test_costs_are_atomic_bounded_and_idempotent(self):
        self.db.charge("req", calls=1, tokens=40, gpu_ms=100)
        self.db.charge("req", calls=1, tokens=40, gpu_ms=100)
        with self.assertRaises(ValueError):
            self.db.charge("req", calls=1)
        for changes in ({"calls": 2}, {"tokens": True}, {"tokens": -1}, {"gpu_ms": 101}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.db.charge("next", **changes)
        self.db.charge("next", calls=1, gpu_ms=100)
        state = self.db.snapshot()
        self.assertEqual(state["costs"], {"calls": 2, "tokens": 40, "gpu_ms": 200})
        self.assertEqual(state["charge_count"], 2)
        self.assertEqual(state["remaining"], {"calls": 0, "gpu_ms": 0})
        with self.assertRaises(ValueError):
            Ledger(self.path, "test", limits={"calls": 3})
        with self.assertRaises(ValueError):
            Ledger(self.path, "other")

    def test_connections_cannot_spend_the_same_slot_twice(self):
        self.db.decide("only", directive("root"))
        start = Barrier(2)

        def take(name):
            with Ledger(self.path, "test") as owned:
                start.wait(timeout=5)
                owned.charge("shared", calls=1)
                try:
                    owned.add(name, **definition("root"))
                except ValueError as exc:
                    self.assertIn("no matching approval", str(exc))
                    return False
                return True

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(list(pool.map(take, ("a", "b"))), [True, False])
        self.assertEqual(self.db.snapshot()["costs"]["calls"], 1)
        self.assertEqual(len(self.db.snapshot()["nodes"]), 2)

    def test_canonical_payload_and_independent_snapshot(self):
        decision = directive("root")
        self.db.decide("a", decision)
        state = self.db.snapshot()
        state["decisions"][0]["parents"].clear()
        state["limits"].clear()
        self.assertEqual(self.db.snapshot()["decisions"][0]["parents"], ["root"])
        self.assertEqual(self.db.snapshot()["limits"]["calls"], 2)
        reader = sqlite3.connect(self.path)
        self.addCleanup(reader.close)
        (encoded,) = reader.execute("SELECT data FROM decisions").fetchone()
        self.assertEqual(
            encoded, json.dumps(decision, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
