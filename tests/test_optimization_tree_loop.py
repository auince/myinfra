"""Continuous scheduling only. Synthetic IDs, CPU-only fixtures, no provider or site."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
import time
import unittest
from uuid import uuid4

from agent_framework.optimization_tree import Budget, Continuous, Runtime, Tree, TreeError, site_lease


def point(label):
    return dict(proposal_id=label, hypothesis="fixture", risk="fixture", expected="fixture",
                validation="fixture", priority=1, change={"kind": "config", "key": "symbol", "value": label})


def batch(claim, labels="", *, outcome="proposed", parent=None, **kwargs):
    parent = parent or claim["context"]["root"]
    return dict(request_id=str(uuid4()), planning_id=claim["planning_id"], context_digest=claim["context_digest"],
                parent_node_id=parent["node_id"], parent_revision_id=parent["revision_id"],
                outcome=outcome, proposals=[point(k) for k in labels], **kwargs)


def review(claim, outcome=None, **kwargs):
    data = dict(request_id=str(uuid4()), analysis_id=claim["analysis_id"], node_id=claim["node_id"],
                result_digest=claim["result_digest"], proposals=[], **kwargs)
    if outcome:
        return dict(data, outcome=outcome)
    return dict(data, analysis=dict(findings="fixture", next_steps="fixture", decision="stop",
                                    evidence_ids=claim["context"]["result"]["evidence_ids"]))


def receipt(job, *, failed=False, score=1):
    revision = job["revision_id"] if job["node_id"] == "root" else "r" + job["proposal"]["proposal_id"]
    return dict(status="failed" if failed else "succeeded", revision_id=None if failed else revision,
                score=None if failed else score, evidence_ids=[job.get("evidence_id", job["attempt_id"])],
                summary="isolated fixture", gpu_seconds=0)


class ContinuousTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "state"
        self.options = dict(task_id="task", tree_id="tree", root_revision_id="r0",
                            root_run_id="baseline", root_attempt_id="attempt0",
                            goal="fixture", rules="isolated", workload="cpu", acceptance="fixture",
                            policy_version="v1", configs={"symbol": list("ABCD")}, repos=["fixture"],
                            budget=Budget(4, 3, 2, 2, 60, 60, 16), resources=(("x",), ("y",)),
                            run_seconds=8, analysis_seconds=8, continuous=Continuous("api", 0.03))

    def open(self, **options):
        self.options.update(options)
        self.tree = Tree(self.path, **self.options)
        self.api = self.tree.bind(actor_id="api", scopes={"read", "analyze", "propose"})
        self.ops = self.tree.bind(actor_id="ops", scopes={"control"})
        self.call = self.api.call

    def control(self, action):
        return self.ops.call("tree_control", dict(request_id=str(uuid4()), action=action))

    def status(self, **kwargs):
        return self.call("tree_status", kwargs)

    def claim(self, request_id=None):
        return self.call("tree_claim_analysis", {"request_id": request_id or str(uuid4())})["claim"]

    def extend(self, claim, index=2, request_id=None):
        key = claim.get("planning_id") or claim["analysis_id"]
        return self.call("tree_claim_analysis", dict(request_id=request_id or str(uuid4()),
                                                      continue_id=key, call_index=index))["continuation"]

    def authorize(self, claim, **overrides):
        args = dict(task_id="task", tree_id="tree", actor_id="api", revision_id="r0", repo_id="fixture",
                    continue_id=claim.get("planning_id") or claim["analysis_id"])
        return self.tree.authorize_source(**dict(args, **overrides))

    # These two helpers isolate failures between transaction boundaries in unit tests.
    def take(self):
        with self.tree._transaction() as ledger:
            return ledger.take_run()

    def seal(self, job, result=None):
        with self.tree._transaction() as ledger:
            ledger.seal(job["attempt_id"], result or receipt(job))

    def ready(self, **options):
        self.open(**options)
        self.seal(self.take())

    def test_root_in_tree_only_verified_receipt_unlocks_first_claim(self):
        with self.assertRaisesRegex(TreeError, "invalid_arguments"):
            Tree(self.path, **dict(self.options, baseline_score=1))
        self.open()
        self.assertIsNone(self.claim())
        self.assertEqual(self.status()["nodes"][0]["execution_state"], "queued")
        root = self.take()
        self.assertEqual((root["node_id"], root["run_id"], root["attempt_id"]), ("root", "baseline", "attempt0"))
        self.assertIsNone(root["proposal"])
        self.assertIsNone(self.tree.node_origin("root"))
        self.assertEqual(self.status()["budget"]["gpu_seconds"], 52)
        self.open()
        self.assertIsNone(self.take())
        self.assertIsNone(self.claim())
        for override, error in (({"revision_id": "wrong"}, "stale_revision"),
                                ({"evidence_ids": ["unbound"]}, "invalid_evidence")):
            with self.assertRaisesRegex(TreeError, error):
                self.seal(root, dict(receipt(root), **override))
            self.assertIsNone(self.claim())
        self.seal(root, dict(receipt(root), gpu_seconds=2))
        self.open()
        status = self.status()
        self.assertEqual(status["budget"]["gpu_seconds"], 58)
        self.assertEqual(status["budget"]["model_calls"], 16)
        self.assertEqual(status["budget"]["nodes"], 4)
        self.assertEqual(status["loop"]["phase"], "planning_pending")
        self.assertEqual([e["kind"] for e in status["events"]][-2:], ["sealed", "planning_pending"])
        self.assertEqual(self.claim()["kind"], "planning")

    def test_root_uncertain_then_definite_failure_fences_all_planning(self):
        self.open()
        first = self.take()
        self.tree._unknown(first["attempt_id"])
        self.open()
        self.assertEqual(self.status()["loop"]["unresolved_runs"], 1)
        self.assertIsNone(self.claim())
        self.assertIsNone(self.take())
        self.tree.reconcile(first["attempt_id"], None)
        retry = self.take()
        self.assertEqual(first["run_id"], retry["run_id"])
        self.assertNotEqual(first["attempt_id"], retry["attempt_id"])
        self.assertNotEqual(first["evidence_id"], retry["evidence_id"])
        self.seal(retry, receipt(retry, failed=True))
        self.assertEqual(self.status()["loop"]["reason"], "baseline_failed")
        self.assertIsNone(self.claim())
        self.assertEqual(self.status()["budget"]["model_calls"], 16)

    def test_initial_and_refill_compete_across_connections(self):
        self.ready()
        for turn in (1, 2, 3):
            gate = Barrier(4)

            def competing(i):
                t = Tree(self.path, **self.options)
                actor = t.bind(actor_id="api", scopes={"analyze", "propose"})
                gate.wait(timeout=3)
                return actor.call("tree_claim_analysis", {"request_id": f"turn{turn}-{i}"})["claim"]

            with ThreadPoolExecutor(max_workers=4) as pool:
                claims = list(pool.map(competing, range(4)))
            self.assertEqual(claims.count(None), 3)
            plan = next(c for c in claims if c)
            self.assertEqual(plan["round"], turn)
            self.assertEqual(len(plan["context"]["history"]), turn - 1)
            self.assertNotIn('"change":', json.dumps(plan))
            self.assertEqual(self.claim(f"turn{turn}-{claims.index(plan)}"), plan)
            identity = dict(version="optimization-tree-v1", task_id="task", tree_id="tree")
            encoded = json.dumps([identity, plan["planning_id"], turn, plan["context"]],
                                 ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            self.assertEqual(plan["context_digest"], sha256(encoded).hexdigest())
            args = batch(plan, "ABCD"[turn - 1])
            self.call("tree_propose", args)
            self.seal(self.take())
            claim = self.claim()
            self.assertEqual(claim["kind"], "analysis")
            self.call("tree_submit_analysis", review(claim))
            self.open()
            status = self.status()
            self.assertEqual(status["budget"]["model_calls"], 16 - turn * 2)
            self.assertEqual(status["loop"]["phase"], "planning_pending")
            self.assertEqual(status["loop"]["round"], turn + 1)
            self.assertEqual(len(status["nodes"]), turn + 1)

    def test_only_bound_api_no_free_proposal_or_forged_lease(self):
        self.ready()
        self.assertTrue(self.api.continuous and self.api.api_authorized)
        self.assertFalse(self.ops.api_authorized)
        for actor, scopes in (("other", {"propose", "analyze"}), ("api", {"analyze"})):
            bound = self.tree.bind(actor_id=actor, scopes=scopes)
            with self.assertRaisesRegex(TreeError, "unavailable"):
                bound.call("tree_claim_analysis", {"request_id": "spoof"})
        with self.assertRaisesRegex(TreeError, "unavailable"):
            Runtime(self.tree, execute=receipt, lease=lambda j: None, analyze=lambda c: None)
        with self.assertRaisesRegex(TreeError, "unavailable"):
            self.call("tree_propose", dict(request_id="x", parent_node_id="root", parent_revision_id="r0",
                                           proposals=[point("A")]))
        with self.assertRaisesRegex(TreeError, "conflict"):
            Tree(self.path, **dict(self.options, continuous=Continuous("other")))
        c = self.claim()
        for bad, error in (({"context_digest": "a" * 64}, "invalid_evidence"),
                           ({"parent_revision_id": "other"}, "stale_revision"),
                           ({"planning_id": "spoof"}, "stale_lease")):
            with self.assertRaisesRegex(TreeError, error):
                self.call("tree_propose", dict(batch(c, "A"), **bad))
        self.assertEqual(len(self.status()["nodes"]), 1)

    def test_known_failures_back_off_but_do_not_complete(self):
        self.ready()
        self.call("tree_propose", batch(self.claim(), "A"))
        self.seal(self.take())
        self.call("tree_submit_analysis", review(self.claim()))
        for reason, labels in (("empty", ""), ("invalid", ""), ("temporary", ""),
                               ("rejected", "X"), ("duplicate", "A")):
            c = self.claim()
            args = batch(c, labels, outcome="proposed" if labels else reason)
            reply = self.call("tree_propose", args)
            s = self.status()
            self.assertEqual((s["state"], s["loop"]["phase"], s["loop"]["reason"]),
                             ("running", "backoff", reason))
            self.assertIsNone(self.claim())
            self.open()
            self.assertEqual(self.call("tree_propose", args), reply)
            self.assertEqual(self.status()["loop"]["round"], c["round"] + 1)
            time.sleep(max(0, s["loop"]["retry_at"] - time.time()) + 0.003)
        c = self.claim()
        self.assertEqual([i["status"] for i in c["context"]["feedback"]], ["rejected", "duplicate"])
        self.assertEqual(c["context"]["budget"]["model_calls"], 8)
        self.call("tree_propose", batch(c, "B"))
        self.assertEqual(self.take()["proposal"]["proposal_id"], "B")

    def test_read_binding_multiple_transmissions_and_ack_loss(self):
        self.ready()
        c = self.claim("first")
        self.assertEqual(self.authorize(c)["parent_revision_id"], "r0")
        for bad, error in (({"task_id": "other"}, "unavailable"), ({"tree_id": "other"}, "unavailable"),
                           ({"repo_id": "other"}, "unavailable"), ({"actor_id": "other"}, "unavailable"),
                           ({"continue_id": "other"}, "stale_lease"), ({"revision_id": "other"}, "stale_revision")):
            with self.assertRaisesRegex(TreeError, error):
                self.authorize(c, **bad)
        cursor = self.status()["snapshot_cursor"]
        g = self.extend(c, request_id="reserve2")
        self.assertTrue(g["granted"])
        self.assertGreater(self.status()["snapshot_cursor"], cursor)
        self.open()
        self.assertEqual(self.extend(c, request_id="reserve2"), g)
        self.assertEqual(self.authorize(c)["call_index"], 2)
        self.assertEqual(g["expires_at"], c["expires_at"])
        self.assertEqual(self.status()["budget"]["model_calls"], 14)
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.extend(c)
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.call("tree_propose", batch(c, "A"))
        self.assertTrue(self.extend(c, 3, "reserve3")["granted"])
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.extend(c, request_id="reserve2")
        args = batch(c, "A", call_index=3)
        result = self.call("tree_propose", args)
        self.open()
        self.assertEqual(self.call("tree_propose", args), result)
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.authorize(c)
        a = self.take()
        self.assertEqual(a["origin"], self.tree.node_origin(a["node_id"]))
        self.assertEqual(a["origin"]["claim_request_id"], "first")
        self.assertEqual(a["origin"]["submit_request_id"], args["request_id"])
        self.assertEqual(a["origin"]["continuation_request_ids"], ["reserve2", "reserve3"])
        self.assertEqual(a["parent_revision_id"], "r0")
        self.assertEqual(self.status()["budget"]["model_calls"], 13)
        self.seal(a)
        check = self.claim()
        with self.assertRaisesRegex(TreeError, "stale_revision"):
            self.authorize(check)
        self.assertEqual(self.authorize(check, revision_id="rA")["parent_node_id"], a["node_id"])
        self.assertTrue(self.extend(check)["granted"])
        submit = review(check, call_index=2)
        submit["analysis"]["decision"] = "explore"
        submit["proposals"] = [dict(point("B"), parent_node_id=a["node_id"], parent_revision_id="rA")]
        first = self.call("tree_submit_analysis", submit)
        self.open()
        self.assertEqual(self.call("tree_submit_analysis", submit), first)
        child = self.take()
        self.assertEqual(child["origin"]["continue_id"], check["analysis_id"])
        self.assertEqual(child["parent_revision_id"], "rA")
        self.assertEqual(self.status()["budget"]["model_calls"], 11)
        self.assertNotIn("claim_request_id", json.dumps(self.status()))
