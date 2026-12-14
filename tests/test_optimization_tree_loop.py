"""Continuous scheduling only. Synthetic IDs, CPU-only fixtures, no provider or site."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from math import inf, nextafter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event, Lock
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent_framework.optimization_tree import Budget, Continuous, Runtime, Tree, TreeError, site_lease
from agent_framework.optimization_tree.ledger import Ledger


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

    def competing_claims(self, tag):
        gate = Barrier(4)

        def competing(i):
            t = Tree(self.path, **self.options)
            actor = t.bind(actor_id="api", scopes={"analyze", "propose"})
            gate.wait(timeout=3)
            return actor.call("tree_claim_analysis", {"request_id": f"{tag}-{i}"})["claim"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(competing, range(4)))

    def test_initial_and_refill_compete_across_connections(self):
        self.ready()
        for turn in (1, 2, 3):
            claims = self.competing_claims(f"turn{turn}")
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

    @patch("agent_framework.optimization_tree.ledger.time")
    def test_known_failures_back_off_but_do_not_complete(self, clock):
        clock.time.return_value = 1_800_000_000.0
        self.ready()
        self.call("tree_propose", batch(self.claim(), "A"))
        self.seal(self.take())
        self.call("tree_submit_analysis", review(self.claim()))
        for reason, labels, delay in (("empty", "", 0.03), ("invalid", "", 0.06), ("temporary", "", 0.12),
                                      ("rejected", "X", 0.24), ("duplicate", "A", 0.48)):
            c = self.claim()
            args = batch(c, labels, outcome="proposed" if labels else reason)
            clock.time.return_value += 1  # Settle later than the claim.
            deadline = clock.time.return_value + delay
            reply = self.call("tree_propose", args)
            s = self.status()
            self.assertEqual((s["state"], s["loop"]["phase"], s["loop"]["reason"]),
                             ("running", "backoff", reason))
            self.assertEqual(s["loop"]["retry_at"], deadline)
            clock.time.return_value = nextafter(deadline, -inf)
            self.open()
            self.assertIsNone(self.claim())
            self.assertIsNone(self.take())
            self.assertEqual(self.call("tree_propose", args), reply)
            self.assertEqual(self.status()["loop"], s["loop"])
            clock.time.return_value = deadline
            due = self.status()
            self.assertEqual(due["loop"]["round"], c["round"] + 1)
            self.assertEqual(due["loop"]["phase"], "planning_pending")
            self.assertIsNone(due["loop"]["retry_at"])
            self.assertEqual(due["budget"]["model_calls"], s["budget"]["model_calls"])
        c = self.claim()
        self.assertEqual([i["status"] for i in c["context"]["feedback"]], ["rejected", "duplicate"])
        self.assertEqual(c["context"]["budget"]["model_calls"], 8)
        self.call("tree_propose", batch(c, "B"))
        self.assertEqual(self.take()["proposal"]["proposal_id"], "B")

    @patch("agent_framework.optimization_tree.ledger.time")
    def test_empty_retry_has_one_claim_one_charge_and_one_dispatch(self, clock):
        settled = 1_800_000_001.0
        for first_read_ms in (29, 31):
            with self.subTest(first_read_ms=first_read_ms):
                self.path = self.path.with_name(f"retry-{first_read_ms}")
                clock.time.return_value = settled - 1
                self.ready()
                empty = batch(self.claim(), outcome="empty")
                clock.time.return_value = settled
                reply = self.call("tree_propose", empty)
                clock.time.return_value = settled + first_read_ms / 1000
                if first_read_ms == 29:
                    before = self.status()
                    self.assertEqual(before["loop"]["phase"], "backoff")
                    self.assertEqual(before["loop"]["retry_at"], settled + 0.03)
                    self.assertEqual(self.competing_claims("early"), [None] * 4)
                    self.assertIsNone(self.take())
                    self.assertEqual(self.status(), before)
                    clock.time.return_value = settled + 0.03

                # A first observation after expiry may never see backoff.
                due = self.status()
                self.assertEqual(due["loop"]["phase"], "planning_pending")
                self.assertIsNone(due["loop"]["retry_at"])
                self.assertEqual(due["budget"]["model_calls"], 15)
                self.assertEqual(due["budget"]["nodes"], 4)
                self.assertIsNone(self.take())
                claims = self.competing_claims("due")
                self.assertEqual(claims.count(None), 3)
                plan = next(c for c in claims if c)
                self.assertEqual((plan["kind"], plan["round"]), ("planning", 2))
                self.assertEqual(self.claim(f"due-{claims.index(plan)}"), plan)
                clock.time.return_value = settled + 0.04
                self.assertEqual(self.competing_claims("again"), [None] * 4)
                self.assertEqual(self.call("tree_propose", empty), reply)
                self.assertIsNone(self.take())
                held = self.status()
                self.assertEqual(held["loop"]["phase"], "planning_claimed")
                self.assertEqual(held["snapshot_cursor"], due["snapshot_cursor"] + 1)
                self.assertEqual(held["budget"]["model_calls"], 14)
                args = batch(plan, "B")
                result = self.call("tree_propose", args)
                self.open()
                self.assertEqual(self.call("tree_propose", args), result)
                job = self.take()
                self.assertEqual(job["proposal"]["proposal_id"], "B")
                self.assertIsNone(self.take())
                self.seal(job)
                final = self.status()
                self.assertEqual(final["budget"]["model_calls"], 14)
                self.assertEqual(final["budget"]["nodes"], 3)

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

    def test_expired_reservation_refund_only_last_untransmitted_call(self):
        self.ready(analysis_seconds=0.2)
        c = self.claim()
        self.extend(c, request_id="next")
        before = self.status()
        time.sleep(max(0, c["expires_at"] - time.time()) + 0.01)
        self.open()
        pending = self.status()
        self.assertGreater(pending["snapshot_cursor"], before["snapshot_cursor"])
        self.assertEqual(pending["loop"]["unresolved_model_calls"], 1)
        self.assertEqual(pending["budget"]["model_calls"], 14)
        self.assertIsNone(self.claim())
        self.assertEqual(self.tree.unresolved()[0]["call_index"], 2)
        for action in (lambda: self.authorize(c), lambda: self.extend(c, request_id="next"),
                       lambda: self.call("tree_propose", batch(c, "A", call_index=2))):
            with self.assertRaisesRegex(TreeError, "stale_lease"):
                action()
        self.tree.reconcile(c["planning_id"], None)
        refunded = self.status()
        self.assertEqual(refunded["budget"]["model_calls"], 15)
        self.assertGreater(refunded["snapshot_cursor"], pending["snapshot_cursor"])
        self.tree.reconcile(c["planning_id"], None)
        self.assertEqual(self.status()["snapshot_cursor"], refunded["snapshot_cursor"])
        next_claim = self.claim()
        self.assertNotEqual(next_claim["planning_id"], c["planning_id"])
        self.assertEqual(next_claim["round"], c["round"])
        self.assertEqual(self.status()["budget"]["model_calls"], 14)

    def test_uncertain_transmission_never_repeats_and_verified_result_commits_once(self):
        self.ready()
        c = self.claim()
        self.extend(c)
        key = c["planning_id"]
        self.tree._unknown(key)
        self.open()
        self.assertEqual(self.status()["loop"]["phase"], "reconcile")
        self.assertIsNone(self.claim())
        self.assertIsNone(self.take())
        self.assertEqual(self.status()["budget"]["model_calls"], 14)
        args = batch(c, "A", call_index=2)
        outcome = {k: args[k] for k in ("outcome", "proposals", "parent_node_id", "parent_revision_id")}
        self.tree.reconcile(key, outcome)
        self.tree.reconcile(key, outcome)
        with self.assertRaisesRegex(TreeError, "conflict"):
            self.tree.reconcile(key, None)
        self.assertEqual(self.status()["budget"]["model_calls"], 14)
        job = self.take()
        self.assertEqual(job["origin"]["call_index"], 2)
        self.assertIsNone(job["origin"]["submit_request_id"])
        self.assertIsNone(self.take())

    def test_busy_reservations_do_not_imply_actual_exhaustion(self):
        self.ready(budget=replace(self.options["budget"], model_calls=3))
        self.call("tree_propose", batch(self.claim(), "AB"))
        for _ in range(2):
            self.seal(self.take())
        a, b = self.claim(), self.claim()
        self.assertEqual(self.status()["budget"]["model_calls"], 0)
        denial = self.extend(a, request_id="deny")
        self.assertFalse(denial["granted"])
        self.assertEqual(denial, self.extend(a, request_id="deny"))
        self.assertEqual(self.status()["state"], "running")
        self.assertIsNone(self.claim())
        self.tree._unknown(b["analysis_id"])
        self.open()
        self.tree.reconcile(b["analysis_id"], None)
        self.assertEqual(self.status()["budget"]["model_calls"], 1)
        retry = self.claim()
        self.assertEqual(retry["node_id"], b["node_id"])
        self.call("tree_submit_analysis", review(retry))
        status = self.status()
        self.assertEqual((status["state"], status["loop"]["reason"]), ("exhausted", "model_limit"))
        self.assertEqual(status["budget"]["model_calls"], 0)
        self.assertIsNone(self.claim())
        self.assertIsNone(self.take())

    def test_explicit_stop_freezes_both_unknowns_and_does_not_refund_automatically(self):
        self.ready()
        self.call("tree_propose", batch(self.claim(), "AB"))
        self.seal(self.take())
        job = self.take()
        claim = self.claim()
        self.extend(claim, request_id="second")
        before = self.status()
        self.control("stop")
        self.open()
        frozen = self.status()
        self.assertEqual(frozen["state"], "stopped")
        self.assertGreater(frozen["snapshot_cursor"], before["snapshot_cursor"])
        self.assertEqual(frozen["loop"]["phase"], "reconcile")
        self.assertEqual(frozen["loop"]["unresolved_model_calls"], 1)
        self.assertEqual(frozen["loop"]["unresolved_runs"], 1)
        self.assertEqual(frozen["budget"]["model_calls"], 13)
        for action in (self.claim, lambda: self.extend(claim, 3),
                       lambda: self.call("tree_submit_analysis", review(claim, call_index=2)),
                       lambda: self.authorize(claim)):
            with self.assertRaisesRegex(TreeError, "stopped"):
                action()
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.extend(claim, request_id="second")
        self.tree.reconcile(job["attempt_id"], None)
        middle = self.status()
        self.assertGreater(middle["snapshot_cursor"], frozen["snapshot_cursor"])
        self.assertEqual(middle["loop"]["unresolved_runs"], 0)
        self.tree.reconcile(claim["analysis_id"], {"charged": True})
        final = self.status()
        self.assertGreater(final["snapshot_cursor"], middle["snapshot_cursor"])
        self.assertEqual(final["loop"]["unresolved_model_calls"], 0)
        self.assertEqual(final["budget"]["model_calls"], 13)
        self.assertEqual(final["loop"]["phase"], "stopped")
        self.assertIsNone(self.take())
        self.assertEqual(self.status()["snapshot_cursor"], final["snapshot_cursor"])
        self.control("resume")
        self.assertNotEqual(self.take()["attempt_id"], job["attempt_id"])
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.call("tree_submit_analysis", review(claim, call_index=2))
        self.stop_trace = [before, frozen, middle, final]

    def test_revoked_initial_plan_cannot_expand_even_by_late_reconciliation(self):
        self.ready()
        c = self.claim()
        self.control("stop")
        self.control("resume")
        self.assertIsNone(self.claim())
        args = batch(c, "A")
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.call("tree_propose", args)
        outcome = {k: args[k] for k in ("outcome", "proposals", "parent_node_id", "parent_revision_id")}
        self.tree.reconcile(c["planning_id"], outcome)
        self.assertIsNone(self.take())
        self.assertEqual(self.status()["budget"]["model_calls"], 15)
        self.assertNotEqual(self.claim()["planning_id"], c["planning_id"])

    @patch("agent_framework.optimization_tree.ledger.time")
    def test_same_parent_two_claims_independently_authorized_and_backoff_is_local(self, clock):
        clock.time.return_value = 1_800_000_000.0
        self.ready(continuous=Continuous("api", 0.3))
        self.call("tree_propose", batch(self.claim(), "ABC"))
        for _ in range(2):
            job = self.take()
            self.seal(job, receipt(job, failed=True))
        a, b = self.claim(), self.claim()
        self.assertEqual(self.authorize(a)["parent_revision_id"], self.authorize(b)["parent_revision_id"])
        self.call("tree_submit_analysis", review(a, "temporary"))
        self.assertEqual(self.status()["loop"]["reason"], "temporary")
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.authorize(a)
        self.assertEqual(self.authorize(b)["continue_id"], b["analysis_id"])
        self.call("tree_submit_analysis", review(b))
        self.assertIsNone(self.claim())
        sibling = self.take()
        self.seal(sibling)
        next_claim = self.claim()
        self.assertEqual(next_claim["node_id"], sibling["node_id"])
        self.call("tree_submit_analysis", review(next_claim))
        state = self.status()
        self.assertEqual(state["loop"]["phase"], "backoff")
        self.assertEqual(state["loop"]["round"], 1)
        self.open()
        clock.time.return_value = state["loop"]["retry_at"]
        retry = self.claim()
        self.assertEqual(retry["result_digest"], a["result_digest"])
        self.assertNotEqual(retry["analysis_id"], a["analysis_id"])
        self.call("tree_submit_analysis", review(retry))
        self.assertEqual(self.status()["loop"]["round"], 2)

    def test_goal_is_host_bound_and_stops_dispatch(self):
        self.ready(target_score=2)
        self.call("tree_propose", batch(self.claim(), "AB"))
        job = self.take()
        self.seal(job, receipt(job, score=2))
        s = self.status()
        self.assertEqual((s["state"], s["loop"]["reason"]), ("completed", "target"))
        self.assertEqual(sum(n["execution_state"] == "cancelled" for n in s["nodes"]), 1)
        self.assertEqual(s["budget"]["model_calls"], 15)
        self.assertIsNone(self.take())
        self.assertIsNone(self.claim())

    def test_same_revision_different_nodes_requires_explicit_parent(self):
        self.ready()
        self.call("tree_propose", batch(self.claim(), "A"))
        a = self.take()
        self.seal(a, dict(receipt(a), revision_id="r0"))
        self.call("tree_submit_analysis", review(self.claim()))
        next_plan = self.claim()
        with self.assertRaisesRegex(TreeError, "stale_revision"):
            self.authorize(next_plan)
        self.assertEqual(self.authorize(next_plan, parent_node_id=a["node_id"])["parent_node_id"], a["node_id"])

    def test_model_exhaustion_during_empty_response_never_reissues(self):
        self.ready(budget=replace(self.options["budget"], model_calls=1))
        c = self.claim()
        self.call("tree_propose", batch(c, outcome="empty"))
        self.assertEqual(self.status()["loop"]["reason"], "model_limit")
        self.assertIsNone(self.claim())
        self.assertIsNone(self.take())

    @contextmanager
    def observe_wait(self, runtime):
        # Observe the actual wait rather than inferring it from a scheduling delay.
        waiting = Event()
        wait = runtime._gate.wait

        def observe(timeout=None):
            waiting.set()
            return wait(timeout)

        with patch.object(runtime._gate, "wait", observe):
            yield waiting

    def blocked_wait(self, pool, runtime, method, *args):
        with self.observe_wait(runtime) as waiting:
            future = pool.submit(method, *args)
            self.assertTrue(waiting.wait(3))
            self.assertFalse(future.done())
            return future

    @contextmanager
    def pause_during_claim(self, pool, runtime):
        taken, commit = Event(), Event()
        take = Ledger.take_run

        def before_commit(ledger):
            job = take(ledger)
            if job:
                taken.set()
                self.assertTrue(commit.wait(5))
            return job

        with patch.object(Ledger, "take_run", before_commit):
            runtime.start()
            try:
                self.assertTrue(taken.wait(3))
                yield self.blocked_wait(pool, runtime, runtime.pause_dispatch)
            finally:
                commit.set()

    def test_pause_fences_committing_claim_then_resumes_same_queue_once(self):
        self.ready(budget=replace(self.options["budget"], parallel=1))
        self.call("tree_propose", batch(self.claim(), "AB"))
        cursor = self.status()["snapshot_cursor"]
        release, released, seal, second = Event(), Event(), Event(), Event()
        runs = []
        acquire = site_lease(self.path.parent, ["x", "y"])

        @contextmanager
        def lease(job):
            with acquire(job) as held:
                yield held
            released.set()
            self.assertTrue(seal.wait(5))

        def execute(job, cancelled):
            runs.append(job["proposal"]["proposal_id"])
            if len(runs) == 2:
                second.set()
            self.assertTrue(release.wait(5))
            self.assertFalse(cancelled())
            return receipt(job)

        host = Runtime(self.tree, execute=execute, lease=lease)
        self.addCleanup(host.stop)
        self.addCleanup(seal.set)
        self.addCleanup(release.set)
        with ThreadPoolExecutor(1) as pool:
            with self.pause_during_claim(pool, host) as pause:
                self.assertEqual(runs, [])
            pause.result(timeout=3)
        host.pause_dispatch()
        self.assertFalse(host.wait_drained(0))
        with self.assertRaisesRegex(TreeError, "busy"):
            host.resume_dispatch()
        self.assertEqual([e["kind"] for e in self.status(cursor=cursor)["events"]], ["started"])
        release.set()
        self.assertTrue(released.wait(3))
        self.assertFalse(host.wait_drained(0))
        self.assertEqual([e["kind"] for e in self.status(cursor=cursor)["events"]], ["started"])
        # Confirm the slot actually parks at the gate with the sibling queued.
        with self.observe_wait(host) as parked:
            seal.set()
            self.assertTrue(parked.wait(3))
        self.assertTrue(host.wait_drained(0))
        paused = self.status(cursor=cursor)
        self.assertEqual([e["kind"] for e in paused["events"]], ["started", "sealed"])
        self.assertEqual(paused["budget"]["parallel"], 1)
        self.assertEqual(paused["budget"]["model_calls"], 15)
        self.tree._notify()
        host.pause_dispatch()
        self.assertTrue(host.wait_drained(0))
        self.assertEqual(self.status()["snapshot_cursor"], paused["snapshot_cursor"])
        host.resume_dispatch()
        self.assertTrue(second.wait(3))
        host.pause_dispatch()
        self.assertTrue(host.wait_drained(3))
        host.stop()
        self.open()
        self.assertCountEqual(runs, ["A", "B"])
        self.assertEqual([e["kind"] for e in self.status(cursor=cursor)["events"]],
                         ["started", "sealed", "started", "sealed"])
        self.assertEqual(host.errors, [])

    def test_stop_interrupts_pause_before_commit(self):
        self.open(budget=replace(self.options["budget"], parallel=1))
        runs = []
        host = Runtime(self.tree, execute=lambda job, cancelled: runs.append(job),
                       lease=site_lease(self.path.parent, ["x", "y"]))
        self.addCleanup(host.stop)
        with ThreadPoolExecutor(2) as pool:
            with self.pause_during_claim(pool, host) as pause:
                stop = pool.submit(host.stop)
                with self.assertRaisesRegex(TreeError, "stopped"):
                    pause.result(timeout=3)
                self.assertFalse(stop.done())
            stop.result(timeout=3)
        self.assertEqual(runs, [])
        self.assertEqual(self.status()["nodes"][0]["execution_state"], "queued")

    def test_stop_interrupts_drain_on_revocation_before_callback_exit(self):
        self.open(budget=replace(self.options["budget"], parallel=1))
        entered, release, revoked = Event(), Event(), Event()

        def execute(job, cancelled):
            entered.set()
            self.assertTrue(release.wait(5))
            if cancelled():
                revoked.set()
                raise InterruptedError
            return receipt(job)

        host = Runtime(self.tree, execute=execute, lease=site_lease(self.path.parent, ["x", "y"])).start()
        self.addCleanup(host.stop)
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(3))
        host.pause_dispatch()
        with ThreadPoolExecutor(2) as pool:
            waiter = self.blocked_wait(pool, host, host.wait_drained, 10)
            self.control("stop")
            stop = pool.submit(host.stop)
            try:
                self.assertFalse(waiter.result(timeout=3))
                self.assertFalse(stop.done())
            finally:
                release.set()
            stop.result(timeout=3)
        self.assertTrue(revoked.is_set())
        with self.assertRaisesRegex(TreeError, "stopped"):
            host.resume_dispatch()
        s = self.status()
        self.assertEqual((s["state"], s["loop"]["unresolved_runs"]), ("stopped", 1))

    def test_pause_holds_unknown_run_and_analysis_until_reconciled(self):
        self.ready(budget=replace(self.options["budget"], parallel=1))
        self.call("tree_propose", batch(self.claim(), "AB"))
        entered, release, second = Event(), Event(), Event()
        jobs = []

        def execute(job, cancelled):
            jobs.append(job)
            if len(jobs) == 1:
                entered.set()
                self.assertTrue(release.wait(5))
                raise ConnectionError
            second.set()
            return receipt(job)

        host = Runtime(self.tree, execute=execute, lease=site_lease(self.path.parent, ["x", "y"])).start()
        self.addCleanup(host.stop)
        self.addCleanup(release.set)
        self.assertTrue(entered.wait(3))
        host.pause_dispatch()
        release.set()
        self.assertTrue(host.wait_drained(3))
        self.open()
        first, = jobs
        self.assertEqual(host.errors, [(first["attempt_id"], "ConnectionError")])
        self.assertEqual(self.status()["loop"]["unresolved_runs"], 1)
        with self.assertRaisesRegex(TreeError, "busy"):
            host.resume_dispatch()
        self.tree.reconcile(first["attempt_id"], receipt(first))
        analysis = self.claim()
        with self.assertRaisesRegex(TreeError, "busy"):
            host.resume_dispatch()
        self.tree._unknown(analysis["analysis_id"])
        self.assertEqual(self.status()["loop"]["unresolved_model_calls"], 1)
        with self.assertRaisesRegex(TreeError, "busy"):
            host.resume_dispatch()
        self.assertEqual(jobs, [first])
        self.tree.reconcile(analysis["analysis_id"], {"charged": True})
        host.resume_dispatch()
        self.assertTrue(second.wait(3))
        host.pause_dispatch()
        self.assertTrue(host.wait_drained(3))
        self.assertCountEqual([job["proposal"]["proposal_id"] for job in jobs], ["A", "B"])
        self.assertEqual(self.tree.unresolved(), [])
        self.assertEqual(self.status()["budget"]["model_calls"], 14)

    def test_single_runtime_crosses_two_drains_while_analysis_overlaps_autonomous_child(self):
        self.open()
        lock = Lock()
        timeline, processes, calls, windows = [], [], [], []
        started = Event()
        acquire = site_lease(self.path.parent, ["x", "y"])
        marker = self.path.parent / "fixture.txt"
        marker.write_text("fixture")
        cpu = """
import time
print("started", flush=True)
deadline = time.monotonic() + 0.6
count = 0
while time.monotonic() < deadline:
    count += 1
print(count, flush=True)
"""

        def mark(event, label, **details):
            with lock:
                timeline.append(dict(event=event, label=label, monotonic_ns=time.monotonic_ns(),
                                     at=time.time(), **details))

        def label(job):
            return job["proposal"]["proposal_id"] if job["proposal"] else "root"

        @contextmanager
        def lease(job):
            with acquire(job) as held:
                if held:
                    mark("acquire", label(job), slots=job["resources"])
                yield held
            if held:
                mark("release", label(job))

        def execute(job, cancelled):
            name = label(job)
            mark("execute", name, run_id=job["run_id"], attempt_id=job["attempt_id"],
                 node_id=job["node_id"], parent_revision_id=job["parent_revision_id"])
            if name == "B":
                # B ends by itself. No message from A or the consumer can release this process.
                with subprocess.Popen([sys.executable, "-I", "-c", cpu], stdout=subprocess.PIPE,
                                      text=True, stdin=subprocess.DEVNULL) as child:
                    processes.append(child)
                    self.assertEqual(child.stdout.readline().strip(), "started")
                    mark("live", name)
                    started.set()
                    output, _ = child.communicate(timeout=4)
                    self.assertEqual(child.returncode, 0)
                    mark("exit", name, iterations=int(output))
            elif name == "A":
                self.assertTrue(started.wait(3))
                self.assertIsNone(processes[0].poll())
            self.assertFalse(cancelled())
            return receipt(job, failed=name == "A")

        def offline_call(claim, index, label):
            status = self.status()
            self.assertEqual(status["state"], "running")
            self.assertEqual(status["budget"]["model_calls"], 16 - len(calls) - 1)
            calls.append(dict(kind=claim["kind"], index=index, round=status["loop"]["round"],
                              balance=status["budget"]["model_calls"], at=time.time()))
            mark("offline_call", label, index=index)

        runtime = Runtime(self.tree, execute=execute, lease=lease).start()
        try:
            end = time.monotonic() + 8
            while time.monotonic() < end:
                status = self.status()
                if status["state"] != "running" or runtime.errors:
                    break
                c = self.claim()
                if not c:
                    self.status(cursor=status["snapshot_cursor"], wait_ms=250)
                    continue
                if c["kind"] == "planning":
                    request_label = f"plan{c['round']}"
                    offline_call(c, 1, request_label)
                    # Simulate a read tool round-trip. Only this test consumer supplies symbols.
                    binding = self.authorize(c)
                    self.assertEqual(marker.read_text(), "fixture")
                    self.assertEqual(self.authorize(c), binding)
                    continuation = self.extend(c)
                    self.assertTrue(continuation["granted"])
                    self.assertEqual(continuation["expires_at"], c["expires_at"])
                    offline_call(c, 2, request_label)
                    labels = ("AB", "C", "D")[c["round"] - 1]
                    args = batch(c, labels, call_index=2)
                    self.assertEqual(args["parent_revision_id"], binding["parent_revision_id"])
                    submitted = self.call("tree_propose", args)
                    self.assertTrue(all(x["status"] == "queued" for x in submitted["items"]))
                else:
                    name = c["context"]["proposal"]["proposal_id"]
                    if name == "A":
                        self.assertEqual(c["context"]["result"]["status"], "failed")
                        self.assertIsNone(processes[0].poll())
                        mark("child_alive", name)
                    offline_call(c, 1, name)
                    self.call("tree_submit_analysis", review(c))
                    if name == "A":
                        self.assertIsNone(processes[0].poll())
                        mark("submitted_during_B", name)
                windows.append(self.status())
        finally:
            runtime.stop()
        self.assertEqual(runtime.errors, [])
        self.open()
        final = self.status()
        self.assertEqual(final["state"], "exhausted")
        self.assertEqual(final["loop"]["reason"], "node_limit")
        self.assertEqual(final["budget"]["model_calls"], 6)
        self.assertEqual(len(calls), 10)
        self.assertEqual(len(final["nodes"]), 5)
        self.assertEqual(len([n for n in final["nodes"] if n["analysis_state"] == "submitted"]), 4)
        self.assertEqual(sum(e["kind"] == "planning_pending" for e in final["events"]), 3)
        self.assertEqual(sum(e["kind"] == "planning_claimed" for e in final["events"]), 3)
        self.assertEqual(sum(e["kind"] == "sealed" for e in final["events"]), 5)
        marks = {(e["label"], e["event"]): e["monotonic_ns"] for e in timeline}
        order = [marks[pair] for pair in [("B", "live"), ("A", "release"), ("A", "child_alive"),
                                          ("A", "submitted_during_B"), ("B", "exit"), ("C", "execute"),
                                          ("D", "execute")]]
        self.assertEqual(order, sorted(order))
        for node in final["nodes"]:
            if node["node_id"] != "root":
                self.assertEqual(self.tree.node_origin(node["node_id"])["call_index"], 2)
        self.trace = dict(mode="offline synthetic API stand-in and CPU subprocess", timeline=timeline,
                          calls=calls, windows=[dict(loop=s["loop"], snapshot_cursor=s["snapshot_cursor"])
                                                for s in windows], status=final)


if __name__ == "__main__":
    # Isolated protocol proof for reviewers. No production entry point or model client.
    evidence = {}
    for name, attribute in (("test_single_runtime_crosses_two_drains_while_analysis_overlaps_autonomous_child",
                             "trace"),
                            ("test_explicit_stop_freezes_both_unknowns_and_does_not_refund_automatically",
                             "stop_trace")):
        test = ContinuousTest(name)
        test.debug()
        evidence[attribute] = getattr(test, attribute)
    print(json.dumps(evidence, indent=2))
