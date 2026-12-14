"""Independent continuous-v1 transcript checks. Inputs are protocol examples, never run evidence."""

import unittest


class ContinuousContract(unittest.TestCase):
    def check_planning(self, root, events, batches, failed=False):
        """Project full events to (tree_id, kind, node_id), batches to API-accepted node IDs."""
        self.assertEqual((root["node_id"], root["execution_state"], root["adoption"], root["score"]),
                         ("root", "queued", "baseline", None))
        self.assertTrue(root["revision_id"])
        self.assertEqual({tree for tree, _, _ in events}, {root["tree_id"]})
        steps = [(kind, node) for _, kind, node in events if kind != "created"]
        self.assertEqual(steps[:3], [(kind, "root") for kind in ("queued", "started", "sealed")])
        if failed:
            self.assertEqual(steps[3:], [("exhausted", None)])
            self.assertEqual(batches, [])
            return

        # One atomic claim/submit per drained queue. Do not require one frame per event.
        self.assertGreaterEqual(len(batches), 3)
        self.assertFalse(any(kind in ("stopped", "exhausted", "completed") for kind, _ in steps[:-1]))
        pending = [i for i, event in enumerate(steps) if event == ("planning_pending", None)]
        self.assertEqual(len(pending), len(batches))
        self.assertEqual(pending[0], 3)
        seen = {"root"}
        for start, end, batch in zip(pending, pending[1:] + [len(steps)], batches):
            part = steps[start:end]
            self.assertEqual([e for e in part if e[0].startswith("planning_")], [
                ("planning_pending", None), ("planning_claimed", None), ("planning_submitted", None)
            ])
            self.assertTrue(batch)
            self.assertEqual(len(batch), len(set(batch)))
            self.assertFalse(seen.intersection(batch))
            seen.update(batch)
            self.assertCountEqual([n for kind, n in part if kind == "queued"], batch)
            self.assertCountEqual([n for kind, n in part if kind == "started"], batch)
            for node in batch:
                self.assertEqual([k for k, n in part if n == node],
                                 ["queued", "started", "sealed", "claimed", "submitted"])
                self.assertLess(part.index(("planning_submitted", None)), part.index(("queued", node)))

    def test_baseline_failure_and_two_automatic_replans(self):
        root = dict(tree_id="t", node_id="root", revision_id="r0", execution_state="queued",
                    adoption="baseline", score=None)
        initial = [("t", k, "root") for k in ("queued", "started", "sealed")]
        self.check_planning(root, initial + [("t", "exhausted", None)], [], failed=True)
        plan = [("t", "planning_" + k, None) for k in ("pending", "claimed", "submitted")]
        with self.assertRaises(AssertionError):
            self.check_planning(root, initial + plan, [], failed=True)
        batches = [["A", "B"], ["C"], ["D"]]
        work = ["queued", "started", "sealed", "claimed", "submitted"]
        events = initial + plan + [("t", k, n) for k in work[:2] for n in batches[0]]
        events += [("t", k, n) for n in batches[0] for k in work[2:]]
        for node in ("C", "D"):
            events += plan + [("t", k, node) for k in work]
        self.check_planning(root, events, batches)
        with self.assertRaises(AssertionError):
            self.check_planning(dict(root, score=1), events, batches)
        for bad in (events[1:], events[:4] + events[5:], events[:5] + plan[1:2] + events[5:],
                    events + [("t", "started", "manual")], events[:-1] + [("other", "submitted", "D")],
                    events[:13] + [("t", "stopped", None)] + events[13:], events[:14] + events[16:]):
            with self.subTest(length=len(bad)), self.assertRaises(AssertionError):
                self.check_planning(root, bad, batches)

    def check_calls(self, claim_id, renewals, sends, charged, submit, unresolved=(), refund=None):
        """One nonempty claim. Compare actual send IDs and budget debit with distinct grants."""
        receipts = {}
        granted = [1]
        closed = False
        for args, data in renewals:  # tree_claim_analysis request and successful data
            request = args["request_id"]
            if request in receipts:
                self.assertEqual(receipts[request], (args, data))
                continue
            receipts[request] = (args, data)
            self.assertFalse(closed)
            self.assertIsNone(data["claim"])
            c = data["continuation"]
            self.assertEqual(args["continue_id"], claim_id)
            self.assertEqual(c["continue_id"], claim_id)
            self.assertIs(type(args["call_index"]), int)
            self.assertEqual(args["call_index"], granted[-1] + 1)
            self.assertEqual(c["call_index"], args["call_index"])
            self.assertIs(type(c["granted"]), bool)
            closed = not c["granted"]
            if not closed:
                granted.append(c["call_index"])
        if refund is not None:
            # Only the final reservation can be returned, after proof it was never sent.
            self.assertFalse(closed)
            self.assertEqual(refund, (claim_id, granted[-1], "confirmed_unsent"))
            self.assertFalse(unresolved)
            self.assertIsNone(submit)
            self.assertEqual(charged, len(granted) - 1)
        else:
            self.assertEqual(charged, len(granted))
        self.assertEqual([index for index, _ in sends], granted if refund is None else granted[:-1])
        self.assertEqual(len({mid for _, mid in sends}), len(sends))
        if refund is not None:
            return
        if closed or unresolved:
            self.assertIsNone(submit)
            self.assertEqual(list(unresolved), [] if closed else [(claim_id, granted[-1])])
        else:
            self.assertIsNotNone(submit)
            self.assertEqual(submit.get("planning_id", submit.get("analysis_id")), claim_id)
            self.assertEqual(submit.get("call_index", 1), granted[-1])

    def test_per_send_budget_replay_denial_and_unknown_tail(self):
        def reserve(index, granted=True):
            args = dict(continue_id="p", call_index=index, request_id=f"reserve{index}")
            reply = dict(continue_id="p", call_index=index, granted=granted, expires_at=100)
            return args, dict(claim=None, continuation=reply)

        one, two, three = ([(i, f"m{i}") for i in range(1, n + 1)] for n in (1, 2, 3))
        self.check_calls("a", [], one, 1, {"analysis_id": "a"})
        self.check_calls("p", [reserve(2, False)], one, 1, None)
        replay = [reserve(2), reserve(2), reserve(3)]
        settlement = {"planning_id": "p", "call_index": 3}
        self.check_calls("p", replay, three, 3, settlement)
        self.check_calls("p", replay, three, 3, None, [("p", 3)])
        self.check_calls("p", replay, two, 2, None, refund=("p", 3, "confirmed_unsent"))
        denied = [reserve(2), reserve(3, False)]
        self.check_calls("p", denied, two, 2, None)
        for bad in ((replay, three, 1, settlement), (replay, three, 4, settlement),
                    (replay, three, 3, dict(settlement, call_index=2)),
                    (replay, three, 3, None, [("p", 2), ("p", 3)]),
                    (replay, two, 2, None, [], ("p", 2, "confirmed_unsent")),
                    (replay, three, 2, None, [], ("p", 3, "confirmed_unsent")),
                    (replay, two, 2, None, [], ("p", 3, "unknown")),
                    ([reserve(3)], two, 2, settlement), (denied, three, 2, None),
                    (denied, two, 2, dict(settlement, call_index=2)),
                    (replay, two + [(3, "m2")], 3, settlement)):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                self.check_calls("p", *bad)

    def check_read(self, args, reply):
        if reply["ok"] is False:
            self.assertIn(reply["error"]["code"], {"stale_lease", "stale_revision", "invalid_evidence", "unavailable"})
            self.assertNotIn("data", reply)
            return
        self.assertIs(reply["ok"], True)
        for key in ("continue_id", "revision_id", "repo_id"):
            self.assertEqual(reply["data"][key], args[key])
        self.assertIsInstance(reply["data"]["content"], str)

    def test_concurrent_reads_cannot_borrow_a_sibling_claim(self):
        args = dict(continue_id="analysis.1", revision_id="r0", repo_id="fixture")
        data = dict(args, content="marker")
        self.check_read(args, dict(ok=True, data=data))
        for code in ("stale_lease", "stale_revision", "invalid_evidence"):
            self.check_read(args, dict(ok=False, error=dict(code=code)))
        for mismatch in (dict(continue_id="analysis.2"), dict(revision_id="r1"), dict(repo_id="other")):
            with self.assertRaises(AssertionError):
                self.check_read(args, dict(ok=True, data=dict(data, **mismatch)))

    def check_proposal(self, actor, grant, claim, args):
        self.assertIs(grant["api_authorized"], True)
        self.assertEqual(actor, grant["api_actor_id"])
        self.assertTrue({"propose", "analyze"}.issubset(grant["scopes"]))
        self.assertNotIn("caller", args)
        for key in ("planning_id", "context_digest"):
            self.assertEqual(args.get(key), claim[key])
        self.assertIn((args["parent_node_id"], args["parent_revision_id"]),
                      [(p["node_id"], p["revision_id"]) for p in claim["context"]["parents"]])

    def test_api_selects_healthy_non_root_after_sibling_stop(self):
        grant = dict(api_actor_id="api", api_authorized=True, scopes=["propose", "analyze"])
        parents = [dict(node_id="root", revision_id="r0"), dict(node_id="B", revision_id="rB")]
        claim = dict(planning_id="p2", context_digest="digest", context=dict(parents=parents))
        args = dict(planning_id="p2", context_digest="digest", parent_node_id="B", parent_revision_id="rB")
        self.check_proposal("api", grant, claim, args)
        for actor, authority, proposal in (
            ("reader", grant, args), ("reader", grant, dict(args, caller="api")),
            ("api", grant, dict(args, caller="api")), ("api", dict(grant, scopes=["propose"]), args),
            ("api", dict(grant, api_authorized=False), args), ("api", grant, {}),
            ("api", grant, dict(args, planning_id="stale")),
            ("api", grant, dict(args, parent_node_id="A")), ("api", grant, dict(args, parent_revision_id="r0")),
        ):
            with self.subTest(actor=actor, proposal=proposal), self.assertRaises(AssertionError):
                self.check_proposal(actor, authority, claim, proposal)

    def check_siblings(self, failed, healthy, next_loop):
        self.assertEqual(failed["parent_node_id"], healthy["parent_node_id"])
        self.assertEqual((failed["execution_state"], failed["analysis"]["decision"]), ("failed", "stop"))
        self.assertEqual(healthy["execution_state"], "succeeded")
        self.assertEqual((next_loop["phase"], next_loop["reason"]), ("planning_pending", "drained"))
        self.assertEqual((next_loop["unresolved_runs"], next_loop["unresolved_model_calls"]), (0, 0))

    def test_branch_stop_is_local(self):
        failed = dict(parent_node_id="root", execution_state="failed", analysis={"decision": "stop"})
        healthy = dict(parent_node_id="root", execution_state="succeeded")
        loop = dict(phase="planning_pending", reason="drained", unresolved_runs=0, unresolved_model_calls=0)
        self.check_siblings(failed, healthy, loop)
        with self.assertRaises(AssertionError):
            self.check_siblings(failed, dict(healthy, execution_state="cancelled"), loop)
        with self.assertRaises(AssertionError):
            self.check_siblings(failed, healthy, dict(loop, phase="stopped"))

    def check_stopped(self, state, loop):
        self.assertEqual(state, "stopped")
        pending = loop["unresolved_runs"] or loop["unresolved_model_calls"]
        self.assertEqual((loop["phase"], loop["reason"]), ("reconcile", "unknown") if pending else ("stopped", "stopped"))

    def test_reconciliation_does_not_restart_a_stopped_tree(self):
        pending = dict(phase="reconcile", reason="unknown", unresolved_runs=1, unresolved_model_calls=0)
        self.check_stopped("stopped", pending)
        self.check_stopped("stopped", dict(pending, unresolved_runs=0, unresolved_model_calls=1))
        settled = dict(phase="stopped", reason="stopped", unresolved_runs=0, unresolved_model_calls=0)
        self.check_stopped("stopped", settled)
        with self.assertRaises(AssertionError):
            self.check_stopped("running", settled)
        with self.assertRaises(AssertionError):
            self.check_stopped("stopped", dict(pending, unresolved_runs=0))
