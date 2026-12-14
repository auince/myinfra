"""CPU-only tests of the persistent queue. No model, GPU or network required."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from math import inf, nextafter
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier, Event
import time
import unittest
from unittest.mock import patch

from agent_framework.optimization_tree import Budget, ROOT_NODE_ID, Runtime, Tree, TreeError, site_lease
from agent_framework.optimization_tree.demo import run
from agent_framework.site import exclusive


def proposal(name, tile=16, priority=10):
    return dict(proposal_id=name, hypothesis="reuse", expected="faster", risk="memory",
                validation="check", priority=priority, change=dict(kind="config", key="tile", value=tile))


def result(name="A", score=110, cost=1):
    return dict(status="succeeded" if score else "failed", revision_id="r" + name if score else None,
                score=score, evidence_ids=["ev" + name], summary="CPU result", gpu_seconds=cost)


def answer(claim, *children):
    ctx = claim["context"]
    analysis = dict(findings="measured", evidence_ids=ctx["result"]["evidence_ids"],
                    decision="explore" if children else "stop", next_steps="review")
    return dict(request_id="reply-" + claim["analysis_id"], analysis_id=claim["analysis_id"],
                node_id=claim["node_id"], result_digest=claim["result_digest"], analysis=analysis,
                proposals=[dict(c, parent_node_id=ctx["parent_node_id"],
                                parent_revision_id=ctx["parent_revision_id"]) for c in children])


class OptimizationTreeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.options = dict(task_id="task", tree_id="tree", root_revision_id="r0", baseline_score=100,
                            goal="throughput", rules="private", workload="cpu", acceptance="trial",
                            policy_version="v1", configs={"tile": [16, 32, 64]}, repos=["torch"],
                            budget=Budget(6, 3, 2, 2, 60, 60, 4), resources=(("slot1",), ("slot2",)),
                            run_seconds=10, analysis_seconds=10)

    def open(self, **options):
        self.options.update(options)
        self.tree = Tree(self.root / "state.db", **self.options)
        self.bound = self.tree.bind(actor_id="actor", scopes={"read", "propose", "analyze", "control"})
        self.call = self.bound.call

    def status(self, **kwargs):
        return self.call("tree_status", kwargs)

    def batch(self, *items, rid="batch", revision="r0"):
        return self.call("tree_propose", dict(request_id=rid, parent_node_id=ROOT_NODE_ID,
                                              parent_revision_id=revision, proposals=list(items)))["items"]

    def claim(self, rid="claim"):
        return self.call("tree_claim_analysis", dict(request_id=rid))["claim"]

    # Step the transaction primitives explicitly to exercise crashes between commits.
    def take(self):
        with self.tree._transaction() as ledger:
            return ledger.take_run()

    def seal(self, job, receipt):
        with self.tree._transaction() as ledger:
            ledger.seal(job["attempt_id"], receipt)

    def test_cpu_process_during_analysis_and_child_dispatch(self):
        demo = run()
        status = demo["status"]
        trace = {(e["name"], e["event"]): e for e in demo["trace"]}
        nodes = {n["proposal_id"]: n for n in status["nodes"]}
        events = {(e["node_id"], e["kind"]): e for e in status["events"]}
        a, child = nodes["A"], nodes["A1"]
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["best_node_id"], child["node_id"])
        self.assertEqual(child["parent_node_id"], a["node_id"])
        self.assertEqual(child["parent_revision_id"], a["revision_id"])
        self.assertEqual(child["adoption"], "trial")
        self.assertAlmostEqual(child["gain_vs_root"], 0.2)
        self.assertAlmostEqual(child["gain_vs_parent"], 120 / 110 - 1)
        self.assertNotEqual(trace["A", "acquired"]["slots"], trace["B", "acquired"]["slots"])
        self.assertEqual(trace["A1", "acquired"]["slots"], trace["A", "acquired"]["slots"])
        self.assertTrue(trace["A", "analysis_during_B"]["b_alive"])
        self.assertTrue(trace["A1", "execute_during_B"]["b_alive"])
        timeline = [
            trace["B", "cpu_ready"]["at"], trace["A", "released"]["at"],
            events[a["node_id"], "sealed"]["at"], trace["A", "analysis"]["at"],
            events[child["node_id"], "queued"]["at"], trace["A1", "execute_during_B"]["at"],
            trace["B", "cpu_exit"]["at"],
        ]
        self.assertEqual(timeline, sorted(timeline))
        self.assertGreater(trace["B", "cpu_exit"]["iterations"], 0)
        self.assertEqual(status["budget"]["model_calls"], 5)

    def test_scope_validation_plan_fence_and_batch_dedup(self):
        self.open()
        a = proposal("A")
        reader = self.tree.bind(actor_id="reader", scopes={"read"})
        with self.assertRaisesRegex(TreeError, "unavailable"):
            reader.call("tree_control", {"request_id": "x", "action": "stop"})
        with self.assertRaisesRegex(TreeError, "conflict"):
            Tree(self.root / "state.db", **dict(self.options, task_id="other"))
        for bad in (dict(a, resources=[]), dict(a, priority=True), dict(a, score=100),
                    dict(a, change={"kind": "patch", "repo_id": "torch", "patch": "--- a/../bad"}),
                    dict(a, change={"kind": "config", "key": "tile", "value": 16, "command": "run"})):
            with self.assertRaisesRegex(TreeError, "invalid_arguments"):
                self.batch(a, bad)
        self.assertEqual(len(self.status()["nodes"]), 1)
        self.assertEqual(self.batch(a, revision="wrong", rid="old")[0]["reason"], "stale_revision")
        items = self.batch(a, proposal("alias"), proposal("off", 99), proposal("A", 32))
        self.assertEqual([r["status"] for r in items], ["queued", "duplicate", "rejected", "rejected"])
        self.assertEqual(items[0]["node_id"], items[1]["node_id"])
        self.assertEqual(items[3]["reason"], "conflict")
        self.open()
        self.assertEqual(items, self.batch(a, proposal("alias"), proposal("off", 99), proposal("A", 32)))
        with self.assertRaisesRegex(TreeError, "conflict"):
            self.claim("batch")
        with self.assertRaisesRegex(TreeError, "conflict"):
            self.batch(proposal("B", 32))
        self.assertEqual(self.status()["budget"]["nodes"], 5)

    def test_concurrent_reopen_claim_once_and_charge_once(self):
        self.open()
        self.batch(proposal("A"))
        self.seal(self.take(), result())
        gate = Barrier(4)

        def claim(index):
            other = Tree(self.root / "state.db", **self.options)
            actor = other.bind(actor_id="actor", scopes={"analyze"})
            gate.wait(timeout=5)
            return actor.call("tree_claim_analysis", {"request_id": f"c{index}"})["claim"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            claims = list(pool.map(claim, range(4)))
        self.assertEqual(claims.count(None), 3)
        c = next(item for item in claims if item)
        self.assertEqual(c, self.claim(f"c{claims.index(c)}"))
        self.assertEqual(self.status()["budget"]["model_calls"], 3)
        ctx = c["context"]
        parts = [{"version": "optimization-tree-v1", "task_id": "task", "tree_id": "tree"},
                 c["node_id"], ctx["node"]["attempt_id"], ctx["result"]]
        raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        self.assertEqual(c["result_digest"], sha256(raw).hexdigest())
        submit = answer(c, proposal("child", 32))
        for actor, error in (("other", "stale_lease"), ("actor", "unavailable")):
            scopes = {"analyze", "propose"} if actor == "other" else {"analyze"}
            with self.assertRaisesRegex(TreeError, error):
                self.tree.bind(actor_id=actor, scopes=scopes).call("tree_submit_analysis", submit)
        for bad in (dict(submit, result_digest="b" * 64),
                    dict(submit, analysis=dict(submit["analysis"], evidence_ids=["not-mine"]))):
            with self.assertRaisesRegex(TreeError, "invalid_evidence"):
                self.call("tree_submit_analysis", bad)
        self.assertEqual(len(self.status()["nodes"]), 2)
        response = self.call("tree_submit_analysis", submit)
        self.open()
        self.assertEqual(self.call("tree_submit_analysis", submit), response)
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.claim(f"c{claims.index(c)}")
        self.assertEqual(self.status()["budget"]["model_calls"], 3)
        self.assertEqual(len(self.status()["nodes"]), 3)

    def test_atomic_disjoint_resources_and_out_of_order(self):
        self.open(resources=(("x", "y"), ("y", "z"), ("z",)), budget=Budget(5, 3, 3, 2, 60, 30, 3))
        self.batch(proposal("low", 16, 1), proposal("high", 32, 99), proposal("mid", 64, 40))

        def attempt(_):
            other = Tree(self.root / "state.db", **self.options)
            with other._transaction() as ledger:
                return ledger.take_run()

        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = {j["proposal"]["proposal_id"]: j for j in pool.map(attempt, range(3)) if j}
        self.assertEqual(set(jobs), {"high", "mid"})
        self.assertEqual(jobs["high"]["resources"], ["x", "y"])
        self.assertEqual(jobs["mid"]["resources"], ["z"])
        self.assertEqual(self.status()["budget"]["gpu_seconds"], 0)
        self.seal(jobs["mid"], result("mid", 150, 4))
        self.assertIsNone(self.take())  # six free seconds cannot cover another ten-second trial
        self.seal(jobs["high"], result("high", 120, 2))
        self.assertEqual(self.status()["best_node_id"], jobs["mid"]["node_id"])
        self.assertEqual(self.status()["budget"]["gpu_seconds"], 24)
        low = self.take()
        with self.assertRaisesRegex(TreeError, "invalid_evidence"):
            self.seal(low, result("mid"))
        self.seal(low, result("low", 90))
        self.assertEqual(self.status()["best_node_id"], jobs["mid"]["node_id"])
        self.assertEqual(self.status()["state"], "running")  # analysis outstanding

    def test_recovery_expired_attempt_unknown_then_confirmed_not_started(self):
        self.open(run_seconds=0.1)
        self.batch(proposal("A"))
        first = self.take()
        time.sleep(max(0, first["expires_at"] - time.time()) + 0.01)
        self.open()
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.seal(first, result(cost=0))
        self.assertIsNone(self.take())
        self.assertEqual(self.tree.unresolved()[0]["payload"], first)
        self.assertAlmostEqual(self.status()["budget"]["gpu_seconds"], 59.9)
        self.tree.reconcile(first["attempt_id"], None)
        self.tree.reconcile(first["attempt_id"], None)
        retry = self.take()
        self.assertEqual(retry["run_id"], first["run_id"])
        self.assertNotEqual(retry["attempt_id"], first["attempt_id"])
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.seal(first, result(cost=0))
        self.tree._unknown(retry["attempt_id"])
        receipt = result(cost=0.05)
        self.tree.reconcile(retry["attempt_id"], receipt)
        self.tree.reconcile(retry["attempt_id"], receipt)
        with self.assertRaisesRegex(TreeError, "conflict"):
            self.tree.reconcile(retry["attempt_id"], None)
        self.assertEqual(self.status()["budget"]["gpu_seconds"], 59.95)
        self.assertEqual([e["kind"] for e in self.status()["events"]].count("sealed"), 1)

    def test_model_expiry_reconcile_charge_or_retry_only_if_unbilled(self):
        self.open(analysis_seconds=0.1)
        self.batch(proposal("A"))
        self.seal(self.take(), result())
        c = self.claim()
        time.sleep(max(0, c["expires_at"] - time.time()) + 0.01)
        self.open()
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.call("tree_submit_analysis", answer(c, proposal("child", 64)))
        self.assertIsNone(self.claim("next"))
        self.assertEqual(self.tree.unresolved()[0]["id"], c["analysis_id"])
        self.tree.reconcile(c["analysis_id"], None)
        self.assertIsNone(self.claim("next"))  # exact replay, including an empty claim
        new = self.claim("fresh")
        self.assertNotEqual(c["analysis_id"], new["analysis_id"])
        self.assertEqual(c["result_digest"], new["result_digest"])
        self.tree._unknown(new["analysis_id"])
        self.tree.reconcile(new["analysis_id"], {"charged": True})
        self.assertEqual(self.status()["budget"]["model_calls"], 3)
        self.assertEqual(self.status()["state"], "completed")

    def test_stop_resume_fences_inflight_analysis_and_execution(self):
        self.open()
        self.batch(proposal("A", priority=99), proposal("B", 32))
        self.seal(self.take(), result())
        b = self.take()
        c = self.claim()
        args = answer(c, proposal("child", 64))
        self.call("tree_control", {"action": "stop", "request_id": "stop"})
        self.assertEqual(len(self.tree.unresolved()), 2)
        with self.assertRaisesRegex(TreeError, "stopped"):
            self.call("tree_submit_analysis", args)
        self.open()
        self.call("tree_control", {"action": "resume", "request_id": "resume"})
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.call("tree_submit_analysis", args)
        with self.assertRaisesRegex(TreeError, "stale_lease"):
            self.seal(b, result("B"))
        self.tree.reconcile(c["analysis_id"], {k: args[k] for k in ("analysis", "proposals")})
        self.tree.reconcile(b["attempt_id"], result("B"))
        self.assertEqual(len(self.status()["nodes"]), 3)
        self.assertEqual(self.status()["budget"]["model_calls"], 3)
        self.assertEqual(self.status()["budget"]["gpu_seconds"], 58)

    def test_failure_diagnostic_uses_ancestor_and_verified_projection(self):
        self.open()
        self.batch(proposal("A"))
        a = self.take()
        self.seal(a, result())
        c = self.claim()
        self.call("tree_submit_analysis", answer(c, proposal("broken", 32)))
        job = self.take()
        failed = result("broken", None)
        projection = dict(failure_reason="check rejected", change_summary="candidate",
                          rollback_node_id=a["node_id"], rollback_revision_id="rA",
                          rollback_evidence_ids=["evbroken"])
        with self.assertRaisesRegex(TreeError, "invalid_evidence"):
            self.seal(job, dict(failed, projection=dict(projection, rollback_evidence_ids=["evA"])))
        with self.assertRaisesRegex(TreeError, "stale_revision"):
            self.seal(job, dict(failed, projection=dict(projection, rollback_revision_id="r0")))
        self.seal(job, dict(failed, projection=projection))
        broken = self.claim("broken")
        self.assertEqual(broken["context"]["parent_node_id"], a["node_id"])
        args = answer(broken, proposal("repair", 64), proposal("stale"))
        args["proposals"][1]["parent_revision_id"] = "r0"
        receipt = self.call("tree_submit_analysis", args)
        self.assertEqual(receipt["items"][1]["reason"], "stale_revision")
        repair = self.take()
        self.assertEqual(repair["parent_revision_id"], "rA")
        status = self.status()
        self.assertNotIn('"change":', json.dumps(status))
        self.assertNotIn('"context":', json.dumps(status))
        self.assertEqual(self.status(node_id=repair["node_id"])["nodes"][0]["source_node_id"], job["node_id"])
        self.assertEqual(status["best_node_id"], a["node_id"])

    def test_shared_lease_all_or_nothing_and_protected_device(self):
        lock = site_lease(self.root, {"gpu-a", "gpu-b"})
        with exclusive(self.root / "gpu-b.lock") as other:
            self.assertTrue(other)
            with lock({"resources": ["gpu-b", "gpu-a"]}) as pair:
                self.assertFalse(pair)
                with exclusive(self.root / "gpu-a.lock") as free:
                    self.assertTrue(free)
        with lock({"resources": ["gpu-b", "gpu-a"]}) as pair:
            self.assertTrue(pair)
            with exclusive(self.root / "gpu-a.lock") as held:
                self.assertFalse(held)
        with self.assertRaisesRegex(TreeError, "unavailable"):
            with lock({"resources": ["protected"]}):
                self.fail("unauthorized device")

    def test_busy_resource_splits_and_stalled_analysis_does_not_block_run_or_status(self):
        self.open(budget=Budget(2, 1, 1, 1, 60, 10, 2))
        first_analysis, second_run, release = Event(), Event(), Event()
        slots = []

        @contextmanager
        def lease(job):
            slots.append(job["resources"])
            yield job["resources"] != ["slot1"]

        def execute(job, cancelled):
            name = job["proposal"]["proposal_id"]
            if name == "B":
                if not first_analysis.wait(3):
                    raise RuntimeError("no concurrent analysis")
                second_run.set()
            return result(name, cost=0)

        def analyze(claim, cancelled):
            first_analysis.set()
            if not release.wait(3):
                raise RuntimeError("analysis hung")
            return {"analysis": answer(claim)["analysis"], "proposals": []}

        runtime = Runtime(self.tree, execute=execute, lease=lease, analyze=analyze).start()
        try:
            self.batch(proposal("A", priority=90), proposal("B", 32))
            self.assertTrue(second_run.wait(3))
            self.assertEqual(self.status()["state"], "running")
            self.assertEqual(slots[:2], [["slot1"], ["slot2"]])
            release.set()
            self.wait_until(lambda: self.status()["state"] == "completed")
            self.assertEqual(runtime.errors, [])
        finally:
            release.set()
            runtime.stop()
        runtime.start().stop()

    def wait_until(self, condition):
        end = time.monotonic() + 3
        while not condition():
            if time.monotonic() >= end:
                self.fail("event timeout")
            time.sleep(0.01)

    def test_runtime_error_is_quarantined_while_sibling_continues(self):
        self.open()
        calls = []

        def compute(job, cancelled):
            calls.append(job["proposal"]["proposal_id"])
            if job["proposal"]["proposal_id"] == "A":
                raise RuntimeError("private exception")
            return result("B")

        runtime = Runtime(self.tree, execute=compute, lease=site_lease(self.root, ["slot1", "slot2"])).start()
        try:
            self.batch(proposal("A"), proposal("B", 32))
            self.wait_until(lambda: self.tree.unresolved() and
                            any(n["analysis_state"] == "pending" for n in self.status()["nodes"]))
            self.assertEqual(self.claim()["context"]["result"]["revision_id"], "rB")
            self.assertNotIn("private exception", json.dumps(self.status()))
        finally:
            runtime.stop()
        self.open()
        self.assertEqual(sorted(calls), ["A", "B"])
        self.assertEqual(self.status()["budget"]["parallel"], 1)
        self.assertEqual(self.tree.unresolved()[0]["kind"], "run")

    def test_real_cancellation_and_unknown_model_recovery(self):
        self.open()
        started = Event()

        def analyze(claim, cancelled):
            started.set()
            self.wait_until(cancelled)
            raise TimeoutError

        runtime = Runtime(self.tree, execute=lambda job, cancel: result(),
                          lease=site_lease(self.root, ["slot1", "slot2"]), analyze=analyze).start()
        try:
            self.batch(proposal("A"))
            self.assertTrue(started.wait(3))
        finally:
            runtime.stop()
        self.open()
        outstanding, = self.tree.unresolved()
        self.assertEqual(outstanding["kind"], "analysis")
        self.tree.reconcile(outstanding["id"], {"charged": True})
        self.assertEqual(self.status()["state"], "completed")

    def test_budget_depth_nodes_card_time_and_model_limit(self):
        self.open(budget=Budget(2, 1, 2, 1, 60, 10, 1))
        results = self.batch(proposal("A", priority=99), proposal("B", 32), proposal("C", 64))
        self.assertEqual(results[-1]["reason"], "node_limit")
        a = self.take()
        self.assertIsNone(self.take())
        self.seal(a, result(cost=10))
        c = self.claim()
        reply = self.call("tree_submit_analysis", answer(c, proposal("D", 64)))
        self.assertEqual(reply["items"][0]["reason"], "node_limit")
        status = self.status()
        self.assertEqual(status["state"], "exhausted")
        self.assertEqual(status["budget"]["gpu_seconds"], 0)
        self.assertEqual(status["budget"]["model_calls"], 0)
        self.assertEqual(self.status(node_id=results[1]["node_id"])["nodes"][0]["execution_state"], "cancelled")
        with self.assertRaisesRegex(TreeError, "stopped"):
            self.call("tree_control", dict(request_id="retry", action="resume"))

    def test_depth_and_pending_model_exhaustion(self):
        self.open(budget=Budget(4, 1, 2, 1, 60, 45, 1))
        self.batch(proposal("A", priority=99), proposal("B", 32))
        self.seal(self.take(), result())
        c = self.claim()
        self.seal(self.take(), result("B"))
        self.assertIsNone(self.claim("empty"))
        self.assertEqual(self.status()["state"], "running")
        reply = self.call("tree_submit_analysis", answer(c, proposal("C", 64)))
        self.assertEqual(reply["items"][0]["reason"], "depth_limit")
        status = self.status()
        self.assertEqual(status["state"], "exhausted")
        self.assertEqual(sum(n["analysis_state"] == "skipped" for n in status["nodes"]), 1)

    @patch("agent_framework.optimization_tree.ledger.time")
    def test_wall_budget_survives_reopen_and_blocks_late_analysis(self, clock):
        clock.time.return_value = 1_800_000_000.0
        deadline = clock.time.return_value + 0.25
        self.open(budget=replace(self.options["budget"], wall_seconds=0.25))
        self.batch(proposal("A"))
        clock.time.return_value += 0.125
        self.open()
        job = self.take()
        self.assertEqual(job["expires_at"], deadline)
        self.seal(job, result())
        clock.time.return_value = nextafter(deadline, -inf)
        c = self.claim()
        self.assertIsNotNone(c)
        self.assertEqual(c["expires_at"], deadline)
        for now in (deadline, nextafter(deadline, inf)):
            clock.time.return_value = now
            self.open()
            s = self.status()
            self.assertEqual(s["state"], "stopped")
            self.assertEqual(s["budget"]["wall_seconds"], 0)
            self.assertEqual(s["budget"]["model_calls"], 3)
            self.assertEqual([u["id"] for u in self.tree.unresolved()], [c["analysis_id"]])
            with self.assertRaisesRegex(TreeError, "stopped"):
                self.call("tree_submit_analysis", answer(c))
        self.tree.reconcile(c["analysis_id"], None)
        self.assertEqual(self.status()["state"], "exhausted")
        self.assertEqual(self.status()["budget"]["model_calls"], 4)
        self.assertIsNone(self.claim("fresh"))

    @patch("agent_framework.optimization_tree.ledger.time")
    def test_wall_deadline_before_first_analysis_skips_without_charge(self, clock):
        clock.time.return_value = 1_800_000_000.0
        self.open(budget=replace(self.options["budget"], wall_seconds=0.25))
        self.batch(proposal("A"))
        self.seal(self.take(), result())
        clock.time.return_value += 0.25
        self.assertIsNone(self.claim())
        clock.time.return_value = nextafter(clock.time.return_value, inf)
        self.open()
        self.assertIsNone(self.claim("fresh"))
        s = self.status()
        self.assertEqual(s["state"], "exhausted")
        self.assertEqual(s["budget"]["model_calls"], 4)
        self.assertEqual(self.tree.unresolved(), [])
        self.assertEqual([e["kind"] for e in s["events"]][-2:], ["skipped", "exhausted"])

    def test_cursor_pages_snapshot_and_no_cached_status(self):
        self.open()
        start = self.status()
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(self.status, cursor=start["cursor"], wait_ms=3000)
            self.batch(proposal("A"))
            self.assertEqual(pending.result(timeout=2)["events"][0]["kind"], "queued")
        for i in range(50):
            self.call("tree_control", {"request_id": f"stop-{i}", "action": "stop"})
            self.call("tree_control", {"request_id": f"resume-{i}", "action": "resume"})
        first = self.status()
        self.assertEqual(first["cursor"], 100)
        self.assertEqual(first["snapshot_cursor"], 102)
        self.assertTrue(first["has_more"])
        self.batch(proposal("B", 32), rid="b")
        next_page = self.status(cursor=first["cursor"])
        self.assertEqual([e["cursor"] for e in next_page["events"]], [101, 102, 103])
        self.assertFalse(next_page["has_more"])
        self.assertEqual(next_page["snapshot_cursor"], 103)
        self.assertEqual(len(first["nodes"]), 2)
        self.assertEqual(len(next_page["nodes"]), 3)
        with self.assertRaisesRegex(TreeError, "invalid_arguments"):
            self.status(cursor=104)

    def test_no_capacity_is_terminal_empty_claim_and_no_phantom_queue(self):
        self.open(budget=replace(self.options["budget"], gpu_seconds=5))
        self.assertEqual(self.batch(proposal("A"))[0]["reason"], "gpu_limit")
        self.assertEqual(self.status()["state"], "exhausted")
        self.assertEqual(len(self.status()["nodes"]), 1)
        self.assertIsNone(self.claim())

    def test_patch_visibility_and_post_completion_replay(self):
        self.open()
        patch = {"kind": "patch", "repo_id": "torch", "patch": "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n"}
        self.batch(dict(proposal("A"), change=patch))
        job = self.take()
        self.assertEqual(job["proposal"]["change"], patch)
        self.seal(job, result())
        c = self.claim()
        self.assertEqual(c["context"]["proposal"]["change"], patch)
        args = answer(c)
        response = self.call("tree_submit_analysis", args)
        self.assertIsNone(self.claim("after"))
        self.assertEqual(self.call("tree_submit_analysis", args), response)
        self.assertNotIn("patch", json.dumps(self.status()))
