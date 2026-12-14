"""Local CPU host boundaries. Callback checks alone never prove tree dispatch."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest

from agent_framework.integration.agent_tools import TREE_PROFILE, preflight
from agent_framework.integration.agent_tools._tree_cpu import (
    EXPECTED, GROUPS, Slots, TrialHost, checked, digest,
)


class LeaseTests(unittest.TestCase):
    def test_whole_group_nonblocking_and_exception_safe(self):
        with TemporaryDirectory() as tmp:
            groups = (("compute", "scratch"), ("another", "scratch"), ("another",))
            slots = Slots(Path(tmp), groups)
            jobs = [dict(resources=list(group), node_id=str(n), attempt_id="try")
                    for n, group in enumerate(groups)]
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with slots.lease(jobs[0]) as first:
                    self.assertTrue(first)
                    with slots.lease(jobs[1]) as blocked:
                        self.assertFalse(blocked)
                    with slots.lease(jobs[2]) as free:
                        self.assertTrue(free)
                    raise RuntimeError("stop")
            with slots.lease(jobs[1]) as recovered:
                self.assertTrue(recovered)
            self.assertFalse(slots.held)
            with self.assertRaises(ValueError), slots.lease(dict(jobs[0], resources=["other"])):
                self.fail("unknown slot")


MODULES = preflight(profile=TREE_PROFILE)["modules"]


@unittest.skipUnless(all(MODULES[k]["files"] == "match"
                         for k in ("source_revisions", "source_runtime")),
                     "Requires reviewed tree source and build exports")
class CPUHostTests(unittest.TestCase):
    def test_real_child_binding_replay_and_cancel(self):
        with TemporaryDirectory() as tmp:
            host = TrialHost(Path(tmp).resolve(), "cpu-trial", "trial-tree")
            base = host.baseline("root")
            job = dict(**host.identity, node_id="child", parent_node_id="root",
                       parent_revision_id=base["revision_id"], run_id="run", attempt_id="try",
                       resources=list(GROUPS[1]), expires_at=time.time() + 60,
                       proposal=dict(change=dict(kind="config", key="tile", value=16)))

            def invoke(item, stop=lambda: False):
                with host.lease(item) as acquired:
                    self.assertTrue(acquired)
                    return host.execute(item, stop)

            self.assertEqual(host.execute(job, lambda: False)["status"], "failed")
            self.assertEqual(invoke(dict(job, parent_revision_id="stale"))["status"], "failed")
            self.assertEqual(invoke(dict(job, expires_at=0))["status"], "failed")
            result = invoke(job)
            self.assertEqual(result["status"], "succeeded")
            entry = host.evidence[result["evidence_ids"][0]]
            self.assertEqual(digest(entry), result["evidence_ids"][0])
            root = host.evidence[base["evidence_ids"][0]]
            binding = entry["binding"]
            self.assertEqual(digest(binding), entry["process"]["binding_sha256"])
            self.assertEqual(binding["parent_revision_id"], base["revision_id"])
            for key in ("commit", "tree"):
                self.assertEqual(binding["baseline"]["repos"][0][key], root["binding"]["snapshot"][key])
            self.assertEqual(binding["snapshot"]["git_parent"], root["binding"]["snapshot"]["commit"])
            self.assertNotEqual(entry["process"]["instance"], root["process"]["instance"])
            self.assertEqual(entry["process"]["loaded_sha256"], binding["snapshot"]["module_sha256"])
            self.assertEqual(entry["process"]["actual"], EXPECTED)
            self.assertEqual(entry["process"]["returncode"], 0)
            self.assertEqual(invoke(job)["status"], "failed")  # Never execute twice.
            stop_job = dict(job, node_id="cancel", run_id="run2", attempt_id="try2")
            live = lambda: any(e["event"] == "live" and e["node_id"] == "cancel" and
                               time.monotonic_ns() - e["after_ns"] > 100_000_000 for e in host.timeline)
            failed = invoke(stop_job, live)
            self.assertEqual((failed["status"], failed["score"], failed["evidence_ids"]),
                             ("failed", None, []))
            events = [e for e in host.timeline if e["node_id"] == "cancel"]
            self.assertEqual([e["event"] for e in events],
                             ["acquired", "live", "exit", "rejected", "released"])
            self.assertLess(events[2]["returncode"], 0)
            self.assertFalse(host.held)
            self.assertEqual(len(host.evidence), 2)


@unittest.skipUnless(find_spec("jsonschema") and all(MODULES[k]["files"] == "match" for k in (
    "source_revisions", "source_runtime", "optimization_tree", "mcp_service")),
    "Requires the pinned tree core, service, source, build and jsonschema")
class TreeBoundaryTests(unittest.TestCase):
    def test_service_reopen_revoke_stop(self):
        from agent_framework.integration.agent_tools.tree import (
            ALLOWED, bind_tree, identity, service_for, snapshot,
        )
        from agent_framework.optimization_tree import ROOT_NODE_ID, Runtime

        running = Event()

        class Observed(TrialHost):
            def record(self, node, event, **fields):
                super().record(node, event, **fields)
                if event == "live" and node != ROOT_NODE_ID:
                    running.set()

        session = "boundary"
        with TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            host = Observed(work, identity(session)["task_id"], "tree-" + session)
            base = host.baseline(ROOT_NODE_ID)
            tree, observer = bind_tree(host, base)
            service, grant = service_for(tree, work, session)
            caps = checked(service, "task_status")["capabilities"]
            self.assertEqual({k for k in caps if k.startswith("tree_") and caps[k]["available"]},
                             set(ALLOWED))
            self.assertFalse(caps["tree_control"]["available"])
            stop = dict(request_id="stop", action="stop")
            self.assertEqual(service.call("tree_control", stop)["error"]["code"], "unavailable")
            self.assertIsNone(checked(service, "tree_claim_analysis", request_id="empty")["claim"])
            args = dict(request_id="submit", parent_node_id=ROOT_NODE_ID,
                        parent_revision_id=base["revision_id"],
                        proposals=[dict(proposal_id="trial", hypothesis="Tile the sum",
                                        expected="Lower overhead", risk="Memory",
                                        validation="Compare the total", priority=5,
                                        change=dict(kind="config", key="tile", value=16))])
            reply = checked(service, "tree_propose", **args)
            self.assertEqual(reply["items"][0]["status"], "queued")
            grant.revoke()
            self.assertEqual(service.call("tree_propose", args)["error"]["code"], "unavailable")
            # Reconnect with the same actor and exact request. Check before starting the dispatcher.
            reopened, reader = bind_tree(host, base, fresh=False)
            current, _ = service_for(reopened, work, session)
            before = snapshot(observer)
            self.assertEqual(checked(current, "tree_propose", **args), reply)
            self.assertEqual(snapshot(reader)["events"], before["events"])
            altered = dict(args, parent_revision_id="wrong")
            self.assertEqual(current.call("tree_propose", altered)["error"]["code"], "conflict")
            ops = tree.bind(actor_id="operator", scopes={"control"})
            runtime = Runtime(tree, execute=host.execute, lease=host.lease, analyze=None)
            runtime.start()
            try:
                self.assertTrue(running.wait(timeout=45))
                self.assertEqual(ops.call("tree_control", stop)["state"], "stopped")
            finally:
                runtime.stop()
            # After stop the core fences the in-flight item. Never reconcile it
            # from an assumption about what the child managed to do.
            pending, = tree.unresolved()
            self.assertEqual(pending["kind"], "run")
            self.assertFalse(host.held or host.children)
            self.assertEqual(len(host.evidence), 1)
            node = reply["items"][0]["node_id"]
            events = [r["event"] for r in host.timeline if r["node_id"] == node]
            self.assertLess(events.index("exit"), events.index("released"))
            self.assertEqual(checked(current, "tree_propose", **args), reply)
            self.assertEqual(current.call("tree_propose", dict(args, request_id="late"))
                             ["error"]["code"], "stopped")
            self.assertEqual(len(snapshot(reader)["nodes"]), 2)
