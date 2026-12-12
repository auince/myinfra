"""Local CPU host boundaries. Callback checks alone never prove tree dispatch."""

from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from agent_framework.integration.agent_tools import _files, preflight
from agent_framework.integration.agent_tools._tree_cpu import (
    EXPECTED, GROUPS, Slots, TrialHost, digest,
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


# Isolated review of the exact #43 tree extension against the unchanged #44.
# This lower-level check never selects or overrides a composition profile.
GIT_REVIEW = "8891ff41f04c2870f3574f3185117a4c33078ccb262b425156159eb9a8060307"


@unittest.skipUnless(_files(("source_revisions/*.py",), GIT_REVIEW) == "match"
                     and preflight()["modules"]["source_runtime"]["files"] == "match",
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
