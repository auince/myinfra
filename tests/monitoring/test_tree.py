import copy
import http.client
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from agent_framework.monitoring import importer, schema, store, tree
from agent_framework.monitoring.server import MonitoringHTTPServer


def node(key, parent=None, **overrides):
    return dict({
        "node_id": key, "parent_node_id": parent, "depth": int(parent is not None),
        "hypothesis": "Check this direction", "parent_revision_id": "r0" if parent else None,
        "revision_id": "r0" if parent is None else None,
        "execution_state": "succeeded" if parent is None else "queued",
        "analysis_state": "none", "adoption": "baseline" if parent is None else "trial",
        "created_at": 1700000000, "updated_at": 1700000001,
    }, **overrides)


def status(**overrides):
    return dict({
        "version": "optimization-tree-v1", "task_id": "task-demo", "tree_id": "tree-demo",
        "root_node_id": "root", "best_node_id": "root", "state": "running",
        "nodes": [node("root", score=100), node("node-a", "root"), node("node-b", "root")],
        "cursor": 2, "snapshot_cursor": 3, "has_more": True,
        "events": [{"cursor": 2, "task_id": "task-demo", "tree_id": "tree-demo", "kind": "queued"}],
        "budget": {"wall_seconds": 50},
    }, **overrides)


class TreeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = self.folder / "monitor.sqlite"
        self.export = self.folder / "status.json"
        self.seed("first", "main-source", "task-demo", attempts=2)
        self.seed("other", "secondary-source", "task-demo")
        self.seed("other-attempt", "main-source", "elsewhere")
        self.seed("unbound", "main-source", None)

    def seed(self, run, origin, task_id, attempts=1):
        source = self.folder / (run + ".jsonl")
        records = [
            {"record": "attempt", "run_id": run, "attempt_id": f"A{i}", "ordinal": i, "type": "training",
             "task_id": task_id, "updated_at": "2026-12-13T01:00:00Z"}
            for i in range(1, attempts + 1)
        ]
        source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        importer.import_jsonl(self.db, source, "simulated", run, origin)

    def ingest(self, value, task="task-demo", origin="main-source", identity="tree-demo", reviewed=False,
               kind="simulated"):
        self.export.write_text(json.dumps(value), encoding="utf-8")
        return tree.import_snapshot(self.db, self.export, kind, task, origin, identity, reviewed_text=reviewed)

    def current(self, task="task-demo"):
        with store.database(self.db) as (db, _):
            return tree.public_tree(db, task)

    def http(self, port, path, method="GET"):
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
            conn.request(method, path)
            reply = conn.getresponse()
            body = reply.read()
            return reply.status, json.loads(body) if "application/json" in reply.headers["Content-Type"] else body

    def start(self, static_dir=None):
        server = MonitoringHTTPServer(self.db, port=0, static_dir=static_dir)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server.server_port

    def test_version_uses_whole_tree_not_event_page_or_budget(self):
        first = status()
        self.assertTrue(self.ingest(first)["accepted"])
        replay = status(events=[], cursor=3, has_more=False, budget={"wall_seconds": 3})
        replay["nodes"].reverse()
        self.assertFalse(self.ingest(replay)["accepted"])
        self.assertFalse(self.ingest(status(snapshot_cursor=2, has_more=False))["accepted"])
        conflict = status(state="stopped")
        with self.assertRaisesRegex(schema.MonitorError, "tree_snapshot_conflict"):
            self.ingest(conflict)
        no_version = status()
        no_version.pop("snapshot_cursor")
        with self.assertRaisesRegex(schema.MonitorError, "tree_snapshot_version_missing"):
            self.ingest(no_version)
        with self.assertRaisesRegex(schema.MonitorError, "unsupported_tree_version"):
            self.ingest(status(version="optimization-tree-v2"))
        self.assertTrue(self.ingest(status(snapshot_cursor=4, state="stopped"))["accepted"])
        self.assertFalse(self.ingest(first)["accepted"])
        saved = self.current()["tree"]
        self.assertEqual((saved["snapshot_cursor"], saved["state"]), (4, "stopped"))
        for internal in ("cursor", "has_more", "events", "budget"):
            self.assertNotIn(internal, saved)

    def test_source_task_and_tree_are_bound_before_public_projection(self):
        with store.database(self.db) as (db, _):
            secondary = store.task_fields(db, "other")["task_id"]
        primary = status()
        primary["nodes"][1].update(run_id="first", attempt_id="A1")
        primary["nodes"][2].update(run_id="other", attempt_id="A1")
        self.ingest(primary)
        with self.assertRaisesRegex(schema.MonitorError, "tree_task_mismatch"):
            self.ingest(primary, task=secondary)
        with self.assertRaisesRegex(schema.MonitorError, "tree_task_mismatch"):
            self.ingest(status(task_id="forged-task", events=[]))
        with self.assertRaisesRegex(schema.MonitorError, "tree_identity_mismatch"):
            self.ingest(primary, identity="another-tree")
        with self.assertRaisesRegex(schema.MonitorError, "tree_identity_conflict"):
            self.ingest(status(tree_id="another-tree", events=[]), identity="another-tree")
        with self.assertRaisesRegex(schema.MonitorError, "data_kind_mismatch"):
            self.ingest(primary, kind="replay")

        secondary_value = status()
        secondary_value["nodes"][1].update(run_id="other", attempt_id="A1")
        secondary_value["nodes"][2].update(run_id="other", attempt_id="unrecorded")
        self.ingest(secondary_value, task=secondary, origin="secondary-source")
        p = self.current()
        s = self.current(secondary)
        self.assertEqual(p["source_task_id"], s["source_task_id"])
        self.assertNotEqual(p["task_id"], s["task_id"])
        self.assertEqual([(n["run_id"], n["attempt_id"]) for n in p["tree"]["nodes"]],
                         [(None, None), ("first", "A1"), (None, None)])
        self.assertEqual([(n["run_id"], n["attempt_id"]) for n in s["tree"]["nodes"]],
                         [(None, None), ("other", "A1"), (None, None)])

    def test_view_preserves_authority_and_privacy_for_model_text_and_rollback(self):
        value = status(best_node_id="node-a")
        value["nodes"][1].update(
            execution_state="succeeded", revision_id="rA", score=110, gain_vs_root=0.100000001, gain_vs_parent=0,
            change_summary="Verified safe change", failure_reason="Discard this failure text",
            analysis_state="submitted", analysis={"decision": "explore", "findings": "A safe finding",
                                                   "next_steps": "Look at /private/arbitrary",
                                                   "evidence_ids": ["private-evidence-key"], "context": "private-context"},
        )
        value["nodes"][2].update(execution_state="failed", source_node_id="node-a",
                                 rollback_node_id="root", rollback_revision_id="r0", failure_reason="Validation failed",
                                 rollback_evidence_ids=["private-rollback-key"], hypothesis="password=example-secret",
                                 patch="private-patch")
        self.ingest(value)
        self.assertIsNone(self.current()["tree"]["nodes"][1]["analysis"]["findings"])
        value["snapshot_cursor"] = 4
        self.ingest(value, reviewed=True)
        saved = self.current()["tree"]
        winner, failed = saved["nodes"][1:]
        self.assertEqual((winner["gain_vs_root"], winner["gain_vs_parent"], winner["score"], winner["adoption"]),
                         (0.100000001, 0, 110, "trial"))
        self.assertEqual((winner["score_unit"], winner["gain_unit"]), (None, "ratio"))
        self.assertEqual(winner["analysis"], {"decision": "explore", "findings": "A safe finding", "next_steps": None})
        self.assertEqual(winner["change_summary"], "Verified safe change")
        self.assertIsNone(winner["failure_reason"])
        self.assertIsNone(failed["hypothesis"])
        self.assertEqual(failed["source_node_id"], "node-a")
        self.assertEqual(failed["rollback"], {"node_id": "root", "revision_id": "r0"})
        self.assertEqual(failed["failure_reason"], "Validation failed")
        with store.database(self.db) as (db, _):
            stored = db.execute("SELECT payload FROM monitor_trees").fetchone()[0]
        for marker in ("private-rollback-key", "private-context", "private-patch", "private-evidence-key",
                       "example-secret", "/private/arbitrary"):
            self.assertNotIn(marker, json.dumps(saved) + stored)

    def test_rejects_mixed_pages_invalid_tree_and_unproved_rollback(self):
        wrong = status()
        wrong["events"][0]["task_id"] = "another"
        orphan = status()
        orphan["nodes"][1]["parent_node_id"] = "missing"
        forged = status()
        forged["nodes"][2].update(rollback_node_id="node-a", rollback_revision_id="r0", rollback_evidence_ids=["ev"])
        empty = copy.deepcopy(forged)
        empty["nodes"][2].update(rollback_node_id="root", rollback_evidence_ids=[])
        invalid = ((wrong, "invalid_tree_events"), (orphan, "invalid_tree_parent"),
                   (forged, "invalid_tree_rollback"), (empty, "invalid_tree_rollback"))
        for value, code in invalid:
            with self.subTest(code=code), self.assertRaisesRegex(schema.MonitorError, code):
                self.ingest(value)
        self.assertFalse(self.current()["has_tree"])

    def test_register_tree_before_runs_without_aliasing_another_task(self):
        value = status(task_id="tree-only", events=[])
        value["nodes"][1].update(run_id="late-run", attempt_id="A1")
        self.export.write_text(json.dumps(value), encoding="utf-8")
        args = (self.db, self.export, "simulated", "tree-only", "main-source", "tree-demo")
        with self.assertRaisesRegex(schema.MonitorError, "task_not_found"):
            tree.import_snapshot(*args)
        with self.assertRaisesRegex(schema.MonitorError, "tree_task_mismatch"):
            tree.import_snapshot(self.db, self.export, "simulated", "task-demo", "main-source", "tree-demo",
                                 register_task=True)
        self.assertTrue(tree.import_snapshot(*args, register_task=True)["accepted"])
        self.assertFalse(tree.import_snapshot(*args)["accepted"])
        before = self.current("tree-only")["tree"]
        self.assertIsNone(before["nodes"][1]["run_id"])
        self.assertFalse(self.current("task-demo")["has_tree"])
        self.seed("late-run", "main-source", "tree-only")
        after = self.current("tree-only")["tree"]
        self.assertEqual(after["snapshot_cursor"], before["snapshot_cursor"])
        self.assertEqual((after["nodes"][1]["run_id"], after["nodes"][1]["attempt_id"]), ("late-run", "A1"))

    def test_same_origin_api_and_legacy_database_without_tree_table(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DROP TABLE monitor_trees")
            db.commit()
        assets = self.folder / "static"
        assets.mkdir()
        (assets / "index.html").write_text("<title>Demo</title>", encoding="utf-8")
        port = self.start(assets)
        prefix = "/api/v1/tasks/"
        route = prefix + "task-demo/optimization-tree"
        status_code, old = self.http(port, route)
        self.assertEqual((status_code, old["has_tree"], old["tree"]), (200, False, None))
        fallback = prefix + quote("~run.unbound", safe="") + "/optimization-tree"
        self.assertFalse(self.http(port, fallback)[1]["has_tree"])
        self.assertEqual(self.http(port, prefix + "unknown/optimization-tree")[0], 404)
        self.assertEqual(self.http(port, route + "?cursor=1")[0], 400)
        self.assertEqual(self.http(port, route, method="POST")[0], 405)
        value = status()
        value["nodes"][1].update(run_id="first", attempt_id="A1")
        self.ingest(value)
        status_code, current = self.http(port, route)
        self.assertEqual((status_code, current["has_tree"], current["data_kind"]), (200, True, "simulated"))
        self.assertFalse(current["acceptance_eligible"])
        self.assertEqual(self.http(port, "/")[1], b"<title>Demo</title>")
        self.assertEqual(self.http(port, "/api/v1/runs?group_by=task")[0], 200)
        detail = self.http(port, "/api/v1/runs/first?attempt_id=A1")[1]
        self.assertEqual((detail["summary"]["attempt_id"], detail["selected"]["attempt_id"]), ("A2", "A1"))
        self.assertEqual(self.http(port, "/api/v1/runs/first/attempts/A1/events")[0], 200)


if __name__ == "__main__":
    unittest.main()
