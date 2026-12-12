import http.client
import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
from urllib.parse import urlencode

from agent_framework.monitoring import importer, tree
from agent_framework.monitoring.server import MonitoringHTTPServer


class TaskDiscoveryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "monitor.sqlite"
        self.now = "2026-12-13T02:00:00Z"

    def add_run(self, run_id, task_id, *, source="source-main", name=None, model="Test model",
                updated="2026-12-13T01:00:00Z", ordinal=1, status="running"):
        path = self.root / "runs.jsonl"
        row = {"record": "attempt", "run_id": run_id, "attempt_id": f"A{ordinal}", "ordinal": ordinal,
               "task_id": task_id, "task_name": name, "type": "training", "status": status,
               "model": model, "updated_at": updated}
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        return importer.import_jsonl(self.db, path, "simulated", f"{run_id}-{ordinal}", source)

    def add_tree(self, task_id, *, stamp=1797123600.125, version=1):
        path = self.root / "tree.json"
        value = {
            "version": "optimization-tree-v1", "task_id": task_id, "tree_id": "tree-unit",
            "root_node_id": "root", "best_node_id": "root", "state": "running",
            "snapshot_cursor": version, "cursor": version, "has_more": False, "events": [],
            "nodes": [{"node_id": "root", "depth": 0, "updated_at": stamp,
                       "adoption": "baseline", "execution_state": "succeeded", "analysis_state": "none"}],
        }
        path.write_text(json.dumps(value), encoding="utf-8")
        return tree.import_snapshot(self.db, path, "simulated", task_id, "source-main", "tree-unit",
                                    register_task=True)

    def start(self):
        server = MonitoringHTTPServer(self.db, port=0, clock=lambda: self.now)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        return server.server_port

    def request(self, port, path, params=None, expected=200, method="GET"):
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as conn:
            uri = path + ("?" + urlencode(params) if params else "")
            conn.request(method, uri)
            response = conn.getresponse()
            body = json.loads(response.read())
            self.assertEqual(response.status, expected, body)
            return body

    def tasks(self, port, **params):
        return self.request(port, "/api/v1/tasks", params)

    def runs(self, port, **params):
        return self.request(port, "/api/v1/runs", params)

    def test_zero_run_and_first_real_run_are_one_task(self):
        self.add_tree("queued-tree")
        port = self.start()
        zero = self.tasks(port)
        self.assertEqual(zero["items"], [{
            "task_id": "queued-tree", "task_name": None, "data_kind": "simulated",
            "has_tree": True, "run_count": 0, "latest_run": None, "updated_at": "2026-12-13T01:00:00.125000Z",
        }])
        self.assertFalse(zero["acceptance_eligible"])
        self.assertIsNone(zero["next_cursor"])
        self.assertEqual(self.runs(port, group_by="task")["items"], [])
        self.assertTrue(self.request(port, "/api/v1/tasks/queued-tree/optimization-tree")["has_tree"])
        self.add_run("first", "queued-tree", name="Registered")
        self.add_run("first", "queued-tree", name="Registered", ordinal=2)
        rows = self.tasks(port)["items"]
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["task_name"], rows[0]["run_count"], rows[0]["latest_run"]["attempt_id"]),
                         ("Registered", 1, "A2"))
        self.assertTrue(rows[0]["has_tree"])
        old = self.runs(port, group_by="task")["items"]
        self.assertEqual([(r["run_id"], r["run_count"]) for r in old], [("first", 1)])

    def test_run_and_task_filters_keep_actual_count_and_scope(self):
        self.add_tree("queued-tree")
        self.add_run("old-fast", "batch", name="Visible name", model="Needle", status="succeeded")
        self.add_run("latest", "batch", updated="2026-12-13T01:01:00Z")
        self.add_run("other-origin", "batch", source="private-origin-marker")
        self.add_run("without-binding", None)
        port = self.start()
        items = self.tasks(port)["items"]
        self.assertEqual(len(items), 4)
        self.assertIn("~run.without-binding", [row["task_id"] for row in items])
        self.assertEqual(sum(row["task_id"].endswith("batch") for row in items), 2)
        self.assertNotIn("source_task_id", json.dumps(items))
        self.assertNotIn("private-origin-marker", json.dumps(items))
        primary = self.tasks(port, task_id="batch")["items"][0]
        self.assertEqual((primary["task_name"], primary["latest_run"]["run_id"], primary["run_count"]),
                         ("Visible name", "latest", 2))
        filtered = self.tasks(port, q="NEEDLE", status="succeeded")["items"]
        self.assertEqual([(row["latest_run"]["run_id"], row["run_count"]) for row in filtered], [("old-fast", 2)])
        self.assertEqual(self.tasks(port, q="visible name")["items"][0]["latest_run"]["run_id"], "latest")
        self.assertEqual(self.tasks(port, q="QUEUED")["items"][0]["task_id"], "queued-tree")
        for field, value in (("type", "training"), ("status", "running"), ("freshness", "no_telemetry")):
            self.assertEqual(self.tasks(port, has_tree="true", **{field: value})["items"], [])
        self.assertEqual(len(self.tasks(port, has_tree="false")["items"]), 3)
        self.request(port, "/api/v1/tasks", {"has_tree": "unknown"}, expected=400)
        self.request(port, "/api/v1/tasks", expected=405, method="POST")

    def test_cursors_pin_both_revisions_and_reject_other_query_scopes(self):
        self.add_run("one", "newest", updated="2026-12-13T01:02:00Z")
        self.add_tree("older-tree")
        self.add_tree("unknown-time", stamp=None)
        port = self.start()
        first = self.tasks(port, limit=1)
        self.assertEqual(first["items"][0]["task_id"], "newest")
        cursor = first["next_cursor"]
        self.add_tree("older-tree", stamp=1797123900, version=2)
        self.add_tree("new-tree", stamp=1797123960)
        self.add_run("new-run", "older-tree", updated="2026-12-13T01:08:00Z")
        pinned = self.tasks(port, cursor=cursor, limit=1)
        self.assertEqual([(row["task_id"], row["run_count"]) for row in pinned["items"]], [("older-tree", 0)])
        self.assertEqual(pinned["items"][0]["updated_at"], "2026-12-13T01:00:00.125000Z")
        final = self.tasks(port, cursor=pinned["next_cursor"], limit=1)
        self.assertEqual(final["items"][0]["task_id"], "unknown-time")
        self.assertIsNone(final["next_cursor"])
        refreshed = self.tasks(port)["items"]
        self.assertEqual([row["task_id"] for row in refreshed], ["older-tree", "new-tree", "newest", "unknown-time"])
        self.assertEqual(self.tasks(port, sort="updated_at")["items"][-1]["task_id"], "unknown-time")
        self.request(port, "/api/v1/runs", {"cursor": cursor}, expected=400)
        self.request(port, "/api/v1/tasks", {"cursor": cursor, "has_tree": "true"}, expected=400)
        self.now = "2026-12-13T02:16:00Z"
        self.request(port, "/api/v1/tasks", {"cursor": cursor}, expected=410)

    def test_read_legacy_tree_and_bind_cursor_through_first_upgrade_write(self):
        self.add_run("one", "run-task", updated="2026-12-13T01:02:00Z")
        self.add_tree("legacy-tree")
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DROP TABLE task_tree_versions")
            db.commit()
        port = self.start()
        file_before = self.db.read_bytes()
        first = self.tasks(port, limit=1)
        self.assertEqual(first["items"][0]["task_id"], "run-task")
        self.assertEqual(self.db.read_bytes(), file_before)
        self.add_tree("legacy-tree", stamp=1797123960, version=2)
        old = self.tasks(port, cursor=first["next_cursor"], limit=1)["items"][0]
        self.assertEqual((old["task_id"], old["updated_at"]), ("legacy-tree", "2026-12-13T01:00:00.125000Z"))
        fresh = self.tasks(port, limit=1)["items"][0]
        self.assertEqual((fresh["task_id"], fresh["updated_at"]), ("legacy-tree", "2026-12-13T01:06:00Z"))


    def test_old_runs_only_database_and_equal_timestamp_pagination(self):
        self.add_run("one", "task-a")
        self.add_run("two", "task-b")
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("DROP TABLE task_tree_versions")
            db.execute("DROP TABLE monitor_trees")
            db.commit()
        port = self.start()
        before = self.db.read_bytes()
        first = self.tasks(port, limit=1)
        second = self.tasks(port, limit=1, cursor=first["next_cursor"])
        actual = first["items"] + second["items"]
        self.assertEqual([(row["task_id"], row["has_tree"]) for row in actual],
                         [("task-b", False), ("task-a", False)])
        self.assertIsNone(second["next_cursor"])
        self.assertEqual([row["task_id"] for row in self.tasks(port, sort="updated_at")["items"]],
                         ["task-a", "task-b"])
        self.assertEqual(self.tasks(port, has_tree="true")["items"], [])
        self.assertEqual(self.runs(port, group_by="task")["items"][0]["run_count"], 1)
        self.assertEqual(self.db.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
