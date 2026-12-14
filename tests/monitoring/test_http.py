import http.client
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from urllib.parse import urlencode

from agent_framework.monitoring import importer
from agent_framework.monitoring.server import MonitoringHTTPServer


EXAMPLE = Path("agent_framework/monitoring/examples/simulated-v0.jsonl")
AT = "2026-12-12T08:05:12Z"


class HTTPTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.db = self.root / "simulated.sqlite"
        importer.import_jsonl(self.db, EXAMPLE, "simulated", "demo")
        self.now = AT

    def start(self, static_dir=None, as_of=AT):
        server = MonitoringHTTPServer(self.db, port=0, static_dir=static_dir, as_of=as_of, clock=lambda: self.now)
        runner = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        runner.start()
        self.addCleanup(server.server_close)
        self.addCleanup(runner.join, 2)
        self.addCleanup(server.shutdown)
        return server.server_port

    def request(self, port, path, method="GET", headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            conn.request(method, path, headers=headers or {})
            response = conn.getresponse()
            body = response.read()
            if "application/json" in response.headers.get("Content-Type", "") and body:
                body = json.loads(body)
            return response.status, body, response.headers
        finally:
            conn.close()

    def get(self, port, path, expected=200):
        status, body, _ = self.request(port, path)
        self.assertEqual(status, expected, body)
        if expected == 200:
            self.assertEqual((body["schema_version"], body["data_kind"], body["acceptance_eligible"]),
                             ("v0", "simulated", False))
        return body

    def append_run(self, run, timestamp, task=None, name=None, origin=None, status="running", stream=None, attempt=1):
        path = self.root / "new.jsonl"
        record = {"record": "attempt", "run_id": run, "attempt_id": f"A{attempt}", "ordinal": attempt,
                  "type": "training", "status": status, "model": "Common-demo", "updated_at": timestamp}
        if task is not None:
            record.update(task_id=task, task_name=name, task_source=origin)
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        importer.import_jsonl(self.db, path, "simulated", stream or f"{run}-{attempt}")

    def test_r7_detail_historical_sealed_and_contiguous_reconnect(self):
        port = self.start()
        result = self.get(port, "/api/v1/runs?q=GRPO&status=running&type=training&freshness=fresh")
        self.assertEqual([(row["run_id"], row["attempt_id"]) for row in result["items"]], [("R7", "A2")])
        detail = self.get(port, "/api/v1/runs/R7")
        self.assertEqual(detail["selected"]["progress"]["current"], 42)
        self.assertIsNone(detail["selected"]["progress"]["total"])
        self.assertEqual(detail["selected"]["last_sample_at"], "2026-12-12T08:05:11Z")
        self.assertEqual(detail["selected"]["updated_at"], AT)
        self.assertEqual(detail["selected"]["resumed_from"], {"attempt_id": "A1", "global_step": 40})
        self.assertIsNone(detail["final_result"])
        historical = self.get(port, "/api/v1/runs/R7?attempt_id=A1")
        self.assertEqual(historical["summary"]["attempt_id"], "A2")
        self.assertEqual(historical["selected"]["status"], "failed")
        self.assertEqual(historical["selected"]["failure_reason"], "进程退出")
        old = self.get(port, "/api/v1/runs/R7/attempts/A1/events")
        self.assertEqual((old["last_seq"], old["sealed"], old["has_more"]), (2, True, False))

        path = "/api/v1/runs/R7/attempts/A2/events"
        resume = self.get(port, path + "?limit=1")
        self.assertEqual(resume["events"][0]["kind"], "resume")
        middle = self.get(port, path + "?after_seq=1&limit=2")
        self.assertEqual((middle["first_available_seq"], middle["last_seq"], middle["next_after_seq"]), (1, 4, 3))
        self.assertTrue(middle["has_more"])
        self.assertEqual([(e["seq"], e["global_step"], e["phase"], e["value"]) for e in middle["events"]],
                         [(2, 42, "train", 0.62), (3, 42, "eval", 0.71)])
        tail = self.get(port, path + "?after_seq=3&limit=2")
        self.assertEqual((tail["next_after_seq"], tail["sealed"], tail["has_more"]), (4, False, False))
        self.assertEqual((tail["events"][0]["global_step"], tail["events"][0]["value"],
                          tail["events"][0]["missing_reason"]), (43, None, "未采集"))
        empty = self.get(port, path + "?after_seq=4")
        self.assertEqual((empty["events"], empty["next_after_seq"]), ([], 4))

    def test_list_pagination_keeps_snapshot_and_cursor_scope(self):
        port = self.start()
        path = "/api/v1/runs?"
        first = self.get(port, path + "limit=1")
        self.assertEqual(first["items"][0]["run_id"], "R7")
        token = first["next_cursor"]
        self.append_run("NEW", "2026-12-12T08:07:00Z")
        next_page = self.get(port, path + urlencode({"limit": 1, "cursor": token}))
        self.assertEqual(next_page["items"][0]["run_id"], "V1")
        fresh = self.get(port, path + "limit=1")
        self.assertEqual(fresh["items"][0]["run_id"], "NEW")
        for change in ({"status": "running"}, {"group_by": "task"}, {"task_id": "~run.R7"}, {"sort": "updated_at"}):
            self.get(port, path + urlencode(dict(change, cursor=token)), 400)
        self.now = "2026-12-12T09:00:00Z"
        self.assertEqual(self.get(port, path + urlencode({"cursor": token}), 410)["error"]["code"],
                         "cursor_expired")

    def test_grouped_pagination_filters_before_picking_representative(self):
        self.append_run("P0", "2026-12-12T08:10:00Z", "pilot", "共同任务", "source-one", "failed")
        self.append_run("P1", "2026-12-12T08:13:00Z", "pilot", "共同任务", "source-one", "succeeded")
        self.append_run("P1", "2026-12-12T08:14:00Z", "pilot", "共同任务", "source-one", "succeeded", attempt=2)
        self.append_run("P2", "2026-12-12T08:08:00Z", "pilot", "共同任务", "source-one", "succeeded")
        self.append_run("S1", "2026-12-12T08:12:00Z", "pilot", "共同任务", "source-two", "succeeded")
        self.append_run("T1", "2026-12-12T08:12:00Z", "other", "共同任务", "source-one", "succeeded")
        self.append_run("pilot", "2026-12-12T08:11:00Z")
        port = self.start()
        route = "/api/v1/runs?"
        params = {"q": "Common-demo", "group_by": "task", "limit": 1}
        observed, token = [], None
        while True:
            body = self.get(port, route + urlencode(dict(params, **({"cursor": token} if token else {}))))
            observed.extend(body["items"])
            token = body["next_cursor"]
            if token is None:
                break
        self.assertEqual([(r["run_id"], r["run_count"]) for r in observed],
                         [("P1", 3), ("T1", 1), ("S1", 1), ("pilot", 1)])
        self.assertEqual({r["task_id"] for r in observed[1:]} & {"pilot"}, set())
        self.assertEqual(observed[2]["source_task_id"], "pilot")
        self.assertEqual(observed[3]["task_id"], "~run.pilot")
        filtered = self.get(port, route + "status=failed&group_by=task&q=Common")
        self.assertEqual([(r["run_id"], r["run_count"]) for r in filtered["items"]], [("P0", 3)])
        first_run = self.get(port, route + "task_id=pilot&limit=1")
        self.assertEqual(first_run["items"][0]["attempt_id"], "A2")
        runs = self.get(port, route + urlencode({"task_id": "pilot", "cursor": first_run["next_cursor"]}))
        self.assertEqual([r["run_id"] for r in runs["items"]], ["P0", "P2"])
        self.assertEqual(self.get(port, route + "task_id=~run.pilot")["items"][0]["run_id"], "pilot")
        chosen = self.get(port, "/api/v1/runs/P1?attempt_id=A1")
        self.assertEqual((chosen["selected"]["attempt_id"], chosen["summary"]["task_id"]), ("A1", "pilot"))
        plain = self.get(port, route + "q=Common-demo")
        self.assertEqual(len(plain["items"]), 6)
        self.assertFalse(any("run_count" in row for row in plain["items"]))
        self.append_run("P3", "2026-12-12T08:15:00Z", "pilot", "共同任务", "source-one")
        refresh = self.get(port, route + "group_by=task&limit=1")
        self.assertEqual((refresh["items"][0]["run_id"], refresh["items"][0]["run_count"]), ("P3", 4))

    def test_event_history_410_then_recover_tail(self):
        with sqlite3.connect(self.db) as db:
            db.execute("DELETE FROM events WHERE run_id='R7' AND attempt_id='A2' AND seq<3")
        port = self.start()
        path = "/api/v1/runs/R7/attempts/A2/events?"
        expired = self.get(port, path + "after_seq=1", 410)
        self.assertEqual(expired, {"error": {"code": "cursor_expired"}, "data_kind": "simulated",
                                   "schema_version": "v0", "acceptance_eligible": False,
                                   "first_available_seq": 3, "last_seq": 4})
        after = expired["first_available_seq"] - 1
        seen = []
        while True:
            page = self.get(port, path + urlencode({"after_seq": after, "limit": 1}))
            seen.extend(e["seq"] for e in page["events"])
            after = page["next_after_seq"]
            if not page["has_more"]:
                break
        self.assertEqual((after, seen), (4, [3, 4]))
        self.assertEqual(self.get(port, path + "after_seq=4")["events"], [])
        self.get(port, path + "after_seq=5", 400)
        self.get(port, "/api/v1/runs/R7/attempts/nonexistent/events", 404)

    def test_current_speedup_is_consistent_across_views_and_pinned_pages(self):
        self.append_run("trial-one", "2026-12-12T08:08:00Z", "series", origin="source", status="succeeded")
        self.append_run("trial-two", "2026-12-12T08:09:00Z", "series", origin="source", status="succeeded")
        result_path = self.root / "results.jsonl"
        records = [
            {"record": "result", "run_id": run, "attempt_id": "A1", "authoritative": True,
             "final_result": {"optimization_result": outcome, "speedup": speedup}}
            for run, outcome, speedup in (("trial-one", "failed", 0.812345679), ("trial-two", "passed", 1.823456789))
        ]
        result_path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
        importer.import_jsonl(self.db, result_path, "simulated", "results")
        port = self.start()
        route = "/api/v1/runs?"
        previous = self.get(port, route + "task_id=series&limit=1")
        representative = self.get(port, route + "task_id=series&group_by=task")["items"][0]
        self.assertEqual((representative["speedup"], representative["run_count"]), (1.823456789, 2))
        self.assertEqual(self.get(port, "/api/v1/runs/trial-two")["summary"], previous["items"][0])
        self.append_run("trial-one", "2026-12-12T08:10:00Z", "series", origin="source", attempt=2)
        pinned = self.get(port, route + urlencode({"task_id": "series", "cursor": previous["next_cursor"]}))
        self.assertEqual((pinned["items"][0]["attempt_id"], pinned["items"][0]["speedup"]), ("A1", 0.812345679))
        plain = self.get(port, route + "q=trial-one")["items"][0]
        current = self.get(port, route + "task_id=series&limit=2")["items"][0]
        grouped = self.get(port, route + "task_id=series&group_by=task")["items"][0]
        filtered = self.get(port, route + "task_id=series&group_by=task&status=succeeded")["items"][0]
        self.assertEqual((filtered["run_id"], filtered["speedup"], filtered["run_count"]),
                         ("trial-two", 1.823456789, 2))
        old = self.get(port, "/api/v1/runs/trial-one?attempt_id=A1")
        self.assertEqual(old["final_result"]["speedup"], 0.812345679)
        self.assertEqual((old["selected"]["status"], old["selected"]["optimization_result"]), ("succeeded", "failed"))
        self.assertIsNone(old["selected"]["failure_reason"])
        self.assertIsNone(self.get(port, "/api/v1/runs/trial-one")["final_result"])
        for item in (plain, current, grouped, old["summary"]):
            self.assertEqual(item["attempt_id"], "A2")
            self.assertNotIn("speedup", item)
            self.assertNotIn("timing_scope", item)

    def test_metrics_status_and_freshness_remain_independent(self):
        port = self.start()
        batch = self.get(port, "/api/v1/runs/B1")
        self.assertEqual(batch["selected"]["status"], "succeeded")
        self.assertEqual(batch["selected"]["optimization_result"], "failed")
        self.assertEqual(batch["final_result"]["raw_verdict"], "REJECT")
        self.assertIsNone(batch["selected"]["failure_reason"])
        events = self.get(port, "/api/v1/runs/B1/attempts/A1/events")
        self.assertEqual([(e["metric"], e["value"]) for e in events["events"] if "metric" in e],
                         [("batch_latency_ms", 120)])
        self.assertIsNone(events["events"][-1]["failure_reason"])
        online = self.get(port, "/api/v1/runs/O1")
        self.assertEqual((online["selected"]["freshness"], online["selected"]["progress"]["total"]),
                         ("disconnected", 0))
        self.assertEqual(self.get(port, "/api/v1/runs/O1/attempts/A1/events")["events"][0]["value"], 0)
        vision = self.get(port, "/api/v1/runs/V1")
        self.assertEqual(vision["selected"]["freshness"], "stale")
        scopes = self.get(port, "/api/v1/runs/V1/attempts/A1/events")["events"]
        self.assertEqual([event["timing_scope"] for event in scopes], ["gpu_forward", "end_to_end"])
        self.assertEqual(self.get(port, "/api/v1/runs/Q1")["selected"]["freshness"], "no_telemetry")

    def test_simulated_observations_preserve_phase_and_unreported_values(self):
        port = self.start()
        for run, phase in (("V1", "forward"), ("O1", "serve")):
            page = self.get(port, f"/api/v1/runs/{run}/attempts/A1/events")
            metrics = [event for event in page["events"] if event["kind"] == "metric"]
            self.assertEqual([event["phase"] for event in metrics], [phase, phase])
        for run in ("Q1", "C1", "V1"):
            selected = self.get(port, f"/api/v1/runs/{run}")["selected"]
            if run != "V1":
                self.assertIsNone(selected["started_at"])
                self.assertIsNone(selected["phase"])
            self.assertEqual(selected["progress"], {
                "current": None, "total": None, "unit": None,
                "current_missing_reason": "未报告", "total_missing_reason": "未报告",
            })

    def test_errors_write_methods_and_static_boundaries(self):
        static = self.root / "dist"
        (static / "assets").mkdir(parents=True)
        (static / "index.html").write_text("<!doctype html><title>demo</title>", encoding="utf-8")
        (static / "assets" / "monitor.js").write_text("console.log('demo');", encoding="utf-8")
        (static / "assets" / "config.json").write_text("private-marker", encoding="utf-8")
        external = self.root / "private.js"
        external.write_text("private-marker", encoding="utf-8")
        (static / "assets" / "external.js").symlink_to(external)
        os.link(external, static / "assets" / "hardlink.js")
        (static / "external").symlink_to(self.root, target_is_directory=True)
        db_before = self.db.read_bytes()
        port = self.start(static)
        self.assertIn(b"<title>demo</title>", self.request(port, "/")[1])
        self.assertEqual(self.request(port, "/assets/monitor.js")[1], b"console.log('demo');")
        for target in ("/assets/", "/missing.js", "/assets/external.js", "/assets/hardlink.js", "/external/private.js",
                       "/assets/config.json", "/%2e%2e/private.js", "/api/v1/unknown", "/api/error"):
            self.assertEqual(self.request(port, target)[0], 404, target)
        for target in ("/api/v1/runs?limit=0", "/api/v1/runs?freshness=bogus",
                       "/api/v1/runs?limit=1&limit=2", "/api/v1/runs?cursor=%C3%A9",
                       "/api/v1/runs?x=private-marker", "/api/v1/runs?group_by=model",
                       "/api/v1/runs/R7?attempt_id=", "/api/v1/runs%2fR7", "/api/v1/runs?limit=%Q"):
            self.assertNotIn("private-marker", str(self.get(port, target, 400)))
        for method in ("HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"):
            status, _, headers = self.request(port, "/api/v1/runs", method)
            self.assertEqual((status, headers["Allow"]), (405, "GET"))
        self.assertEqual(self.request(port, "/api/v1/runs", headers={"Host": "invalid.example"})[0], 400)
        self.assertEqual(self.db.read_bytes(), db_before)
        self.get(port, "/api/v1/runs")
        for path in (None, self.root / "unbuilt"):
            api = self.start(path)
            self.get(api, "/api/v1/runs/R7")
            self.assertEqual(self.request(api, "/")[0], 404)


if __name__ == "__main__":
    unittest.main()
