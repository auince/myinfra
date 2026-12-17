"""Offline coverage for the mailbox, pilot call sites and live Studio protocol."""

import json
import os
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework import director_chat as chat
from agent_framework import env_snapshot, web_studio
from agent_framework.pilots.grpo_loop import loop as grpo
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.transformers_loop import evaluator, loop as transformers
from agent_framework.pilots.vision_pilot import yolo_loop as yolo
from agent_framework.studio_demo import write


class StudioCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.work = self.root / "run"


class MailboxTests(StudioCase):
    def test_append_only_versions_permissions_and_recovery(self):
        self.assertEqual(chat.list_messages(self.work), [])
        row = chat.append_message(self.work, "user", " \x00\x1babc\t\n" + "测" * 2100)
        self.assertEqual(len(row["text"]), 2000)
        self.assertTrue(row["text"].startswith("abc\t\n"))
        path = self.work / "director_chat.jsonl"
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        first = path.read_bytes()
        with path.open("ab") as stream:
            stream.write(b'{"torn":')
        chat.append_message(self.work, "director", "reply", kind="chat", status="answered")
        self.assertEqual(chat.pending_guidance(self.work), [row])
        self.assertEqual(chat.mark_guidance_applied(self.work, [row["id"]], round_idx=2, node_id="B1"), 1)
        self.assertEqual(chat.mark_guidance_applied(self.work, [row["id"]]), 0)
        self.assertTrue(path.read_bytes().startswith(first))
        saved, reply = chat.list_messages(self.work)
        self.assertEqual((saved["applied_round"], saved["applied_node"], saved["status"]), (2, "B1", "applied"))
        self.assertEqual(reply["role"], "director")
        self.assertFalse(chat.pending_guidance(self.work))

    def test_scrub_nested_metadata_and_reject_invalid_values(self):
        sentinel = "private-" + os.urandom(6).hex()
        chat.append_message(self.work, "user", f"Authorization: Bearer {sentinel}\npassword={sentinel}",
                            meta={"nested": [{"api_key": sentinel, "secret_key": sentinel, "id": 1}]})
        self.assertNotIn(sentinel, (self.work / "director_chat.jsonl").read_text())
        self.assertEqual(chat.list_messages(self.work)[0]["meta"], {"nested": [{"id": 1}]})
        for args in [("system", "x"), ("user", " \0 "), ("director", None)]:
            with self.assertRaises(ValueError):
                chat.append_message(self.work, *args)

    def test_concurrent_writers_and_atomic_ack(self):
        with ThreadPoolExecutor(6) as pool:
            rows = list(pool.map(lambda i: chat.append_message(self.work, "user", str(i)), range(16)))
            self.assertEqual(len(chat.pending_guidance(self.work)), 8)
            ids = [r["id"] for r in rows]
            results = pool.map(lambda _: chat.mark_guidance_applied(self.work, ids), range(4))
            self.assertEqual(sum(results), 16)
        self.assertEqual(len(chat.list_messages(self.work)), 16)


class PilotTests(StudioCase):
    def setUp(self):
        super().setUp()
        self.repo = self.root / "repo"
        self.enterContext(patch.object(env_snapshot, "_probe", return_value=None))
        chat.append_message(self.work, "user", "Check shapes")

    def target(self, name):
        path = self.repo / name
        path.parent.mkdir(parents=True)
        (self.repo / name.split("/")[0] / "__init__.py").touch()
        path.write_text("def step(x):\n    return x * 1\n")
        return name

    def check(self, prompt):
        self.assertIn("Check shapes", prompt)
        self.assertIn("user_guidance", prompt)
        self.assertFalse(chat.pending_guidance(self.work))
        self.assertEqual(chat.list_messages(self.work)[0]["applied_round"], 1)

    def test_yolo_planning_and_optimizer_arrival(self):
        target = self.target("ultralytics/utils/ops.py")
        spec = yolo.YoloWorkloadSpec(str(self.repo), "fake.pt")

        def respond(config, prompt, work):
            self.assertIn("Check shapes", prompt)
            self.assertTrue(chat.pending_guidance(self.work))
            if "director_" in work.name:
                chat.append_message(self.work, "user", "Second suggestion")
                return json.dumps(dict(action="branch", parent_id="base", reason="test",
                                       branches=[dict(focus="layout", hypothesis="copy", instructions="try")]))
            self.assertIn("Second suggestion", prompt)
            return json.dumps(dict(name="identity", file_edits={target: [dict(old="x * 1", new="x")]}))

        with patch.object(yolo, "_measure", return_value=dict(status="REJECT", speedup=1.,
                          reasons=["insufficient_speedup"], correctness_ok=True, device="cuda:0")), \
             patch.object(yolo.transport, "complete", side_effect=respond) as mocked:
            yolo.run_yolo_loop(spec, self.work, self.root, targets=(target,), max_rounds=1)
        self.check(mocked.call_args.args[1])
        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(chat.list_messages(self.work)[1]["applied_node"], "A1")

    def test_transformers_proposal(self):
        target = self.target("transformers/cache_utils.py")
        spec = evaluator.TransformersWorkloadSpec("", "", str(self.repo), min_free_mem_mib=0)
        plan = dict(action="branch", parent_id="base", reason="test",
                    branches=[dict(focus="cache", hypothesis="copy", instructions="try")])
        with patch.object(transformers.transport, "complete", side_effect=[json.dumps(plan), "{}"]) as api:
            transformers.run_transformers_loop(spec, self.work, self.root, targets=(target,), max_rounds=1)
        self.check(api.call_args.args[1])
        self.assertNotIn("user_guidance", (self.work / "journal.jsonl").read_text())

    def test_grpo_node_context(self):
        self.target("trl/kernels/logprob_entropy.py")
        spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="grpo-trainer")
        with patch.object(transport, "complete", return_value="{}") as api:
            grpo.run_grpo_loop(spec, self.work, grpo.astra_proposer(self.root, self.repo),
                               run_trial_fn=lambda _: None, config=grpo.GrpoLoopConfig(max_rounds=1))
        self.assertIn("Check shapes", api.call_args.args[1])
        self.assertEqual(len(chat.pending_guidance(self.work)), 1)
        self.assertIsNone(chat.list_messages(self.work)[0]["applied_node"])
        self.assertNotIn("user_guidance", (self.work / "journal.jsonl").read_text())


class ServerTests(StudioCase):
    def start(self, *roots, config=None):
        server = web_studio.Studio(("127.0.0.1", 0), roots or [self.work], config, poll_interval=.025)
        self.address = server.server_address
        worker = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 1)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def request(self, path, body=None, status=200):
        conn = HTTPConnection(*self.address, timeout=3)
        try:
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body), {"Content-Type": "application/json"})
            res = conn.getresponse()
            self.assertEqual(res.status, status)
            self.assertEqual(res.getheader("Cache-Control"), "no-store")
            self.assertEqual(res.getheader("X-Content-Type-Options"), "nosniff")
            raw = res.read()
            return json.loads(raw) if "application/json" in res.getheader("Content-Type") else raw
        finally:
            conn.close()

    def test_session_and_standalone_duplicate_ids_and_telemetry(self):
        other = self.root / "other"
        write(other / "summary.json", dict(task_id="same", passes=2))
        write(self.work / "scheduler_summary.json", {})
        run = self.work / "same"
        write(run / "lineage.json", dict(task_id="same", nodes={
            "B1": dict(parent_ids=["A1", "A2"]), "A1": dict(parent_ids=["base"]),
            "base": {}, "A2": dict(parent_ids=["base"])}))
        (run / "journal.jsonl").write_text(json.dumps(dict(node_id="B1", status="PASS", layer="operator",
            speedup=1.3, screen_threshold_used=1.02, stage1_screen=dict(tokens_per_s=77))) + "\n{")
        write(run / "api-traces/optimizer_B1_turn_2/api-trace/summary.json",
              dict(model="m", first_text_ns=5000000, duration_ns=93000000, usage=dict(reasoning_tokens=42)))
        (self.work / "scheduler_journal.jsonl").write_text(json.dumps(dict(
            task_id="same", node_id="B1", event="dispatched", at=42, devices=["0"])))
        self.start(self.work, other)
        tasks = self.request("/api/v1/tasks")
        self.assertEqual([t["id"] for t in tasks], ["run::same", "other::same"])
        result = self.request("/api/v1/overview?session=run")
        self.assertEqual(result["kpis"]["tasks"], 1)
        self.assertEqual(result["api_telemetry"][0]["ttft_ms"], 5)
        self.assertEqual(result["api_telemetry"][0]["p95_ms"], 93)
        url = "/api/v1/tasks/same"
        message = {"text": "only for other"}
        self.request(url, status=409)
        self.request(url + "/chat", message, 409)
        self.request("/api/v1/tasks/run%3A%3Asame/chat?session=other", message, 404)
        self.assertEqual(self.request(url + "?session=other")["task"]["session"], "other")
        self.request(url + "/chat?session=other", message)
        self.assertEqual(len(chat.pending_guidance(other)), 1)
        self.assertFalse(chat.pending_guidance(run))
        detail = self.request("/api/v1/tasks/run%3A%3Asame?session=run")
        self.assertEqual(detail["route_state"]["active_lease"]["node_id"], "B1")
        self.assertEqual(detail["task"]["active_layer"], "L5")
        self.assertEqual(detail["task"]["best_node"], "B1")
        self.assertEqual(sum(e["kind"] == "merge" for e in detail["tree"]["edges"]), 2)
        self.assertEqual(next(n for n in detail["tree"]["nodes"] if n["id"] == "B1")["generation"], 2)

    def test_demo_cli_and_endpoints(self):
        def serve(server):
            self.address = server.server_address
            worker = threading.Thread(target=lambda: [server.handle_request() for _ in range(6)], daemon=True)
            worker.start()
            self.assertIn(b"MyInfra Studio", self.request("/"))
            self.assertIn(b"export", self.request("/web/studio/tree.mjs"))
            overview = self.request("/api/v1/overview")
            self.assertEqual(overview["kpis"]["tasks"], 5)
            self.assertTrue(all(overview["layers"].values()))
            self.assertTrue(overview["gpu_timeline"])
            result = self.request("/api/v1/tasks/YOLO")
            self.assertEqual({t["role"] for t in result["conversations"]},
                             {"user", "director", "optimizer", "verdict"})
            reply = self.request("/api/v1/tasks/YOLO/chat", {"mode": "guidance", "text": "retry"})
            self.assertEqual(reply["user_message"]["status"], "queued")
            self.assertIn(result["task"]["best_node"], reply["director_reply"]["text"])
            self.assertEqual(self.request("/api/v1/tasks/YOLO")["task"]["queued_guidance"], 1)
            worker.join(1)

        with patch.object(web_studio.Studio, "serve_forever", serve), patch("builtins.print"):
            web_studio.main(["--port", "0", "--demo"])

    def test_ask_provider_and_offline_fallback(self):
        write(self.work / "monitor.json", dict(task_id="job"))
        self.start(config=self.root / "mock-provider")
        with patch.object(transport, "complete", side_effect=["ok", OSError("unavailable")]):
            url = "/api/v1/tasks/job/chat"
            result = self.request(url, dict(text="state", mode="ask"))
            self.assertEqual(result["director_reply"]["text"], "ok")
            self.assertFalse(chat.pending_guidance(self.work))
            result = self.request(url, dict(text="later", mode="guidance"))
            self.assertIn("已入队", result["director_reply"]["text"])
            self.assertEqual(len(chat.pending_guidance(self.work)), 1)
            self.request(url, dict(text="", mode="ask"), 400)
            self.request(url, dict(text="bad mode", mode="send"), 400)

    def test_sse_changes_and_disconnect(self):
        write(self.work / "lineage.json", dict(task_id="job"))
        self.start()
        conn = HTTPConnection(*self.address, timeout=2)
        self.addCleanup(conn.close)
        conn.request("GET", "/api/v1/stream")
        with conn.getresponse() as res:
            self.assertEqual(res.getheader("Content-Type"), "text/event-stream")

            def event():
                self.assertEqual(res.readline(), b"event: update\n")
                line = res.readline()
                self.assertEqual(res.readline(), b"\n")
                self.assertNotIn(str(self.root).encode(), line)
                return json.loads(line.removeprefix(b"data: "))["version"]

            version = event()
            chat.append_message(self.work, "user", "change")
            changed = event()
            self.assertGreater(changed, version)
            write(self.work / "monitor.json", dict(passes=1))
            self.assertGreater(event(), changed)

    def test_traversal_symlinks_and_private_fields(self):
        sentinel = os.urandom(8).hex()
        outside = self.root / "outside"
        write(outside / "summary.json", {"task_id": "outside", "hardware": sentinel})
        write(self.work / "monitor.json", dict(task_id="safe", secret=sentinel, hardware=str(outside)))
        (self.work / "summary.json").symlink_to(outside / "summary.json")
        (self.work / "other").symlink_to(outside)
        (self.work / "director_chat.jsonl").symlink_to(outside / "summary.json")
        (self.work / "journal.jsonl").write_text(json.dumps(dict(node_id="A1", status="INVALID",
            files=[str(outside)], diagnostic=f"password={sentinel}", reasons=[f"Bearer {sentinel}"])))
        self.start()
        for route in ("overview", "tasks", "tasks/safe"):
            body = json.dumps(self.request("/api/v1/" + route))
            self.assertNotIn(sentinel, body)
            self.assertNotIn(str(self.root), body)
        self.request("/api/v1/tasks/safe/chat", dict(text="no"), 503)
        self.request("/api/v1/tasks/outside", status=404)
        self.request("/api/v1/tasks/%2e%2e%2foutside", status=400)
        self.request("/web/studio/%2e%2e/monitor/index.html", status=400)
        for name in ("api.key", "config.toml", "summary.json"):
            self.request("/" + name, status=404)
