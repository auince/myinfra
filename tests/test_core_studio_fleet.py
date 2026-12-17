"""Only local HTTP servers, temporary runs and simulated remote transports."""
import ast
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

from agent_framework import studio_fleet as fleet
from agent_framework.web_studio import Studio

SSH = dict(id="box", kind="ssh", user="tester", host="box.invalid", runs_dir="/private/runs")
HTTP = dict(id="peer", kind="http", url="https://studio.invalid/base", token_env="STUDIO_TOKEN")


class TestFleet(unittest.TestCase):
    def test_ssh_script_python38(self):
        script = fleet.ssh_script(fleet.FleetNode.parse(SSH))
        tree = ast.parse(script, feature_version=(3, 8))
        turn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "turn")
        self.assertFalse(any(isinstance(n, ast.BitOr) for n in ast.walk(turn)))
        for n in ast.walk(tree):
            if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
                # Regex and file-open flags use integer OR.
                for operand in (n.left, n.right):
                    self.assertNotIsInstance(operand, (ast.Dict, ast.DictComp))
                    self.assertFalse(isinstance(operand, ast.Call) and ast.unparse(operand.func) == "dict")
            if isinstance(n, ast.Attribute):
                self.assertNotIn(n.attr, ("removeprefix", "removesuffix", "is_relative_to"))
            if isinstance(n, ast.Call) and ast.unparse(n.func) == "zip":
                self.assertNotIn("strict", [kw.arg for kw in n.keywords])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.path = self.root / "run" / "task"
        self.path.mkdir(parents=True)
        (self.path.parent / "scheduler_summary.json").write_text("{}")
        (self.path / "monitor.json").write_text('{"status":"running"}')

    def start(self, **kwargs):
        server = Studio(("127.0.0.1", 0), [self.root], **kwargs)
        self.address = server.server_address
        worker = threading.Thread(target=server.serve_forever, args=(.02,))
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        return server.fleet

    def request(self, path, body=None, method=None, status=200, **headers):
        conn = HTTPConnection(*self.address, timeout=4)
        try:
            conn.request(method or ("GET" if body is None else "POST"), "/api/v1/" + path,
                         None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            self.assertEqual(response.status, status, path)
            return json.loads(response.read())
        finally:
            conn.close()

    def test_validation_and_public_fields(self):
        for changes in (dict(host="-oProxyCommand"), dict(host="x;echo"), dict(host="x y"),
                        dict(port=True), dict(port=0), dict(port=65536), dict(user="x@y"),
                        dict(runs_dir="/x/../y"), dict(key_path="/tmp/a;id"), dict(nvidia_smi="/a$(id)"),
                        dict(password_env="1_PASS"), dict(password="secret"), dict(id="../bad")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                fleet.FleetNode.parse({**SSH, **changes})
        for changes in (dict(token="secret"), dict(token_env="lower"), dict(url="ftp://x"),
                        dict(url="https://u:p@x"), dict(url="http://x\ny"), dict(url="http://x y")):
            with self.assertRaises(ValueError):
                fleet.FleetNode.parse({**HTTP, **changes})
        for path in ("../task", "/a/../b", "/x\x00"):
            with self.assertRaises(ValueError):
                fleet.FleetNode.parse(dict(id="a", kind="local", runs_dir=path))
        node = fleet.FleetNode.parse(dict(SSH, key_path="/private/key", password_env="SECRET"))
        public = fleet.public_node(node, dict(gpus=[dict(password="secret")]), error_code="bad /private")
        self.assertNotRegex(json.dumps(public), "private|secret|key_path|password|SECRET|runs_dir|bad ")

    def test_local_crud_origin_config_and_ambiguity(self):
        config = self.root / "fleet.json"
        manager = self.start(fleet_config=config)
        payload = dict(id="mirror", kind="local", runs_dir=str(self.root))
        self.request("nodes", payload, status=403, Origin="https://evil.invalid")
        self.assertEqual(self.request("nodes/probe", payload)["status"], "online")
        self.request("nodes", payload)
        self.assertEqual(config.stat().st_mode & 0o777, 0o600)
        copy = fleet.FleetManager([self.root], config)
        copy.close()
        self.assertFalse(copy.thread.is_alive())
        self.assertEqual(len(copy.list_nodes()), 2)
        self.assertEqual(len(self.request("nodes")), 2)
        self.request("tasks/task", status=409)
        self.assertEqual(self.request("tasks?node=mirror")[0]["id"], "mirror::run::task")
        self.assertEqual(self.request("overview?node=local")["tasks"][0]["id"], "run::task")
        self.request("tasks/mirror::run::task?node=local", status=404)
        self.request("nodes/mirror", method="DELETE", status=403, Origin="http://other.invalid")
        self.request("nodes/mirror/toggle", {"enabled": False})
        self.assertFalse(manager.aggregate_tasks("mirror"))
        self.request("nodes/mirror", method="DELETE")
        self.assertEqual(json.loads(config.read_text())["nodes"], [])

    def test_http_transport_and_cached_offline(self):
        with patch("urllib.request.build_opener") as opener, patch.dict(os.environ, STUDIO_TOKEN="test-secret"):
            response = opener.return_value.open.return_value.__enter__.return_value
            response.read.return_value = b'{"tasks":[]}'
            fleet.http_request(fleet.FleetNode.parse(HTTP), "overview")
            call = opener.return_value.open.call_args
            self.assertEqual(call.args[0].get_header("Authorization"), "Bearer test-secret")
            self.assertEqual(call.kwargs["timeout"], 10)
            self.assertIsInstance(opener.call_args.args[0], fleet._NoRedirect)
        mock = patch.object(fleet, "http_request")
        request = mock.start()
        self.addCleanup(mock.stop)
        self.start()
        snap = fleet.scan([self.root])
        def remote(node, path, body=None):
            if path == "overview":
                return snap
            if path.endswith("/chat"):
                return {"chat": [body]}
            return snap["details"]["run::task"]
        request.side_effect = remote
        self.request("nodes", HTTP)
        self.assertEqual(self.request("nodes/peer/test", {})["status"], "online")
        self.request("nodes/peer/sync", {})
        key = self.request("overview?node=peer")["tasks"][0]["id"]
        self.assertEqual(key, "peer::run::task")
        self.assertEqual(self.request("tasks/" + key)["task"]["node_kind"], "http")
        reply = self.request("tasks/" + key + "/chat?node=peer", {"text": "go"})
        self.assertEqual(reply["chat"][0]["text"], "go")
        self.assertEqual(request.call_args.args[1], "tasks/run%3A%3Atask/chat")
        request.side_effect = OSError("private failure text")
        node = self.request("nodes/peer/sync", {})
        self.assertNotIn("failure", json.dumps(node))
        self.assertEqual(self.request("tasks?node=peer")[0]["node_status"], "offline")
        self.assertEqual(self.request("tasks/" + key)["task"]["node_status"], "offline")
        self.request("nodes/peer/delete", {})

    def test_poller_scoped_cache_survives_outage(self):
        second = self.root / "other"
        second.mkdir()
        (second / "summary.json").write_text("{}")
        ready = threading.Event()
        def collect(node, path):
            session = path.partition("session=")[2]
            snap = fleet.scan([self.root], session)
            snap.pop("details")
            if session == "run":
                ready.set()
            return snap
        with patch.object(fleet, "http_request", side_effect=collect) as remote:
            manager = fleet.FleetManager([])
            try:
                manager.add_node(HTTP)
                self.assertTrue(ready.wait(3))
                # Wait for the complete snapshot to be published under the manager lock.
                for _ in range(100):
                    if len(manager.aggregate_tasks()) == 2:
                        break
                    manager.stop.wait(.01)
                self.assertEqual(len(manager.aggregate_tasks()), 2)
                remote.side_effect = OSError("offline")
                manager.sync_node("peer")
                remote.reset_mock()
                overview = manager.aggregate_overview("peer", "run")
                self.assertEqual(overview["tasks"][0]["id"], "peer::run::task")
                self.assertEqual(overview["tasks"][0]["node_status"], "offline")
                self.assertEqual(len(overview["speedup_series"]), 1)
                remote.assert_not_called()
            finally:
                manager.close()

    def test_password_is_environment_only(self):
        node = fleet.FleetNode.parse(dict(SSH, password_env="FLEET_PASSWORD", key_path="/home/test/key"))
        with patch.dict(os.environ, FLEET_PASSWORD="test-pass"), patch.object(fleet.subprocess, "run") as run:
            run.return_value.stdout = "{}"
            fleet.ssh_request(node)
            args = run.call_args.args[0]
            self.assertEqual(args[:3], ["sshpass", "-e", "ssh"])
            self.assertIn("ConnectTimeout=8", args)
            self.assertNotIn("BatchMode=yes", args)
            self.assertNotIn("test-pass", str(args) + run.call_args.kwargs["input"])
            self.assertEqual(run.call_args.kwargs["env"]["SSHPASS"], "test-pass")

    def test_ssh_stdin_snapshot_and_guidance(self):
        # Execute only the shipped Python on a temporary tree. No SSH or GPU command.
        run = subprocess.run
        def local(args, **kwargs):
            self.assertEqual(args[-2:], ["python3", "-"])
            self.assertIn("BatchMode=yes", args)
            self.assertFalse(kwargs["shell"])
            return run([sys.executable, "-B", "-"], input=kwargs["input"], capture_output=True,
                       text=True, check=True, timeout=3)
        # Keep a concurrent controller telemetry poll outside the SSH stub.
        self.enterContext(patch.object(fleet.shutil, "which", return_value=None))
        mock = patch.object(fleet.subprocess, "run", side_effect=local)
        mock.start()
        self.addCleanup(mock.stop)
        self.start()
        mailbox = self.path / "director_chat.jsonl"
        mailbox.touch()
        mailbox.chmod(0o644)
        self.request("nodes", dict(SSH, runs_dir=str(self.root), nvidia_smi="/bin/false"))
        self.assertEqual(self.request("nodes/box/sync", {})["status"], "online")
        self.assertEqual(mailbox.stat().st_mode & 0o777, 0o644)
        key = "tasks/box::run::task"
        self.assertEqual(self.request(key)["task"]["node_id"], "box")
        text = 'check "quotes"\nprint(123)'
        self.assertEqual(self.request(key + "/chat", {"text": text})["chat"][0]["text"], text)
        self.assertEqual(self.request(key)["chat"][0]["status"], "queued")

    def test_demo_http(self):
        self.start(demo=True, fleet_config=self.root / "ignored")
        nodes = self.request("nodes")
        self.assertEqual([n["id"] for n in nodes], ["fhy4090", "newmeng2", "newmeng3"])
        self.assertEqual(len({n["gpus"][0]["name"] for n in nodes}), 3)
        self.assertTrue(all(len(n["gpus"]) == 2 for n in nodes))
        tasks = self.request("overview")["tasks"]
        self.assertEqual(len(tasks), 6)
        frozen, = [t for t in tasks if t["status"] == "frozen"]
        self.assertEqual(frozen["node_id"], "newmeng2")
        self.assertGreater(frozen["quota_freeze"]["probe_count"], 0)
        conn = HTTPConnection(*self.address)
        self.addCleanup(conn.close)
        conn.request("GET", "/web/studio/nodes.mjs")
        self.assertIn(b"export function machines", conn.getresponse().read())
