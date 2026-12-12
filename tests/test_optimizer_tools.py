"""Isolated v1 contract fixtures. No models, repository checkouts or jobs."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_framework.optimizer_tools.evaluation import Adapters
from agent_framework.optimizer_tools.journal import read_events
from agent_framework.optimizer_tools.registry import TOOLS
from agent_framework.optimizer_tools.service import Service


SECRET = "SECRET_never_log"
PATCH = "diff --git a/model.py b/model.py\n--- a/model.py\n+++ b/model.py\n@@ -1 +1 @@\n-old\n+new\n"


def config(root):
    return dict(task_id="trial", run_id="run-1", attempt_id="attempt-1",
                state_dir=str(root / "state"), allow_tools=list(TOOLS), workload_ids=["example"],
                repos={"demo": {"path": str(root / "repo"), "commit": "a" * 40}})


def write_config(root, settings):
    path = root / "trial.json"
    path.write_text(json.dumps(settings))
    path.chmod(0o600)
    return path


def ok(**data):
    return {"ok": True, "data": data}


class Source:
    def __init__(self, context):
        self.context = context
        self.state = Path(context["state_dir"]) / "fixture-revision"

    def snapshot(self):
        n = int(self.state.read_text()) if self.state.exists() else 0
        return {"revision_id": f"r{n}", "repos": [{
            "repo_id": "demo", "commit": chr(97 + n) * 40, "tree": "d" * 40,
            "path": "/private/" + SECRET}]}

    def resolve_revision(self, revision_id):
        return self.snapshot()

    def call(self, name, args):
        if name == "source_read":
            if args["path"] == "fail":
                raise RuntimeError(SECRET)
            if args["path"] == "deny":
                return {"ok": False, "error": {"code": SECRET, "message": SECRET}}
            return ok(content="old\n", private=SECRET)
        if name == "source_list":
            return ok(entries=[{"name": "model.py", "type": "file", "private": SECRET}])
        if name in ("source_apply", "source_rollback"):
            self.state.write_text(str(int(self.snapshot()["revision_id"][1:]) + 1))
        return ok(**self.snapshot())


class Runtime:
    def __init__(self, context):
        self.context = context

    def call(self, name, args):
        if name == "env_build":
            self.context["resolve_revision"](args["revision_id"])
            return ok(build_id="b" + args["revision_id"], revision_id=args["revision_id"])
        return ok(verified=True, proof_id="proof-" + args["build_id"], logs=SECRET)


class Fixture:
    """Synthetic receipts for boundary tests, never official evaluation."""

    permit = True
    tamper = None
    previous = None

    def __init__(self):
        self.calls = []

    def authorize(self, expected):
        self.expected = expected
        return self.permit

    def inspect(self, evidence_id):
        return dict({**self.expected, "process_verified": True, "registered": True},
                    **(self.tamper or {}))

    def call(self, name, args):
        self.calls.append(name)
        if name == "skills_list":
            return ok(skills=[dict(skill_id="demo", summary="Fixture only", hidden=SECRET)])
        if name == "skills_read":
            return ok(content="Fixture card", notes=SECRET)
        if name == "kernel_util_analyze":
            return ok(summary={"kernels": 3, "log": SECRET})
        if name == "compare_runs":
            return ok(**args, decision="keep", reason="fixture_only",
                      previous_best_id=self.previous, check_id="ev-normal")
        return ok(evidence_id="ev-" + args["request_id"],
                  summary={"sample": 1, "secret": SECRET}, logs=SECRET)


def fixture_service(path, fixture, *, source_factory=Source, runtime_factory=Runtime, adapters=None):
    factories = {"agent_framework.source_revisions": source_factory,
                 "agent_framework.source_runtime": runtime_factory}

    def module(name):
        return SimpleNamespace(create_backend=factories[name])

    with patch("agent_framework.optimizer_tools.service.import_module", module):
        return Service(path, adapters=adapters or Adapters(fixture, fixture, fixture, fixture, fixture))


class OptimizerToolsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = config(self.root)
        self.path = write_config(self.root, self.config)
        self.fixture = Fixture()
        self.s = fixture_service(self.path, self.fixture)
        self.counter = count()
        self.apply = dict(request_id="edit", repo_id="demo", expected_revision_id="r0", patch=PATCH)
        self.run = dict(revision_id="r0", build_id="br0", workload_id="example")

    def call(self, name, expected=None, **args):
        if TOOLS[name].writes:
            args.setdefault("request_id", f"id-{next(self.counter)}")
        result = self.s.call(name, args)
        self.assertNotIn(SECRET, json.dumps(result))
        if expected:
            self.assertEqual(result.get("error", {}).get("code"), expected, result)
            return
        self.assertTrue(result["ok"], result)
        return result["data"]

    def build(self, revision="r0", verify=True):
        self.call("env_build", revision_id=revision)
        self.run.update(revision_id=revision, build_id="b" + revision)
        if verify:
            self.call("env_verify", revision_id=revision, build_id="b" + revision)

    def test_config_binding_precedes_import_and_no_fallback_loader(self):
        for change in ({"task_id": "other"}, {"attempt_id": "other"}, {"run_id": "other"},
                       {"runtime": {"different": True}}, {"module": SECRET}, {"state_dir": "."},
                       {"repos": {"demo": {"path": "/a", "commit": "abc"}}}):
            with self.subTest(change=change), patch("agent_framework.optimizer_tools.service.import_module") as imp:
                service = Service(write_config(self.root, {**self.config, **change}))
                self.assertEqual(service.call("task_status", {})["error"]["code"], "unavailable")
                imp.assert_not_called()
        write_config(self.root, self.config).chmod(0o644)
        self.assertIsNotNone(Service(self.path).problem)
        self.path.chmod(0o600)
        link = self.root / "symlink"
        link.symlink_to(self.path)
        self.assertIsNotNone(Service(link).problem)
        self.path.write_text('{"allow_tools":[],"allow_tools":[]}')
        self.assertIsNotNone(Service(self.path).problem)

    def test_no_plugins_and_missing_modules_are_unavailable(self):
        with patch("agent_framework.optimizer_tools.service.import_module", side_effect=ModuleNotFoundError(SECRET)):
            s = Service(self.path)
        result = s.call("task_status", {})
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertFalse(result["data"]["capabilities"]["source_status"]["available"])
        self.assertEqual(s.call("source_status", {})["error"]["code"], "unavailable")
        self.assertEqual(s.call("bench_run", dict(request_id="b", **self.run))["error"]["code"],
                         "unavailable")
        isolated = replace(self.s.adapters, inspector=None)
        self.assertIsNotNone(fixture_service(self.path, self.fixture, adapters=isolated).reason("check_run"))

    def test_strict_validation(self):
        read = dict(repo_id="demo", revision_id="r0", path="model.py")
        for path in ("", "/tmp/a", "a/../b", ".GIT/config", "a\\b", "A:/b", "a//b", "a\0b"):
            self.call("source_read", "invalid_arguments", **{**read, "path": path})
        for arg in ({"start_line": 0}, {"max_lines": True}, {"max_lines": 1.0},
                    {"max_lines": 1001}, {"run_id": "other"}, {"cmd": SECRET},
                    {"caller": "supervisor"}, {"revision_id": "bad\n"}):
            self.call("source_read", "invalid_arguments", **{**read, **arg})
        self.call("source_read", "unavailable", **{**read, "repo_id": "other"})
        for arg in ({"gpu": 0}, {"mode": "final"}, {"final": False}, {"proof_id": "proof"},
                    {"command": "any"}, {"site": "any"}, {"loader": "any"}, {"verified": True},
                    {"decision": "keep"}, {"attempt_id": "other"}, {"token": SECRET}):
            self.call("check_run", "invalid_arguments", **self.run, **arg)
        for bad in ("echo hello", PATCH.replace("model.py", "../x"), PATCH.replace("a/model", "/model")):
            self.call("source_apply", "invalid_arguments", **{**self.apply, "patch": bad})
        self.assertFalse(self.fixture.calls)

    def test_read_and_audit_projection(self):
        self.assertEqual(self.call("source_list", repo_id="demo", revision_id="r0")["entries"][0]["name"],
                         "model.py")
        for path in ("deny", "fail"):
            self.call("source_read", "backend_error", path=path, repo_id="demo", revision_id="r0")
        self.s.call(SECRET, {"path": SECRET})
        self.call("source_apply", **{**self.apply, "patch": PATCH + "+" + SECRET})
        self.assertNotIn(SECRET.encode(), self.s.journal.path.read_bytes())
        events = read_events(self.config["state_dir"], after=1)
        self.assertEqual(events[-1]["phase"], "finished")
        self.assertEqual(events[-1]["attempt_id"], self.config["attempt_id"])
        self.assertNotIn(SECRET, json.dumps(events))

    def test_concurrent_reconnect_replay_conflict_and_revocation(self):
        other = fixture_service(self.path, self.fixture)
        with ThreadPoolExecutor(6) as pool:
            results = list(pool.map(lambda s: s.call("source_apply", self.apply), [self.s, other] * 3))
        self.assertTrue(all(r == results[0] and r["data"]["revision_id"] == "r1" for r in results))
        self.call("source_apply", "conflict", **{**self.apply, "patch": PATCH + "+changed"})
        self.call("env_build", "conflict", request_id="edit", revision_id="r1")
        self.call("source_apply", "stale_revision", **{**self.apply, "request_id": "stale"})
        self.assertEqual(self.call("request_status", request_id="edit")["receipt"], results[0])
        self.config["allow_tools"].remove("source_apply")
        self.config["caller"] = "codex"
        self.s = fixture_service(write_config(self.root, self.config), self.fixture)
        self.call("source_apply", "unavailable", **self.apply)
        self.call("request_status", "not_found", request_id="edit")

    def test_restart_after_interrupted_write_never_reexecutes(self):
        class Crash(Source):
            def call(self, name, args):
                result = super().call(name, args)
                if name == "source_apply":
                    raise SystemExit
                return result

        dying = fixture_service(self.path, self.fixture, source_factory=Crash)
        with self.assertRaises(SystemExit):
            dying.call("source_apply", self.apply)
        self.s = fixture_service(self.path, self.fixture)
        self.call("source_apply", "interrupted", **self.apply)
        self.call("request_status", "interrupted", request_id="edit")
        self.call("env_build", "interrupted", revision_id="r1")
        self.assertEqual(self.call("task_status")["progress"]["unresolved"], 1)
        self.assertEqual(self.call("source_status")["revision_id"], "r1")

    def test_cancelled_write_is_replayable(self):
        stop = Event()
        stop.set()
        first = self.s.call("source_apply", self.apply, stop)
        self.assertEqual(first["error"]["code"], "cancelled")
        self.assertEqual(self.s.call("source_apply", self.apply), first)
        self.assertEqual(self.call("source_status")["revision_id"], "r0")

    def test_build_and_process_evidence_fail_closed(self):
        self.call("bench_run", "unverified_build", **self.run)
        self.build(verify=False)
        self.call("bench_run", "unverified_build", **self.run)
        self.call("env_verify", "unverified_build", revision_id="r0", build_id="old")
        self.call("env_verify", revision_id="r0", build_id="br0")
        self.call("bench_run", "unavailable", **{**self.run, "workload_id": "other"})
        self.fixture.permit = False
        self.call("bench_run", "unavailable", **self.run)
        self.assertFalse(self.fixture.calls)
        self.fixture.permit = True
        for change in ({"process_verified": False}, {"registered": False}, {"final": True},
                       {"repos": []}, {"task_id": "other"}, {"build_id": "other"},
                       {"revision_id": "other"}, {"proof_id": "old"}, {"operation": "check"}):
            self.fixture.tamper = change
            self.call("bench_run", "invalid_evidence", **self.run)
        self.assertEqual(self.call("task_status")["progress"]["references"], {})
        self.call("source_apply", **self.apply)
        self.call("profile_run", "stale_revision", **self.run)
        self.call("bench_run", "unverified_build", **{**self.run, "revision_id": "r1"})
        self.build("r1")
        self.call("bench_run", "invalid_evidence", **self.run)

    def test_baseline_best_and_normal_check_are_distinct(self):
        self.build()
        original = self.call("bench_run", request_id="base", **self.run)["evidence_id"]
        self.call("source_apply", **self.apply)
        self.build("r1")
        self.call("check_run", "invalid_evidence", **self.run)
        candidate = self.call("bench_run", request_id="candidate", **self.run)["evidence_id"]
        ids = dict(baseline_id=original, candidate_id=candidate)
        self.call("check_run", mode="quick", **self.run)
        self.call("compare_runs", "invalid_evidence", **ids)
        self.call("check_run", request_id="normal", **self.run)
        self.assertEqual(self.call("check_run", request_id="normal", mode="normal", **self.run)["timing_id"],
                         candidate)
        self.call("compare_runs", "invalid_evidence", baseline_id=candidate, candidate_id=original)
        self.assertEqual(self.call("compare_runs", **ids)["decision"], "keep")
        self.assertEqual(self.call("task_status")["progress"]["references"]["example"],
                         {"baseline_id": original, "best_id": candidate})
        self.call("bench_run", request_id="repeat", **self.run)
        self.call("compare_runs", "invalid_evidence", **ids)
        self.call("compare_runs", "invalid_evidence", baseline_id=original, candidate_id="ev-repeat")
        self.call("source_rollback", expected_revision_id="r1", target_revision_id="r0")
        self.call("compare_runs", "unverified_build", **ids)


if __name__ == "__main__":
    unittest.main()
