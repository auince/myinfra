"""Offline MCP message fixtures only. No running service, proof, model or ledger."""

from copy import deepcopy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from agent_framework.integration import agent_tools
from agent_framework.integration.agent_tools import Capture, VersionRef, preflight


def reply(body):
    return {"structuredContent": body, "content": [{"type": "text", "text": json.dumps(body)}]}


def success(**data):
    return reply({"ok": True, "data": data})


def blocked(code="unavailable"):
    return reply({"ok": False, "error": {"code": code, "message": "fixture", "retryable": False}})


def call(name, result, **args):
    return {"name": name, "arguments": args}, result


class PreflightTests(unittest.TestCase):
    def test_only_explicit_complete_profile_changes_the_pins(self):
        (legacy, count, select, search, rollback, confirmed, timing, tree, loop, paused,
         diagnostic, synced, parallel) = [
            preflight(profile=p)["modules"] for p in agent_tools.PROFILES]
        self.assertEqual({k for k in parallel if parallel[k] != synced[k]}, {"api_agent"})
        self.assertEqual(parallel["api_agent"]["pin"], "d7c4e4588a4778f148fbaf8d47b0708dc954aaf4")
        self.assertEqual(rollback, search)
        self.assertEqual(preflight(profile="edit-rollback")["profile"], "edit-rollback")
        self.assertEqual({k for k in legacy if legacy[k]["pin"] != count[k]["pin"]},
                         {"mcp_service", "api_agent"})
        self.assertEqual({k for k in count if count[k]["pin"] != select[k]["pin"]}, {"experience"})
        self.assertEqual({k for k in count if count[k]["pin"] != search[k]["pin"]}, {"mcp_service"})
        self.assertEqual({k for k in rollback if rollback[k] != confirmed[k]}, {"api_agent"})
        self.assertEqual(rollback["api_agent"]["pin"], "91a2ed33dc001dce8931d1dfabd1b3b21aa072b4")
        self.assertEqual(confirmed["api_agent"]["pin"], "accf9e4a057ecc1725f3ed81b52e9dccb37b0358")
        self.assertEqual({k for k in confirmed if confirmed[k] != timing[k]}, {"measurements"})
        self.assertEqual(confirmed["measurements"]["pin"], "6f5816051335bf081a65deae969121c5c983a04d")
        self.assertEqual(timing["measurements"]["pin"], "f56672ac867d4df4e4ee522e6bd68e77d9bd7867")
        self.assertEqual(set(tree) - set(timing), {"optimization_tree"})
        self.assertEqual({k for k in timing if timing[k] != tree[k]},
                         {"api_agent", "source_revisions", "mcp_service"})
        self.assertEqual({k for k in tree if tree[k] != loop[k]},
                         {"api_agent", "mcp_service", "optimization_tree"})
        self.assertEqual({k for k in paused if paused[k] != loop[k]}, {"optimization_tree"})
        self.assertEqual({k for k in paused if paused[k] != diagnostic[k]}, {"api_agent"})
        self.assertEqual(paused["api_agent"]["pin"], "55d88c9c04a648e83328192fb00e0e384d5621a0")
        self.assertEqual(diagnostic["api_agent"]["pin"], "d08f08d9113c70fd327a06420d3f2706bbb30fd7")
        self.assertEqual({k for k in synced if synced[k] != diagnostic[k]},
                         {"api_agent", "experience", "mcp_service", "optimization_tree"})
        self.assertEqual(synced["api_agent"]["pin"], "b3238e1c0a1a0a9216580fb47efb679b369c2f42")
        self.assertEqual(synced["mcp_service"]["pin"], "2c10bdcc9070e23b45c987c3bacf41cc5e7925b0")
        for name in ("mcp_service", "optimization_tree"):
            self.assertEqual(synced[name]["files"], diagnostic[name]["files"])
        for left, right in ((paused, diagnostic), (loop, paused), (tree, loop), (legacy, count), (count, select), (count, search),
                            (rollback, confirmed), (confirmed, timing), (timing, tree)):
            for name in left:
                if left[name]["pin"] != right[name]["pin"]:
                    self.assertNotEqual((left[name]["files"], right[name]["files"]), ("match", "match"))
        with self.assertRaises(ValueError):
            preflight(profile="auto")

    def test_offline_entry_point(self):
        run = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "agent_framework.integration.agent_tools"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, check=False,
        )
        self.assertEqual((run.returncode, run.stderr), (2, ""))
        report = json.loads(run.stdout)
        self.assertEqual(report, preflight())
        self.assertFalse(report["ok"])
        self.assertEqual(report["error"]["code"], "unavailable")
        self.assertFalse(report["observations"]["ok"])
        self.assertEqual(report["modules"]["registry"]["files"], "match")
        for name in ("inference", "training", "timing", "measurements", "source_revisions", "source_runtime"):
            self.assertRegex(report["modules"][name]["pin"], r"^[0-9a-f]{40}$")
        for name in ("api_agent", "mcp_service", "experience", "methods", "kernel"):
            self.assertRegex(report["modules"][name]["pin"], r"^[0-9a-f]{40}$")
        for name in ("measurement", "kernel_analysis", "skill_cards", "numerics", "real_path",
                     "comparison", "final_review"):
            self.assertFalse(report[name]["ok"])
            module = {"kernel_analysis": "kernel", "skill_cards": "methods"}.get(name)
            delivered = bool(module and report["modules"][module]["files"] == "match")
            self.assertEqual(report[name]["backend_delivered"], delivered)
            self.assertFalse(report[name]["real_call"])
            self.assertEqual(report[name]["error"]["code"], "unavailable")
            self.assertTrue(report[name]["missing"])
        self.assertEqual(report["kernel_analysis"]["optimization_potential"], "unknown")
        self.assertIsNone(report["skill_cards"]["selftest_mock_call"])
        self.assertIsNone(report["real_path"]["selftest_mock_call"])

    def test_cold_start_requires_fresh_state_and_no_project_experience(self):
        from agent_framework.integration.agent_tools.local import check_cold_start

        with tempfile.TemporaryDirectory() as tmp:
            context = dict(task_id="t", run_id="r", attempt_id="a", state_dir=tmp, repos={})
            check_cold_start(context)
            for key in ("experience", "matches", "allow_tools", "cache"):
                with self.assertRaises(ValueError):
                    check_cold_start({**context, key: {}})
            Path(tmp, "previous").touch()
            with self.assertRaises(ValueError):
                check_cold_start(context)
        self.assertEqual(preflight()["experience"], {
            "mode": "cold_start", "project_read": False, "project_write": False,
            "reuse_matches": False, "builtin_skills": "separate", "service_tested": False,
        })

    def test_untrusted_or_absent_local_sources_are_not_loaded(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent_tools, "_ROOT", Path(tmp)):
            self.assertEqual(preflight()["modules"]["registry"]["files"], "missing")
            path = Path(tmp, "core", "registry.py")
            path.parent.mkdir()
            path.write_text("raise RuntimeError('must not import')")
            self.assertEqual(preflight()["modules"]["registry"]["files"], "mismatch")
            Path(tmp, "bench").symlink_to(path.parent)
            self.assertEqual(preflight()["modules"]["timing"]["files"], "unverified")

    def test_fingerprint_is_in_file_order_not_pattern_order(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(agent_tools, "_ROOT", Path(tmp)):
            (Path(tmp) / "bench").mkdir()
            digest = sha256()
            for name in ("bench/telemetry.py", "bench/timing.py"):
                Path(tmp, name).write_bytes(b"# local")
                digest.update(name.encode() + b"\0" + sha256(b"# local").digest())
            patterns = ("bench/timing.py", "bench/telemetry.py")
            self.assertEqual(agent_tools._files(patterns, digest.hexdigest()), "match")


class CaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.identity = dict(task_id="task", run_id="run", attempt_id="attempt")
        state = Path(tmp.name, "attempt")
        state.mkdir(mode=0o700)
        self.context = dict(self.identity, state_dir=str(state), runtime={"fixture": True},
                            repos={"demo": {"path": str(Path(tmp.name, "repo")), "commit": "a" * 40}})
        self.source = dict(revision_id="rev", repos=[dict(repo_id="demo", commit="b" * 40, tree="c" * 40)])
        workload = dict(revision_id="rev", build_id="build", workload_id="demo")
        calls = (
            call("task_status", success(**self.identity, revision_id="rev")),
            call("source_status", success(**deepcopy(self.source))),
            call("source_list", success(entries=[]), repo_id="demo", revision_id="rev"),
            call("source_read", blocked("denied"), repo_id="demo", revision_id="rev", path="hidden"),
            call("bench_run", blocked(), request_id="time", **workload),
            call("profile_run", blocked(), request_id="profile", **workload),
            call("check_run", blocked(), request_id="check", **workload),
        )
        tools = [{"name": params["name"], "inputSchema": {"type": "object"},
                  "annotations": {"readOnlyHint": True}} for params, _ in calls]
        binding = {"command": "fixture-only", "args": ["private-config"]}
        self.service = Capture(binding, {"tools": tools}, calls)
        self.api = deepcopy(self.service)
        self.codex = deepcopy(self.service)
        self.compose = Mock(return_value=self.service)

    def inspect(self, **overrides):
        inputs = dict(context=self.context, source=self.source, build_id="build",
                      compose=self.compose, api=self.api, codex=self.codex)
        return preflight(**{**inputs, **overrides})

    def assertBlocked(self, **overrides):
        report = self.inspect(**overrides)
        self.assertFalse(report["observations"]["ok"])
        self.assertEqual(report["observations"]["error"]["code"], "unavailable")
        self.assertFalse(report["measurement"]["ok"])
        self.assertFalse(report["final_review"]["ok"])

    def test_same_binding_and_discovered_permissions_only(self):
        for client in (self.service, self.api, self.codex):
            client.tools_list["tools"].append({"name": "new_from_service", "inputSchema": {}})
        self.codex.tools_list["tools"].reverse()
        report = self.inspect()
        self.compose.assert_called_once_with(self.context)
        self.assertEqual(report["observations"]["data"],
                         {"scope": "capture_parity_only", "tool_count": 8, "call_count": 7})
        self.assertFalse(report["ok"])
        self.assertEqual([report[k]["selftest_mock_call"] for k in
                          ("measurement", "kernel_analysis", "numerics")],
                         ["bench_run", "profile_run", "check_run"])
        self.assertFalse(list(Path(self.context["state_dir"]).iterdir()))

    def test_missing_or_reused_views_and_wrong_command_or_config(self):
        for overrides in ({"api": None}, {"codex": None}, {"compose": None}, {"codex": self.api}):
            self.assertBlocked(**overrides)
        for change in ({"command": "other"}, {"args": ["other"]}, {"enabled_tools": []}):
            altered = deepcopy(self.codex)
            altered.stdio.update(change)
            self.assertBlocked(codex=altered)

    def test_bad_context_stops_before_composition(self):
        for change in ({"run_id": " "}, {"attempt_id": None}, {"state_dir": "relative"},
                       {"state_dir": self.context["state_dir"] + "/absent"}, {"repos": {}},
                       {"experience": {}}, {"matches": ["previous"]}, {"cache": "previous"},
                       {"repos": {"demo": {"path": "local", "commit": "brief"}}}):
            self.assertBlocked(context={**self.context, **change})
        self.compose.assert_not_called()

    def test_capability_schema_permission_and_error_drift(self):
        for change in (lambda tools: tools.pop(), lambda tools: tools.append(tools[0]),
                       lambda tools: tools[0].update(inputSchema={"type": "string"}),
                       lambda tools: tools[1].update(annotations={"readOnlyHint": False})):
            altered = deepcopy(self.api)
            change(altered.tools_list["tools"])
            self.assertBlocked(api=altered)
        self.codex.tools_list["nextCursor"] = "more"
        self.assertBlocked()
        self.codex.tools_list.pop("nextCursor")
        self.api.calls[3][1].update(blocked("other"))
        self.assertBlocked()

    def test_both_clients_cannot_replace_service_discovery(self):
        for view in (self.api, self.codex):
            view.tools_list["tools"][0]["inputSchema"]["additionalProperties"] = False
        self.assertBlocked()

    def test_matching_but_contradictory_envelopes_are_blocked(self):
        for view in (self.service, self.api, self.codex):
            view.calls[3][1]["content"] = success(entries=[])["content"]
        self.assertBlocked()
        for view in (self.service, self.api, self.codex):
            view.calls[3][1].update(success(entries=[]), isError=True)
        self.assertBlocked()

    def test_wrong_identity_snapshot_or_build_even_if_all_agree(self):
        for key in (*self.identity, "revision_id"):
            altered = deepcopy(self.service)
            altered.calls[0][1].update(success(**{**self.identity, "revision_id": "rev", key: "other"}))
            self.assertBlocked(compose=lambda ctx: altered, api=deepcopy(altered), codex=deepcopy(altered))
        for key in ("commit", "tree"):
            source = deepcopy(self.source)
            source["repos"][0][key] = "d" * 40
            self.assertBlocked(source=source)
        self.assertBlocked(source={**self.source, "revision_id": "other"})
        self.assertBlocked(build_id="stale")
        self.assertBlocked(build_id=None)

    def test_malformed_response_and_private_exceptions_are_sanitized(self):
        self.service.calls[1][1]["content"][0]["text"] = "private-wire-text"
        self.assertBlocked()
        self.compose.side_effect = RuntimeError("private-wire-text " + self.context["state_dir"])
        report = self.inspect()
        self.assertFalse(report["observations"]["ok"])
        for value in ("private-wire-text", self.context["state_dir"], "private-config"):
            self.assertNotIn(value, json.dumps(report))

    def test_matching_build_self_check_is_not_workload_proof(self):
        def with_self_check(view):
            listing = deepcopy(view.tools_list)
            listing["tools"].append({"name": "env_verify", "inputSchema": {"type": "object"}})
            verify = call("env_verify", success(verified=True, proof_id="build-only"),
                          request_id="verify", revision_id="rev", build_id="build")
            return Capture(view.stdio, listing, view.calls[:2] + (verify,) + view.calls[2:])

        self.compose.return_value = with_self_check(self.service)
        report = self.inspect(api=with_self_check(self.api), codex=with_self_check(self.codex))
        self.assertTrue(report["observations"]["ok"])
        self.assertFalse(report["measurement"]["ok"])
        self.assertIn("verified_workload_process", report["measurement"]["missing"])
        self.assertFalse(report["comparison"]["ok"])
        self.assertNotIn("build-only", json.dumps(report))

    def test_version_roles_retain_separate_evidence_even_at_same_revision(self):
        original = VersionRef("task", "rev", "frozen")
        best = VersionRef("task", "rev", "retained")
        candidate = VersionRef("task", "rev", "pending")
        with self.assertRaises(FrozenInstanceError):
            original.revision_id = "other"
        roles = self.inspect(original=original, best=best, candidate=candidate)["roles"]
        self.assertEqual(len({v["revision_sha256"] for v in roles.values()}), 1)
        self.assertEqual(len({v["evidence_sha256"] for v in roles.values()}), 3)
        self.assertEqual(self.inspect(original=original, best=original)["roles"]["candidate"],
                         {"status": "missing"})
        foreign = VersionRef("other", "rev", "foreign")
        self.assertEqual(self.inspect(best=foreign)["roles"]["best"], {"status": "rejected"})

    def test_claims_never_authorize_measurement_comparison_or_final_review(self):
        for claim in ("quick", "ordinary", "agent"):
            with self.subTest(claim=claim):
                for view in (self.service, self.api, self.codex):
                    view.calls[-1][1].update(success(
                        claim=claim, verified=True, proof_id="self-report",
                        judge={"verdict": "PASS", "final_mode": True, "real_path_passed": True},
                    ))
                report = self.inspect()
                self.assertTrue(report["observations"]["ok"])
                for key in ("measurement", "comparison", "final_review"):
                    self.assertFalse(report[key]["ok"])
                self.assertIn("verified_workload_process", report["measurement"]["missing"])
                self.assertTrue({"independent_process", "same_task_run_attempt_revision_build",
                                 "original_candidate_original", "real_path"}
                                <= set(report["final_review"]["missing"]))
                self.assertNotIn("PASS", json.dumps(report))


if __name__ == "__main__":
    unittest.main()
