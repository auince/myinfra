"""Both clients use real stdio. Only FIXTURE_CLI injects test backends."""

import asyncio
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from agent_framework.optimizer_tools.journal import read_events
from agent_framework.optimizer_tools.registry import TOOLS
from test_optimizer_tools import SECRET, PATCH, Fixture, Source, config, fixture_service, write_config


try:
    HAS_SDK = version("mcp") == "2.3.0"
except PackageNotFoundError:
    HAS_SDK = False

if HAS_SDK:
    from agent_framework.optimizer_tools.smoke import clients, wire


FIXTURE_CLI = ["-c", "import sys; sys.path.insert(0, 'tests'); "
               "from test_optimizer_tools_stdio import serve_fixture; serve_fixture()"]


def serve_fixture():
    import anyio
    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server

    class CancellableSource(Source):
        def call(self, name, args):
            if name == "source_apply" and args["request_id"] == "slow":
                (self.state.parent / "running").touch()
                deadline = time.monotonic() + 10
                while not self.context["cancelled"]() and time.monotonic() < deadline:
                    time.sleep(0.01)
                if self.context["cancelled"]():
                    return {"ok": False, "error": {"code": "cancelled", "message": SECRET}}
            return super().call(name, args)

    class SharedProfiles(Fixture):
        """A synthetic registry shared only by this test's two stdio processes."""

        def call(self, name, args):
            result = super().call(name, args)
            if name in ("profile_run", "bench_run", "check_run"):
                eid = result["data"]["evidence_id"]
                Path(sys.argv[1]).with_name(eid).write_text(json.dumps(super().inspect(eid)))
            return result

        def inspect(self, evidence_id):
            path = Path(sys.argv[1]).with_name(evidence_id)
            return json.loads(path.read_text()) if path.is_file() else None

    async def serve():
        async with stdio_server() as streams:
            server = make_server(fixture_service(sys.argv[1], SharedProfiles(), source_factory=CancellableSource))
            await server.run(*streams, server.create_initialization_options())

    anyio.run(serve)


@unittest.skipUnless(HAS_SDK, "Install optimizer_tools/requirements.txt for official MCP stdio tests")
class ProtocolTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = {**config(self.root), "experience": {"fixture": True}}
        self.path = write_config(self.root, self.config)
        self.edit = dict(request_id="edit", repo_id="demo", patch=PATCH, expected_revision_id="r0")
        self.run = dict(workload_id="example", revision_id="r0", build_id="br0")

    async def common_cases(self, sdk, raw, listing):
        self.assertEqual([tool["name"] for tool in listing], list(TOOLS))
        status = await sdk("task_status")
        self.assertEqual(status, await raw.call("task_status"))
        self.assertEqual(status["data"]["attempt_id"], self.config["attempt_id"])
        for call in (sdk, raw.call):
            for name, args in (
                ("task_status", {"task_id": SECRET}),
                ("source_status", {"site": SECRET}),
                ("check_run", dict(request_id="t", mode="final", **self.run)),
                ("check_run", dict(request_id="t", final=True, **self.run)),
                ("bench_run", dict(request_id="t", proof_id=SECRET, **self.run)),
                ("compare_runs", dict(request_id="t", baseline_id="b", candidate_id="c", decision="keep")),
                ("kernel_util_analyze", dict(request_id="t", evidence_id="id", path="/host/file")),
            ):
                error = await call(name, **args)
                self.assertEqual(error["error"]["code"], "invalid_arguments")
                self.assertNotIn(SECRET, json.dumps(error))
            denied = await call("request_status", request_id="foreign")
            self.assertEqual(denied["error"]["code"], "not_found")
        return status["data"]["capabilities"]

    async def test_real_cli_discovery_permissions_and_bad_config(self):
        self.config.update(allow_tools=["request_status", "profile_run"])
        write_config(self.root, self.config)
        async with clients(self.path) as (sdk, raw, listing):
            capabilities = await self.common_cases(sdk, raw, listing)
            for extra in ({"task_id": "other"}, {"arguments": None}, {"final": True}):
                denied = await raw.rpc("tools/call", {"name": "task_status", **extra})
                self.assertEqual(denied["structuredContent"]["error"]["code"], "invalid_arguments")
            for call in (sdk, raw.call):
                for name, args in (("source_apply", self.edit), ("profile_run", dict(request_id="p", **self.run)),
                                   ("skills_list", {}), ("bench_run", dict(request_id="b", **self.run))):
                    self.assertFalse(capabilities[name]["available"])
                    self.assertEqual((await call(name, **args))["error"]["code"], "unavailable")
        self.path.chmod(0o644)
        async with clients(self.path) as (sdk, raw, invalid_listing):
            self.assertEqual(listing, invalid_listing)
            for call in (sdk, raw.call):
                self.assertEqual((await call("task_status"))["error"]["code"], "unavailable")

    async def test_same_fixtures_concurrent_mutation_compare_and_restart(self):
        async with clients(self.path, FIXTURE_CLI) as (sdk, raw, listing):
            capabilities = await self.common_cases(sdk, raw, listing)
            self.assertTrue(all(c["available"] for c in capabilities.values()))

            async def both(name, error=None, **args):
                a, b = await asyncio.gather(sdk(name, **args), raw.call(name, **args))
                self.assertEqual(a, b)
                self.assertNotIn(SECRET, json.dumps(a))
                if error:
                    self.assertEqual(a["error"]["code"], error)
                else:
                    self.assertTrue(a["ok"], a)
                    return a["data"]

            async def build(rev):
                await both("env_build", request_id="build" + rev, revision_id=rev)
                await both("env_verify", request_id="verify" + rev, revision_id=rev, build_id="b" + rev)

            await both("source_read", "backend_error", repo_id="demo", path="fail", revision_id="r0")
            await both("source_read", "backend_error", repo_id="demo", path="deny", revision_id="r0")
            await both("source_list", repo_id="demo", revision_id="r0")
            await both("source_search", repo_id="demo", path="model.py", revision_id="r0", query="old")
            await both("source_diff", repo_id="demo", path="model.py", revision_id="r0", base_revision_id="r0")
            await both("skills_list")
            await both("skills_read", skill_id="demo")
            await both("bench_run", "unverified_build", request_id="unverified", **self.run)
            await build("r0")
            base = await both("bench_run", request_id="base", **self.run)
            await both("skills_read", "not_found", skill_id="recipe:demo")
            match = (await both("recipe_match", query="lookup", limit=1))["items"][0]
            skill = dict(skill_id=match["skill_id"])
            await both("skills_read", **skill)
            evidence = [base["evidence_id"]]
            await both("recipe_register", "invalid_evidence", request_id="missing", lesson="no evidence",
                       evidence_ids=["foreign"])
            await both("recipe_register", request_id="learn", lesson="fixture", evidence_ids=evidence)
            await both("recipe_register", "conflict", request_id="learn", lesson="changed", evidence_ids=evidence)
            await both("recipe_feedback", request_id="reuse", **skill, version=match["version"], evidence_ids=evidence)
            profile = await both("profile_run", request_id="profile", **self.run)
            await both("kernel_util_analyze", request_id="kernel", evidence_id=profile["evidence_id"])
            await both("kernel_util_analyze", "invalid_evidence", request_id="fake",
                       evidence_id=base["evidence_id"])
            (self.root / profile["evidence_id"]).unlink()
            await both("profile_run", "invalid_evidence", request_id="profile", **self.run)
            await both("request_status", "invalid_evidence", request_id="kernel")
            await both("kernel_util_analyze", "invalid_evidence", request_id="another",
                       evidence_id=profile["evidence_id"])
            edited = await both("source_apply", **self.edit)
            self.assertEqual(edited["revision_id"], "r1")
            await both("source_apply", "conflict", **{**self.edit, "patch": PATCH + "+changed"})
            await both("profile_run", "stale_revision", request_id="stale", **self.run)
            await build("r1")
            self.run.update(revision_id="r1", build_id="br1")
            candidate = await both("bench_run", request_id="candidate", **self.run)
            ids = dict(baseline_id=base["evidence_id"], candidate_id=candidate["evidence_id"])
            await both("check_run", mode="quick", request_id="quick", **self.run)
            await both("compare_runs", "invalid_evidence", request_id="unready", **ids)
            await both("check_run", request_id="normal", **self.run)
            decision = await both("compare_runs", request_id="decision", **ids)
            self.assertEqual(decision["reason"], "fixture_only")

        async with clients(self.path, FIXTURE_CLI) as (sdk, raw, _):
            await both("source_apply", **self.edit)
            await both("skills_read", "not_found", **skill)
            await both("recipe_match")
            await both("skills_read", **skill)
            await both("recipe_register", request_id="learn", lesson="fixture", evidence_ids=evidence)
            recovered = await both("request_status", request_id="decision")
            self.assertEqual(recovered["receipt"]["data"], decision)
            await both("source_rollback", request_id="rollback", expected_revision_id="r1", target_revision_id="r0")
            self.assertEqual((await both("source_status"))["revision_id"], "r2")
        events = read_events(self.config["state_dir"])
        self.assertEqual(sum(e["phase"] == "started" and e["tool"] == "source_apply" for e in events), 1)
        self.assertNotIn(SECRET, json.dumps(events))
        self.config.update(task_id="other")
        write_config(self.root, self.config)
        async with clients(self.path, FIXTURE_CLI) as (sdk, raw, _):
            for call in (sdk, raw.call):
                denied = await call("request_status", request_id="edit")
                self.assertEqual(denied["error"]["code"], "unavailable")

    async def test_protocol_cancel_reaches_running_backend(self):
        async with wire(self.path, FIXTURE_CLI) as raw:
            req = await raw.send("tools/call", {"name": "source_apply",
                                                "arguments": {**self.edit, "request_id": "slow"}})
            async with asyncio.timeout(5):
                while not (Path(self.config["state_dir"]) / "running").exists():
                    await asyncio.sleep(0.01)
            await raw.send("notifications/cancelled", {"requestId": req, "reason": SECRET}, notification=True)
            result = await raw.call("request_status", request_id="slow")
            self.assertEqual(result["data"]["receipt"]["error"]["code"], "cancelled")
            self.assertEqual((await raw.call("source_status"))["data"]["revision_id"], "r0")


if __name__ == "__main__":
    unittest.main()
