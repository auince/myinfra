"""No model, network, GPU or measurement. Optional real backends use a fixed tiny CPU package."""

import asyncio
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_framework.optimizer_tools.evaluation import Adapters
from agent_framework.optimizer_tools.host import RuntimeGrant
from agent_framework.optimizer_tools.service import Service
from test_optimizer_tools import Fixture, FixturePolicy, Runtime, SECRET, Source, config, write_config
from test_optimizer_tools_stdio import HAS_SDK


def grant(root, policy):
    return RuntimeGrant(task_id="trial", run_id="run-1", attempt_id="attempt-1",
                        state_dir=str(root / "state"), policy=policy)


class RuntimeAccessTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.cfg = config(self.root)
        self.cfg["runtime"] = {"policy": {"reviewed": True}, "factory": SECRET, "command": SECRET}
        self.path = write_config(self.root, self.cfg)
        self.approval = grant(self.root, FixturePolicy())
        self.created = []

    def open(self, approval, *, installed=True, supported=True):
        def factory(context):
            self.created.append(context["runtime"])
            return Runtime(context)

        def module(name):
            if name == "agent_framework.source_revisions":
                return SimpleNamespace(create_backend=Source)
            if installed and name == "agent_framework.source_runtime":
                return SimpleNamespace(create_backend=factory, TrustedLocal=FixturePolicy if supported else None)
            raise ModuleNotFoundError(SECRET)

        self.jobs = Fixture()
        with patch("agent_framework.optimizer_tools.service.import_module", module):
            return Service(self.path, runtime_grant=approval,
                           adapters=Adapters(measurement=self.jobs, inspector=self.jobs))

    def assert_state(self, service, state):
        status = service.call("task_status", {})["data"]
        self.assertNotIn(SECRET, json.dumps(status))
        for tool in ("env_build", "env_verify"):
            cap = status["capabilities"][tool]
            self.assertEqual(cap["state"], state)
            self.assertEqual(cap["available"], state == "authorized")
            if not cap["available"]:
                args = dict(request_id=tool, revision_id="r0")
                if tool == "env_verify":
                    args["build_id"] = "br0"
                result = service.call(tool, args)
                self.assertEqual(result["error"]["code"], "unavailable")
                self.assertEqual(result["error"]["message"], cap["reason"])
        return status["progress"]

    def test_installation_is_not_authority(self):
        self.assert_state(self.open(None, installed=False), "not_installed")
        self.assert_state(self.open(None), "missing_policy")
        self.assert_state(self.open(self.approval, supported=False), "unsupported")
        self.assert_state(self.open(self.cfg["runtime"]), "unsupported")
        self.assert_state(self.open(grant(self.root, self.cfg["runtime"]["policy"])), "unsupported")
        for key in ("task_id", "run_id", "attempt_id", "state_dir"):
            self.assert_state(self.open(replace(self.approval, **{key: "foreign"})), "denied")
        self.assertEqual(self.created, [])
        self.assertFalse((self.root / "state/runtime").exists())

    def test_revoke_blocks_replay_and_measurement_with_previous_proof(self):
        service = self.open(self.approval)
        self.assert_state(service, "authorized")
        self.assertEqual(list(self.created[0]), ["policy"])
        args = dict(request_id="build", revision_id="r0")
        self.assertTrue(service.call("env_build", args)["ok"])
        verify = dict(request_id="verify", revision_id="r0", build_id="br0")
        self.assertTrue(service.call("env_verify", verify)["ok"])
        self.assertTrue(self.assert_state(service, "authorized")["verified"])
        self.approval.revoke()
        self.assertNotIn("build_id", self.assert_state(service, "denied"))
        for name, arguments in [("env_build", args), ("env_verify", verify),
                                ("request_status", {"request_id": "verify"})]:
            self.assertEqual(service.call(name, arguments)["error"]["code"], "unavailable")
        job = {**verify, "request_id": "bench", "workload_id": "example"}
        self.assertEqual(service.call("bench_run", job)["error"]["code"], "unverified_build")
        self.assertEqual(self.jobs.calls, [])
        self.assert_state(self.open(self.approval), "denied")
        self.assertEqual(len(self.created), 1)

    def test_disabled_tools_cannot_be_reenabled_by_a_host_grant(self):
        self.cfg["allow_tools"] = ["task_status", "source_status"]
        write_config(self.root, self.cfg)
        self.assert_state(self.open(self.approval), "disabled")
        self.assertEqual(self.created, [])
        self.cfg["allow_tools"] = ["source_read", "env_build", "env_verify"]
        write_config(self.root, self.cfg)
        self.assert_state(self.open(self.approval), "unsupported")
        self.assertEqual(self.created, [])


def tiny_policy(pins):
    from agent_framework.source_runtime import Project, TrustedLocal

    return TrustedLocal(projects={"tiny": Project("tiny", "1.0")},
                        reviewed=tuple({"tiny": commit} for commit in pins),
                        exported_trees=pins, entrypoints={"inference": "tiny:exercise"})


def serve_reviewed():
    """Test launcher only. The host supplies pre-reviewed Git pins outside the protocol."""
    import anyio
    from agent_framework.optimizer_tools.__main__ import serve
    from test_source_runtime import fixture, git

    commit, tree, attempt, filename = sys.argv[1:]
    # Even the test launcher refuses arbitrary packages. Reconstruct approved
    # trees from the fixed wheel backend and the two reviewed function bodies.
    with TemporaryDirectory() as tmp:
        reference = Path(tmp).resolve() / "reference"
        fixture(reference)
        allowed = set()
        for value in (1, 7):
            (reference / "init.py").write_text(f"def exercise(): return {value}\n")
            git(reference, "add", ".")
            allowed.add(git(reference, "write-tree"))
        if tree not in allowed:
            raise ValueError("Unreviewed CPU fixture")
    path = Path(filename)
    approval = grant(path.parent, tiny_policy({commit: tree}))
    if attempt != approval.attempt_id:
        approval = replace(approval, attempt_id="another")
    anyio.run(partial(serve, path, runtime_grant=approval))


def host(pins, *, foreign=False):
    (commit, tree), = pins.items()
    return ["-B", "-c", "import sys; sys.path.insert(0, 'tests'); "
            "from test_optimizer_tools_host import serve_reviewed; serve_reviewed()",
            commit, tree, "another" if foreign else "attempt-1"]


@unittest.skipUnless(HAS_SDK and find_spec("agent_framework.source_runtime")
                     and find_spec("agent_framework.source_revisions"),
                     "Requires MCP, source_revisions and source_runtime")
class HostProtocolTest(unittest.IsolatedAsyncioTestCase):
    async def test_reviewed_cpu_package_edit_build_recover_and_rollback(self):
        from agent_framework.optimizer_tools.smoke import clients
        from test_source_runtime import fixture, git, process

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        origin = root / "tiny"
        fixture(origin)
        git(origin, "add", ".")
        git(origin, "commit", "-m", "reviewed CPU fixture")
        initial = git(origin, "rev-parse", "HEAD")
        tree = git(origin, "rev-parse", "HEAD^{tree}")
        # Compute the only other approved tree independently of all service responses.
        expected = root / "expected"
        fixture(expected)
        (expected / "init.py").write_text("def exercise(): return 7\n")
        git(expected, "add", ".")
        edited_tree = git(expected, "write-tree")
        cfg = config(root)
        cfg["repos"] = {"tiny": {"path": str(origin), "commit": initial}}
        cfg["runtime"] = {"policy": {"approved": True, "command": SECRET}}
        path = write_config(root, cfg)
        runtime = root / "state/runtime"
        pins = {initial: tree}
        builds, outputs, pids = set(), [], set()

        async def both(name, args=None, error=None):
            left = await sdk(name, **(args or {}))
            self.assertEqual(left, await raw.call(name, **(args or {})))
            self.assertNotIn(SECRET, json.dumps(left))
            self.assertNotIn(str(root), json.dumps(left))
            self.assertEqual(left.get("error", {}).get("code"), error, (name, left))
            return left.get("data")

        async def capabilities(state):
            self.assertEqual(len(listing), 21)
            result = await both("task_status")
            for name in ("env_build", "env_verify"):
                cap = result["capabilities"][name]
                self.assertEqual(cap["state"], state)
                self.assertEqual(cap["available"], state == "authorized")
            return result

        for prefix, state in (([], "missing_policy"), ([host(pins, foreign=True)], "denied")):
            async with clients(path, *prefix) as (sdk, raw, listing):
                status = await capabilities(state)
                original = status["revision_id"]
                args = dict(request_id="unauthorized", revision_id=original)
                await both("env_build", args, "unavailable")
                await both("env_verify", dict(args, build_id="foreign"), "unavailable")
                await both("env_build", dict(args, policy={"approved": True}), "invalid_arguments")
                self.assertFalse(runtime.exists())

        current = original
        previous = None
        for step in range(3):
            async with clients(path, host(pins)) as (sdk, raw, listing):
                self.assertEqual((await capabilities("authorized"))["revision_id"], current)
                if previous:
                    await both("env_verify", dict(previous, request_id=f"old-{step}"), "stale_revision")
                    await both("env_verify", dict(previous, revision_id=current,
                                                  request_id=f"wrong-{step}"), "unverified_build")
                build = await both("env_build", dict(request_id=f"build-{step}", revision_id=current))
                builds.add(build["build_id"])
                previous = dict(request_id=f"verify-{step}", revision_id=current, build_id=build["build_id"])
                proof = await both("env_verify", previous)
                self.assertTrue(proof["verified"])
                saved = await both("request_status", {"request_id": previous["request_id"]})
                self.assertEqual(saved["receipt"]["data"], proof)
                # No process or command tool is published. The trusted host reopens
                # this attempt to run the one reviewed role with the actual proof.
                def run_reviewed():
                    service = Service(path, runtime_grant=grant(root, tiny_policy(pins)))
                    with process(service.backends["runtime"], proof) as job:
                        outputs.append(job.run())
                        pids.add(job.evidence()["pid"])

                await asyncio.to_thread(run_reviewed)
                if step == 2:
                    break
                if step == 0:
                    changed = await both("source_apply", dict(
                        request_id="edit", repo_id="tiny", expected_revision_id=current,
                        patch="--- a/init.py\n+++ b/init.py\n@@ -1 +1 @@\n"
                              "-def exercise(): return 1\n+def exercise(): return 7\n"))
                else:
                    changed = await both("source_rollback", dict(request_id="restore",
                                         expected_revision_id=current, target_revision_id=original))
                current = changed["revision_id"]
                await capabilities("unreviewed")
                before = set(runtime.iterdir())
                await both("env_build", dict(request_id="not-reviewed", revision_id=current), "unavailable")
                await both("request_status", {"request_id": previous["request_id"]}, "unavailable")
                self.assertEqual(before, set(runtime.iterdir()))
                item, = changed["repos"]
                expected_tree = edited_tree if step == 0 else tree
                self.assertEqual(item["tree"], expected_tree)
                # Confirm the exact pre-reviewed tree in the private repository as well.
                commit = item["commit"]
                repo = root / "state/revisions/store/git/tiny"
                self.assertEqual(git(repo, "rev-parse", commit + "^{tree}"), expected_tree)
                self.assertNotIn(commit, pins)
                pins = {commit: expected_tree}

        async with clients(path, host(pins)) as (sdk, raw, listing):
            self.assertTrue((await capabilities("authorized"))["progress"]["verified"])
            self.assertEqual(await both("env_verify", previous), proof)

        # Replacing a policy without changing the commit cannot resurrect an
        # environment built under a different toolchain / execution policy.
        def replaced():
            policy = replace(tiny_policy(pins), timeout=90)
            service = Service(path, runtime_grant=grant(root, policy))
            self.assertNotIn("build_id", service.call("task_status", {})["data"]["progress"])
            self.assertFalse(service.call("env_verify", previous)["ok"])
            self.assertFalse(service.call("request_status", {"request_id": previous["request_id"]})["ok"])

        await asyncio.to_thread(replaced)
        async with clients(path, host({commit: edited_tree})) as (sdk, raw, listing):
            await capabilities("unreviewed")
            await both("env_verify", previous, "unavailable")

        async with clients(path) as (sdk, raw, listing):
            self.assertNotIn("build_id", (await capabilities("missing_policy"))["progress"])
            await both("env_verify", previous, "unavailable")
            await both("request_status", {"request_id": previous["request_id"]}, "unavailable")
        self.assertEqual(outputs, [1, 7, 1])
        self.assertEqual((len(builds), len(pids)), (3, 3))
        self.assertEqual(git(origin, "rev-parse", "HEAD"), initial)
