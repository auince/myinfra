"""Real API transport and native-config probe over #34's reviewed offline host."""

import asyncio
from hashlib import sha1
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.integration.agent_tools import SEARCH_PROFILES, TIME_PROFILE
from agent_framework.integration.agent_tools.local import read_local_process
from agent_framework.schemas import canonical_digest
from tests.test_integration_agent_tools_knowledge import native_probe
from tests.test_integration_agent_tools_mcp import (
    HAS_CLIENT, MODULES, PINS, PROFILE, ROOT, launch, run_node,
)
from tests.test_integration_agent_tools_source import check_public, git


CLIENT = r"""
import { readFileSync } from "node:fs";
import { Tools } from "./src/mcp.js";
const {task, probe} = JSON.parse(readFileSync(0, "utf8"));
globalThis.fetch = async () => { throw Error("network disabled"); };
const tools = new Tools();
const options = () => ({timeout:60000});
try {
  await tools.open(task.mcp, options);
  const listing = await tools.client.listTools();
  const bodies = [];
  for (const [name, args] of probe)
    bodies.push(await tools.call(name, args, options()));
  console.log(JSON.stringify({listing, bodies}));
} finally { await tools.close(); }
"""


@unittest.skipUnless(PROFILE != "legacy" and PINS and HAS_CLIENT,
                     "Requires a grant profile, #34 and #44 host fixtures, Node and mcp")
class HostTests(unittest.TestCase):
    def test_shared_grant_and_live_recovery(self):
        from agent_framework.optimizer_tools.service import Service

        sys.path.insert(0, str(ROOT / "tests"))
        try:
            import test_optimizer_tools_host as host
            from test_source_runtime import fixture
        finally:
            sys.path.pop(0)
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        origin = root / "tiny"
        fixture(origin)
        git(origin, "add", ".")
        git(origin, "commit", "-m", "Reviewed local package")
        initial = git(origin, "rev-parse", "HEAD").decode().strip()
        tree = git(origin, "rev-parse", "HEAD^{tree}").decode().strip()
        expected = root / "reference"
        fixture(expected)
        (expected / "init.py").write_text("def exercise(): return 7\n")
        git(expected, "add", ".")
        edited = git(expected, "write-tree").decode().strip()
        cfg = host.config(root)
        cfg.update(repos={"tiny": dict(path=str(origin), commit=initial)})
        path = host.write_config(root, cfg)
        self.report = {"profile": PROFILE, "native_codex": "config_only", "steps": [],
                       "calls": [], "formal_measurement": False}
        listing = None

        def both(calls, *, pins=None, foreign=False, native_first=False):
            # Both launch definitions are identical. Each client closes its
            # own process before the next batch or any change to the grant.
            nonlocal listing
            binding = launch(root, path)
            if pins is not None:
                binding["args"][-4:] = [*host.host(pins, foreign=foreign), str(path)]
            args = [(name, data) for name, data, _ in calls]
            if native_first:
                native = asyncio.run(native_probe(binding, args))
            api = run_node(root, CLIENT, {"mcp": binding}, args)
            if not native_first:
                native = asyncio.run(native_probe(binding, args))
            if listing is None:
                listing = api["listing"]
                self.assertEqual(len(listing["tools"]), 21)
            self.assertEqual(api["listing"], listing)
            self.assertEqual(native[0], listing)
            self.assertEqual(api["bodies"], native[1])
            check_public(native[1])
            self.assertNotIn(str(root), json.dumps(native[1]))
            for (name, _, error), reply in zip(calls, native[1], strict=True):
                self.assertEqual(reply.get("error", {}).get("code"), error, name)
                self.report["calls"].append([name, error or "ok"])
            return [r.get("data") for r in native[1]]

        def status(expected_state, **options):
            data, = both([("task_status", {}, None)], **options)
            for name in ("env_build", "env_verify"):
                cap = data["capabilities"][name]
                self.assertEqual(cap["state"], expected_state)
                self.assertEqual(cap["available"], expected_state == "authorized")
            if expected_state != "authorized":
                self.assertNotIn("build_id", data["progress"])
            self.report["calls"][-1].append(expected_state)
            return data["revision_id"]

        pins = {initial: tree}
        original = status("missing_policy")
        cfg["runtime"] = {"policy": {"approved": True, "reviewed": [initial]}}
        # Use a separate directory for an unrelated, self-declared JSON policy.
        other = root / "self-declared"
        other.mkdir()
        previous_path = path
        path = host.write_config(other, {**cfg, "state_dir": str(other / "state")})
        untrusted = status("missing_policy")
        both([("env_build", dict(request_id="json", revision_id=untrusted), "unavailable")])
        both([("env_verify", dict(request_id="self", revision_id=untrusted, build_id="claimed"),
               "unavailable")])
        self.assertFalse((other / "state/runtime").exists())
        path = previous_path
        status("denied", pins=pins, foreign=True)
        both([("env_build", dict(request_id="wrong", revision_id=original), "unavailable")],
             pins=pins, foreign=True)
        self.assertFalse((root / "state/runtime").exists())
        revision, previous = original, None
        pids = set()
        for step, value in enumerate((1, 7, 1)):
            self.assertEqual(status("authorized", pins=pins), revision)
            if previous:
                both([("env_verify", dict(previous, request_id=f"stale-{step}"), "stale_revision"),
                      ("env_verify", dict(previous, request_id=f"old-{step}", revision_id=revision),
                       "unverified_build")], pins=pins)
            build = dict(request_id=f"build-{step}", revision_id=revision)
            built, = both([("env_build", build, None)], pins=pins, native_first=step == 1)
            verify = dict(request_id=f"verify-{step}", revision_id=revision, build_id=built["build_id"])
            restore = {"request_id": verify["request_id"]}
            proof, saved = both([("env_verify", verify, None), ("request_status", restore, None)],
                                pins=pins, native_first=step == 1)
            self.assertIs(proof["verified"], True)
            self.assertEqual(saved["receipt"]["data"], proof)
            approval = host.grant(root, host.tiny_policy(pins))
            service = Service(path, runtime_grant=approval)
            # The live handle belongs to the trusted host, never to the MCP caller.
            binding = canonical_digest({"entry": "tiny:exercise", "step": step, "expected": value})
            plan = dict(slot="inference:0", target="local", binding_sha256=binding)
            query = dict(verify_request_id=verify["request_id"], **plan)
            with service.backends["runtime"].process(
                    revision, proof["build_id"], proof["proof_id"], **plan) as job:
                self.assertEqual(read_local_process(service, job, **query)["error"]["code"], "unavailable")
                self.assertEqual(job.run(), value)
                record = job.evidence()
                summary = read_local_process(service, job, **query)["data"]
                self.assertEqual(summary, dict(
                    scope="local_execution_only", revision_id=revision, build_id=proof["build_id"],
                    proof_id=proof["proof_id"], process_sha256=canonical_digest(record),
                    binding_sha256=binding, identity_sha256=canonical_digest(service.journal.identity),
                    snapshot_sha256=canonical_digest(proof["snapshot"])))
                self.assertFalse(read_local_process(service, record, **query)["ok"])
                self.assertFalse(read_local_process(service, job, **dict(query, slot="trainer:0"))["ok"])
                if step:
                    stale = dict(query, verify_request_id=f"verify-{step-1}")
                    self.assertFalse(read_local_process(service, job, **stale)["ok"])
                self.assertNotIn(record["pid"], pids)
                pids.add(record["pid"])
                for key in ("task_id", "run_id", "attempt_id"):
                    self.assertEqual(record[key], cfg[key])
                for key in ("revision_id", "build_id", "proof_id"):
                    self.assertEqual(record[key], proof[key])
                self.assertIsNone(service.adapters.inspector)
                self.assertFalse(service.call("task_status", {})["data"]["capabilities"]["bench_run"]["available"])
                if step == 2:
                    approval.revoke()
                    self.assertFalse(read_local_process(service, job, **query)["ok"])
                    self.assertEqual(job.evidence(), record)  # The child was not terminated.
            self.assertFalse(read_local_process(service, job, **query)["ok"])
            approval.revoke()
            with self.assertRaises(ValueError):
                job.evidence()
            commit, = pins
            self.report["steps"].append(dict(summary, commit=commit, tree=pins[commit], output=value))
            cap = service.call("task_status", {})["data"]["capabilities"]["env_build"]
            self.assertEqual(cap["state"], "denied")
            replay = [("env_build", build, "unavailable"), ("env_verify", verify, "unavailable"),
                      ("request_status", restore, "unavailable")]
            for name, args, error in replay:
                self.assertEqual(service.call(name, args)["error"]["code"], error)
            self.report["calls"].append(["private_grant", "revoked"])
            both(replay)  # All previous stdio sessions are closed. No grant on reconnect.
            if step == 2:
                self.assertEqual(status("missing_policy"), revision)
                # An old receipt does not establish authority on a fresh connection.
                both(replay, pins=pins, foreign=True)
                wrong_tree = {commit: edited}
                self.assertEqual(status("unreviewed", pins=wrong_tree), revision)
                both(replay, pins=wrong_tree)
                again, = both([("env_verify", verify, None)], pins=pins)
                self.assertEqual(again, proof)
                break
            change = dict(request_id=f"change-{step}", expected_revision_id=revision)
            if step == 0:
                tool = "source_apply"
                change.update(repo_id="tiny", patch="--- a/init.py\n+++ b/init.py\n@@ -1 +1 @@\n"
                              "-def exercise(): return 1\n+def exercise(): return 7\n")
            else:
                tool = "source_rollback"
                change.update(target_revision_id=original)
            changed, = both([(tool, change, None)], pins=pins, native_first=step == 1)
            revision = changed["revision_id"]
            self.assertEqual(status("unreviewed", pins=pins), revision)
            both([*replay, ("env_build", dict(request_id="unreviewed", revision_id=revision),
                            "unavailable")], pins=pins)
            item, = changed["repos"]
            expected_tree = edited if step == 0 else tree
            self.assertEqual(item["tree"], expected_tree)
            # Independently check retained object bytes and parent before reapproval.
            raw = git(root / "state/revisions/store/git/tiny", "cat-file", "commit",
                      "refs/myinfra/" + item["commit"])
            self.assertEqual(sha1(f"commit {len(raw)}\0".encode() + raw).hexdigest(), item["commit"])
            self.assertTrue(raw.startswith(f"tree {expected_tree}\nparent {commit}\n".encode()))
            pins = {item["commit"]: expected_tree}
            previous = verify
        self.assertEqual(git(origin, "status", "--porcelain"), b"")
        for name in ("revision_id", "commit", "build_id", "proof_id", "process_sha256"):
            self.assertEqual(len({entry[name] for entry in self.report["steps"]}), 3)


class TimeHostTests(unittest.TestCase):
    def test_no_reader_or_prior_authorization(self):
        from agent_framework.integration.agent_tools.inspector import HostInspector

        reader = HostInspector()
        self.assertFalse(reader.ready)
        self.assertFalse(reader.authorize({}))
        self.assertIsNone(reader.inspect("unknown"))

    @unittest.skipUnless(PROFILE == TIME_PROFILE or (
        PINS and PROFILE in SEARCH_PROFILES and MODULES["measurements"]["files"] == "match"),
        "Requires pinned timing host, source, runtime and measurement modules")
    def test_real_dispatch_blocks_before_measurement(self):
        timing = PROFILE == TIME_PROFILE
        if timing:
            self.assertEqual(len(MODULES), 12)
            self.assertEqual({item["files"] for item in MODULES.values()}, {"match"})
        from agent_framework import source_runtime
        from agent_framework.integration import measurements
        from agent_framework.integration.agent_tools.inspector import create_time_host
        from agent_framework.optimizer_tools.host import RuntimeGrant
        from tests.test_integration_agent_tools_mcp import setup_attempt
        from tests.test_integration_agent_tools_search import TREE

        with TemporaryDirectory() as tmp:
            path, config, trees = setup_attempt(Path(tmp).resolve())
            self.assertEqual(trees[0], TREE)
            commit = config["repos"]["micro"]["commit"]
            if timing:
                from tests.test_integration_agent_tools_rollback import ORIGIN
                self.assertEqual(commit, ORIGIN)
            policy = source_runtime.TrustedLocal(
                projects={"micro": source_runtime.Project("micro", "1.0", native=("micro._value",))},
                reviewed=({"micro": commit},), exported_trees={commit: TREE})
            scope = {k: config[k] for k in ("task_id", "run_id", "attempt_id")}
            grant = RuntimeGrant(**scope, state_dir=config["state_dir"], policy=policy)
            backend = measurements.create_backend(config)
            if not timing:
                missing = create_time_host(path, runtime_grant=grant, measurement=backend)
                caps = missing.call("task_status", {})["data"]["capabilities"]
                self.assertFalse(caps["bench_run"]["available"])

            # Negative-only probes. Never supply a site approval, registration or successful check.
            approvals, authorizations, lookups, unexpected = [], [], [], []

            def denied(expected):
                approvals.append(expected)
                return None

            def unreachable(*args):
                unexpected.append(True)
                return False

            def missing_record(evidence_id):
                lookups.append(evidence_id)
                return None

            def opened():
                return create_time_host(
                    path, runtime_grant=grant, measurement=backend,
                    read_approval=denied, read_record=missing_record,
                    validate_launch=measurements.validate_launch if timing else unreachable,
                    validate_observation=measurements.validate_observation if timing else unreachable)

            host = opened()
            authorize = host.adapters.inspector.authorize

            def observe(expected):
                decision = authorize(expected)
                authorizations.append(decision)
                return decision

            snapshot = host.call("source_status", {})["data"]
            built = host.call("env_build", dict(request_id="build", revision_id=snapshot["revision_id"]))["data"]
            self.assertEqual(built.pop("snapshot"), snapshot)
            verified = host.call("env_verify", dict(request_id="verify", **built))["data"]
            self.assertIs(verified["verified"], True)
            args = dict(request_id="measure", workload_id="local", **built)
            if not timing:
                self.assertEqual(host.call("bench_run", dict(args, approved=True))["error"]["code"],
                                 "invalid_arguments")
                self.assertFalse(approvals)
            with patch.object(backend, "call", wraps=backend.call) as measured:
                with patch.object(host.adapters.inspector, "authorize", observe):
                    refused = host.call("bench_run", args)
                self.assertIs(refused["ok"], False)
                self.assertEqual(refused["error"]["code"], "unavailable")
                for current in ((host, opened()) if timing else (host,)):
                    self.assertEqual(current.call("bench_run", args), refused)
                    status = current.call("request_status", {"request_id": args["request_id"]})
                    self.assertEqual(status["data"]["receipt"], refused)
                    self.assertIsNone(current.adapters.inspector.inspect("unknown"))
                measured.assert_not_called()
            self.assertEqual(approvals, [{**scope, **args, **snapshot, "proof_id": verified["proof_id"],
                                          "operation": "time", "final": False, "baseline_id": None,
                                          "timing_id": None}])
            self.assertEqual(len(authorizations), 1)
            self.assertIs(authorizations[0], False)
            self.assertFalse(lookups or unexpected)
            if timing:
                with host.journal.session(read_only=True) as db:
                    rows = db.execute("SELECT COUNT(*) FROM evidence").fetchone()[0]
                self.assertEqual(rows, 0)
                # Missing approval stops dispatch before these pure checks. Check them separately.
                self.assertIs(measurements.validate_launch(approvals[0], None), False)
                self.assertIs(measurements.validate_observation(approvals[0], None, None), False)
                self.report = dict(profile=PROFILE, matched=len(MODULES), formal=False,
                                   error=refused["error"]["code"], approval_reads=len(approvals),
                                   authorized=authorizations[0], measurement_calls=measured.call_count,
                                   evidence_reads=len(lookups), evidence_rows=rows, reopen="same_refusal")
            grant.revoke()
            if not timing:
                self.assertFalse(host.call("bench_run", dict(args, request_id="after"))["ok"])
                self.assertEqual(len(approvals), 1)


if __name__ == "__main__":
    case = (TimeHostTests("test_real_dispatch_blocks_before_measurement") if PROFILE == TIME_PROFILE
            else HostTests("test_shared_grant_and_live_recovery"))
    result = case.run()
    if result.skipped or not result.wasSuccessful():
        print(json.dumps({"ok": False, "error": {"code": "unavailable"}}))
        raise SystemExit(2)
    print(json.dumps(case.report, sort_keys=True))
