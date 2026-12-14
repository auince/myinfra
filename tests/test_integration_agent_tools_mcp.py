"""Pinned optimizer service, actual API client, and a native-config transport probe."""

import asyncio
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest

from agent_framework.integration.agent_tools import Capture, PROFILE_ENV, SEARCH_PROFILES, preflight, profile_name
from agent_framework.integration.agent_tools.observations import unavailable
from tests.test_integration_agent_tools_source import check_public, git, patch, seed


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "agent_framework/optimizer_tools/examples"
API = ROOT / "agents/api-optimizer"
PROFILE = profile_name()
MODULES = preflight()["modules"]
PINS = all(MODULES[k]["files"] == "match" for k in ("source_runtime", "source_revisions", "mcp_service"))
try:
    SDK = version("mcp") == "2.3.0"
except PackageNotFoundError:
    SDK = False
NODE = shutil.which("node")
HAS_CLIENT = (SDK and NODE and MODULES["api_agent"]["files"] == "match"
              and (API / "node_modules/@modelcontextprotocol/sdk").is_dir())


# Execute only pinned application modules. No model transport or inherited credentials.
IMPORTS = r"""
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { Tools } from "./src/mcp.js";
import { optimize } from "./src/index.js";
import { search } from "./src/pi.js";
import { response } from "./test/fixture.js";
"""
SETUP = r"""
const target = {model:"script", endpoint:"https://offline.invalid/responses", env:"MYINFRA_API_KEY"};
const marker = randomUUID();
globalThis.fetch = async () => { throw Error("network disabled"); };
"""
CLIENT_COMMON = IMPORTS + 'const {task, stateDir, probe} = JSON.parse(readFileSync(0, "utf8"));' + SETUP
CLIENT = CLIENT_COMMON + r"""
if (probe) {
  const tools = new Tools();
  const actions = [];
  try {
    await tools.open(task.mcp, () => ({timeout: 20000}));
    const listing = await tools.client.listTools();
    const calls = [];
    for (const name of ["task_status","source_status"]) {
      const params = {name, arguments:{}};
      calls.push([params, await tools.client.callTool(params)]);
    }
    const revision_id = calls[1][1].structuredContent.data.revision_id;
    for (const [name,args] of [["source_list",{repo_id:"micro",revision_id,path:"micro"}],
                              ["recipe_match",{}]]) {
      const params = {name, arguments:args};
      calls.push([params,await tools.client.callTool(params)]);
    }
    const script = [
      ["source_read",{repo_id:"micro",path:"micro/__init__.py"}], ["stop_search",{}]
    ];
    await search({target, key:marker, definitions:tools.definitions, prompt:{goal:task.goal},
      request:async () => response(script[actions.length], actions.length+1),
      act:async (name,args) => {
        actions.push(name);
        if (name === "stop_search") return {terminate:true,output:{}};
        if (name !== "source_read") throw Error("unexpected action");
        const data = await tools.call(name, {...args,revision_id},{timeout:20000});
        if (!data.ok || !data.data.content.includes("def exercise")) throw Error("source");
        return {terminate:false,output:{content:data.data.content}};
      }});
    console.log(JSON.stringify({listing,calls,actions,consumed:tools.registry.size}));
  } finally { await tools.close(); }
} else {
  const tools = new Tools();
  const trace = [];
  const call = tools.call.bind(tools);
  tools.call = async (name,args,options) => {
    const reply = await call(name,args,options);
    trace.push([name,args.mode ?? null,reply.error?.code ?? "ok"]);
    return reply;
  };
  const result = await optimize({task, target, tools, stateDir, env:{[target.env]:marker},
    send:async () => { throw Error("unexpected model request"); }});
  const {status,phase,reason,accepted,final_review,used,requests} = result;
  console.log(JSON.stringify({status,phase,reason,accepted,final_review,
    model_calls:used.model_calls,calls:requests.map(r=>r.name),trace}));
}
"""


def attempt_config(root, initial):
    from agent_framework.optimizer_tools.registry import TOOLS

    # Authorization belongs to the server. No project library, matches or prior state.
    config = dict(task_id="cold", run_id="run", attempt_id="first", state_dir=str(root / "state"),
                  repos={"micro": {"path": str(root / "seed"), "commit": initial}},
                  allow_tools=[k for k, spec in TOOLS.items() if spec.backend != "experience"],
                  workload_ids=["local"])
    return config


def setup_attempt(root):
    initial, trees = seed(root / "seed")
    config = attempt_config(root, initial)
    path = root / "attempt.json"
    with path.open("x") as f:
        os.fchmod(f.fileno(), 0o600)
        json.dump(config, f)
    return path, config, trees


def injected_service(path, config, trees, candidate=None, *, kernel=None, rehearsal=None):
    """Upstream test composition. Measurement, inspector and judge are fixtures."""
    initial = config["repos"]["micro"]["commit"]
    approved = {initial: trees[0]}
    if candidate:
        # Only the pre-reviewed Python change on top of the known initial object.
        repo = Path(config["state_dir"]) / "revisions/store/git/micro"
        raw = git(repo, "cat-file", "commit", "refs/myinfra/" + candidate)
        from hashlib import sha1
        if (sha1(f"commit {len(raw)}\0".encode() + raw).hexdigest() != candidate
                or not raw.startswith(f"tree {trees[1]}\nparent {initial}\n".encode())):
            raise ValueError("Unreviewed candidate")
        approved[candidate] = trees[1]
    return approved_service(path, config, approved, kernel=kernel, rehearsal=rehearsal)


def approved_service(path, config, approved, *, kernel=None, rehearsal=None):
    from agent_framework import source_revisions, source_runtime
    from agent_framework.optimizer_tools.evaluation import Adapters
    from tests.test_optimizer_tools import Fixture, fixture_service

    if rehearsal and PROFILE not in SEARCH_PROFILES:
        raise ValueError("Unexpected profile")
    policy = source_runtime.TrustedLocal(
        projects={"micro": source_runtime.Project("micro", "1.0", native=("micro._value",))},
        reviewed=tuple({"micro": commit} for commit in approved), exported_trees=approved,
        entrypoints={"inference": "micro:exercise"} if rehearsal else {},
    )
    fixture = Fixture()
    adapters = Adapters(measurement=fixture, inspector=fixture, judge=fixture, kernel=kernel)
    if PROFILE != "legacy":
        from agent_framework.optimizer_tools.host import RuntimeGrant
        from agent_framework.optimizer_tools.service import Service

        identity = {key: config[key] for key in ("task_id", "run_id", "attempt_id", "state_dir")}
        return Service(path, adapters=rehearsal or adapters, runtime_grant=RuntimeGrant(**identity, policy=policy))
    return fixture_service(
        path, fixture, source_factory=source_revisions.create_backend,
        runtime_factory=lambda ctx: source_runtime.create_backend({**ctx, "runtime": {"policy": policy}}),
        adapters=adapters,
    )


async def serve_test_attempt():
    # No path, policy or source is accepted from the caller. Never used by the production CLI.
    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server

    with TemporaryDirectory() as tmp:
        service = injected_service(*setup_attempt(Path(tmp).resolve()))
        async with stdio_server() as streams:
            server = make_server(service)
            await server.run(*streams, server.create_initialization_options())


def launch(root, path=None):
    # The API transport starts in /. Set the same effective cwd in both child commands.
    args = ["-i", "-C", str(ROOT), "PATH=/usr/bin:/bin", "HOME=" + str(root), "LANG=C",
            sys.executable, "-EsB", "-m"]
    if not path and PROFILE != "legacy":
        args.insert(-3, PROFILE_ENV + "=" + PROFILE)
    args += (["agent_framework.optimizer_tools", "--config", str(path)] if path else
             ["tests.test_integration_agent_tools_mcp", "--injected-service"])
    return {"command": "/usr/bin/env", "args": args}


def api(root, binding, probe=False):
    task = dict(task_id="cold", run_id="run", attempt_id="first", workload_id="local",
                goal="Read the reviewed package", mcp=binding,
                budget=dict(rounds=1, no_gain=1, model_calls=3, tool_calls=25, tokens=50000,
                            wall_ms=90000, timeout_ms=40000, output_tokens=500))
    return run_node(root, CLIENT, task, probe)


def run_node(root, client, task, probe):
    result = subprocess.run(
        [NODE, "--input-type=module", "-e", client], cwd=API, timeout=100,
        input=json.dumps(dict(task=task, stateDir=str(root / "controller"), probe=probe)),
        text=True, capture_output=True, env={"HOME": str(root), "PATH": os.defpath, "TMPDIR": str(root)},
    )
    if result.returncode:
        raise RuntimeError("API exercise failed")
    return json.loads(result.stdout)


async def capture(binding, cwd):
    from mcp import ClientSession, StdioServerParameters, stdio_client

    params = StdioServerParameters(**binding, cwd=cwd)
    async with stdio_client(params) as streams, ClientSession(*streams) as sdk:
        await sdk.initialize()
        listing = (await sdk.list_tools()).model_dump(mode="json", by_alias=True, exclude_none=True, exclude_unset=True)
        calls = []
        for name in ("task_status", "source_status", "source_list", "recipe_match"):
            args = {}
            if name == "source_list":
                revision = calls[1][1]["structuredContent"]["data"]["revision_id"]
                args = dict(repo_id="micro", revision_id=revision, path="micro")
            result = await sdk.call_tool(name, args)
            calls.append((dict(name=name, arguments=args), result.model_dump(
                mode="json", by_alias=True, exclude_none=True, exclude_unset=True)))
        return Capture(binding, listing, tuple(calls))


@unittest.skipUnless(PINS and HAS_CLIENT, "Combine pinned modules, Node dependencies and mcp 2.3.0")
class ClientTests(unittest.TestCase):
    def test_api_and_native_binding(self):
        from agent_framework.optimizer_tools.journal import read_events

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        path, config, _ = setup_attempt(root)
        codex = tomllib.loads((EXAMPLES / "codex.toml").read_text())
        native = codex["mcp_servers"]["myinfra"]
        pi = json.loads((EXAMPLES / "pi-mcp.json").read_text())["mcpServers"]["myinfra"]
        for key in ("command", "args", "cwd"):
            self.assertEqual(native[key], pi[key])
        self.assertTrue(native["required"])
        self.assertTrue({"enabled_tools", "disabled_tools", "tools"}.isdisjoint(native))
        self.assertEqual(codex["sandbox_mode"], "read-only")
        self.assertFalse(codex["features"]["shell_tool"])
        binding = launch(root, path)
        native.update(binding, cwd=str(ROOT))
        api_view = api(root, binding, True)
        self.assertEqual(api_view["actions"], ["source_read", "stop_search"])
        control = asyncio.run(capture(binding, "/"))
        codex_view = asyncio.run(capture({k: native[k] for k in binding}, native["cwd"]))
        view = Capture(binding, api_view["listing"], tuple(api_view["calls"]))
        source = control.calls[1][1]["structuredContent"]["data"]
        context = {k: config[k] for k in ("task_id", "run_id", "attempt_id", "state_dir", "repos")}
        parity = preflight(context=context, source=source, compose=lambda ctx: control,
                           api=view, codex=codex_view)["observations"]
        self.assertTrue(parity["ok"], parity)
        self.assertTrue(control.calls[2][1]["structuredContent"]["ok"])
        self.assertEqual(control.calls[3][1]["structuredContent"]["error"]["code"], "unavailable")
        status = control.calls[0][1]["structuredContent"]["data"]
        self.assertFalse(status["capabilities"]["recipe_match"]["available"])
        self.assertFalse(status["capabilities"]["bench_run"]["available"])
        if PROFILE != "legacy":
            self.assertEqual(api_view["consumed"], 18)
            for name in ("env_build", "env_verify"):
                capability = status["capabilities"][name]
                self.assertEqual(capability["state"], "missing_policy")
                self.assertFalse(capability["available"])
        run = api(root, binding)
        events = read_events(config["state_dir"])
        check_public(events)
        self.assertFalse(run["accepted"])
        self.assertEqual(run["model_calls"], 0)
        self.assertEqual(run["calls"], ["task_status"])
        self.assertEqual(run["reason"], "unavailable")
        self.assertEqual(events[-1]["tool"], "task_status")
        # The optimizer stopped on absent measurement capabilities. Exercise
        # the default JSON-to-runtime composition independently.
        from agent_framework.optimizer_tools.service import Service
        built = Service(path).call("env_build", {"request_id": "policy-probe",
                                                "revision_id": source["revision_id"]})
        self.assertEqual(built["error"]["code"], "unavailable")
        events = read_events(config["state_dir"])
        check_public(events)
        self.assertEqual(events[-1]["code"], "unavailable")
        self.assertTrue(any(e["tool"] == "recipe_match" and e["code"] == "unavailable" for e in events))
        self.report = dict(discovered=parity["data"]["tool_count"], api_consumed=api_view["consumed"],
                           pi_script=api_view["actions"], native_codex="config_only", cli=run)

    def test_actual_api_order_with_fixture_inspector(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = api(root, launch(root))
            self.assertFalse(run["accepted"])
            self.assertEqual(run["model_calls"], 0)
            self.assertEqual(run["calls"][-3:], ["env_build", "env_verify", "check_run"])
            self.assertEqual(run["phase"], "baseline_quick")
            self.assertEqual(run["reason"], "unverified_check")
            self.assertEqual(run["trace"][-1], ["check_run", "quick", "ok"])
            self.report = run


@unittest.skipUnless(PINS, "Combine service, test fixtures and both source modules")
class OrderTests(unittest.TestCase):
    def test_latest_timing_and_nonfinal_check(self):
        with TemporaryDirectory() as tmp:
            attempt = setup_attempt(Path(tmp).resolve())
            service = injected_service(*attempt)
            trace = []

            def call(name, *, error=None, **args):
                response = service.call(name, {"request_id": f"exercise-{len(trace)}", **args})
                check_public(response)
                actual = response.get("error", {}).get("code")
                trace.append([name, actual or "ok"])
                self.assertEqual(actual, error, trace)
                return response.get("data")

            original = service.call("source_status", {})["data"]["revision_id"]

            def rebuild(revision=original):
                built = call("env_build", revision_id=revision)
                args = {"revision_id": revision, "build_id": built["build_id"]}
                call("env_verify", **args)
                return {**args, "workload_id": "local"}

            args = rebuild()
            call("check_run", **args, error="invalid_evidence")
            baseline = call("bench_run", **args)
            changed = call("source_apply", repo_id="micro", expected_revision_id=original, patch=patch(1))
            call("check_run", **args, error="stale_revision")
            service = injected_service(*attempt, candidate=changed["repos"][0]["commit"])
            args = rebuild(changed["revision_id"])
            call("check_run", **args, error="invalid_evidence")
            call("bench_run", **args)
            call("check_run", **args)
            latest = call("bench_run", **args)
            quick = call("check_run", **args, mode="quick")
            self.assertIsNone(quick["timing_id"])
            call("compare_runs", baseline_id=baseline["evidence_id"],
                 candidate_id=latest["evidence_id"], error="invalid_evidence")
            call("check_run", **args, mode="final", error="invalid_arguments")
            normal = call("check_run", **args)
            self.assertEqual(normal["mode"], "normal")
            self.assertEqual(normal["timing_id"], latest["evidence_id"])
            self.assertNotIn("accepted", normal)
            current = rebuild(changed["revision_id"])
            call("check_run", **args, error="unverified_build")
            call("check_run", **current, error="invalid_evidence")
            call("bench_run", **current)
            call("source_rollback", expected_revision_id=changed["revision_id"], target_revision_id=original)
            call("check_run", **current, error="stale_revision")
            self.report = {"scope": "order_only_synthetic_measurement", "trace": trace}


if __name__ == "__main__":
    if sys.argv[1:] == ["--injected-service"]:
        asyncio.run(serve_test_attempt())
    else:
        reports = {}
        for case in (OrderTests, ClientTests):
            for name in unittest.defaultTestLoader.getTestCaseNames(case):
                test = case(name)
                result = test.run()
                if not result.wasSuccessful() or result.skipped:
                    print(json.dumps(unavailable("Cannot verify " + name)))
                    raise SystemExit(2)
                reports[name] = test.report
        print(json.dumps(reports, sort_keys=True))
