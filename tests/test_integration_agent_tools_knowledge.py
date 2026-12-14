"""Cross-check public service projections. Only local rehearsal data, no authority to adopt."""

import asyncio
from importlib import import_module
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest

from agent_framework.schemas import canonical_digest
from tests.test_integration_agent_tools_mcp import (
    API, CLIENT, CLIENT_COMMON, EXAMPLES, HAS_CLIENT, IMPORTS, MODULES, NODE, PINS, PROFILE, ROOT, SETUP, injected_service,
    launch, run_node, setup_attempt,
)


METHODS = all(MODULES[name]["files"] == "match" for name in ("methods", "kernel"))
SERVICE = MODULES["mcp_service"]["files"] == "match"
HISTORY = SERVICE and MODULES["experience"]["files"] == "match"


# Use the real controller's recall/read path in a Pi session. No call to apply,
# no assumed verified build and no model-supplied grant or receipt.
LOOKUP = r"""
import { digest } from "./src/policy.js";
import { Journal } from "./src/journal.js";
import { Optimizer } from "./src/loop.js";
import { initial } from "./src/runtime.js";
import { recall, readSkill, revalidate } from "./src/skills.js";
const tools = new Tools();
const journal = new Journal(stateDir);
journal.lock();
try {
  const state = initial(task,target);
  const loop = new Optimizer({task,target,key:marker,tools,journal,state,
    signal:new AbortController().signal});
  await tools.open(task.mcp, () => loop.options());
  const listing = await tools.client.listTools();
  const trace = [];
  const call = tools.call.bind(tools);
  tools.call = async (name,args,options) => {
    const body = await call(name,args,options);
    trace.push([name,args,body]);
    return body;
  };
  const actions = [];
  const dispatch = async ([name,args]) => tools.call(name,args,loop.options());
  if (probe.fixture) {
    for (const step of probe.boot) if (!(await dispatch(step)).ok) throw Error("setup");
    const status = await loop.read("task_status");
    if (!status.progress.verified) throw Error("unverified");
    state.current = {...status,build_id:status.progress.build_id};
  }
  if (probe.history) {
    await recall(loop);
    const [item] = state.privateState.skillIndex;
    if (item) {
      const script = [["skills_read",{skill_id:item.skill_id}],["stop_search",{}]];
      await search({target,key:marker,definitions:tools.definitions,prompt:{goal:task.goal},
        request:async () => response(script[actions.length], actions.length+1),
        act:async (name,args) => {
          actions.push(name);
          if (name === "stop_search") return {terminate:true,output:{}};
          if (name !== "skills_read" || args.skill_id !== item.skill_id) throw Error("index");
          return {terminate:false,output:await readSkill(loop,args.skill_id)};
        }});
    }
  } else if (probe.methods) {
    const { refreshMethods } = await import("./src/skills.js");
    await refreshMethods(loop);
    const [item] = loop.methods;
    if (item) {
      const card = await readSkill(loop, item.skill_id);
      if (!card.content || card.content !== trace.at(-1)[2].data.content) throw Error("method");
    }
  } else {
    // Raw SDK discovery is separate from the API controller's supported subset.
    for (const [name,args] of probe.calls) {
      const reply = await tools.client.callTool({name,arguments:args});
      trace.push([name,args,reply.structuredContent]);
    }
  }
  if (probe.fixture) {
    if (!state.privateState.loaded[0]?.candidate || !(await revalidate(loop))) throw Error("grant");
    const candidate = trace.at(-1)[2].data.candidate;
    // Replay #34's protocol example via the API transport. Its sample patch
    // is not an Optimizer proposal and its records cannot certify real work.
    for (const step of probe.steps) if (!(await dispatch(step)).ok) throw Error("sample");
    const feedback = ["recipe_feedback",{...probe.feedback,skill_id:candidate.skill_id,
      version:candidate.version}];
    const attempt = request_id => dispatch([feedback[0],{...feedback[1],request_id}]);
    await attempt("absent");
    for (const code of probe.cases) {
      console.log(JSON.stringify({code,candidate}));
      if ((await lines.next()).value !== "ready") throw Error("test records");
      const receipt = await attempt(code);
      if (receipt.ok && receipt.data.submitted === true && receipt.data.adoption_allowed === true
        && receipt.data.candidate_id === candidate.candidate_id) await dispatch(probe.comparison);
    }
  }
  const pid = tools.transport.pid;
  if (!Number.isInteger(pid) || pid === process.pid) throw Error("service process");
  console.log(JSON.stringify({listing,trace,actions,stdio:digest([pid,process.pid]),loaded:state.privateState.loaded.length,
    hasCandidate:state.privateState.loaded.some(v=>v.candidate),
    consumesIndex:tools.registry.has("skills_list")}));
} finally { await tools.close(); journal.unlock(); }
"""


PROBE = CLIENT_COMMON + LOOKUP
SAMPLE = IMPORTS + """
import { createInterface } from "node:readline";
const lines = createInterface({input:process.stdin})[Symbol.asyncIterator]();
const {task,stateDir,probe} = JSON.parse((await lines.next()).value);
""" + SETUP + LOOKUP


def configuration(path, config):
    with path.open("w") as stream:
        os.fchmod(stream.fileno(), 0o600)
        json.dump(config, stream)


async def native_probe(binding, calls):
    from mcp import ClientSession, StdioServerParameters, stdio_client

    spec = tomllib.loads((EXAMPLES / "codex.toml").read_text())["mcp_servers"]["myinfra"]
    spec.update(binding, cwd=str(ROOT))
    params = StdioServerParameters(**{key: spec[key] for key in ("command", "args", "cwd")})
    async with stdio_client(params) as streams, ClientSession(*streams) as sdk:
        await sdk.initialize()
        listing = (await sdk.list_tools()).model_dump(mode="json", by_alias=True,
                                                      exclude_none=True, exclude_unset=True)
        bodies = []
        for name, args in calls:
            if callable(args):
                args = args(bodies)
            reply = await sdk.call_tool(name, args)
            if json.loads(reply.content[0].text) != reply.structured_content:
                raise ValueError("Inconsistent protocol output")
            bodies.append(reply.structured_content)
        return listing, bodies


def probe(root, binding, config, **options):
    task = {key: config[key] for key in ("task_id", "run_id", "attempt_id")}
    task.update(goal="Inspect authorized methods", workload_id="local", mcp=binding,
                budget=dict(tool_calls=32, wall_ms=60000, timeout_ms=20000))
    if options.get("history"):
        task.update(experience={"purpose": "development"})
    return run_node(root, PROBE, task, options)


def rehearsal(root):
    # Only the library author's CPU rehearsal prepares historical data. The
    # consumer uses a fresh directory, a real stdio server and its own journal.
    from agent_framework.experience import create_backend
    from tests.test_experience_replay import (
        _baseline, _body, _group, _trial, context, ok, register,
    )

    if PROFILE == "grant-select":
        sys.path.insert(0, str(ROOT / "tests"))
        try:
            from test_experience_selection import _measure_selection, _session
        finally:
            sys.path.pop(0)
        producer, records = _session(root, "producer")
        ids = _measure_selection(producer, records, random.Random(91).sample(range(-50000, 50000), 8192))
        consumer, _ = _session(root, "consumer")
        cfg = consumer["experience"]
        cfg["approved_edits"] = [dict(method="select", profile_sha256=canonical_digest(cfg["profile"]),
                                      before=["sort", "first"], after=["min"])]
        values = random.Random(17).sample(range(-50000, 50000), 8192)
    else:
        producer, records = context(root, "producer")
        edit = canonical_digest({"before": _body(_baseline), "after": _body(_group)})
        ids, observed = _trial(producer, records, "group", random.Random(5).choices(range(512), k=8192),
                               edit=edit)
        if not observed["qualified"]:
            raise ValueError("No qualified local history")
        consumer, _ = context(root, "consumer")
        values = random.Random(17).choices(range(512), k=8192)
    original = ok(create_backend(producer), "recipe_register", **register(ids))
    if original["label"] != "supported":
        raise ValueError("Unsupported rehearsal")
    config = {key: consumer[key] for key in ("task_id", "run_id", "attempt_id", "state_dir",
                                             "allow_tools", "experience")}
    # These are the rehearsal's target identifiers, never proofs of a build.
    config["experience"].update(
        allow_tools=list(config["allow_tools"]), allow_code=True,
        current=dict(build_id="build-r0", revision_id="r0",
                     workload_sha256=canonical_digest({"input": values})),
    )
    return config, "recipe:" + original["skill_id"]


@unittest.skipUnless(HISTORY and HAS_CLIENT, "Requires library, service, API and SDKs")
class ExperienceTests(unittest.TestCase):
    def test_real_match_read_and_missing_receipt(self):
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            config, skill_id = rehearsal(root)
            path = root / "attempt.json"
            configuration(path, config)
            binding = launch(root, path)
            read = ("skills_read", {"skill_id": skill_id})
            _, (denied,) = asyncio.run(native_probe(binding, [read]))
            self.assertEqual(denied["error"]["code"], "not_found")
            result = probe(root, binding, config, history=True)
            self.assertEqual(result["actions"], ["skills_read", "stop_search"])
            self.assertEqual(result["loaded"], 0)
            self.assertFalse(result["hasCandidate"])
            match, detail = result["trace"]
            self.assertEqual(match[:2], ["recipe_match", {"limit": 20}])
            item, = match[2]["data"]["items"]
            self.assertEqual((item["skill_id"], item["version"]), (skill_id, "1"))
            self.assertEqual(detail[:2], list(read))
            # A project grant alone cannot release code for an unverified build.
            self.assertEqual(detail[2]["error"]["code"], "unavailable")
            retries = [("recipe_feedback", dict(request_id="negative-" + version, skill_id=skill_id,
                                                version=version, evidence_ids=["absent", "absent-check"]))
                       for version in ("1", "2")]
            listing, replies = asyncio.run(native_probe(binding, [read, match[:2], read, *retries]))
            self.assertEqual(listing, result["listing"])
            self.assertFalse(replies[0]["ok"])  # Previous session grants cannot restore access.
            self.assertEqual(replies[1:3], [match[2], detail[2]])
            self.assertEqual(replies[3]["error"]["code"], "invalid_evidence")
            self.assertEqual(replies[4]["error"]["code"], "not_found")
            config["experience"]["history"] = False
            configuration(path, config)
            _, denied = asyncio.run(native_probe(binding, [match[:2], read]))
            self.assertTrue(all(not body["ok"] and "data" not in body for body in denied))
            resumed = root / "reconnected"
            resumed.mkdir()
            revoked = probe(resumed, binding, config, history=True)
            self.assertEqual((revoked["actions"], revoked["loaded"]), ([], 0))
            self.assertFalse(revoked["trace"][0][2]["ok"])
            self.report = dict(stdio=result["stdio"], actions=result["actions"],
                               matched=skill_id, unverified=detail[2]["error"]["code"],
                               missing_evidence=replies[3]["error"]["code"],
                               wrong_version=replies[4]["error"]["code"],
                               revoked=revoked["trace"][0][2]["error"]["code"])


def sample_task(root):
    sys.path.insert(0, str(ROOT / "tests"))
    try:
        import test_optimizer_tools_retest as sample
    finally:
        sys.path.pop(0)
    history, skill_id = rehearsal(root)
    cfg = sample.config(root)
    cfg.update({k: v for k, v in history.items() if k != "allow_tools"})
    cfg["experience"]["current"] = sample.TARGET.copy()
    path = sample.write_config(root, cfg)
    binding = launch(root, path)
    binding["args"][-4:] = [*sample.CLI, "installed", str(path)]
    task = {k: cfg[k] for k in ("task_id", "run_id", "attempt_id")}
    task.update(goal="Inspect authorized methods", workload_id="example", mcp=binding,
                budget=dict(tool_calls=64, wall_ms=60000, timeout_ms=20000, rounds=1, no_gain=1,
                            model_calls=3, tokens=50000, output_tokens=500),
                experience=dict(purpose="development", allow_code=True,
                                profile_sha256=canonical_digest(cfg["experience"]["profile"]),
                                workload_sha256=sample.TARGET["workload_sha256"]))
    return task, cfg, sample, skill_id


async def fixture_flow(root, last):
    """Drive the service author's installed-library sample, keeping its records private."""
    task, cfg, sample, skill_id = sample_task(root)
    negative = {"stale": {"trial": {"build_id": sample.TARGET["build_id"]}},
                "premature": {"trial": {"observed_at": 1}},
                "wrong-task": {"trial": {"task_id": "other"}},
                "not-normal": {"review": {"mode": "quick"}},
                "failed": {"review": {"correct": False, "decision": "revert"}},
                "valid": {}}
    cases = ["stale", "premature", "wrong-task", "not-normal", last]
    options = dict(history=True, fixture=True, cases=cases, feedback=sample.FEEDBACK,
                   boot=[*sample.build("r0"), ("bench_run", sample.BASE)], steps=sample.steps(),
                   comparison=["compare_runs", dict(request_id="compare", baseline_id="ev-base",
                                                     candidate_id="ev-time")])
    proc = await asyncio.create_subprocess_exec(
        NODE, "--input-type=module", "-e", SAMPLE, cwd=API, limit=1024*1024,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
        env={"HOME": str(root), "PATH": os.defpath, "TMPDIR": str(root)},
    )
    try:
        async with asyncio.timeout(75):
            data = dict(task=task, stateDir=str(root / "controller"), probe=options)
            proc.stdin.write(json.dumps(data).encode() + b"\n")
            for code in cases:
                event = json.loads(await proc.stdout.readline())
                if event.get("code") != code or event["candidate"]["skill_id"] != skill_id:
                    raise ValueError("Unexpected sample response")
                # Unmodified #34 attach writes only its own test records. No evidence
                # is accepted via a tool argument, and no job process is attested.
                if PROFILE == "grant-select":
                    reviewed = {"before": "sorted(xs)[0]", "after": "min(xs)"}
                    if any(event["candidate"][k] != v for k, v in reviewed.items()):
                        raise ValueError("Wrong selection candidate")
                    negative[code].setdefault("trial", {}).update(
                        method="select", edit_sha256=canonical_digest(reviewed))
                sample.attach(root, cfg, event["candidate"], **negative[code])
                proc.stdin.write(b"ready\n")
            proc.stdin.close()
            result = json.loads(await proc.stdout.readline())
            if await proc.wait():
                raise ValueError("Sample controller failed")
        return result, cfg, sample.LocalInspector(root)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


@unittest.skipUnless(HISTORY and HAS_CLIENT, "Requires experience, service, API and SDKs")
class ProjectionTests(unittest.TestCase):
    def test_server_authors_rehearsal(self):
        with TemporaryDirectory(dir="/tmp") as tmp:
            root = Path(tmp).resolve()
            task, *_ = sample_task(root)
            run = run_node(root, CLIENT, task, False)
            self.assertEqual(run["trace"][-4:], [
                ["check_run", "quick", "ok"], ["bench_run", None, "ok"],
                ["check_run", "normal", "ok"], ["profile_run", None, "backend_error"],
            ])
            self.assertFalse(run["accepted"])
            self.assertEqual(run["model_calls"], 0)
        self.reports = {"full_optimizer_in_fixture": run}
        for last in ("valid", "failed"):
            with self.subTest(last=last), TemporaryDirectory(dir="/tmp") as tmp:
                result, cfg, inspector = asyncio.run(fixture_flow(Path(tmp).resolve(), last))
                trace = result["trace"]
                names = [name for name, _, _ in trace]
                self.assertTrue(result["hasCandidate"])
                self.assertEqual(result["actions"], ["skills_read", "stop_search"])
                self.assertEqual(names[4:8], ["recipe_match", "skills_read"] * 2)
                self.assertEqual(names[8:14], ["source_apply", "env_build", "env_verify",
                                               "check_run", "bench_run", "check_run"])
                self.assertEqual(trace[11][1]["mode"], "quick")
                self.assertEqual(trace[13][1]["mode"], "normal")
                self.assertEqual(trace[13][2]["data"]["timing_id"], "ev-time")
                offer = trace[5][2]["data"]["candidate"]
                self.assertEqual(offer, trace[7][2]["data"]["candidate"])
                self.assertTrue(offer["retest_required"])
                self.assertFalse(offer["adoption_allowed"])
                self.assertEqual(offer["target_sha256"], canonical_digest(cfg["experience"]["current"]))
                trial, review = [inspector.inspect(k)["experience"] for k in ("ev-time", "ev-normal")]
                self.assertEqual(trial["reuse"], dict(skill_id=offer["skill_id"].removeprefix("recipe:"),
                                                     version=offer["version"], candidate_id=offer["candidate_id"]))
                self.assertEqual(trial["edit_sha256"], offer["edit_sha256"])
                self.assertEqual(review["trial_sha256"], canonical_digest(trial))
                current = {k: trial[k] for k in ("revision_id", "build_id", "workload_sha256")}
                self.assertEqual(review["retested_sha256"], canonical_digest(current))
                self.assertNotEqual(review["retested_sha256"], offer["target_sha256"])
                replies = [(a, r) for n, a, r in trace if n == "recipe_feedback"]
                self.assertEqual(len(replies), 6)
                for args, reply in replies:
                    self.assertEqual(args["evidence_ids"], ["ev-time", "ev-normal"])
                    if args["request_id"] != "valid":
                        self.assertEqual(reply["error"]["code"], "invalid_evidence")
                if last == "valid":
                    self.assertEqual(replies[-1][1]["data"], dict(submitted=True, adoption_allowed=True,
                                                                 candidate_id=offer["candidate_id"]))
                    self.assertEqual(names[-1], "compare_runs")
                    self.assertEqual(trace[-1][2]["data"]["reason"], "fixture_only")
                else:
                    self.assertNotIn("compare_runs", names)
                self.reports[last] = dict(
                    scope="synthetic_source_build_inspector_comparison", formal=False,
                    stdio=result["stdio"], target=offer["target_sha256"], retested=review["retested_sha256"],
                    candidate_id=offer["candidate_id"], before=cfg["experience"]["current"],
                    after=current, steps=names, actions=result["actions"],
                    decision=trace[-1][2]["data"]["reason"] if last == "valid" else None,
                    timing_id=review["timing_id"], mode=review["mode"],
                    evidence_ids=replies[-1][0]["evidence_ids"],
                    feedback={a["request_id"]: r.get("data", r.get("error", {}).get("code"))
                              for a, r in replies},
                )


def methods(path):
    from agent_framework.optimizer_tools.config import load
    from agent_framework.optimizer_tools.evaluation import Adapters
    from agent_framework.optimizer_tools.service import Service
    from agent_framework.skills_loader import SkillContext, SkillGrant, SkillsBackend

    task = load(path)["task_id"]
    context = SkillContext(task, "l40-frp@r1", "pilot-vllm-infer", "S4")
    grant = SkillGrant(context, frozenset(["action-ladder"])) if task == "cold" else None
    backend = SkillsBackend(ROOT / "skills", context, lambda: grant)
    return Service(path, adapters=Adapters(skills=backend))


async def serve_methods(path):
    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server

    async with stdio_server() as streams:
        server = make_server(methods(path))
        await server.run(*streams, server.create_initialization_options())


@unittest.skipUnless(SERVICE and METHODS, "Requires #29, service and source modules")
class MethodTests(unittest.TestCase):
    @unittest.skipUnless(HAS_CLIENT, "Requires real API and MCP SDKs")
    def test_scoped_methods_over_stdio(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path, config, _ = setup_attempt(root)
            binding = launch(root, path)
            binding["args"][-3:] = ["tests.test_integration_agent_tools_knowledge", "--methods", str(path)]
            calls = [("skills_list", {}), ("skills_read", {"skill_id": "action-ladder"}),
                     ("skills_read", {"skill_id": "fusion-patterns"})]
            result = probe(root, binding, config, calls=calls)
            listing, replies = asyncio.run(native_probe(binding, calls))
            self.assertEqual(listing, result["listing"])
            self.assertEqual(replies, [entry[2] for entry in result["trace"]])
            self.assertEqual(result["consumesIndex"], PROFILE != "legacy")
            card, = replies[0]["data"]["skills"]
            self.assertEqual(card["skill_id"], "action-ladder")
            self.assertTrue(replies[1]["data"]["content"])
            self.assertEqual(replies[2]["error"]["code"], "not_found")
            if PROFILE != "legacy":
                selected = probe(root, binding, config, methods=True)
                self.assertEqual(selected["trace"], result["trace"][:2])
                self.assertEqual(selected["loaded"], 0)
            config.update(task_id="other", state_dir=str(root / "other"))
            configuration(path, config)
            _, denied = asyncio.run(native_probe(binding, calls))
            self.assertTrue(all(body["error"]["code"] == "unavailable" for body in denied))
            second = root / "new-client"
            second.mkdir()
            switched = probe(second, binding, config, calls=calls)
            self.assertEqual(denied, [entry[2] for entry in switched["trace"]])
            if PROFILE != "legacy":
                restricted = probe(second, binding, config, methods=True)
                self.assertEqual(restricted["trace"], switched["trace"][:1])
                self.assertEqual(restricted["loaded"], 0)

    @unittest.skipUnless(PINS, "Requires the source and runtime modules")
    def test_kernel_summary_on_fixture_profile_only(self):
        from tests.test_kernel_util import abc

        kernel = import_module("skills.kernel-utilization-analysis.scripts.kernel_util")
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            profiles = {}
            service = injected_service(*setup_attempt(root), kernel=kernel.KernelBackend(profiles.get))
            revision = service.call("source_status", {})["data"]["revision_id"]
            build = service.call("env_build", dict(request_id="build", revision_id=revision))["data"]
            args = dict(revision_id=revision, build_id=build["build_id"])
            self.assertTrue(service.call("env_verify", dict(request_id="verify", **args))["ok"])
            for label, events in (("abc", abc()), ("empty", [])):
                data = service.call("profile_run", dict(request_id=label, workload_id="local", **args))
                eid = data["data"]["evidence_id"]
                path = root / label
                path.write_text(json.dumps(events))
                profiles[eid] = dict(trace_path=path, device=0, sm_count=142)
                reply = service.call("kernel_util_analyze", dict(request_id="inspect-" + label, evidence_id=eid))
                if label == "empty":
                    self.assertEqual(reply["error"]["code"], "invalid_evidence")
                else:
                    summary = reply["data"]["summary"]
                    self.assertEqual((summary["total_calls"], summary["total_kernel_us"]), (7, 50))
                    self.assertTrue(summary["plateau_unverified"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--methods"]:
        asyncio.run(serve_methods(sys.argv[2]))
    else:
        cli = ExperienceTests("test_real_match_read_and_missing_receipt")
        replay = ProjectionTests("test_server_authors_rehearsal")
        for case in (cli, replay):
            result = case.run()
            if not result.wasSuccessful() or result.skipped:
                print(json.dumps({"ok": False, "error": {"code": "unavailable"}}))
                raise SystemExit(2)
        print(json.dumps(dict(profile=PROFILE, default_service=cli.report, rehearsal=replay.reports,
                              formal_measurement=False, native_codex="config_only"), sort_keys=True))
