"""Portable CPU-only search rehearsal. No device trace, project history or formal verdict."""

import asyncio
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter_ns
import unittest
from unittest.mock import Mock

from agent_framework.integration.agent_tools import ROLLBACK_PROFILES, SEARCH_PROFILES
from agent_framework.schemas import canonical_digest
from tests.test_integration_agent_tools_knowledge import native_probe
from tests.test_integration_agent_tools_mcp import (
    CLIENT_COMMON, HAS_CLIENT, MODULES, PROFILE, ROOT, SDK, approved_service, launch, run_node, setup_attempt,
)
from tests.test_integration_agent_tools_source import files


READY = PROFILE in SEARCH_PROFILES and SDK and all(item["files"] == "match" for item in MODULES.values())
CARD = "tiered-profiling"
# The same reviewed step-zero Python and C files as the five-step exercise.
TREE = "8182d880f5a5ab6b9ed85c6cff6bf21db9049862"


def rehearsal(root, variant, *, review=None, observe=None):
    """Bind the service author's test fixture to live local handles and #29's synthetic trace."""
    from agent_framework.optimizer_tools.evaluation import Adapters
    from agent_framework.optimizer_tools.receipts import failure, success
    from agent_framework.skills_loader import SkillContext, SkillGrant, SkillsBackend
    from tests.test_kernel_util import abc
    from tests.test_optimizer_tools import Fixture

    if review is None:
        path, config, trees = setup_attempt(root)
        if trees[0] != TREE:
            raise ValueError("Unreviewed exercise")
        commit, tree, step = config["repos"]["micro"]["commit"], TREE, 0
    else:
        if PROFILE not in ROLLBACK_PROFILES:
            raise ValueError("Unexpected review")
        path, config, commit, tree, step = review
    fixture = Fixture()
    receipts = {}
    trace = root / "synthetic.json"
    trace.write_text(json.dumps(abc()))
    checksum = sha256(trace.read_bytes()).digest()
    module = sha256(files(step)["micro/__init__.py"].encode()).hexdigest()
    context = SkillContext("cold", "offline", "local", "development")
    skills = SkillsBackend(ROOT / "skills", context, lambda: SkillGrant(context, frozenset({CARD})))

    def inspect(eid):
        if eid not in receipts:
            return None
        record, expiry = receipts[eid]
        if monotonic() >= expiry:
            return None
        if record["operation"] == "profile":
            if variant == "fault":
                raise OSError("Offline fixture read failure")
            if variant == "missing" or sha256(trace.read_bytes()).digest() != checksum:
                return None
        return record.copy()

    def resolve(eid):
        item = inspect(eid)
        if item and item["operation"] == "profile":
            return dict(trace_path=trace, device=0, sm_count=142)

    kernel = import_module("skills.kernel-utilization-analysis.scripts.kernel_util").KernelBackend(resolve)

    def measure(name, args):
        # Fixture.authorize receives the service binding privately. No caller-supplied proof.
        expected = fixture.expected
        if (expected["repos"] != [dict(repo_id="micro", commit=commit, tree=tree)]
                or expected["workload_id"] != "local" or expected["final"] is not False
                or any(expected[k] != config[k] for k in ("task_id", "run_id", "attempt_id"))
                or any(expected[k] != v for k, v in args.items())):
            raise ValueError("Unexpected binding")
        if name == "profile_run" and variant == "no-kernel":
            return failure("unavailable")
        binding = canonical_digest(expected)
        runtime = service.backends["runtime"]
        with runtime.process(expected["revision_id"], expected["build_id"], expected["proof_id"],
                             "inference:0", binding, target="local") as job:
            start = perf_counter_ns()
            output = job.run()
            elapsed = perf_counter_ns() - start
            live = job.evidence()
            modules = live["packages"]["micro"]["modules"]
            native = modules["micro._value"]
            # The fixed semantic reference is independent of which tree was allowed to run.
            passed = output == {"pid": live["pid"], "output": [2, 3]}
            if ((not passed and (review is None or name != "check_run"))
                    or output["pid"] != live["pid"] or live["pid"] == os.getpid()
                    or live["binding_sha256"] != binding or live["target"] != "local"
                    or live["slot"] != "inference:0" or job.evidence() != live or elapsed <= 0
                    or modules["micro"]["sha256"] != module or not native["native"]
                    or live["images"][native["path"]] != native["sha256"]
                    or any(live[k] != expected[k] for k in ("task_id", "run_id", "attempt_id",
                                                           "revision_id", "build_id", "proof_id"))):
                raise ValueError("Unexpected CPU observation")
            eid = canonical_digest(live)
            if observe is not None:
                observe(name, expected, live, output, passed)
        if expected.get("mode") == "normal":
            timed = inspect(expected["timing_id"])
            if not timed or timed["operation"] != "time" or any(
                    timed[k] != expected[k] for k in ("revision_id", "build_id", "proof_id", "workload_id")):
                return failure("invalid_evidence")
        # The synthetic receipt is restricted to this in-memory test. Never export the process record.
        receipts[eid] = (Fixture.inspect(fixture, eid), monotonic() + 60)
        summary = dict(formal=False, synthetic=True)
        if name == "profile_run":
            # This is a separately labeled offline trace, not a capture of the CPU process.
            if not inspect(eid):
                return failure("invalid_evidence")
            result = kernel.call("kernel_util_analyze", dict(request_id=args["request_id"], evidence_id=eid))
            if not result["ok"]:
                return result
            metrics = result["data"]["summary"]
            if (metrics.get("total_calls"), metrics.get("total_kernel_us")) != (7, 50) or not inspect(eid):
                return failure("invalid_evidence")
            summary.update(metrics)
            if variant != "raw":
                summary.update(count=metrics["total_calls"], duration_ms=metrics["total_kernel_us"] / 1000)
            if variant == "empty":
                summary = {}
        elif name == "check_run":
            summary.update(passed=passed)
        elif name == "bench_run":
            summary.update(time_ms=elapsed / 1_000_000)
        else:
            raise ValueError("Unexpected operation")
        return success(evidence_id=eid, summary=summary)

    authorize = fixture.authorize
    fixture.authorize = lambda e: authorize(e) and not (variant == "denied" and e["operation"] == "profile")
    fixture.inspect = inspect
    fixture.call = Mock(side_effect=measure)
    adapters = Adapters(measurement=None if variant == "absent" else fixture, inspector=fixture,
                        judge=Mock(call=Mock(side_effect=AssertionError)), skills=skills,
                        kernel=None if variant == "no-kernel" else kernel)
    service = approved_service(path, config, {commit: tree}, rehearsal=adapters)
    return service, receipts, trace


async def serve(variant):
    from agent_framework.optimizer_tools.__main__ import make_server
    from mcp import stdio_server

    with TemporaryDirectory() as tmp:
        service, _, _ = rehearsal(Path(tmp).resolve(), variant)
        async with stdio_server() as streams:
            server = make_server(service)
            await server.run(*streams, server.create_initialization_options())


SEARCH = CLIENT_COMMON + r"""
import {createHash} from "node:crypto";
const hash = s => createHash("sha256").update(s).digest("hex");
const tools = new Tools(), original = tools.call.bind(tools);
const calls = [], inputs = [], jobs = [];
let card, projection, source, available;
tools.call = async (name, args, options) => {
  const r = await original(name,args,options);
  calls.push([name,args.mode ?? null,r.error?.code ?? "ok"]);
  if (name === "task_status") available = r.data?.capabilities.profile_run.available;
  if (name === "source_status") source = r.data;
  if (name === "skills_read" && r.ok) card = hash(r.data.content);
  if (r.ok && ["profile_run","check_run","bench_run"].includes(name)) {
    const {evidence_id,build_id,proof_id,revision_id,summary} = r.data;
    jobs.push({evidence_id,build_id,proof_id,revision_id});
    if (name === "profile_run") projection = summary;
  }
  return r;
};
const result = await optimize({task,target,stateDir,tools,env:{[target.env]:marker},
  send:async (_route,_key,body) => {
    const view = JSON.parse(body.input[0].content);
    const next = inputs.length + 1;
    if (next === 1) {
      const [item] = view.methods;
      if (view.methods.length !== 1 || Object.keys(item).sort().join(",") !== "skill_id,summary"
          || item.skill_id !== probe.card || body.input.length !== 1 || card) throw Error("index");
      inputs.push({phase:view.phase,profile:view.profile,chosen:item.skill_id});
      return response(["skills_read",{skill_id:item.skill_id}],next);
    }
    const [call,output] = body.input.slice(-2);
    if (next !== 2 || call.name !== "skills_read" || call.call_id !== "call-1"
        || output.call_id !== call.call_id || JSON.parse(call.arguments).skill_id !== probe.card
        || hash(JSON.parse(output.output).content) !== card) throw Error("followup");
    inputs.push({phase:view.phase,profile:view.profile,call_id:call.call_id,card_sha256:card});
    return response(["stop_search",{}],next);
  }});
const {phase,status,reason,accepted,final_review,used} = result;
console.log(JSON.stringify({phase,status,reason,accepted,final_review,scripted:used.model_calls,
  calls,source,inputs,available,projection,jobs}));
"""


def controller(root, variant):
    binding = launch(root)
    binding["args"][-2:] = ["tests.test_integration_agent_tools_search", "--serve", variant]
    task = dict(task_id="cold", run_id="run", attempt_id="first", workload_id="local", mcp=binding,
                goal="Inspect a synthetic kernel trace without editing",
                budget=dict(rounds=1, no_gain=1, model_calls=3, tool_calls=64, tokens=50000,
                            wall_ms=90000, timeout_ms=40000, output_tokens=500))
    return run_node(root, SEARCH, task, {"card": CARD}), binding


CASES = {"valid": "ok", "raw": "ok", "absent": None, "denied": "unavailable",
         "no-kernel": "unavailable", "missing": "invalid_evidence",
         "fault": "backend_error", "empty": "invalid_evidence"}


def native_calls():
    def bound(rows):
        return dict(revision_id=rows[1]["data"]["revision_id"], build_id=rows[2]["data"]["build_id"])

    def workload(request, **extra):
        return lambda rows: dict(**bound(rows), request_id=request, workload_id="local", **extra)

    return [
        ("task_status", {}), ("source_status", {}),
        ("env_build", lambda rows: dict(revision_id=rows[1]["data"]["revision_id"], request_id="b")),
        ("env_verify", lambda rows: dict(**bound(rows), request_id="v")),
        ("check_run", workload("q", mode="quick")), ("bench_run", workload("t")),
        ("check_run", workload("n", mode="normal")), ("profile_run", workload("p")),
        ("kernel_util_analyze", lambda rows: dict(evidence_id=rows[7]["data"]["evidence_id"], request_id="k")),
        ("skills_list", {}), ("skills_read", {"skill_id": CARD}),
    ]


@unittest.skipUnless(READY and HAS_CLIENT, "Requires profile-search, reviewed CPU fixtures, Node and MCP")
class SearchTests(unittest.TestCase):
    def test_controller_and_native_projection(self):
        self.report = {}
        for variant, code in CASES.items():
            with self.subTest(variant=variant), TemporaryDirectory() as tmp:
                report, binding = controller(Path(tmp).resolve(), variant)
                self.report[variant] = report
                self.assertIs(report["accepted"], False)
                self.assertEqual(report["final_review"], "pending")
                self.assertEqual(report["scripted"], 2 if variant == "valid" else 0)
                calls = report["calls"]
                if variant == "absent":
                    self.assertEqual(calls, [["task_status", None, "ok"]])
                    self.assertFalse(report["available"])
                    self.assertEqual((report["phase"], report["reason"]), ("initial", "unavailable"))
                    continue
                self.assertEqual(calls[4:8], [["check_run", "quick", "ok"], ["bench_run", None, "ok"],
                                              ["check_run", "normal", "ok"], ["profile_run", None, code]])
                if variant != "valid":
                    self.assertEqual(len(calls), 8)
                    reason = "unavailable" if code in ("unavailable", "ok") else "tool_failed"
                    self.assertEqual((report["phase"], report["reason"]), ("profile", reason))
                    self.assertEqual(report["inputs"], [])
                if code != "ok":
                    continue
                summary = report["projection"]
                self.assertEqual((summary["total_calls"], summary["total_kernel_us"]), (7, 50))
                self.assertTrue(summary["plateau_unverified"])
                self.assertTrue(summary["synthetic"])
                self.assertFalse(summary["formal"])
                self.assertEqual(len({j["evidence_id"] for j in report["jobs"]}), 4)
                for key in ("revision_id", "build_id", "proof_id"):
                    self.assertEqual(len({j[key] for j in report["jobs"]}), 1)
                if variant == "raw":
                    self.assertNotIn("count", summary)
                    self.assertNotIn("duration_ms", summary)
                    continue
                self.assertEqual(report["reason"], "search_stopped")
                self.assertEqual([c[0] for c in calls[8:]], ["skills_list", "skills_read", "skills_list"])
                self.assertEqual(len(report["inputs"]), 2)
                for view in report["inputs"]:
                    self.assertEqual(view["phase"], "search")
                    self.assertEqual(view["profile"], {"count": 7, "duration_ms": 0.05})
                # Separate stdio lifetime and state, same launcher, identity and reviewed source.
                listing, rows = asyncio.run(native_probe(binding, native_calls()))
                self.assertEqual(len(listing["tools"]), 21)
                self.assertTrue(all(r["ok"] for r in rows))
                self.assertEqual(rows[1]["data"]["repos"], report["source"]["repos"])
                self.assertEqual(rows[6]["data"]["timing_id"], rows[5]["data"]["evidence_id"])
                self.assertEqual(rows[7]["data"]["summary"], summary)
                self.assertEqual(rows[8]["data"]["summary"]["total_calls"], summary["count"])
                self.assertEqual([c["skill_id"] for c in rows[9]["data"]["skills"]], [CARD])
                digest = sha256(rows[10]["data"]["content"].encode()).hexdigest()
                self.assertEqual(digest, report["inputs"][1]["card_sha256"])
                report["native_config_probe"] = {"matched": True, "profile": rows[7]["data"]["evidence_id"]}

    def test_replay_requires_current_trace(self):
        self.report = {}
        with TemporaryDirectory() as tmp:
            service, records, trace = rehearsal(Path(tmp).resolve(), "valid")
            rows = []
            for name, args in native_calls()[:7]:
                reply = service.call(name, args(rows) if callable(args) else args)
                self.assertTrue(reply["ok"], name)
                rows.append(reply)
            for fault in ("expired", "tampered"):
                profile = native_calls()[7][1](rows)
                profile["request_id"] = fault
                measured = service.call("profile_run", profile)
                eid = measured["data"]["evidence_id"]
                analyze = dict(evidence_id=eid, request_id=fault + "-kernel")
                for name, args in (("profile_run", profile), ("kernel_util_analyze", analyze)):
                    result = service.call(name, args)
                    self.assertTrue(result["ok"])
                    saved = service.call("request_status", dict(request_id=args["request_id"]))
                    self.assertEqual(saved["data"]["receipt"], result)
                if fault == "expired":
                    records[eid] = (records[eid][0], monotonic() - 1)
                else:
                    trace.write_text("[]")
                before = service.adapters.measurement.call.call_count
                errors = []
                for name, args in (("profile_run", profile), ("kernel_util_analyze", analyze),
                                   ("request_status", dict(request_id=profile["request_id"])),
                                   ("request_status", dict(request_id=analyze["request_id"]))):
                    code = service.call(name, args)["error"]["code"]
                    self.assertEqual(code, "invalid_evidence")
                    errors.append([name, code])
                self.assertEqual(service.adapters.measurement.call.call_count, before)
                self.report[fault] = errors


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if not READY or len(sys.argv) != 3 or sys.argv[1] != "--serve" or sys.argv[2] not in CASES:
            raise SystemExit(2)
        asyncio.run(serve(sys.argv[2]))
    else:
        reports = {"profile": PROFILE, "trace": "synthetic", "formal": False, "native_codex": "config_only"}
        for case in unittest.defaultTestLoader.loadTestsFromTestCase(SearchTests):
            result = case.run()
            if result.skipped or not result.wasSuccessful():
                print(json.dumps({"ok": False, "error": {"code": "unavailable"}}))
                raise SystemExit(2)
            reports[case.id().split(".")[-1]] = case.report
        print(json.dumps(reports, sort_keys=True))
