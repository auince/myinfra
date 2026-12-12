"""One wrong, pre-reviewed CPU edit. Only the actual optimizer can request a rollback."""

import asyncio
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from agent_framework.integration.agent_tools import ROLLBACK_PROFILES
from agent_framework.integration.agent_tools.local import _check_export
from agent_framework.schemas import canonical_digest
from tests.test_integration_agent_tools_mcp import (
    CLIENT_COMMON, HAS_CLIENT, PROFILE, attempt_config, launch, run_node, setup_attempt,
)
from tests.test_integration_agent_tools_search import CARD, READY, TREE, rehearsal
from tests.test_integration_agent_tools_source import check_public, files, git, patch


ENABLED = PROFILE in ROLLBACK_PROFILES and READY
CONFIRMED = PROFILE == "edit-rollback-confirmed"
ORIGIN = "2267dd93e4c0f21fcf9eebd7a2bb51595ec1281a"
CANDIDATE_TREE = "14580470388fcc94a181b39245cb06fd1f55313c"
NAME = "micro/__init__.py"
EDIT = f"diff --git a/{NAME} b/{NAME}\n" + patch(1)


def review(root):
    """Reopen with zero build authority. Verify only root, edit, or edit followed by restore."""
    from agent_framework.optimizer_tools.config import trusted_json
    from agent_framework.optimizer_tools.service import Service

    path = root / "attempt.json"
    config = attempt_config(root, ORIGIN)
    if root.resolve() != root or root.stat().st_mode & 0o077 or trusted_json(path) != config:
        raise ValueError("Unexpected exercise configuration")
    source = Service(path).backends["source"]
    status = source.call("source_status", {})["data"]
    chain = [status]
    while chain[0]["parent_revision_id"]:
        if len(chain) == 3:
            raise ValueError("Too many changes")
        chain.insert(0, source.resolve_revision(chain[0]["parent_revision_id"]))
    state = root / "state/revisions"
    parent = None
    history = []
    for index, snapshot in enumerate(chain):
        step = index % 2
        tree = (TREE, CANDIDATE_TREE)[step]
        item, = snapshot["repos"]
        commit = item["commit"]
        if (item["repo_id"] != "micro" or item["tree"] != tree or len(commit) != 40
                or any(c not in "0123456789abcdef" for c in commit)
                or (index == 0 and commit != ORIGIN)
                or (index and snapshot["operation"] != ("source_apply" if step else "source_rollback"))
                or snapshot["target_revision_id"] != (chain[0]["revision_id"] if index == 2 else None)):
            raise ValueError("Unreviewed source")
        raw = git(state / "store/git/micro", "cat-file", "commit", "refs/myinfra/" + commit)
        header = raw.split(b"\n\n", 1)[0].decode().splitlines()
        if (sha1(f"commit {len(raw)}\0".encode() + raw).hexdigest() != commit
                or header[0] != "tree " + tree or [h for h in header if h.startswith("parent ")]
                != (["parent " + parent] if parent else [])):
            raise ValueError("Unexpected Git chain")
        resolved, = source.resolve_revision(snapshot["revision_id"])["repos"]
        export = Path(resolved["path"])
        _check_export(export, state)
        if (resolved["commit"] != commit or resolved["tree"] != tree or resolved["submodules"]
                or {p.relative_to(export).as_posix(): p.read_text()
                    for p in export.rglob("*") if p.is_file()} != files(step)):
            raise ValueError("Unexpected export")
        history.append(dict(commit=commit, tree=tree, parent=parent, revision_id=snapshot["revision_id"],
                            request_id=snapshot["request_id"], target=snapshot["target_revision_id"]))
        parent = commit
    return (path, config, commit, tree, step), history


def reviewed_host(root, scratch, observe):
    reviewed, history = review(root)
    service, _, _ = rehearsal(scratch, "valid", review=reviewed, observe=observe)
    return service, history


async def serve(root, scratch):
    from agent_framework.optimizer_tools.__main__ import make_server
    from mcp import stdio_server

    def record(**event):
        check_public(event)
        fd = os.open(root / "events", os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
        with os.fdopen(fd, "a") as stream:
            print(json.dumps(event), file=stream)

    def observe(name, expected, live, result, passed):
        record(job=name, mode=expected.get("mode"), request_id=expected["request_id"], pid=live["pid"],
               timing_id=expected["timing_id"], module_sha256=live["packages"]["micro"]["modules"]["micro"]["sha256"],
               revision_id=live["revision_id"], build_id=live["build_id"], proof_id=live["proof_id"],
               process_sha256=canonical_digest(live), binding_sha256=live["binding_sha256"],
               actual=result["output"], expected=[2, 3], matches=passed)

    service, history = reviewed_host(root, scratch, observe)
    record(approved=history[-1]["commit"])

    def dispatch(name, args, stop):
        nonlocal service
        result = service.call(name, args, stop)
        if name in ("source_apply", "source_rollback") and result["ok"]:
            # No mutation here. The existing grant must fail before a fresh, independent review.
            cap = service.call("task_status", {})["data"]["capabilities"]["env_build"]
            service.runtime.grant.revoke()
            if cap["state"] != "unreviewed":
                raise ValueError("Unexpected prior approval")
            service, chain = reviewed_host(root, scratch, observe)
            record(approved=chain[-1]["commit"], previous=cap["state"])
        return result

    async with stdio_server() as streams:
        server = make_server(SimpleNamespace(call=dispatch))
        await server.run(*streams, server.create_initialization_options())


# Pi and Tools run unchanged. Only the model reply uses a loopback script. No provider
# headers, user input or environment values go to the listener. No rollback is scripted.
CONTROLLER = CLIENT_COMMON + r"""
import {createServer, get} from "node:http";
import {once} from "node:events";
import {status as checkpoint} from "./src/index.js";
const actions = [
  ["skills_read",{skill_id:probe.card}],
  ["source_read",{repo_id:"micro",path:probe.path}],
  ["source_apply",{repo_id:"micro",patch:probe.patch,method:"other",
    hypothesis:"Exercise a pre-reviewed constant substitution on the offline fixture"}]
];
const calls=[], scripts=[], checks=[];
const server = createServer((req,res) => {
  const index=actions.findIndex((_,i)=>req.url==="/"+i);
  if(index<0) { res.writeHead(404); res.end(); return; }
  res.end(JSON.stringify(response(actions[index],index+1)));
});
server.listen(0,"127.0.0.1");
await once(server,"listening");
async function send(_route,_unused,body,signal,id) {
  const i=scripts.length, view=JSON.parse(body.input[0].content);
  if (i>=actions.length || view.phase!=="search" || view.profile.count!==7
      || view.profile.duration_ms!==0.05 || (i===0 && view.methods[0].skill_id!==probe.card)
      || (i===2 && JSON.parse(body.input.at(-1).output).content!==probe.content))
    throw Error("Unexpected search state");
  scripts.push([actions[i][0],id]);
  return new Promise((resolve,reject)=>{
    get({host:"127.0.0.1",port:server.address().port,path:"/"+i,signal,agent:false},async res=>{
      try {
        let text=""; for await(const chunk of res) text+=chunk;
        resolve(JSON.parse(text));
      } catch(e) {reject(e);}
    }).on("error",reject);
  });
}
const tools=new Tools(), call=tools.call.bind(tools);
tools.call=async(name,args,options)=>{
  const r=await call(name,args,options);
  calls.push([name,args.request_id??null,args.mode??null,r.error?.code??"ok"]);
  if (name==="check_run" && r.ok) {
    if (r.data.mode!==args.mode || (args.mode==="quick" && r.data.timing_id!==null))
      throw Error("Unexpected check binding");
    checks.push([args.request_id,r.data.evidence_id,r.data.summary.passed]);
  }
  if (probe.substitute && name==="request_status" && r.ok) {
    // Only this negative control substitutes the old snapshot in transit. Never alter the journal.
    r.data.receipt.data=probe.substitute;
  }
  if (probe.interrupt && r.ok && ["source_apply","source_rollback"].includes(name))
    throw Error("Lost reply after commit");
  return r;
};
try {
  const result=await optimize({task,target,tools,stateDir,send,mode:probe.mode,env:{[target.env]:marker}});
  const run=checkpoint(stateDir);
  if (JSON.stringify(result)!==JSON.stringify(run)
      || ["task_id","run_id","attempt_id","workload_id"].some(k=>run[k]!==task[k]))
    throw Error("Checkpoint mismatch");
  const {status,reason,phase,used,accepted,final_review,rounds,best,current,pending}=run;
  const round=rounds.at(-1)??{};
  const c=round.candidate, q=c?.quick;
  const candidate=q && {revision_id:c.revision_id,build_id:c.build_id,proof_id:c.proof_id,
    evidence_id:q.evidence_id,mode:q.mode,passed:q.passed,timing_id:q.timing_id,
    timed:c.bench!=null,compared:round.comparison!=null};
  const order=run.requests.map(({name,request_id,outcome})=>[name,request_id,outcome]);
  console.log(JSON.stringify({calls,scripts,checks,order,status,reason,phase,accepted,final_review,candidate,no_gain:run.no_gain,
    used:used.model_calls,pending:pending?.request_id,best:best?.revision_id,current:current?.revision_id,
    decision:round.decision,rejection:round.reason,rolled_back:round.rolled_back,reverified:round.reverified}));
} finally { server.close(); }
"""


def run_attempt(root, interrupt):
    _, config, trees = setup_attempt(root)
    if config != attempt_config(root, ORIGIN) or trees[:2] != [TREE, CANDIDATE_TREE]:
        raise ValueError("Different reviewed fixture")
    (root / "events").touch(mode=0o600, exist_ok=False)
    binding = launch(root)
    binding["args"][-2:] = ["tests.test_integration_agent_tools_rollback", "--serve"]
    task = {key: config[key] for key in ("task_id", "run_id", "attempt_id")}
    task.update(workload_id="local", mcp=binding, goal="Preserve the fixed CPU result",
                budget=dict(rounds=1, no_gain=1, model_calls=5, tool_calls=70, tokens=90000,
                            wall_ms=180000, timeout_ms=40000, output_tokens=1200))
    options = dict(card=CARD, path=NAME, patch=EDIT, content=files(0)[NAME], interrupt=interrupt)
    runs = []

    def invoke(mode, **extra):
        return run_node(root, CONTROLLER, task, dict(options, mode=mode, **extra))

    runs.append(invoke("run"))
    if interrupt:
        runs.append(invoke("resume"))
        _, chain = review(root)
        candidate = chain[1]
        old = dict(revision_id=candidate["revision_id"], repos=[
            dict(repo_id="micro", commit=candidate["commit"], tree=candidate["tree"])])
        runs.append(invoke("resume", substitute=old))
        runs.append(invoke("resume"))
    runs.append(invoke("resume"))
    _, history = review(root)
    events = [json.loads(line) for line in (root / "events").read_text().splitlines()]
    return runs, history, events


@unittest.skipUnless(ENABLED and HAS_CLIENT, "Requires edit-rollback, reviewed sources, Node and MCP")
class RollbackTests(unittest.TestCase):
    def exercise(self, interrupt):
        with TemporaryDirectory(prefix="infra-edit-") as tmp:
            root = Path(tmp).resolve()
            runs, history, events = run_attempt(root, interrupt)
            self.assertEqual(git(root / "seed", "status", "--porcelain"), b"")
            self.assertEqual([h["tree"] for h in history], [TREE, CANDIDATE_TREE, TREE])
            original, candidate, restored = history
            self.assertEqual(restored["target"], original["revision_id"])
            for key in ("commit", "revision_id"):
                self.assertEqual(len({h[key] for h in history}), 3)
            self.assertEqual([e["previous"] for e in events if "previous" in e], ["unreviewed"] * 2)
            self.assertEqual({e["approved"] for e in events if "approved" in e}, {h["commit"] for h in history})

            scripts = [name for r in runs for name, _ in r["scripts"]]
            self.assertEqual(scripts, ["skills_read", "source_read", "source_apply"])
            calls = [call for r in runs for call in r["calls"]]
            self.assertTrue(all(c[-1] == "ok" for c in calls))
            self.assertEqual([(n, rid) for n, rid, _, _ in calls if n in ("source_apply", "source_rollback")],
                             [("source_apply", candidate["request_id"]), ("source_rollback", restored["request_id"])])
            self.assertNotIn("compare_runs", [c[0] for c in calls])
            if interrupt:
                for run, entry in zip(runs[:2], history[1:], strict=True):
                    self.assertEqual((run["status"], run["reason"], run["pending"]),
                                     ("reconciliation_required", "unknown_write", entry["request_id"]))
                self.assertEqual((runs[2]["status"], runs[2]["reason"]), ("reconciliation_required", "reconcile"))
                self.assertEqual([c[0] for c in runs[2]["calls"]], ["task_status", "source_status", "request_status"])
                self.assertEqual([c[1] for c in calls if c[0] == "request_status"],
                                 [candidate["request_id"], restored["request_id"], restored["request_id"]])
            done, repeated = runs[-2:]
            self.assertEqual(repeated, dict(done, calls=[], scripts=[], checks=[]))
            order = done["order"]
            self.assertEqual([n for n, _, _ in order if n != "responses"], [c[0] for c in calls])
            self.assertEqual([rid for n, rid, _ in order if n == "responses"],
                             [rid for r in runs for _, rid in r["scripts"]])
            self.assertEqual(len({rid for _, rid, _ in order}), len(order))
            self.assertTrue(all(not r["accepted"] and r["final_review"] == "pending" for r in runs))
            self.assertEqual((done["status"], done["phase"], done["reason"], done["used"]),
                             ("stopped", "round", "rounds_limit" if CONFIRMED else "no_gain", 3))
            self.assertEqual(done["no_gain"], 0 if CONFIRMED else 1)
            self.assertEqual((done["decision"], done["rejection"]), ("revert", "incorrect"))
            self.assertTrue(done["rolled_back"] and done["reverified"])
            self.assertEqual((done["best"], done["current"]), (original["revision_id"], restored["revision_id"]))

            jobs = [e for e in events if "job" in e]
            self.assertEqual(len({j.pop("pid") for j in jobs}), 8)
            self.assertEqual(len({j["process_sha256"] for j in jobs}), 8)
            self.assertEqual([(j["job"], j["request_id"], j["mode"]) for j in jobs],
                             [tuple(c[:3]) for c in calls if c[0] in ("check_run", "bench_run", "profile_run")])
            self.assertEqual([check for r in runs for check in r["checks"]],
                             [[j["request_id"], j["process_sha256"], j["matches"]] for j in jobs if j["job"] == "check_run"])
            self.assertEqual([j["actual"] for j in jobs], [[2, 3]] * 4 + [[5, 3]] + [[2, 3]] * 3)
            self.assertEqual([j["matches"] for j in jobs], [True] * 4 + [False] + [True] * 3)
            self.assertEqual([j["mode"] or j["job"] for j in jobs],
                             ["quick", "bench_run", "normal", "profile_run", "quick", "quick", "bench_run", "normal"])
            for i in (2, 7):
                self.assertEqual(jobs[i]["timing_id"], jobs[i-1]["process_sha256"])
            for step, (entry, group) in enumerate(zip(history, (jobs[:4], jobs[4:5], jobs[5:]), strict=True)):
                for key in ("build_id", "proof_id"):
                    self.assertEqual(len({j[key] for j in group}), 1)
                    entry[key] = group[0][key]
                self.assertTrue(all(j["revision_id"] == entry["revision_id"] for j in group))
                self.assertEqual(group[0]["module_sha256"], sha256(files(step % 2)[NAME].encode()).hexdigest())
            for key in ("build_id", "proof_id"):
                self.assertEqual(len({h[key] for h in history}), 3)
            # Join the persisted failure to the actual child, service response and write request.
            wrong = jobs[4]
            self.assertIsNone(wrong["timing_id"])
            self.assertEqual([(op, result) for op, rid, result in order if rid == wrong["request_id"]],
                             [("check_run", "confirmed" if CONFIRMED else "invalid_receipt")])
            saved = dict(revision_id=candidate["revision_id"], build_id=candidate["build_id"],
                         proof_id=candidate["proof_id"], evidence_id=wrong["process_sha256"],
                         timed=False, compared=False)
            if CONFIRMED:
                saved.update(mode="quick", passed=False, timing_id=None)
                self.assertIs(done["candidate"]["passed"], False)
            self.assertEqual(done["candidate"], saved)
            for run in runs:
                del run["order"]
            self.report = dict(task_id="cold", run_id="run", attempt_id="first", workload_id="local",
                               history=history, jobs=jobs, runs=runs, interrupt=interrupt, requests=order,
                               stale=self.stale_checks(root, history, calls, jobs))

    def stale_checks(self, root, history, calls, jobs):
        # Read-only test of historical bindings after the optimizer is finished.
        service, _ = reviewed_host(root, root, None)
        initial, wrong, current = history
        before = service.call("source_status", {})["data"]
        errors = {}

        def reject(label, name, args, error):
            reply = service.call(name, args)
            self.assertEqual(reply["error"]["code"], error)
            errors[label] = error

        for i, old in enumerate((initial, wrong)):
            reject(f"stale-{i}", "env_verify", dict(request_id=f"stale-{i}",
                   revision_id=old["revision_id"], build_id=old["build_id"]), "stale_revision")
            reject(f"swapped-{i}", "env_verify", dict(request_id=f"swapped-{i}",
                   revision_id=current["revision_id"], build_id=old["build_id"]), "unverified_build")
        for tool in ("env_build", "env_verify"):
            ids = [c[1] for c in calls if c[0] == tool]
            self.assertEqual(len(set(ids)), 3)
            for i, rid in enumerate(ids[:2]):
                reject(f"{tool}-{i}", "request_status", dict(request_id=rid), "unavailable")
        profile = jobs[3]
        reject("profile", "profile_run", dict(request_id=profile["request_id"], workload_id="local",
               revision_id=initial["revision_id"], build_id=initial["build_id"]), "invalid_evidence")
        reject("profile-status", "request_status", dict(request_id=profile["request_id"]), "invalid_evidence")
        reject("old-trace", "kernel_util_analyze", dict(request_id="old", evidence_id=profile["process_sha256"]),
               "invalid_evidence")
        # A valid build ID cannot borrow the proof of a different process environment.
        with self.assertRaises(ValueError), service.backends["runtime"].process(
                current["revision_id"], current["build_id"], wrong["proof_id"],
                "inference:0", jobs[-1]["binding_sha256"], target="local"):
            self.fail("Borrowed candidate proof")
        errors["swapped-proof"] = "rejected"
        self.assertEqual(service.call("source_status", {})["data"], before)
        self.assertEqual(service.adapters.measurement.call.call_count, 0)
        return errors

    def test_controller_reverts_wrong_result(self):
        self.exercise(False)

    def test_lost_write_replies_reconcile_once(self):
        self.exercise(True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if not ENABLED or sys.argv[1:] != ["--serve"]:
            raise SystemExit(2)
        with TemporaryDirectory() as tmp:
            asyncio.run(serve(Path.home(), Path(tmp).resolve()))
    else:
        report = dict(profile=PROFILE, formal=False, synthetic_trace=True, model="loopback_script")
        for case in unittest.defaultTestLoader.loadTestsFromTestCase(RollbackTests):
            result = case.run()
            if result.skipped or not result.wasSuccessful():
                print(json.dumps({"ok": False, "error": {"code": "unavailable"}}))
                raise SystemExit(2)
            report[case.id().split(".")[-1]] = case.report
        print(json.dumps(report, sort_keys=True))
