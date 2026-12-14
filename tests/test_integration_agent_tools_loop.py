"""Continuous host boundary tests. No real provider configuration or site environment."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_framework.integration.agent_tools import loop
from agent_framework.integration.agent_tools._loop_host import ParentReader, export, redact


class LoopBoundaryTests(unittest.TestCase):
    def test_synced_profile_requires_isolated_resolution(self):
        self.assertIn(loop.SYNC_PROFILE, loop.ISOLATED_PROFILES)
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            api = root / "agents/api-optimizer"
            (api / "node_modules/@modelcontextprotocol/sdk").mkdir(parents=True)
            with patch.multiple(loop, ROOT=root, API=api), patch.object(loop.shutil, "which", return_value="node"):
                with patch.object(loop, "PROFILE", loop.PAUSE_PROFILE):
                    self.assertTrue(loop._node_ready())
                with patch.object(loop, "PROFILE", loop.SYNC_PROFILE):
                    self.assertFalse(loop._node_ready())

    def test_public_arguments_do_not_authorize(self):
        for argv in ([], ["run"], ["resume"], ["run", "--mock"], ["--api-config", "-"]):
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(loop.main(argv), 2)
            reply = json.loads(out.getvalue())
            self.assertIn("trusted controller and site deployment", reply["missing"])
            self.assertFalse(reply["ok"])

    def test_ownership_is_exclusive_and_route_is_continuous(self):
        with TemporaryDirectory() as directory:
            work = Path(directory).resolve()
            with loop.ownership(work), self.assertRaises(BlockingIOError):
                with loop.ownership(work):
                    self.fail()
            for mode in ("run", "resume"):
                self.assertEqual(loop.cli(mode, work, work / "route")[1:4],
                                 ["cli.js", mode, "--continuous"])
            with self.assertRaises(ValueError):
                loop.cli("steer", work, work / "route")

    def test_absent_claim_reader_never_falls_back(self):
        reader = ParentReader(None, "fixture", "marker.py")
        args = dict(path="marker.py", repo_id="fixture", revision_id="same")
        for body in (args, dict(args, continue_id="other")):
            self.assertFalse(reader.call("source_read", body)["ok"])

    def test_before_unsettled_is_published(self):
        # Partial journal only, never passed to the real controller or dispatcher.
        grant = dict(request_id="grant", name="tree_claim_analysis", outcome="confirmed")
        last = dict(request_id="grant", model_request_id="mid", call_index=1)
        link = dict(kind="planning", planning_id="p", request_id="mid",
                    reservation_id="grant", call_index=1)
        job = dict(kind="planning", planning_id="p", claim_id="grant", reservations=[last])
        model = dict(link, name="responses")
        state = dict(status="running", reason=None, requests=[grant, model],
                     tree=dict(contexts=[dict(link, claim_request_id="grant")], unsettled=[]),
                     privateState=dict(tree=dict(jobs=[job])))
        for outcome in ("provider_rejected", "sent", "unknown_model", "missing"):
            model["outcome"] = outcome
            with self.assertRaises(ValueError):
                loop._check_jobs(state)
        model["outcome"] = "rate_limited"
        job["intent"] = {"outcome": "temporary"}
        loop._check_jobs(state)
        model["outcome"] = "received"
        del job["intent"]
        loop._check_jobs(state)
        job["failure"] = "provider_rejected"
        with self.assertRaises(ValueError):
            loop._check_jobs(state)
        del job["failure"]
        last["model_request_id"] = "different"
        with self.assertRaises(ValueError):
            loop._check_jobs(state)

    def test_monitor_file_keeps_cursor_and_withholds_text(self):
        data = dict(nodes=[dict(hypothesis="internal", analysis=dict(
            findings="internal", next_steps="internal", decision="stop", evidence_ids=["internal"]))],
                    snapshot_cursor=11, cursor=9, has_more=True)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            export(work, redact(data))
            path = work / "tree.json"
            self.assertFalse(path.stat().st_mode & 0o077)
            self.assertNotIn("internal", path.read_text())
            public = json.loads(path.read_text())
            self.assertEqual(public["snapshot_cursor"], 11)
            self.assertEqual(public["nodes"][0]["analysis"]["decision"], "stop")
            self.assertEqual(data["nodes"][0]["hypothesis"], "internal")


# Separate offline composition root. Nothing in agent_tools imports this module.
import asyncio
from copy import deepcopy
from difflib import unified_diff
from hashlib import sha256
import os
import shutil
import subprocess
import sys
from threading import Event
import time
from uuid import uuid4

from agent_framework.integration.agent_tools import _files, _LOOP
from agent_framework.integration.agent_tools._loop_controller import invoke, transport
from agent_framework.integration.agent_tools._loop_host import Session
from agent_framework.integration.agent_tools._tree_cpu import (
    GROUPS, IDENTITY, NAME, Slots, _BUILDER, build, checked, digest, observe,
    require, review, seed,
)
from agent_framework.integration.agent_tools.tree import identity

SYMBOLS = ("base", "A", "B", "C", "D")
SIZES = (500_000, 18_000_000, 68_000_000, 500_000, 500_000)
_SYNTHETIC = """import time

def stamp():
    first = time.monotonic_ns()
    return dict(before_ns=first, unix_ns=time.time_ns(), after_ns=time.monotonic_ns())

def exercise():
    start = stamp()
    cpu = time.process_time_ns()
    total = @OFFSET@
    for step in range(@COUNT@):
        total += step % 10
    return [total, start, stamp(), time.process_time_ns() - cpu]
# marker @LABEL@
"""


def contents(symbol):
    count = SIZES[SYMBOLS.index(symbol)]
    return {
        NAME: _SYNTHETIC.replace("@LABEL@", symbol).replace("@COUNT@", str(count))
                        .replace("@OFFSET@", str(int(symbol == "A"))),
        "builder.py": _BUILDER,
        "pyproject.toml": '[build-system]\nrequires=[]\nbuild-backend="builder"\nbackend-path=["."]\n',
    }


class CPU(Slots):
    """A synthetic marker changes a known checksum. No business inputs or commands."""

    def __init__(self, work, task, *, bad_root=False):
        from agent_framework.optimization_tree import ROOT_NODE_ID
        from agent_framework.source_revisions import create_backend

        super().__init__(work, GROUPS)
        self.identity = dict(task_id=task["task_id"], tree_id=task["tree"]["tree_id"])
        self.bad_root = bad_root
        self.evidence = {}
        self.sources = {}
        self.lookups = []
        repo = work / "fixture"
        origin, self.trees = seed(repo, SYMBOLS, contents)
        self.repos = {"tiles": dict(path=str(repo), commit=origin)}
        (work / "nodes").mkdir()
        state = work / "nodes" / ROOT_NODE_ID
        state.mkdir()
        ids = dict(**self.identity, node_id=ROOT_NODE_ID, run_id=task["run_id"],
                   attempt_id=task["attempt_id"])
        self.base = create_backend(dict(**ids, state_dir=str(state), repos=self.repos))
        self.initial = checked(self.base, "source_status")
        require(self.initial["repos"][0]["commit"] == origin, "root commit")
        self.root_binding = dict(**ids, revision_id=self.initial["revision_id"])

    def attach(self, tree):
        require(tree.task_id == self.identity["task_id"] and tree.tree_id == self.identity["tree_id"],
                "wrong tree")
        self.tree = tree

    def source_at(self, node):
        source, reviewed, _, _ = self.sources[node]
        return source, deepcopy(reviewed)

    def lookup(self, *, attempt_id, evidence_id):
        record = self.evidence[evidence_id]
        require(record["binding"]["attempt_id"] == attempt_id, "wrong attempt")
        self.lookups.append(evidence_id)
        return deepcopy(record["receipt"])

    def lookup_attempt(self, *, attempt_id):
        if not self.visible:
            return {"state": "unresolved"}
        key, = [k for k, v in self.evidence.items() if v["binding"]["attempt_id"] == attempt_id]
        return dict(state="sealed", evidence_id=key, result=deepcopy(self.evidence[key]["receipt"]))

    def execute(self, job, cancelled):
        from agent_framework.source_revisions import derive_backend

        def check():
            require(not cancelled() and time.time() < job["expires_at"], "expired")

        node = job["node_id"]
        check()
        require(self.held[node] == digest(job) and self.tree.node_origin(node) == job["origin"],
                "wrong lease")
        state = self.root / "nodes" / node
        require(state.parent == self.root / "nodes" and node not in ("", ".", ".."), "bad id")
        ids = {k: job[k] for k in IDENTITY}
        ctx = dict(**ids, state_dir=str(state))
        baseline = None
        if node == self.root_binding["node_id"]:
            source, snapshot, symbol = self.base, self.initial, SYMBOLS[0]
        else:
            parent, _, locked, old = self.sources[job["parent_node_id"]]
            require(locked["revision_id"] == job["parent_revision_id"], "stale")
            change = job["proposal"]["change"]
            symbol = change["value"]
            require(symbol in SYMBOLS[1:] and old != symbol and change == dict(
                kind="config", key="symbol", value=symbol), "marker")
            state.mkdir()
            source = derive_backend(ctx, parent=parent, parent_node_id=job["parent_node_id"],
                                    parent_revision_id=job["parent_revision_id"], parent_snapshot=locked)
            baseline = checked(source, "source_status")
            require(baseline["repos"] == locked["repos"]
                    and source.baseline_revision_id == baseline["revision_id"], "wrong parent")
            patch = "".join(unified_diff(contents(old)[NAME].splitlines(True),
                                         contents(symbol)[NAME].splitlines(True),
                                         "a/" + NAME, "b/" + NAME))
            check()
            snapshot = checked(source, "source_apply", request_id="marker", repo_id="tiles",
                               expected_revision_id=baseline["revision_id"], patch=patch)
            require(snapshot["parent_revision_id"] == baseline["revision_id"], "wrong edit")
        reviewed = review(state, source, snapshot, symbol, self.trees[symbol],
                          baseline["repos"][0]["commit"] if baseline else None, contents=contents)
        reviewed["symbol"] = reviewed.pop("tile")
        runtime, proof, package = build(ctx, source, reviewed, check)
        count = SIZES[SYMBOLS.index(symbol)]
        binding = dict(**ids, snapshot=reviewed, package=package, baseline=baseline,
                       parent_node_id=job["parent_node_id"], parent_revision_id=job["parent_revision_id"],
                       resources=job["resources"], units=count, origin_sha256=digest(job["origin"]))
        expected = 45 * (count // 10)
        if not baseline and self.bad_root:
            expected += 1
        live = observe(runtime, proof, binding, lambda e, **kw: self.record(node, e, **kw),
                       cancelled, expected=expected)
        check()
        correct = live["actual"] == expected
        elapsed = live["end_ns"] - live["begin_ns"]
        record = dict(binding=binding, process=live)
        key = job.get("evidence_id", digest(record))
        receipt = dict(status="succeeded" if correct else "failed",
                       revision_id=snapshot["revision_id"] if correct else None,
                       score=count * 1e9 / elapsed if correct else None, evidence_ids=[key],
                       summary="CPU marker checksum " + ("matched" if correct else "mismatch"),
                       gpu_seconds=0)
        if baseline:
            receipt["projection"] = dict(change_summary="Synthetic marker " + symbol)
        if correct:
            self.sources[node] = (source, reviewed, snapshot, symbol)
        else:
            receipt.setdefault("projection", {})["failure_reason"] = "Synthetic checksum mismatch"
        self.evidence[key] = dict(**record, receipt=deepcopy(receipt), sha256=digest(record))
        self.record(node, "verified", evidence_id=key, correct=correct)
        return receipt


def fixture(work, read, *, bad_root=False, calls=16):
    from agent_framework.optimization_tree import Budget

    token = uuid4().hex
    task = dict(**identity(token), workload_id="marker", goal="Validate synthetic markers",
                tree=dict(continuous=True, tree_id="tree-" + token, analysis_concurrency=2,
                          acceptance=["Verify the synthetic checksum"],
                          configs={"symbol": list(SYMBOLS[1:])}),
                budget=dict(rounds=8, no_gain=8, model_calls=16, tool_calls=256,
                            timeout_ms=30000, tokens=300000, output_tokens=2000, wall_ms=120000),
                mcp=transport(work))
    if read:
        task["tree"]["repos"] = ["tiles"]
    limits = dict(rules="Synthetic CPU markers only", policy_version="marker1", run_seconds=60,
                  analysis_seconds=30, resources=GROUPS, budget=Budget(
                      nodes=4, depth=3, parallel=2, analyses=2,
                      wall_seconds=120, gpu_seconds=500, model_calls=calls))
    executor = CPU(work, task, bad_root=bad_root)
    permitted = Event()
    permitted.set()
    host = Session(work, "api-" + token, task, executor, limits, permission=permitted.is_set,
                   source=("tiles", NAME) if read else None)
    return host, permitted


def check_packages():
    require(not loop.dependencies(), "missing dependencies")
    scripts = tuple("agents/api-optimizer/test/" + f + ".js"
                    for f in ("fixture", "loop-script", "loop-loopback"))
    expected = {
        loop.PAUSE_PROFILE: "de66365db4d7d610106486546b032ac7b7d4131ebf0c02d39bb62f1aed0df245",
        loop.DIAGNOSTIC_PROFILE: "aea4db412bc2b696cee3fe686933329f02ee46dc58c5e25051448b0647e058a1",
        loop.PARALLEL_PROFILE: "960751663c9b3d7c3fd39647fe32305e17b2df55362b4d62aa44d11c1c58cd58",
        loop.SYNC_PROFILE: "072e45e736b8a972c4ffa6643608ce6c4566d87799d6e2cac94a0a9db2db6e86",
    }[loop.PROFILE]
    require(_files((*_LOOP["api_agent"][1], *scripts), expected) == "match", "wrong offline scripts")


def trial(read=False, drop=None):
    """One owner and one runtime. Only an explicit receipt-loss case reconnects."""
    from agent_framework.optimization_tree import Tree

    check_packages()
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        host, _ = fixture(work, read)
        cpu = host.executor
        wire, pending, sessions = [], {}, []

        def observe_line(direction, message):
            key = message.get("id")
            if direction == "in" and message.get("method") in ("tools/list", "tools/call"):
                params = message.get("params", {})
                row = dict(name=params.get("name", message["method"]), received=cpu.sample(),
                           arguments=params.get("arguments", {}), rpc_id=key, session=len(sessions))
                pending[key] = row
                wire.append(row)
            elif direction == "out" and key in pending:
                row = pending.pop(key)
                result = message["result"]
                if row["name"] == "tools/list":
                    reply = [t["name"] for t in result["tools"]]
                else:
                    reply = result["structuredContent"]
                    require(json.loads(result["content"][0]["text"]) == reply, "wire")
                row.update(reply=reply, returned=cpu.sample())

        async def launch(owner, mode, stopping):
            async def send(which, lost=None):
                body = dict(task=owner.task, stateDir=str(work / "controller"), mode=which)
                if read:
                    body["read"] = dict(repo_id="tiles", path=NAME)
                if lost:
                    body["drop"] = lost
                run = await invoke(owner, [shutil.which("node"), "test/loop-loopback.js"],
                                   payload=json.dumps(body).encode(), observe=observe_line,
                                   stopping=stopping)
                sessions.append(run)
                return run["report"]

            report = await send(mode, drop)
            if drop:
                require(report["status"] == "reconciliation_required", "reply not lost")
                report = await send("resume")
            before = (len(wire), len(cpu.evidence))
            final = await send("resume")
            require(final == report and not sessions[-1]["model"]
                    and before == (len(wire), len(cpu.evidence)), "duplicate work")

        status = asyncio.run(loop.drive(host, "run", Event(), launch))
        require(not pending and not cpu.held and not cpu.children and not host.runtime.errors,
                "unreleased")
        reopened = Tree(host.db, **host.params)
        origins = {n["node_id"]: reopened.node_origin(n["node_id"]) for n in status["nodes"]}
        return dict(status=status, frames=list(host.frames.values()), sessions=sessions, wire=wire,
                    timeline=cpu.timeline, evidence=cpu.evidence, lookups=cpu.lookups, origins=origins,
                    reads=host.source.reads if read else [], actor=host.actor, drop=drop)


def audit_loop(raw):
    """Audit the real offline wire in memory. Publish hashes, never request or source bodies."""
    def js(value):
        return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":"),
                                 allow_nan=False).encode()).hexdigest()

    def one(rows, **keys):
        item, = (v for v in rows if all(v.get(k) == val for k, val in keys.items()))
        return item

    tree = raw["status"]
    runs = raw["sessions"]
    report = runs[-1]["report"]
    requests = [m for r in runs for m in r["model"]]
    identity = {k: tree[k] for k in ("version", "task_id", "tree_id")}
    require(report["task_id"] == tree["task_id"] and report["tree"]["tree_id"] == tree["tree_id"]
            and not report["tree"]["unsettled"], "report scope")
    operations, links, events = {}, [], tree["events"]
    replayed = 0
    for call in raw["wire"]:
        name, args, reply = call["name"], call["arguments"], call["reply"]
        if name == "tools/list":
            require(len(set(reply)) == 26 and "tree_control" in reply, "discovery")
            continue
        require(reply["ok"] is True and name != "tree_control", "operation unavailable")
        data = reply["data"]
        if name == "task_status":
            caps = data["capabilities"]
            require(not caps["tree_control"]["available"] and all(
                caps[key]["available"] for key in ("tree_status", "tree_claim_analysis",
                                                   "tree_propose", "tree_submit_analysis")), "authority")
        elif name == "source_read":
            require(all(data[k] == args[k] for k in ("repo_id", "revision_id", "continue_id"))
                    and data["content"] == contents("base")[NAME] and args["path"] == NAME,
                    "wrong file")
        else:
            require(all(data[k] == v for k, v in identity.items()), "MCP identity")
            if name == "tree_status":
                continue
            key = args["request_id"]
            if key in operations:
                prior = operations[key]
                require((name, args, reply) == (prior["name"], prior["arguments"], prior["reply"]),
                        "different replay")
                replayed += 1
            else:
                operations[key] = call
    require(len([e for e in events if e["kind"] == "planning_pending"]) == 3 and
            [f["loop"]["round"] for f in raw["frames"]
             if f["loop"]["phase"] == "planning_pending" and f["loop"]["reason"] == "drained"]
            == [2, 3], "refill")
    origins = raw["origins"]
    for row in report["rounds"]:
        first = operations[row["claim_request_id"]]
        last = operations[row["request_id"]]
        result = last["arguments"]
        claim = first["reply"]["data"]["claim"]
        context = claim["context"]
        planning = claim["kind"] == "planning"
        identifier = "planning_id" if planning else "analysis_id"
        field = "context_digest" if planning else "result_digest"
        parts = ([identity, claim[identifier], claim["round"], context] if planning else
                 [identity, claim["node_id"], context["node"]["attempt_id"], context["result"]])
        require(digest(parts) == claim[field] == result[field] == row[field]
                and claim[identifier] == row[identifier] == result[identifier]
                and result.get("call_index", 1) == len(row["reservations"])
                and row["items"] == last["reply"]["data"]["items"], "wrong submission")
        if planning:
            require(any(p["node_id"] == result["parent_node_id"]
                        and p["revision_id"] == result["parent_revision_id"]
                        for p in context["parents"]), "unapproved parent")
        else:
            require(row["evidence_ids"] == context["result"]["evidence_ids"]
                    and row["node_id"] == context["node"]["node_id"]
                    and result["analysis"]["decision"] == "stop", "wrong analysis")
        for item in row["items"]:
            origin = origins[item["node_id"]]
            require(origin == dict(actor_id=raw["actor"], kind=row["kind"], continue_id=row[identifier],
                                   claim_request_id=row["claim_request_id"], submit_request_id=row["request_id"],
                                   call_index=len(row["reservations"]), continuation_request_ids=[
                                       r["request_id"] for r in row["reservations"][1:]]), "wrong origin")
        for index, grant in enumerate(row["reservations"], 1):
            link = loop.receipt_link(report, row, grant)
            reservation = operations[grant["request_id"]]
            request = one(requests, request_id=grant["model_request_id"])
            frame = one(report["tree"]["contexts"], request_id=request["request_id"])
            receipt = one(report["requests"], request_id=request["request_id"])
            if planning and index == 1 and len(context["parents"]) > 1:
                choice = context["parents"][request["output"][0]["parent_index"]]
                require(not request["input"]["base"] and "parent_node_id" not in frame
                        and choice["node_id"] == row["parent_node_id"]
                        and choice["revision_id"] == row["parent_revision_id"], "first parent choice")
            else:
                require(frame["parent_node_id"] == row["parent_node_id"]
                        and frame["parent_revision_id"] == row["parent_revision_id"], "parent changed")
            require(index == grant["call_index"] and frame[field] == row[field]
                    and request["input_digest"] == frame["input_digest"]
                    and request["request_digest"] == frame["request_digest"]
                    and request["response_digest"] == receipt["response_digest"]
                    and request["projection_digest"] == js([request["input"], request["output"]])
                    and not frame["omitted"] and receipt["outcome"] == "received", "request")
            if index > 1:
                continuation = reservation["reply"]["data"]["continuation"]
                require(continuation == dict(continue_id=row[identifier], call_index=index,
                                             granted=True, expires_at=claim["expires_at"]), "reservation")
                prior = one(requests, request_id=row["reservations"][index-2]["model_request_id"])
                pair, = request["input"]["pairs"]
                require(pair["call_id"] == prior["output"][0]["call_id"]
                        and prior["output"][0]["name"] == "source_read"
                        and frame["pairs"] == [pair["ref"]]
                        and pair["ref"] == js(dict(content=contents("base")[NAME]))
                        and any(r["continue_id"] == row[identifier]
                                and r["revision_id"] == row["parent_revision_id"]
                                and r["parent_node_id"] == row["parent_node_id"]
                                for r in raw["reads"]), "unbound read")
            begin, end = request["received"], request["returned"]
            require(reservation["returned"]["unix_ns"] < (begin["unix_ms"] + 1) * 1_000_000
                    and begin["unix_ms"] <= end["unix_ms"] < claim["expires_at"] * 1000
                    and int(begin["monotonic_ns"]) <= int(end["monotonic_ns"])
                    and end["unix_ms"] * 1_000_000 <= last["received"]["unix_ns"], "lease time")
            links.append(dict(link_sha256=link, kind=row["kind"], call_index=index,
                              context_sha256=row[field], request_sha256=request["request_digest"],
                              response_sha256=request["response_digest"], received=begin, returned=end))
    require(len(links) == len(requests) == len({l["link_sha256"] for l in links})
            and sum(e["kind"] == "continued" for e in events) == len(links) - 7, "extra request")
    processes = {}
    for key, entry in raw["evidence"].items():
        binding, live = entry["binding"], entry["process"]
        node = binding["node_id"]
        public = one(tree["nodes"], node_id=node)
        require(entry["sha256"] == digest(dict(binding=binding, process=live))
                and key in entry["receipt"]["evidence_ids"] and live["binding_sha256"] == digest(binding)
                and binding["origin_sha256"] == digest(origins[node])
                and live["loaded_sha256"] == binding["snapshot"]["module_sha256"]
                and live["returncode"] == 0 and live["cpu_ns"] > 0
                and (live["actual"] == live["expected"]) == (public["execution_state"] == "succeeded")
                and all(public[k] == binding[k] for k in ("node_id", "run_id", "attempt_id",
                                                          "parent_node_id", "parent_revision_id")),
                "CPU evidence")
        if binding["baseline"]:
            parent = one(tree["nodes"], node_id=binding["parent_node_id"])
            require(parent["revision_id"] == binding["parent_revision_id"]
                    and binding["baseline"]["repos"][0]["commit"] == binding["snapshot"]["git_parent"],
                    "Git lineage")
        times = {event: one(events, node_id=node, kind=event)["at"]
                 for event in ("queued", "started", "sealed")}
        require(times["queued"] <= times["started"] <= live["start"]["unix_ns"] / 1e9
                < live["finish"]["unix_ns"] / 1e9 <= times["sealed"], "event order")
        processes[binding["snapshot"]["symbol"]] = (node, live)
    a, b = processes["A"][0], processes["B"][0]
    process = processes["B"][1]
    row = one(report["rounds"], node_id=a)
    model = one(requests, request_id=row["reservations"][0]["model_request_id"])
    release = one(raw["timeline"], node_id=a, event="released")
    returned = operations[row["request_id"]]["returned"]
    sealed = one(events, node_id=a, kind="sealed")
    require(release["active"].get(b) == returned["active"].get(b) == process["instance"]
            and process["start"]["unix_ns"] < release["unix_ns"] <= sealed["at"] * 1e9
            <= (model["received"]["unix_ms"] + 1) * 1e6
            and max((model["returned"]["unix_ms"] + 1) * 1e6, returned["unix_ns"])
            < process["finish"]["unix_ns"], "absent overlap")
    return dict(links=links, replays=replayed, overlap=True,
                clock_resolution_ms=1, refill_rounds=[2, 3])


def summary(raw):
    """Public CPU output. Keep payloads, actor and claim/request IDs private."""
    status = raw["status"]
    runs = raw["sessions"]
    report = runs[-1]["report"]
    model = [m for run in runs for m in run["model"]]
    require(report["reason"] == "tree_node_limit" and status["loop"]["round"] == 3
            and status["loop"]["reason"] == "node_limit" and not report["accepted"]
            and len(model) == report["used"]["model_calls"] == 16 - status["budget"]["model_calls"]
            and len({m["request_id"] for m in model}) == len(model), "controller accounting")
    require(len(raw["evidence"]) == len(raw["lookups"]) == 5
            and set(raw["evidence"]) == set(raw["lookups"])
            and len({e["process"]["instance"] for e in raw["evidence"].values()}) == 5, "lookup")
    require([len(r["items"]) for r in report["rounds"] if r["kind"] == "planning"] == [2, 1, 1]
            and sum(r.get("decision") == "stop" for r in report["rounds"]) == 4, "rounds")
    return dict(ok=True, formal="blocked", scope="synthetic-cpu", status=redact(status),
                frames=raw["frames"], timeline=raw["timeline"], evidence=raw["evidence"],
                audit=audit_loop(raw), counts=report["used"], drop=raw["drop"], sends=[len(run["model"]) for run in runs],
                wire_messages=len(raw["wire"]), source_reads=len(raw["reads"]))



def deployment_check():
    """Exercise the real setup with a non-running, test-only site boundary."""
    from agent_framework.optimization_tree import Budget, ROOT_NODE_ID

    class BeforeLaunch:
        def authorized(self, binding):
            return self.allowed and binding == expected

        def attach(self, tree):
            self.attached += 1
            if self.attached == 1:
                raise ConnectionError("deliberate pre-start interruption")

        def forbidden(self, *args, **kwargs):
            raise AssertionError("no dispatch, source read, provider or device")

        execute = lease = lookup = lookup_attempt = source_at = forbidden

    with TemporaryDirectory() as tmp:
        base = Path(tmp).resolve()
        work = base / "owner"
        work.mkdir(mode=0o700)
        route = base / "inert"
        route.touch(mode=0o600)
        site = BeforeLaunch()
        site.attached = 0
        site.allowed = False
        site.identity = dict(task_id="isolated", tree_id="fixture")
        site.root_binding = dict(**site.identity, node_id=ROOT_NODE_ID, run_id="run",
                                 attempt_id="first", revision_id="private-fixture")
        site.repos = {"trl": dict(path=str(base / "isolated-repo"), commit="a" * 40)}
        task = dict(task_id="isolated", run_id="run", attempt_id="first", goal="合成",
                    workload_id="fixture", budget=dict(model_calls=3),
                    tree=dict(continuous=True, tree_id="fixture", repos=["trl"], acceptance=["local"]))
        raw = json.dumps(task, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        expected = dict(**site.identity, actor_id="private", task_sha256=sha256(raw).hexdigest(),
                        root_revision_id=site.root_binding["revision_id"])
        limits = dict(rules="test", policy_version="test", resources=(("gpu0", "gpu1"),),
                      run_seconds=30, analysis_seconds=15, budget=Budget(
                          nodes=2, depth=2, parallel=1, analyses=1, wall_seconds=90,
                          gpu_seconds=120, model_calls=3))
        deployment = loop.Deployment(work=work, task=task, executor=site, actor="private",
                                     api_config=route, source=("trl", "trl/trainer/grpo_trainer.py"),
                                     limits=limits, authorize=lambda mode, b: mode == "run" and b == expected)
        with loop.ownership(work):
            try:
                loop._deployment_session(deployment, "run")
                raise AssertionError("station grant was required")
            except ValueError:
                require(not any(work.iterdir()), "early side effects")
            site.allowed = True
            try:
                loop._deployment_session(deployment, "run")
                raise AssertionError("attach should fail")
            except ConnectionError:
                pass
            before = (work / "tree.db").stat().st_ino
            host = loop._deployment_session(deployment, "run")
            try:
                status = host.capture()
                root, = status["nodes"]
                require(before == (work / "tree.db").stat().st_ino and site.attached == 2
                        and not host.started and host.params["configs"] is None
                        and "configs" not in host.task["tree"] and digest(task) == expected["task_sha256"]
                        and root["execution_state"] == "queued" and root["score"] is None
                        and root["revision_id"] == site.root_binding["revision_id"], "changed task")
                loop._exclusive_file(work / "started.json", expected, "run")
                try:
                    loop._deployment_session(deployment, "run")
                    raise AssertionError("duplicate initialization")
                except ValueError:
                    require(site.attached == 2, "re-attached a used deployment")
            finally:
                host.close()
    return dict(root="queued", attachments=2, api=0, execution=0)


def isolated_recovery():
    """Lose an actual CPU response, never manufacture a site receipt or a model claim."""
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        host, _ = fixture(work, False)
        cpu = host.executor
        first = cpu.execute

        def lost(job, cancelled):
            first(job, cancelled)
            raise ConnectionError("offline lost receipt")

        cpu.execute = lost
        cpu.visible = False

        async def never(*args):
            raise AssertionError("unconfirmed root must not launch controller")

        try:
            asyncio.run(loop.drive(host, "run", Event(), never))
            raise AssertionError("unknown attempt")
        except ValueError:
            pass
        require(host.capture()["state"] == "running", "disconnect stopped tree")
        host.control.call("tree_control", {"action": "stop", "request_id": uuid4().hex})
        pending = host.capture()
        require(pending["state"] == "stopped" and pending["loop"]["unresolved_runs"] == 1
                and len(cpu.evidence) == 1 and not cpu.lookups, "must isolate")
        cpu.visible = True
        limits = {k: host.params[k] for k in ("rules", "policy_version", "budget", "resources",
                                             "analysis_seconds", "run_seconds")}
        reopened = Session(work, host.actor, host.task, cpu, limits, permission=lambda: True)
        try:
            reopened.reconcile_runs()
            reopened.reconcile_runs()
            final = reopened.capture()
            require(final["state"] == "stopped" and not reopened.tree.unresolved()
                    and len(cpu.evidence) == len(cpu.lookups) == 1
                    and not cpu.held and not cpu.children, "duplicate or resumed")
            return dict(pending=redact(pending), settled=redact(final),
                        executions=len(cpu.evidence), lookups=len(cpu.lookups))
        finally:
            reopened.close()


def failure_check():
    with TemporaryDirectory() as tmp:
        host, _ = fixture(Path(tmp).resolve(), False, bad_root=True)

        async def never(*args):
            raise AssertionError("unverified root")

        status = asyncio.run(loop.drive(host, "run", Event(), never))
        require(status["loop"]["reason"] == "baseline_failed" and len(status["nodes"]) == 1,
                "unexpected plan")
        return redact(status)



# A single marker-only response fixture for the production task *shape*. The
# upstream four-symbol loopback requires configs and cannot cover this case.
_OFFLINE = r"""
import {readFileSync} from "node:fs";
import {randomUUID} from "node:crypto";
import {optimize} from "./src/index.js";
import {route} from "./src/responses.js";
import {Tools} from "./src/mcp.js";
import {response} from "./test/fixture.js";
const {mode, task, stateDir, drop, reject, cli} = JSON.parse(readFileSync(0, "utf8"));
const target = route("synthetic", 'model_provider="local"\n[model_providers.local]\nwire_api="responses"\nbase_url="https://offline.invalid"');
const sent = [];
class Channel extends Tools {
  async call(name, args, options) {
    const value = await super.call(name, args, options);
    if (drop && value.ok && name === "tree_claim_analysis" && args.continue_id) {
      throw Error("offline loss");
    }
    return value;
  }
}
function marker(body, request) {
    sent.push(request);
    const context = JSON.parse(body.input[0].content);
    const path = "trl/trainer/grpo_trainer.py";
    if (context.kind === "analysis" && reject) {
      return null;
    }
    if (context.kind === "analysis") return response(["tree_submit_analysis", {
      analysis:{findings:"Synthetic marker", decision:"stop", next_steps:"End marker",
        evidence_ids:context.evidence_ids}, proposals:[]}], request.slice(0, 12));
    if (body.input.length === 1) return response(["source_read", {repo_id:"trl",path}], request.slice(0,12));
    const text = JSON.parse(body.input.at(-1).output).content;
    if (text !== "# synthetic zero\n") throw Error("fixture only");
    const patch = "diff --git a/"+path+" b/"+path+"\n--- a/"+path+"\n+++ b/"+path+
      "\n@@ -1 +1 @@\n-"+text+"+# synthetic one\n";
    const proposals = [{hypothesis:"Marker", expected:"One", validation:"Read marker",
      risk:"Synthetic", priority:2, change:{kind:"patch",repo_id:"trl",patch}}];
    if (reject) proposals.push({...proposals[0], priority:1,
      change:{...proposals[0].change,patch:patch.replace("one","two")}});
    return response(["tree_propose", {proposals}], request.slice(0,12));
}
let result;
if (reject) {
  // Exercise the real CLI and its built-in post. There is no network fallback.
  globalThis.fetch = async (url, options) => {
    if (url !== target.endpoint) throw Error("offline only");
    const data = marker(JSON.parse(options.body), options.headers["X-Client-Request-Id"]);
    return data ? Response.json(data) : new Response(null, {status:403});
  };
  process.env[target.env] = randomUUID();
  // node -e parseArgs consumes argv from index one, without a script filename.
  process.argv = [process.execPath, ...cli.slice(1)];
  const log = console.log;
  console.log = line => { result = JSON.parse(line); };
  await import("./cli.js");
  console.log = log;
} else {
  result = await optimize({mode, task, stateDir, tools: new Channel(), target,
    env: {[target.env]: randomUUID()}, send: async (_t, _k, body, _signal, id) => marker(body, id)});
}
console.log(JSON.stringify({result, sent, exit: process.exitCode ?? 0}));
"""


def reconnect(reject=False):
    """One in-memory test site, real root/child Git and persistent controller/core/service."""
    from unittest.mock import patch
    from agent_framework.optimization_tree import Budget, ROOT_NODE_ID
    from agent_framework.source_revisions import create_backend, derive_backend
    from agent_framework.integration.agent_tools._tree_cpu import git

    name = "trl/trainer/grpo_trainer.py"
    initial = "# synthetic zero\n"
    changed = "# synthetic one\n"
    audit, sent, reservations, modes, exits = [], [], [], [], []
    diagnostic = loop.PROFILE in loop.ISOLATED_PROFILES
    token = uuid4().hex
    task = dict(**identity(token), goal="Check marker", workload_id="synthetic",
                tree=dict(continuous=True, tree_id="tree-" + token,
                          repos=["trl"], acceptance=["Read marker"]),
                budget=dict(rounds=3, no_gain=3, model_calls=6, tool_calls=128,
                            timeout_ms=20000, tokens=300000, output_tokens=2000, wall_ms=120000))

    class Station(Slots):
        def __init__(self, base):
            super().__init__(base, (("gpu0", "gpu1"),))  # only empty files in this test directory
            self.identity = dict(task_id=task["task_id"], tree_id=task["tree"]["tree_id"])
            self.executions = []
            self.rows = {}
            repo = base / "marker"
            (repo / name).parent.mkdir(parents=True)
            git(repo, "init", "--template=", ".")
            (repo / name).write_text(initial)
            git(repo, "add", ".")
            git(repo, "commit", "-m", "synthetic")
            self.repos = dict(trl=dict(path=str(repo), commit=git(repo, "rev-parse", "HEAD").decode().strip()))
            ids = dict(**self.identity, node_id=ROOT_NODE_ID, run_id=task["run_id"],
                       attempt_id=task["attempt_id"])
            self.parent = create_backend(dict(**ids, repos=self.repos, state_dir=str(base / ROOT_NODE_ID)))
            self.original = checked(self.parent, "source_status")
            self.root_binding = dict(**ids, revision_id=self.original["revision_id"])

        def attach(self, tree):
            self.tree = tree

        def authorized(self, binding):
            return binding == expected

        def source_at(self, node):
            require(node == ROOT_NODE_ID, "wrong parent")
            return self.parent, dict(**self.original["repos"][0], revision_id=self.original["revision_id"],
                                     module_sha256=sha256(initial.encode()).hexdigest())

        def lookup(self, *, attempt_id, evidence_id):
            return deepcopy(self.rows[attempt_id, evidence_id])

        def lookup_attempt(self, *, attempt_id):
            raise AssertionError("no missing execution receipt")

        def execute(self, job, cancelled):
            require(not cancelled() and job["node_id"] not in self.executions, "repeated dispatch")
            self.executions.append(job["node_id"])
            if job["node_id"] == ROOT_NODE_ID:
                receipt, key = self.original, job["evidence_id"]
            else:
                child = derive_backend(dict(**{k: job[k] for k in IDENTITY}, state_dir=str(self.root / job["node_id"])),
                                       parent=self.parent, parent_node_id=ROOT_NODE_ID,
                                       parent_revision_id=job["parent_revision_id"],
                                       parent_snapshot=self.original)
                receipt = checked(child, "source_apply", repo_id="trl", request_id="only-marker",
                                  expected_revision_id=child.baseline_revision_id,
                                  patch=job["proposal"]["change"]["patch"])
                value = checked(child, "source_read", repo_id="trl", path=name,
                                revision_id=receipt["revision_id"])["content"]
                require(value in (changed, "# synthetic two\n"), "bad marker")
                if value == "# synthetic two\n":
                    with subprocess.Popen([sys.executable, "-IBS", "-c",
                                           "print(sum(i % 10 for i in range(320000000)))"],
                                          env={"PATH": os.defpath}, cwd=self.root,
                                          stdout=subprocess.PIPE) as sibling:
                        self.sibling = sibling
                        answer, _ = sibling.communicate(timeout=30)
                        require(answer == b"1440000000\n" and sibling.returncode == 0
                                and not cancelled(), "cancelled sibling")
                key = digest(receipt)
            result = dict(status="succeeded", revision_id=receipt["revision_id"], evidence_ids=[key],
                          gpu_seconds=0, score=1, summary="Isolated marker read")
            self.rows[job["attempt_id"], key] = result
            return deepcopy(result)

    async def offline(host, command, *, stopping):
        require(command[1:4] == ["cli.js", command[2], "--continuous"], "route")
        modes.append(command[2])

        def trace(direction, message):
            params = message.get("params", {})
            if direction == "in" and params.get("name") == "tree_claim_analysis":
                args = params["arguments"]
                if args.get("continue_id"):
                    reservations.append(digest(args))

        body = dict(mode=command[2], cli=command[1:], stateDir=command[5], task=host.task, reject=reject,
                    drop=not reject and len(modes) == 1)
        data = await invoke(host, [shutil.which("node"), "--input-type=module", "-e", _OFFLINE],
                            payload=json.dumps(body).encode(), observe=trace, stopping=stopping)
        if reject:
            require(site.sibling.poll() is None, "no live sibling at disconnect")
        sent.extend(data["sent"])
        exits.append(data["exit"])
        audit.append((data["result"]["status"], data["result"]["reason"], len(data["sent"])))
        return data["result"]

    with TemporaryDirectory() as tmp, patch.object(loop, "invoke", offline):
        base = Path(tmp).resolve()
        site = Station(base)
        route = base / "inert"
        route.touch(mode=0o600)
        if reject:
            route.write_text('model="synthetic"\nmodel_provider="local"\n[model_providers.local]\n'
                             'wire_api="responses"\nbase_url="https://offline.invalid"')
        work = base / "owner"
        work.mkdir(mode=0o700)
        expected = dict(**site.identity, actor_id="offline", task_sha256=digest(task),
                        root_revision_id=site.root_binding["revision_id"])
        limits = dict(rules="Only synthetic markers", policy_version="fixture", resources=site.groups,
                      run_seconds=30, analysis_seconds=30, budget=Budget(
                          nodes=2 if reject else 1, depth=2, parallel=1, analyses=1, wall_seconds=120,
                          gpu_seconds=120, model_calls=6))
        owner = loop.Deployment(work=work, actor="offline", api_config=route, executor=site,
                                source=("trl", name), task=task, limits=limits,
                                authorize=lambda mode, b: mode in ("run", "resume") and b == expected)
        for action, code in (("run", 2), ("resume", 2 if reject else 0)):
            out = StringIO()
            with redirect_stdout(out):
                actual = loop.main([action], deployment=owner)
            require(actual == code, "wrong exit")
            frame = json.loads((work / "public/tree.json").read_text())
            if action == "run":
                drain = json.loads(out.getvalue())["drain"]
                require(drain["runtime_errors"] == 0 and drain["pending_runs"] == 0
                        and not any(e["kind"] in ("started", "requeued")
                                    and e["cursor"] > drain["pause_cursor"] for e in frame["events"]),
                        "new dispatch after pause")
                if reject:
                    require(any(e["kind"] == "sealed" and e["cursor"] > drain["pause_cursor"]
                                for e in frame["events"]), "did not retain sibling")
                require(len(json.loads(out.getvalue())["pending_links"]) == 1, "missing receipt binding")
                require(frame["state"] == "running" and (reject or site.executions == [ROOT_NODE_ID]),
                        "transport stopped the tree")
                checkpoint = work / "controller/api-optimizer/checkpoint.json"
                before = sha256(checkpoint.read_bytes()).digest()
                inode = (work / "tree.db").stat().st_ino
        if reject:
            state = json.loads(checkpoint.read_text())
            # Probe the CLI against a private copy. It may persist a new timestamp.
            # The host refused before both dispatch and controller launch.
            probe_dir = work / "probe"
            shutil.copytree(work / "controller", probe_dir)
            args = loop.cli("resume", work, route)
            args[5] = str(probe_dir)
            probe = subprocess.run([shutil.which("node"), "--input-type=module", "-e", _OFFLINE],
                                   input=json.dumps(dict(reject=True, cli=args[1:])),
                                   capture_output=True, text=True, timeout=15, cwd=loop.API,
                                   env={"HOME": str(work), "TMPDIR": str(work), "PATH": os.defpath})
            again = json.loads(probe.stdout)
            expected = "reconciliation_required" if diagnostic else "pending"
            require(not again["sent"] and exits == [probe.returncode] == [int(diagnostic)]
                    and all(again["result"][k] == state[k] for k in
                            ("task_id", "tree", "requests", "used", "status", "reason")),
                    "changed report or exit")
            reservation = state["tree"]["unsettled"][0]["reservation"]
            mid = reservation["model_request_id"]
            request, = [r for r in state["requests"] if r["request_id"] == mid]
            require(mid == sent[-1] and request["outcome"] == "provider_rejected"
                    and request["reserved_tokens"] > 0 and "tokens" not in request,
                    "unaccounted rejection")
            early = deepcopy(state)
            early.update(status="running", reason=None)
            early["tree"].pop("unsettled")
            for job in early["privateState"]["tree"]["jobs"]:
                job.pop("failure", None)
            try:
                loop._check_jobs(early)
            except ValueError:
                pass
            else:
                raise AssertionError("rejection missed before summary")
            observation = request.get("diagnostic")
            if diagnostic:
                require(observation == {"http_status": 403, "http_kind": "forbidden"}, "diagnostic")
                query = subprocess.check_output(
                    [args[0], "cli.js", "status", "--state", str(probe_dir), "--request-id", mid],
                    text=True, cwd=loop.API, timeout=15, stderr=subprocess.DEVNULL,
                    env={"HOME": str(work), "TMPDIR": str(work), "PATH": os.defpath})
                require(json.loads(query) == dict(request_id=mid, **observation), "request mismatch")
            require(before == sha256(checkpoint.read_bytes()).digest() and len(modes) == 1
                    and audit == [(expected, "provider_rejected", 3)]
                    and len(state["tree"]["unsettled"]) == 1
                    and len(site.executions) == len(site.rows) == 3 and not site.held
                    and all(n["execution_state"] == "succeeded" for n in frame["nodes"])
                    and sum(n["analysis_state"] == "claimed" for n in frame["nodes"]) == 1
                    and site.sibling.returncode == 0 and not site.tree.unresolved(), "rejection guard")
            return dict(controllers=audit, cli_exit=exits[0], diagnostic=observation,
                        pre_summary_blocked=True, checkpoint_unchanged=True, sends_after_disconnect=0,
                        sibling_live_at_disconnect=True, sealed=3, unsettled=1,
                        controller_probe_sends=len(again["sent"]), drain=drain, snapshot=frame)
        require(inode == (work / "tree.db").stat().st_ino and frame["loop"]["reason"] == "node_limit"
                and modes == ["run", "resume"] and len(site.executions) == 2
                and len(reservations) == 2 and len(set(reservations)) == 1
                and len(set(sent)) == len(sent) == 3 and audit[0][1] == "unknown_write"
                and digest(task) == expected["task_sha256"], "duplicate or changed task")
        return dict(controllers=audit, dispatches=len(site.executions), transmissions=len(sent),
                    unique_reservations=len(set(reservations)), reservation_replays=1, drain=drain)



def interrupted_root():
    """Drop the local channel while the only granted CPU attempt is in progress."""
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        host, _ = fixture(work, False)
        cpu = host.executor
        entered = Event()
        execute = cpu.execute

        def mark(job, cancelled):
            entered.set()
            return execute(job, cancelled)

        cpu.execute = mark
        host.start()
        try:
            require(entered.wait(15), "missing dispatch")
            require(host.capture()["nodes"][0]["execution_state"] == "running", "not live")
        finally:
            host.disconnect(Event())
        final = host.capture()
        require(not host.tree.unresolved() and len(cpu.evidence) == len(cpu.lookups) == 1
                and final["nodes"][0]["execution_state"] == "succeeded"
                and not cpu.held and not cpu.children and final["state"] == "running"
                and loop._controller_mode(work, "resume") == "run", "cancelled on transport loss")
        return dict(dispatched=1, sealed=1, pending=0, next_controller="run")


def interrupt_drain(revoke):
    """Keep the actual pause/wait methods. Cut permission or signal stop during the first wait."""
    with TemporaryDirectory() as tmp:
        host, permit = fixture(Path(tmp).resolve(), False)
        entered, stop = Event(), Event()
        original = host.executor.execute
        wait = host.runtime.wait_drained

        def active(job, cancelled):
            entered.set()
            return original(job, cancelled)

        def interrupt(timeout):
            if revoke:
                permit.clear()
            else:
                stop.set()
            return wait(timeout=timeout)

        host.executor.execute = active
        host.runtime.wait_drained = interrupt
        host.start()
        try:
            require(entered.wait(15), "no active work")
        finally:
            host.disconnect(stop)
        frame = host.capture()
        require(frame["state"] == "stopped" and not host.executor.held and not host.executor.children
                and host.service.reason("tree_propose") is not None, "stop not fenced")
        return dict(state=frame["state"], unresolved=frame["loop"]["unresolved_runs"],
                    released=True, new_requests=0)


def main(args):
    try:
        if args == ["--interrupt"]:
            check_packages()
            data = dict(ok=True, formal="blocked", stop=interrupt_drain(False),
                        revoke=interrupt_drain(True))
        elif args in (["--reconnect"], ["--rejected"]):
            check_packages()
            data = dict(ok=True, formal="blocked", reconnect=reconnect(reject=args == ["--rejected"]))
        elif args == ["--boundaries"]:
            check_packages()
            data = dict(ok=True, formal="blocked", deployment=deployment_check(),
                        execution=isolated_recovery(), failure=failure_check(), drain=interrupted_root())
        else:
            require(args in ([], ["--read"], ["--lost"]), "arguments")
            data = summary(trial(read=bool(args), drop="continuation" if args == ["--lost"] else None))
        print(json.dumps(data, allow_nan=False))
        return 0
    except Exception:
        print(json.dumps(dict(ok=False, error="unavailable", formal="blocked")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
