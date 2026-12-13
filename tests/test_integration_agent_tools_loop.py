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
    require(_files((*_LOOP["api_agent"][1], *scripts),
                   "de66365db4d7d610106486546b032ac7b7d4131ebf0c02d39bb62f1aed0df245")
            == "match", "wrong offline scripts")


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
                counts=report["used"], drop=raw["drop"], sends=[len(run["model"]) for run in runs],
                wire_messages=len(raw["wire"]), source_reads=len(raw["reads"]))


def main(args):
    try:
        require(args in ([], ["--read"]), "arguments")
        data = summary(trial(read=bool(args)))
        print(json.dumps(data, allow_nan=False))
        return 0
    except Exception:
        print(json.dumps(dict(ok=False, error="unavailable", formal="blocked")))
        return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
