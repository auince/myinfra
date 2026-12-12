"""Single-use, local scripted optimizer with the real stdio service and CPU host."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from . import PROFILE_ENV, TREE_PROFILE, preflight
from ._tree_cpu import GROUPS, TILES, TrialHost, digest, require

ROOT = Path(__file__).resolve().parents[3]
GOAL = "Evaluate independent tile choices on a fixed CPU sum of squares."
ACCEPT = "Match the independent sum and record elapsed time for the same workload."
WORKLOAD = "cpu-squares"
CONFIGS = {"tile": list(TILES[1:])}
SCOPES = {"read", "propose", "analyze"}
ALLOWED = ("tree_status", "tree_propose", "tree_claim_analysis", "tree_submit_analysis")


def snapshot(reader):
    """Freeze nodes on page one. Never attach events newer than those nodes."""
    first = reader.call("tree_status", {})
    limit = first["snapshot_cursor"]
    page = first
    events = []
    cursor = 0
    while True:
        require(page["task_id"] == reader.task_id and page["tree_id"] == reader.tree_id
                and page["snapshot_cursor"] >= limit
                and page["has_more"] == (page["cursor"] < page["snapshot_cursor"]),
                "invalid snapshot")
        for event in page["events"]:
            require(event["cursor"] > cursor and event["task_id"] == reader.task_id
                    and event["tree_id"] == reader.tree_id, "event scope")
            cursor = event["cursor"]
            if cursor <= limit:
                events.append(event)
        require(cursor == page["cursor"], "invalid cursor")
        if cursor >= limit:
            require(not limit or events[-1]["cursor"] == limit, "missing boundary")
            return dict(first, events=events, cursor=limit, has_more=False)
        require(page["events"] and page["has_more"], "truncated history")
        page = reader.call("tree_status", {"cursor": cursor})


def identity(session):
    return dict(task_id="task-" + session, run_id="controller-" + session,
                attempt_id="try-" + session)


def controller_task(work, session):
    # Node launches the same reviewed module with an empty environment.
    args = ["-i", "-C", str(ROOT), "HOME=" + str(work), "TMPDIR=" + str(work),
            "PATH=" + os.defpath, "LANG=C", PROFILE_ENV + "=" + TREE_PROFILE, sys.executable,
            "-EsB", "-m", "agent_framework.integration.agent_tools.tree", "--stdio", session]
    return dict(**identity(session), goal=GOAL, workload_id=WORKLOAD,
                mcp=dict(command="/usr/bin/env", args=args),
                budget=dict(rounds=2, no_gain=2, model_calls=8, tool_calls=256,
                            tokens=200000, wall_ms=120000, timeout_ms=30000, output_tokens=2000),
                tree=dict(tree_id="tree-" + session, acceptance=[ACCEPT],
                          analysis_concurrency=2, configs=CONFIGS))


def service_for(tree, work, session):
    from agent_framework.optimizer_tools.config import trusted_json
    from agent_framework.optimizer_tools.service import Service
    from agent_framework.optimizer_tools.tree import TreeGrant

    actor = "actor-" + session
    trusted = dict(**identity(session), state_dir=str(work / "service"))
    config = work / "trusted.json"
    expected = dict(**trusted, allow_tools=["task_status", *ALLOWED])
    if not config.exists():
        with config.open("x") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(expected, stream)
    require(trusted_json(config) == expected, "changed permissions")
    bound = tree.bind(actor_id=actor, scopes=set(SCOPES))
    grant = TreeGrant(**trusted, tree_id=bound.tree_id, bound=bound)
    return Service(config, tree_grant=grant), grant


class Trace:
    """Observe the local SDK wire at its text boundary. Forward messages unchanged."""

    def __init__(self, host):
        self.host = host
        self.pending = {}
        self.calls = []

    async def __aiter__(self):
        import anyio

        async for line in anyio.wrap_file(sys.stdin):
            msg = json.loads(line)
            if msg.get("method") in ("tools/list", "tools/call"):
                params = msg.get("params", {})
                call = dict(rpc_id=msg["id"], name=params.get("name", msg["method"]),
                            arguments=params.get("arguments", {}), received=self.host.sample())
                call["request_sha256"] = digest([call["name"], call["arguments"]])
                self.pending[msg["id"]] = call
                self.calls.append(call)
            yield line

    async def write(self, text):
        msg = json.loads(text)
        call = self.pending.pop(msg.get("id"), None)
        if call is not None:
            result = msg["result"]
            if call["name"] == "tools/list":
                reply = [t["name"] for t in result["tools"]]
            else:
                reply = result["structuredContent"]
                require(json.loads(result["content"][0]["text"]) == reply, "wire mismatch")
            call.update(returned=self.host.sample(), reply=reply, reply_sha256=digest(reply))
        sys.stdout.write(text)

    async def flush(self):
        sys.stdout.flush()


def bind_tree(host, base, *, fresh=True):
    from agent_framework.optimization_tree import Budget, ROOT_NODE_ID, Tree

    tree = Tree(host.root / "tree.db", **host.identity, root_revision_id=base["revision_id"],
                baseline_score=base["score"], goal=GOAL, rules="Local trial only",
                workload=WORKLOAD, acceptance=ACCEPT, policy_version="cpu1",
                repos=(), configs=CONFIGS, resources=GROUPS, run_seconds=60,
                analysis_seconds=30, budget=Budget(nodes=6, depth=3, parallel=2, analyses=2,
                                                   wall_seconds=120, gpu_seconds=300, model_calls=7))
    reader = tree.bind(actor_id="observer", scopes={"read"})
    initial = snapshot(reader)
    if fresh:
        require(len(initial["nodes"]) == 1, "state already used")
    root, = (n for n in initial["nodes"] if n["node_id"] == ROOT_NODE_ID)
    require(initial["root_node_id"] == root["node_id"] == ROOT_NODE_ID
            and root["revision_id"] == base["revision_id"]
            and all(initial[k] == v for k, v in host.identity.items()), "unbound root")
    return tree, reader


async def serve_trial(work, session):
    from mcp import stdio_server
    from agent_framework.optimization_tree import ROOT_NODE_ID, Runtime
    from agent_framework.optimizer_tools.__main__ import make_server

    require(len(session) == 32 and all(c in "0123456789abcdef" for c in session)
            and work.name == "stdio-" + session and not any(work.iterdir()), "invalid session")
    state = work / "trial"
    state.mkdir(mode=0o700)
    host = TrialHost(state, identity(session)["task_id"], "tree-" + session)
    base = host.baseline(ROOT_NODE_ID)
    tree, reader = bind_tree(host, base)
    service, grant = service_for(tree, work, session)
    server = make_server(service)
    trace = Trace(host)
    runtime = Runtime(tree, execute=host.execute, lease=host.lease, analyze=None)
    runtime.start()
    try:
        async with stdio_server(stdin=trace, stdout=trace) as streams:
            await server.run(*streams, server.create_initialization_options())
    finally:
        runtime.stop()
        final = snapshot(reader)
        with (work / "trial.json").open("x") as out:
            json.dump(dict(controller=identity(session), actor=grant.bound.actor_id,
                           scopes=sorted(grant.bound.scopes), status=final, calls=trace.calls,
                           timeline=host.timeline, evidence=host.evidence, baseline=base,
                           errors=len(runtime.errors), outstanding=len(tree.unresolved()), held=len(host.held)), out,
                      allow_nan=False)


def run_trial():
    api = ROOT / "agents/api-optimizer"
    node = shutil.which("node")
    require(node and (api / "node_modules/@modelcontextprotocol/sdk").is_dir(), "offline deps")
    session = uuid4().hex
    with TemporaryDirectory() as tmp:
        work = Path(tmp).resolve()
        stdio = work / ("stdio-" + session)
        stdio.mkdir(mode=0o700)
        payload = dict(task=controller_task(stdio, session), stateDir=str(work / "controller"))

        def invoke(mode):
            child = subprocess.run(
                [node, "test/tree-loopback.js"], input=json.dumps(dict(payload, mode=mode)),
                text=True, cwd=api, timeout=150, capture_output=True, check=True,
                env=dict(HOME=str(work), TMPDIR=str(work), PATH=os.defpath, LANG="C"))
            return json.loads(child.stdout)

        result = invoke("run")
        report = result["report"]
        require(report["reason"] == "tree_completed", "controller")
        path = stdio / "trial.json"
        raw = path.read_bytes()
        trial = json.loads(raw)
        wire_sha256 = digest(trial)
        # A fresh Node process opens the completed journal. No second service
        # workspace, dispatch, model or interleaved intervention is permitted.
        resumed = invoke("resume")
        require(not resumed["model"] and resumed["report"] == report and path.read_bytes() == raw,
                "duplicate work")
        trial.update(model=result["model"], report=report, resume=dict(
            report_sha256=digest(resumed["report"]), new_model_requests=len(resumed["model"]),
            wire_sha256=wire_sha256))
        require(str(work) not in json.dumps(trial), "private output")
        return trial


def main():
    modules = preflight(profile=TREE_PROFILE)["modules"]
    missing = [k for k, v in modules.items() if v["files"] != "match"]
    marker = dict(scope="scripted-local-cpu", formal="blocked", profile=TREE_PROFILE)
    stage = "sources"
    try:
        require(os.environ.get(PROFILE_ENV) == TREE_PROFILE and not missing, "source lock")
        stage = "dependencies"
        from importlib.metadata import version
        require(version("mcp") == "2.3.0", "MCP")
        if len(sys.argv) == 3 and sys.argv[1] == "--stdio":
            import anyio
            os.umask(0o077)
            work = Path.home().resolve()
            require(work.stat().st_uid == os.getuid() and not work.stat().st_mode & 0o077,
                    "private workspace")
            anyio.run(serve_trial, work, sys.argv[2])
            return 0
        require(len(sys.argv) == 1, "arguments")
        stage = "controller"
        trial = run_trial()
        stage = "evidence"
        from ._tree_review import verify
        verify(trial)
        print(json.dumps(dict(**marker, **trial, modules=modules, ok=True), allow_nan=False))
        return 0
    except Exception:
        if "--stdio" not in sys.argv:
            print(json.dumps(dict(**marker, ok=False, error="unavailable", stage=stage, missing=missing)))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
