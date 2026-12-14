"""MCP boundary probes. Scripted backend outputs are synthetic, never scheduler evidence."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import replace
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from agent_framework.optimizer_tools.journal import read_events
from agent_framework.optimizer_tools.registry import TOOLS, TREE_NAMES
from agent_framework.optimizer_tools.service import Service
from agent_framework.optimizer_tools.tree import TreeGrant
from agent_framework.optimizer_tools.tree_schema import TREE_TOOLS, VERSION
from test_optimizer_tools import PATCH, SECRET, config, write_config
from test_optimizer_tools_stdio import HAS_SDK


EXAMPLE = Path(__file__).resolve().parents[1] / "agent_framework/optimizer_tools/examples/tree-session.json"
CALLS = json.loads(EXAMPLE.read_text())
SCOPES = frozenset(("read", "propose", "analyze", "control"))
MODULE = "agent_framework.optimization_tree"
BUDGET = dict(nodes=6, depth=3, parallel=1, analyses=1, wall_seconds=60, gpu_seconds=0, model_calls=3)


def binding(cfg, bound):
    return TreeGrant(**{k: cfg[k] for k in ("task_id", "run_id", "attempt_id", "state_dir")},
                     tree_id="tree-1", bound=bound)


def settings(root):
    return dict(config(root), repos={}, allow_tools=["task_status", "request_status", *TREE_NAMES])


class Rejected(Exception):
    def __init__(self, code):
        super().__init__(SECRET)
        self.code = code


def node(node_id, revision_id, parent=None):
    return dict(node_id=node_id, revision_id=revision_id, parent_node_id=parent,
                parent_revision_id="r0" if parent else None, source_node_id=None,
                proposal_id="A" if parent else None, hypothesis="Synthetic trial", depth=int(bool(parent)),
                priority=80, run_id="run-A" if parent else None, attempt_id="attempt-A" if parent else None,
                execution_state="succeeded",
                analysis_state="claimed" if parent else "none", adoption="trial" if parent else "baseline",
                score=1, gain_vs_root=0, gain_vs_parent=0, analysis=None, created_at=1, updated_at=2)


class Script:
    """Fixed public transcript only. No queue, ledger, scheduling or on-disk claims."""

    task_id, tree_id, actor_id = "trial", "tree-1", "session"
    scopes = SCOPES

    def __init__(self):
        self.calls = []

    def call(self, name, args):
        self.calls.append(name)
        data = dict(version=VERSION, task_id=self.task_id, tree_id=self.tree_id)
        root, a = node("root", "r0"), node("node-A", "rA", "root")
        if name == "tree_status":
            return dict(data, state="running", cursor=args.get("cursor", 0), nodes=[root], events=[],
                        budget=BUDGET, root_node_id="root", best_node_id="root")
        if name == "tree_claim_analysis":
            context = dict(goal="Offline", rules="No approvals", workload="tiny", acceptance="Check output",
                           policy_version="p1", budget=BUDGET, root=root, best=root, path=[root, a], node=a,
                           proposal=CALLS["tree_propose"]["proposals"][0], parent_node_id="node-A",
                           parent_revision_id="rA", result=dict(status="succeeded", revision_id="rA",
                           score=1, evidence_ids=["trial-A"], summary="Synthetic only"))
            claim = dict(analysis_id="analysis-A", node_id="node-A",
                         result_digest=CALLS["tree_submit_analysis"]["result_digest"],
                         expires_at=time.time()+60, context=context)
            return dict(data, claim=claim)
        if name == "tree_control":
            return dict(data, state="stopped")
        if name == "tree_submit_analysis":
            data.update(analysis_id="analysis-A", node_id="node-A")
        return dict(data, items=[dict(proposal_id=p["proposal_id"], node_id="node-"+p["proposal_id"],
                                      status="queued", reason=None) for p in args["proposals"]])


def scripted(path, grant):
    with patch.dict(sys.modules, {MODULE: SimpleNamespace(TreeError=Rejected)}):
        return Service(path, tree_grant=grant)


class TreeBoundary(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name).resolve()
        self.cfg = settings(self.root)
        self.path = write_config(self.root, self.cfg)
        self.script = Script()
        self.grant = binding(self.cfg, self.script)

    def test_no_core_no_authority_and_mismatched_host_keep_legacy_directory(self):
        with patch.dict(sys.modules, {MODULE: None}):
            missing = Service(self.path, tree_grant=self.grant)
        services = [missing, Service(self.path), scripted(self.path, {"scopes": SCOPES})]
        for field in ("task_id", "run_id", "attempt_id", "state_dir", "tree_id"):
            services.append(scripted(self.path, replace(self.grant, **{field: "other"})))
        for s in services:
            self.assertEqual(list(s.tools), list(TOOLS))
            self.assertEqual(len(s.call("task_status", {})["data"]["capabilities"]), 21)
            self.assertEqual(s.call("tree_status", {})["error"]["code"], "unavailable")
        self.assertFalse(self.script.calls)

    def open(self):
        if not find_spec("jsonschema"):
            self.skipTest("Install optimizer_tools/requirements.txt")
        s = scripted(self.path, self.grant)
        self.assertEqual(list(s.tools), [*TOOLS, *TREE_NAMES])
        return s

    def test_effective_scopes_intersect_config_and_cannot_grow(self):
        self.script.scopes = {"read", "analyze"}
        s = self.open()
        self.script.scopes = SCOPES
        self.assertFalse(s.call("task_status", {})["data"]["capabilities"]["tree_propose"]["available"])
        for name in ("tree_propose", "tree_submit_analysis", "tree_control"):
            self.assertEqual(s.call(name, CALLS[name])["error"]["code"], "unavailable")
        self.script.scopes = SCOPES
        self.cfg["allow_tools"].remove("tree_propose")
        write_config(self.root, self.cfg)
        s = self.open()
        self.assertEqual(s.call("tree_submit_analysis", CALLS["tree_submit_analysis"])["error"]["code"],
                         "unavailable")
        self.script.actor_id = "another"
        self.assertFalse(s.call("tree_status", {})["ok"])
        self.script.actor_id = "session"
        self.grant.revoke()
        self.assertFalse(s.call("tree_status", {})["ok"])
        self.assertFalse(self.script.calls)

    def test_strict_schemas_and_rejection_before_dispatch(self):
        s = self.open()
        from jsonschema import Draft202012Validator
        for name, tool in TREE_TOOLS.items():
            Draft202012Validator.check_schema(tool.schema)
            Draft202012Validator.check_schema(tool.output_schema)
            for key in ("task_id", "actor_id", "tree_id", "run_id", "attempt_id", "role", "budget",
                        "command", "device", "path", "evidence", "score", "final"):
                self.assertEqual(s.call(name, dict(CALLS[name], **{key: 1}))["error"]["code"], "invalid_arguments")
        p = CALLS["tree_propose"]
        proposal = p["proposals"][0]
        for change in ({"priority": True}, {"priority": 2.0}, {"priority": 101}, {"expected": " "},
                       {"change": dict(kind="config", key="tile", value=["command"])},
                       {"change": dict(kind="patch", repo_id="demo", patch=PATCH.replace("model.py", "../x"))}):
            args = dict(p, proposals=[dict(proposal, **change)])
            self.assertEqual(s.call("tree_propose", args)["error"]["code"], "invalid_arguments")
        submit = CALLS["tree_submit_analysis"]
        for change in ({"decision": "keep"}, {"decision": "stop"}, {"evidence_ids": ["x", "x"]},
                       {"next_steps": "x"*2049}, {"approved": True}):
            args = dict(submit, analysis=dict(submit["analysis"], **change))
            self.assertEqual(s.call("tree_submit_analysis", args)["error"]["code"], "invalid_arguments")
        for args in ({"request_id": "cached"}, {"cursor": -1}, {"wait_ms": 5001}):
            self.assertEqual(s.call("tree_status", args)["error"]["code"], "invalid_arguments")
        self.assertFalse(self.script.calls)

    def test_claim_retries_and_failures_never_come_from_local_cache(self):
        s = self.open()
        name = "tree_claim_analysis"
        args = CALLS[name]
        response = self.script.call(name, args)
        empty = dict(response, claim=None)
        expired = dict(response, claim=dict(response["claim"], expires_at=time.time()-10))
        wrong = dict(response, task_id="other")
        changed = deepcopy(response)
        changed["claim"]["context"]["result"]["evidence_ids"] = ["foreign"]
        leak = deepcopy(response)
        leak["claim"]["context"]["hidden"] = SECRET
        cases = [empty, response, expired, wrong, dict(response, tree_id="other"), changed, leak,
                 Rejected("conflict"), Rejected("stopped"), Rejected("stale_lease"), Rejected(SECRET)]
        expected = [None, None, "stale_lease", "invalid_evidence", "invalid_evidence", "invalid_evidence", "backend_error",
                    "conflict", "stopped", "stale_lease", "backend_error"]
        with patch.object(self.script, "call", side_effect=cases) as core:
            for i, code in enumerate(expected):
                result = s.call(name, dict(args, request_id="empty") if i == 0 else args)
                self.assertNotIn(SECRET, json.dumps(result))
                if code:
                    self.assertEqual(result["error"]["code"], code)
                else:
                    self.assertEqual(result["data"], cases[i])
            self.assertEqual(core.call_count, len(cases))
        self.assertEqual(s.call("request_status", args)["error"]["code"], "not_found")
        events = json.dumps(read_events(self.cfg["state_dir"]))
        self.assertNotIn("trial-A", events)
        self.assertNotIn(SECRET, events)

    def test_wait_does_not_lock_mutations_and_response_is_rechecked(self):
        s = self.open()
        entered, release = Event(), Event()
        call = self.script.call

        def wait(name, args):
            if name == "tree_status":
                entered.set()
                release.wait(5)
            return call(name, args)

        with patch.object(self.script, "call", side_effect=wait), ThreadPoolExecutor(2) as pool:
            poll = pool.submit(s.call, "tree_status", {"wait_ms": 5000})
            try:
                self.assertTrue(entered.wait(2))
                write = pool.submit(s.call, "tree_propose", CALLS["tree_propose"])
                self.assertTrue(write.result(timeout=2)["ok"])
                self.assertFalse(poll.done())
                self.grant.revoke()
            finally:
                release.set()
            self.assertEqual(poll.result()["error"]["code"], "unavailable")

    def test_fresh_events_identity_order_and_cancellation(self):
        s = self.open()
        status = self.script.call("tree_status", {})
        event = dict(task_id="trial", tree_id="tree-1", node_id="node-A", parent_node_id="root",
                     run_id=None, attempt_id=None, cursor=1, kind="queued", at=1)
        current = dict(status, cursor=1, events=[event], snapshot_cursor=2, has_more=True)
        with patch.object(self.script, "call", side_effect=[
            status, current, dict(current, events=[dict(event, task_id="foreign")]), current
        ]) as backend:
            self.assertEqual(s.call("tree_status", {})["data"]["cursor"], 0)
            self.assertEqual(s.call("tree_status", {})["data"]["events"], [event])
            self.assertEqual(s.call("tree_status", {})["error"]["code"], "invalid_evidence")
            self.assertEqual(s.call("tree_status", {"cursor": 1})["error"]["code"], "invalid_evidence")
            stop = Event()
            stop.set()
            self.assertEqual(s.call("tree_control", CALLS["tree_control"], stop)["error"]["code"], "cancelled")
            self.assertEqual(backend.call_count, 4)
        self.script.tree_id = "other"
        other = scripted(self.path, replace(self.grant, tree_id="other"))
        self.assertEqual(list(other.tools), list(TOOLS))
        self.assertEqual(other.call("tree_status", {})["error"]["code"], "unavailable")


def serve_script():
    import anyio
    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server

    path = Path(sys.argv[-1])

    class Probe(Script):
        def call(self, name, args):
            if name == "tree_claim_analysis" and (path.parent / "expired").exists():
                raise Rejected("stale_lease")
            return super().call(name, args)

    async def serve():
        cfg = json.loads(path.read_text())
        probe = Probe()
        if "tree_control" not in cfg["allow_tools"]:
            probe.scopes = SCOPES - {"control"}
        s = scripted(path, binding(cfg, probe))
        async with stdio_server() as streams:
            server = make_server(s)
            await server.run(*streams, server.create_initialization_options())

    anyio.run(serve)


def launcher(function):
    return ["-B", "-c", "import sys; sys.path.insert(0, 'tests'); "
            f"from test_optimizer_tools_tree import {function}; {function}()"]


@unittest.skipUnless(HAS_SDK, "Install optimizer_tools/requirements.txt for stdio")
class TreeProtocol(unittest.IsolatedAsyncioTestCase):
    async def test_four_grants_keep_control_visible_but_denied(self):
        from agent_framework.optimizer_tools.smoke import clients

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            cfg = settings(root)
            cfg["allow_tools"].remove("tree_control")
            path = write_config(root, cfg)
            async with clients(path, launcher("serve_script")) as (sdk, raw, listing):
                self.assertEqual([t["name"] for t in listing[21:]], list(TREE_NAMES))
                for call in (sdk, raw.call):
                    caps = (await call("task_status"))["data"]["capabilities"]
                    for name in TREE_NAMES[:-1]:
                        self.assertEqual(caps[name], {"available": True, "reason": None})
                    self.assertEqual(caps["tree_control"],
                                     {"available": False, "reason": "Operation disabled by task policy."})
                    denied = await call("tree_control", **CALLS["tree_control"])
                    self.assertEqual(denied["error"]["code"], "unavailable")

    async def test_both_clients_discover_the_same_extension_and_recheck_replays(self):
        from agent_framework.optimizer_tools.smoke import clients

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = write_config(root, settings(root))
            async with clients(path) as (sdk, raw, original):
                self.assertEqual(len(original), 21)
                for call in (sdk, raw.call):
                    self.assertEqual((await call("tree_status"))["error"]["code"], "unavailable")
            async with clients(path, launcher("serve_script")) as (sdk, raw, listing):
                self.assertEqual(original, listing[:21])
                self.assertEqual([t["name"] for t in listing[21:]], list(TREE_NAMES))
                self.assertEqual([t["annotations"]["readOnlyHint"] for t in listing[21:]],
                                 [True, False, False, False, False])
                self.assertEqual(await sdk("task_status"), await raw.call("task_status"))
                for call in (sdk, raw.call):
                    for name, args in CALLS.items():
                        reply = await call(name, **args)
                        self.assertTrue(reply["ok"], reply)
                        self.assertEqual(reply["data"]["version"], VERSION)
                        if name == "tree_claim_analysis":
                            claim = reply["data"]["claim"]
                            self.assertEqual(claim["context"]["result"]["evidence_ids"], ["trial-A"])
                        denied = await call(name, **args, task_id="another")
                        self.assertEqual(denied["error"]["code"], "invalid_arguments")
                (root / "expired").touch()
                for call in (sdk, raw.call):
                    stale = await call("tree_claim_analysis", **CALLS["tree_claim_analysis"])
                    self.assertEqual(stale["error"]["code"], "stale_lease")
                    self.assertNotIn(SECRET, json.dumps(stale))
