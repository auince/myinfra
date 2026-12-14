"""Continuous MCP boundary tests. Offline transport vectors only, no model or execution."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from agent_framework.optimizer_tools.journal import read_events
from agent_framework.optimizer_tools.registry import TOOLS, TREE_NAMES
from agent_framework.optimizer_tools.service import Service
from agent_framework.optimizer_tools.tree import API_WRITES
from agent_framework.optimizer_tools.tree_schema import LOOP_TOOLS, VERSION
from test_optimizer_tools import SECRET, config, ok, write_config
from test_optimizer_tools_stdio import HAS_SDK
from test_optimizer_tools_tree import BUDGET, MODULE, Rejected, binding, node


IDENTITY = dict(version=VERSION, task_id="trial", tree_id="tree-1")
ROOT = node("root", "r0")
POINT = dict(proposal_id="P", hypothesis="fixture", expected="fixture", risk="fixture",
             validation="fixture", priority=1, change=dict(kind="config", key="symbol", value="A"))
CONTEXT = dict(goal="synthetic", rules="offline", workload="fixture", acceptance="fixture",
               policy_version="v1", budget=BUDGET, root=ROOT, best=ROOT)
PARENT = dict(parent_node_id="root", parent_revision_id="r0")
RESERVE = dict(request_id="reserve", continue_id="p1", call_index=2)
READ = dict(repo_id="fixture", path="symbol.py", revision_id="r0", continue_id="a1")
CLAIM = "tree_claim_analysis"
SUBMIT = "tree_submit_analysis"


def digest(parts):
    data = json.dumps(parts, separators=(",", ":"), sort_keys=True, ensure_ascii=False)
    return sha256(data.encode()).hexdigest()


def vectors():
    context = dict(CONTEXT, parents=[ROOT], history=[], feedback=[])
    plan = dict(kind="planning", planning_id="p1", round=1, context=context,
                context_digest=digest([IDENTITY, "p1", 1, context]), expires_at=time.time()+60)
    trial = node("n1", "r1", "root")
    result = dict(status="succeeded", score=1, revision_id="r1", evidence_ids=["e1"], summary="fixture")
    context = dict(CONTEXT, node=trial, path=[ROOT, trial], proposal=POINT, result=result,
                   parent_node_id="n1", parent_revision_id="r1")
    analysis = dict(kind="analysis", analysis_id="a1", node_id="n1", context=context,
                    result_digest=digest([IDENTITY, "n1", trial["attempt_id"], result]), expires_at=time.time()+60)
    return plan, analysis


PLAN, ANALYSIS = vectors()
PROPOSE = dict(request_id="settle", planning_id="p1", context_digest=PLAN["context_digest"],
               outcome="proposed", proposals=[POINT], **PARENT)
SETTLE = dict(request_id="settle2", analysis_id="a1", node_id="n1", result_digest=ANALYSIS["result_digest"],
              analysis=dict(evidence_ids=["e1"], findings="fixture", decision="stop", next_steps="end"), proposals=[])


class Transcript:
    """Fixed data for checking wire shapes. No business logic, queue or budget simulation."""

    continuous = api_authorized = True
    task_id, tree_id, actor_id = "trial", "tree-1", "api"
    scopes = frozenset({"read", "propose", "analyze"})

    def call(self, name, args):
        if name == "tree_status":
            loop = dict(version="continuous-v1", phase="planning_pending", reason="initial",
                        round=1, retry_at=None, unresolved_runs=0, unresolved_model_calls=0)
            return dict(IDENTITY, loop=loop, nodes=[ROOT], root_node_id="root", best_node_id="root",
                        state="running", cursor=0, snapshot_cursor=0, has_more=False, budget=BUDGET, events=[])
        if name == CLAIM:
            if "continue_id" in args:
                return dict(IDENTITY, claim=None, continuation=dict(continue_id="p1", call_index=2,
                                                                   expires_at=time.time()+60, granted=True))
            return dict(IDENTITY, claim={"plan": PLAN, "analysis": ANALYSIS}.get(args["request_id"]))
        if name == SUBMIT:
            return dict(IDENTITY, analysis_id="a1", node_id="n1", items=[])
        if name == "tree_propose":
            items = [dict(proposal_id="P", node_id="n1", status="queued", reason=None)]
            return dict(IDENTITY, planning_id="p1", round=1, items=items if args["proposals"] else [])
        raise AssertionError(name)


def settings(root):
    cfg = config(root)
    cfg["repos"] = {"fixture": cfg["repos"]["demo"]}
    return dict(cfg, caller="api", allow_tools=[*TOOLS, *TREE_NAMES])


def scripted(path, grant):
    with patch.dict(sys.modules, {MODULE: SimpleNamespace(TreeError=Rejected, BoundTree=Transcript)}):
        return Service(path, tree_grant=grant)


@unittest.skipUnless(find_spec("jsonschema"), "Install optimizer_tools/requirements.txt")
class LoopBoundary(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.config = settings(self.root)
        self.path = write_config(self.root, self.config)
        self.bound = Transcript()
        self.grant = replace(binding(self.config, self.bound), api_actor_id="api")

    def open(self, **kwargs):
        return scripted(self.path, replace(self.grant, **kwargs))

    def test_host_and_scheduler_must_both_grant_live_authority(self):
        service = self.open()
        self.assertFalse(service.backends)
        self.assertTrue(service.call("tree_status", {})["ok"])
        denied = self.open(api_actor_id=None)
        mismatched = self.open(api_actor_id="another")
        self.bound.api_authorized = False
        observer = self.open()
        self.bound.api_authorized = True
        for scope in ("analyze", "propose"):
            self.bound.scopes = Transcript.scopes - {scope}
            reduced = self.open()
            self.assertFalse(service.call(CLAIM, {"request_id": "plan"})["ok"])
            self.bound.scopes = Transcript.scopes
            for s in (denied, mismatched, observer, reduced):
                caps = s.call("task_status", {})["data"]["capabilities"]
                self.assertEqual({k for k, v in caps.items() if v["available"]}, {"task_status", "tree_status"})
                for name in API_WRITES:
                    self.assertEqual(s.call(name, RESERVE)["error"]["code"], "unavailable")
        for name in API_WRITES:
            cfg = dict(self.config, allow_tools=[k for k in self.config["allow_tools"] if k != name])
            write_config(self.root, cfg)
            self.assertEqual(self.open().call(CLAIM, RESERVE)["error"]["code"], "unavailable")
        self.bound.actor_id = "alternate"
        self.assertFalse(service.call(CLAIM, RESERVE)["ok"])

    def test_no_downgrade_or_execution_even_with_broad_config(self):
        s = self.open()
        self.assertEqual(list(s.tools), [*TOOLS, *TREE_NAMES])
        self.assertFalse(any(s.reason(k) is None for k in TOOLS if k != "task_status"))
        self.assertEqual(s.call("env_build", dict(request_id="b", revision_id="r0"))["error"]["code"], "unavailable")
        self.assertEqual(s.call("request_status", {"request_id": "reserve"})["error"]["code"], "unavailable")
        self.assertEqual(s.call("source_read", READ)["error"]["code"], "unavailable")
        self.assertFalse(Service(self.path).call("task_status", {})["ok"])
        self.assertFalse(self.open(attempt_id="other").call(CLAIM, RESERVE)["ok"])
        self.assertFalse(self.open(bound=SimpleNamespace(**vars(self.bound))).call(CLAIM, RESERVE)["ok"])
        self.bound.continuous = False
        self.assertFalse(self.open().call(CLAIM, RESERVE)["ok"])
        self.assertFalse(self.open(api_actor_id=None).call("task_status", {})["ok"])
        self.assertFalse(s.call("tree_status", {})["ok"])
        for key in ("api_actor_id", "continuous", "source_reader"):
            path = write_config(self.root, dict(self.config, **{key: "api"}))
            self.assertFalse(Service(path, tree_grant=self.grant).call("task_status", {})["ok"])

    def test_invalid_requests_never_reach_scheduler(self):
        from jsonschema import Draft202012Validator
        for spec in LOOP_TOOLS.values():
            Draft202012Validator.check_schema(spec.schema)
            Draft202012Validator.check_schema(spec.output_schema)
        s = self.open()
        invalid = {
            CLAIM: [dict(request_id="x", continue_id="p1"), dict(request_id="x", call_index=2),
                    *[dict(RESERVE, call_index=i) for i in (1, True, 2.0, 2**53)]],
            "tree_propose": [dict(request_id="x", **PARENT, proposals=[POINT]),
                             dict(PROPOSE, proposals=[]), dict(PROPOSE, outcome="invalid"),
                             dict(PROPOSE, call_index=0), dict(PROPOSE, context_digest="x")],
            SUBMIT: [dict(SETTLE, outcome="empty"), dict(SETTLE, call_index=1),
                     dict(SETTLE, analysis=None, outcome="invalid")],
        }
        with patch.object(self.bound, "call") as backend:
            for name, cases in invalid.items():
                for key in ("granted", "actor_id", "api_actor_id", "caller", "role", "expires_at", "tree_id"):
                    cases.append(dict({CLAIM: RESERVE, SUBMIT: SETTLE, "tree_propose": PROPOSE}[name], **{key: "api"}))
                for args in cases:
                    self.assertEqual(s.call(name, args)["error"]["code"], "invalid_arguments")
            backend.assert_not_called()

    def test_continuation_identity_digest_expiry_and_original_replay(self):
        s = self.open()
        reply = self.bound.call(CLAIM, RESERVE)
        def receipt(**changes):
            return dict(reply, continuation=dict(reply["continuation"], **changes))
        cases = [(receipt(continue_id="foreign"), "invalid_evidence"), (receipt(call_index=3), "invalid_evidence"),
                 (dict(reply, claim=PLAN), "invalid_evidence"), (dict(IDENTITY, claim=None), "invalid_evidence"),
                 (receipt(expires_at=1), "stale_lease"), (receipt(granted=1), "backend_error"),
                 (dict(reply, task_id="other"), "invalid_evidence"), (Rejected("stopped"), "stopped"),
                 (Rejected("conflict"), "conflict"), (Rejected("stale_lease"), "stale_lease")]
        with patch.object(self.bound, "call", side_effect=[reply, receipt(granted=False), *[r for r, _ in cases]]) as core:
            self.assertTrue(s.call(CLAIM, RESERVE)["data"]["continuation"]["granted"])
            self.assertFalse(s.call(CLAIM, RESERVE)["data"]["continuation"]["granted"])
            for _, error in cases:
                self.assertEqual(s.call(CLAIM, RESERVE)["error"]["code"], error)
            self.assertEqual(core.call_count, len(cases)+2)
        for claim in [dict(PLAN, context=dict(PLAN["context"], goal="changed")), dict(PLAN, round=2),
                      dict(PLAN, context=dict(PLAN["context"], private=SECRET)), dict(PLAN, expires_at=1),
                      dict(ANALYSIS, result_digest="0"*64)]:
            with patch.object(self.bound, "call", return_value=dict(IDENTITY, claim=claim)):
                result = s.call(CLAIM, {"request_id": "fresh"})
                self.assertFalse(result["ok"])
                self.assertNotIn(SECRET, json.dumps(result))
        foreign = dict(self.bound.call("tree_propose", PROPOSE), planning_id="foreign")
        with patch.object(self.bound, "call", return_value=foreign):
            self.assertEqual(s.call("tree_propose", PROPOSE)["error"]["code"], "invalid_evidence")
        events = json.dumps(read_events(self.config["state_dir"]))
        self.assertNotIn(PLAN["context_digest"], events)
        self.assertNotIn("reserve", events)

    def test_same_parent_reads_are_correlated_and_rechecked(self):
        reader = Mock()
        s = self.open(source_reader=reader)
        response = dict(repo_id="fixture", revision_id="r0", continue_id="a1", content="A", private=SECRET)
        reader.call.return_value = ok(**response)
        self.assertEqual(s.call("source_read", READ)["data"]["content"], "A")
        for key, value in (("continue_id", "a2"), ("revision_id", "r2"), ("repo_id", "other")):
            reader.call.return_value = ok(**dict(response, **{key: value}))
            self.assertEqual(s.call("source_read", READ)["error"]["code"], "invalid_evidence")
        for args in (dict(READ, path="../other"), dict(READ, actor_id="api"),
                     {k: v for k, v in READ.items() if k != "continue_id"}):
            self.assertEqual(s.call("source_read", args)["error"]["code"], "invalid_arguments")
        self.assertEqual(reader.call.call_count, 4)
        def revoked(*_):
            s.tree.grant.revoke()
            return ok(**response)
        reader.call.side_effect = revoked
        for _ in range(2):
            result = s.call("source_read", READ)
            self.assertEqual(result["error"]["code"], "unavailable")
            self.assertNotIn("data", result)
        self.assertEqual(reader.call.call_count, 5)


def serve_vectors(observer):
    import anyio
    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server

    path = Path(sys.argv[-1])
    bound = Transcript()
    if observer:
        bound.actor_id, bound.api_authorized = "viewer", False
    grant = replace(binding(json.loads(path.read_text()), bound), api_actor_id=None if observer else "api")
    async def run():
        server = make_server(scripted(path, grant))
        async with stdio_server() as streams:
            await server.run(*streams, server.create_initialization_options())
    anyio.run(run)


def launcher(call):
    return ["-B", "-c", "import sys; sys.path.insert(0, 'tests'); import test_optimizer_tools_loop as t; t." + call]


@unittest.skipUnless(HAS_SDK, "Install optimizer_tools/requirements.txt for stdio")
class LoopProtocol(unittest.IsolatedAsyncioTestCase):
    async def test_both_clients_observe_permissions_and_distinct_lease_shapes(self):
        from agent_framework.optimizer_tools.smoke import clients

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = write_config(root, settings(root))
            async with clients(path, launcher("serve_vectors(False)")) as (sdk, raw, listing):
                self.assertEqual([t["name"] for t in listing[21:]], list(TREE_NAMES))
                for call in (sdk, raw.call):
                    self.assertEqual((await call("tree_status"))["data"]["loop"]["round"], 1)
                    self.assertIsNone((await call(CLAIM, request_id="none"))["data"]["claim"])
                    for request in ("plan", "analysis"):
                        claim = (await call(CLAIM, request_id=request))["data"]["claim"]
                        self.assertEqual(claim["kind"], "planning" if request == "plan" else request)
                    self.assertTrue((await call(CLAIM, **RESERVE))["data"]["continuation"]["granted"])
                    self.assertFalse((await call(CLAIM, **RESERVE, granted=True))["ok"])
                    self.assertTrue((await call("tree_propose", **PROPOSE, call_index=2))["ok"])
                    self.assertTrue((await call(SUBMIT, **SETTLE))["ok"])
                    for failure in ("empty", "invalid", "temporary"):
                        args = dict(PROPOSE, outcome=failure, proposals=[])
                        self.assertEqual((await call("tree_propose", **args))["data"]["items"], [])
                        args = dict(SETTLE, outcome=failure, call_index=2)
                        del args["analysis"]
                        self.assertEqual((await call(SUBMIT, **args))["data"]["items"], [])
            async with clients(path, launcher("serve_vectors(True)")) as (sdk, raw, readonly):
                self.assertEqual(listing, readonly)
                for call in (sdk, raw.call):
                    status = (await call("tree_status"))["data"]
                    self.assertNotIn("claim", status)
                    self.assertTrue(status["loop"])
                    for name, args in ((CLAIM, RESERVE), ("tree_propose", PROPOSE), (SUBMIT, SETTLE)):
                        self.assertEqual((await call(name, **args))["error"]["code"], "unavailable")
