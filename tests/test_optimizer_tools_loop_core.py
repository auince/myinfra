"""Optional #46 + #43 protocol integration. Isolated CPU fixtures only."""

import asyncio
from contextlib import nullcontext
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from agent_framework.optimizer_tools.tree import TreeGrant
from test_optimizer_tools_loop import CLAIM, HAS_SDK, POINT, SUBMIT, settings, write_config


START = ["-B", "-c", "import sys; sys.path.insert(0, 'tests'); "
         "import test_optimizer_tools_loop_core as t; t.serve_core()"]
SOURCE = "SYMBOL = 'A'\n"
GOAL = "offline-controller-check"
ROOT = dict(task_id="trial", tree_id="tree-1", run_id="base", attempt_id="attempt0", node_id="root")


def fixture(root):
    from agent_framework.optimizer_tools.smoke import ENV
    repo = root / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, env={**ENV, "HOME": str(root)},
                                       text=True).strip()

    git("init", "-q")
    (repo / "symbol.py").write_text(SOURCE)
    git("add", "symbol.py")
    git("-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    cfg = settings(root)
    cfg["repos"]["fixture"]["commit"] = git("rev-parse", "HEAD")
    return write_config(root, cfg)


def reopen(path):
    from agent_framework.optimization_tree import Budget, Continuous, Tree
    from agent_framework.source_revisions import create_backend

    cfg = json.loads(path.read_text())
    source = create_backend(dict(ROOT, repos=cfg["repos"], state_dir=str(path.parent / "root")))
    revision = source.call("source_status", {})["data"]["revision_id"]
    credits = 1 if (path.parent / "single").exists() else 16
    tree = Tree(path.parent / "loop.db", task_id=cfg["task_id"], tree_id=ROOT["tree_id"],
                root_revision_id=revision, root_run_id=ROOT["run_id"], root_attempt_id=ROOT["attempt_id"],
                goal=GOAL, rules="fixture", workload="fixture", acceptance="fixture", policy_version="v1",
                budget=Budget(4, 3, 1, 2, 60, 60, credits), resources=(("cpu",),), run_seconds=10,
                analysis_seconds=20, continuous=Continuous("api", 0.01),
                configs={"symbol": list("ABCD")}, repos=["fixture"])
    return cfg, tree, source, revision


def serve_core():
    import anyio
    from agent_framework.optimization_tree import TreeError
    from agent_framework.optimizer_tools.__main__ import serve

    path = Path(sys.argv[-1])
    cfg, tree, source, _ = reopen(path)
    bound = tree.bind(actor_id="api", scopes={"read", "propose", "analyze"})

    class FixtureReader:
        def call(self, name, args):
            key = args.pop("continue_id")

            def verify():
                return tree.authorize_source(task_id=bound.task_id, tree_id=bound.tree_id, actor_id=bound.actor_id,
                                             continue_id=key, repo_id=args["repo_id"], revision_id=args["revision_id"])

            try:
                proof = verify()
                if proof["parent_node_id"] != "root" or args.get("path", "symbol.py") != "symbol.py":
                    return {"ok": False, "error": {"code": "unavailable"}}
                result = source.call(name, args)
                # Let the test host stop the tree between Git I/O and final authorization.
                if (path.parent / "hold").exists():
                    (path.parent / "read").touch()
                    deadline = time.monotonic() + 5
                    while (path.parent / "hold").exists() and time.monotonic() < deadline:
                        time.sleep(0.01)
                if proof != verify():
                    return {"ok": False, "error": {"code": "stale_lease"}}
                if result["ok"]:
                    result["data"]["continue_id"] = key
                return result
            except TreeError as error:
                return {"ok": False, "error": {"code": error.code}}

    async def run():
        grant = TreeGrant(**{k: cfg[k] for k in ("task_id", "run_id", "attempt_id", "state_dir")},
                          tree_id=bound.tree_id, bound=bound, api_actor_id="api", source_reader=FixtureReader())
        await serve(path, tree_grant=grant)
    anyio.run(run)


def synthetic_job(job, cancelled):
    # A synthetic root and two failed siblings with the exact same readable parent.
    root = job["node_id"] == "root"
    # Child attempts can begin with the controller's private ID "attempt-1".
    # Keep citations in a separate namespace, preserving the host-issued root ID.
    evidence = (job["evidence_id"] if root else
                "evidence-" + sha256(job["attempt_id"].encode()).hexdigest())
    return dict(status="succeeded" if root else "failed", revision_id=job["revision_id"] if root else None,
                score=1 if root else None, evidence_ids=[evidence],
                summary="offline fixture", gpu_seconds=0)


class FixtureEvidenceTests(unittest.TestCase):
    def test_citations_do_not_echo_private_attempts(self):
        def cite(attempt):
            return synthetic_job(dict(node_id="child", attempt_id=attempt), None)["evidence_ids"][0]

        # Deterministically cover the prefix collision even in a checkout without Node.
        first = "attempt-1" + "a" * 31
        self.assertNotIn("attempt-1", cite(first))
        self.assertEqual(cite(first), cite(first))
        self.assertNotEqual(cite(first), cite("attempt-1" + "b" * 31))
        root = dict(node_id="root", revision_id="r", attempt_id=first, evidence_id="e-root")
        self.assertEqual(synthetic_job(root, None)["evidence_ids"], ["e-root"])


async def until(call, ready):
    deadline = time.monotonic() + 8
    cursor = 0
    while time.monotonic() < deadline:
        status = (await call("tree_status", cursor=cursor, wait_ms=100))["data"]
        if ready(status):
            return status
        cursor = status["cursor"]
    raise AssertionError("Tree did not reach expected phase")


@unittest.skipUnless(HAS_SDK and find_spec("agent_framework.optimization_tree")
                     and find_spec("agent_framework.source_revisions"), "Requires continuous #46 and #43")
class LoopCore(unittest.IsolatedAsyncioTestCase):
    async def test_reservation_without_credit_does_not_reopen_or_extend(self):
        from agent_framework.optimization_tree import Runtime
        from agent_framework.optimizer_tools.smoke import clients

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "single").touch()
            path = await asyncio.to_thread(fixture, root)
            _, tree, _, _ = await asyncio.to_thread(reopen, path)
            runtime = Runtime(tree, execute=synthetic_job, lease=lambda job: nullcontext(True)).start()
            try:
                async with clients(path, START) as (sdk, raw, _):
                    await until(sdk, lambda s: s["loop"]["phase"] == "planning_pending")
                    plan = (await sdk(CLAIM, request_id="first"))["data"]["claim"]
                    args = dict(request_id="reserve", continue_id=plan["planning_id"], call_index=2)
                    reply = await raw.call(CLAIM, **args)
                    self.assertEqual(reply, await sdk(CLAIM, **args))
                    self.assertIsNone(reply["data"]["claim"])
                    self.assertIs(reply["data"]["continuation"]["granted"], False)
                    self.assertEqual(reply["data"]["continuation"]["expires_at"], plan["expires_at"])
                    self.assertEqual((await sdk(CLAIM, request_id="first"))["error"]["code"], "stale_lease")
                    self.assertEqual((await sdk("tree_status"))["data"]["loop"]["reason"], "model_limit")
            finally:
                runtime.stop()

    async def test_shared_ledger_reservations_restart_and_same_parent_read_revocation(self):
        from agent_framework.optimization_tree import Runtime
        from agent_framework.optimizer_tools.smoke import clients

        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            path = await asyncio.to_thread(fixture, root)
            _, tree, _, revision = await asyncio.to_thread(reopen, path)
            runtime = Runtime(tree, execute=synthetic_job, lease=lambda job: nullcontext(True))
            try:
                async with clients(path, START) as (sdk, raw, _):
                    self.assertIsNone((await sdk(CLAIM, request_id="early"))["data"]["claim"])
                    runtime.start()
                    await until(sdk, lambda s: s["loop"]["phase"] == "planning_pending")
                    grants = await asyncio.gather(sdk(CLAIM, request_id="r1"), raw.call(CLAIM, request_id="r2"))
                    claims = [r["data"]["claim"] for r in grants if r["data"]["claim"]]
                    self.assertEqual(len(claims), 1)
                    plan = claims[0]
                    self.assertEqual(plan["kind"], "planning")
                    reservation = dict(request_id="reserve", continue_id=plan["planning_id"], call_index=2)
                    receipt = await sdk(CLAIM, **reservation)
                    self.assertTrue(receipt["data"]["continuation"]["granted"])
                    snapshot = (await raw.call("tree_status"))["data"]
                    self.assertEqual(snapshot["budget"]["model_calls"], 14)
                # Lose the reservation response, reopen the same durable tree, replay the exact intent.
                async with clients(path, START) as (sdk, raw, _):
                    self.assertEqual(receipt, await raw.call(CLAIM, **reservation))
                    self.assertEqual((await sdk("tree_status"))["data"]["snapshot_cursor"], snapshot["snapshot_cursor"])
                    for key, expected in (("reserve", "conflict"), ("gap", "stale_lease")):
                        error = await sdk(CLAIM, **dict(reservation, request_id=key, call_index=4))
                        self.assertEqual(error["error"]["code"], expected)
                    proposals = [dict(POINT, proposal_id=k, change=dict(POINT["change"], value=k)) for k in "AB"]
                    args = dict(parent_node_id="root", parent_revision_id=revision, proposals=proposals)
                    legacy = await sdk("tree_propose", request_id="legacy", **args)
                    self.assertFalse(legacy["ok"])
                    args.update(planning_id=plan["planning_id"], context_digest=plan["context_digest"], outcome="proposed")
                    stale = await sdk("tree_propose", request_id="stale", **args)
                    self.assertEqual(stale["error"]["code"], "stale_lease")
                    args.update(request_id="settle", call_index=2)
                    queued = await raw.call("tree_propose", **args)
                    self.assertEqual(queued, await sdk("tree_propose", **args))
                    for item in queued["data"]["items"]:
                        link = tree.node_origin(item["node_id"])
                        self.assertEqual(link["continuation_request_ids"], ["reserve"])
                        self.assertEqual(link["submit_request_id"], "settle")
                    await until(sdk, lambda s: sum(n["analysis_state"] == "pending" for n in s["nodes"]) == 2)
                    a, b = [(await call(CLAIM, request_id=key))["data"]["claim"]
                            for call, key in ((sdk, "a"), (raw.call, "b"))]
                    self.assertNotEqual(a["analysis_id"], b["analysis_id"])
                    for claim in (a, b):
                        self.assertEqual(claim["kind"], "analysis")
                        self.assertEqual(claim["context"]["parent_revision_id"], revision)

                    def read(claim):
                        return dict(repo_id="fixture", revision_id=revision, continue_id=claim["analysis_id"])

                    for call, claim in ((sdk, a), (raw.call, b)):
                        result = await call("source_read", path="symbol.py", **read(claim))
                        self.assertEqual(result["data"], dict(read(claim), content=SOURCE, start_line=1))
                    wrong = await sdk("source_list", **dict(read(b), revision_id="other"))
                    self.assertEqual(wrong["error"]["code"], "stale_revision")
                    reserve = dict(request_id="more", continue_id=a["analysis_id"], call_index=2)
                    self.assertTrue((await raw.call(CLAIM, **reserve))["data"]["continuation"]["granted"])
                    settle = dict(analysis_id=a["analysis_id"], node_id=a["node_id"], result_digest=a["result_digest"],
                                  proposals=[], analysis=dict(findings="fixture", decision="stop", next_steps="end",
                                                             evidence_ids=a["context"]["result"]["evidence_ids"]))
                    self.assertEqual((await sdk(SUBMIT, request_id="old", **settle))["error"]["code"], "stale_lease")
                    result = await sdk(SUBMIT, request_id="done", call_index=2, **settle)
                    self.assertTrue(result["ok"], result)
                    self.assertEqual(result, await raw.call(SUBMIT, request_id="done", call_index=2, **settle))
                    for name, kwargs in ((CLAIM, reserve), ("source_read", dict(read(a), path="symbol.py"))):
                        self.assertEqual((await raw.call(name, **kwargs))["error"]["code"], "stale_lease")
                    listing = await sdk("source_list", **read(b))
                    self.assertEqual(listing["data"]["entries"][0]["name"], "symbol.py")
                    ops = tree.bind(actor_id="ops", scopes={"control"})
                    (root / "hold").touch()
                    reading = asyncio.create_task(raw.call("source_read", path="symbol.py", **read(b)))
                    try:
                        deadline = time.monotonic() + 4
                        while not (root / "read").exists() and time.monotonic() < deadline:
                            await asyncio.sleep(0.01)
                        self.assertTrue((root / "read").exists())
                        ops.call("tree_control", {"action": "stop", "request_id": "stop"})
                    finally:
                        (root / "hold").unlink()
                    blocked = await reading
                    self.assertEqual(blocked["error"]["code"], "stopped")
                    self.assertNotIn("data", blocked)
                    self.assertEqual((await sdk("source_list", **read(b)))["error"]["code"], "stopped")
                    self.assertEqual((await sdk("tree_status"))["data"]["loop"]["unresolved_model_calls"], 1)
            finally:
                runtime.stop()
            self.assertFalse(runtime.errors)


@unittest.skipUnless(os.environ.get("MYINFRA_LOOP_TEST_NODE"), "Optional #31 offline loopback with Node 24")
class ControllerLoopback(unittest.TestCase):
    def test_scripted_controller_refills_twice_and_recovers_lost_receipts(self):
        from agent_framework.optimization_tree import Runtime
        from agent_framework.optimizer_tools.smoke import ENV

        project = Path(__file__).resolve().parents[1]
        api = project / "agents" / "api-optimizer"
        node = Path(os.environ["MYINFRA_LOOP_TEST_NODE"])
        self.assertTrue(node.is_absolute() and (api / "test/loop-loopback.js").is_file())
        for drop in (None, "continuation", "tree_propose", SUBMIT):
            read = drop is not None
            with self.subTest(drop=drop), TemporaryDirectory() as tmp:
                root = Path(tmp).resolve()
                path = fixture(root)
                cfg, tree, _, _ = reopen(path)
                command = ("import sys; sys.path[:0] = sys.argv[1:3]; "
                           "import test_optimizer_tools_loop_core as t; t.serve_core()")
                mcp = dict(command=sys.executable, args=["-IB", "-c", command, str(project),
                                                         str(project / "tests"), str(path)])
                task = dict(task_id=cfg["task_id"], run_id=cfg["run_id"], attempt_id=cfg["attempt_id"],
                            goal=GOAL, workload_id="fixture", mcp=mcp,
                            tree=dict(tree_id=tree.tree_id, continuous=True, acceptance=["fixture"],
                                      configs={"symbol": list("ABCD")}, repos=["fixture"] if read else []),
                            budget=dict(rounds=16, no_gain=8, model_calls=16, tool_calls=256,
                                        tokens=300000, wall_ms=60000, timeout_ms=10000, output_tokens=2048))

                def run(mode, **extra):
                    payload = dict(mode=mode, stateDir=str(root / "controller"), task=task, **extra)
                    if read:
                        payload.update(read=dict(repo_id="fixture", path="symbol.py"))
                    result = subprocess.run([node, "test/loop-loopback.js"], cwd=api, text=True,
                                            env={**ENV, "HOME": str(root)}, capture_output=True,
                                            input=json.dumps(payload), check=True, timeout=45)
                    return json.loads(result.stdout)

                runtime = Runtime(tree, execute=synthetic_job, lease=lambda job: nullcontext(True)).start()
                try:
                    result = run("run", **({"drop": drop} if drop else {}))
                    requests = result["model"]
                    if drop:
                        self.assertEqual(result["report"]["status"], "reconciliation_required")
                        result = run("resume")
                        requests += result["model"]
                    report = result["report"]
                    self.assertEqual(report["status"], "stopped", report.get("reason"))
                    self.assertEqual(len(requests), 10 if read else 7)
                    self.assertEqual(len({r["request_id"] for r in requests}), len(requests))
                    self.assertEqual(len(report["rounds"]), 7)
                    reservations = [r for entry in report["rounds"] for r in entry["reservations"]]
                    self.assertCountEqual([r["request_id"] for r in requests],
                                          [r["model_request_id"] for r in reservations])
                    for entry in report["rounds"]:
                        for item in entry["items"]:
                            origin = tree.node_origin(item["node_id"])
                            self.assertEqual(origin["continue_id"], entry["planning_id"])
                            self.assertEqual(origin["claim_request_id"], entry["claim_request_id"])
                            self.assertEqual(origin["submit_request_id"], entry["request_id"])
                            self.assertEqual(origin["call_index"], len(entry["reservations"]))
                            self.assertEqual(origin["continuation_request_ids"],
                                             [r["request_id"] for r in entry["reservations"][1:]])
                    view = tree.bind(actor_id="viewer", scopes={"read"}).call("tree_status", {})
                    self.assertEqual(view["loop"]["reason"], "node_limit")
                    self.assertEqual(view["loop"]["round"], 3)
                    self.assertEqual(view["budget"]["model_calls"], 16-len(requests))
                finally:
                    runtime.stop()
                self.assertFalse(runtime.errors)
