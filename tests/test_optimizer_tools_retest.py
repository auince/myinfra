"""Only synthetic measurements. No CLI path to these fixtures or their authority."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from agent_framework.schemas import canonical_digest as digest
from test_optimizer_tools import SECRET, PATCH, Fixture, Recipes, config, fixture_service, ok, write_config
from test_optimizer_tools_stdio import HAS_SDK


EDIT = {"before": "{k: xs.count(k) for k in set(xs)}", "after": "dict(Counter(xs))"}
TARGET = dict(build_id="br0", revision_id="r0", workload_sha256=digest({"input": "fixture"}))
SKILL = {"skill_id": "recipe:demo", "version": "v1"}
EDIT_ARGS = dict(request_id="edit", repo_id="demo", patch=PATCH, expected_revision_id="r0")
FEEDBACK = dict(request_id="accept", evidence_ids=["ev-time", "ev-normal"])
CLI = ["-c", "import sys; sys.path.insert(0, 'tests'); "
       "from test_optimizer_tools_retest import serve; serve()"]


class Library(Recipes):
    """Deliberately permissive double so service-side gates are exercised."""

    def call(self, name, args):
        if name == "skills_read":
            cfg = self.context["experience"]
            edit = dict(**EDIT, candidate_id="a"*64, source_ref="b"*64, edit_sha256=digest(EDIT),
                        skill_id="demo", version="v1", target_sha256=digest(TARGET),
                        profile_sha256=digest(cfg["profile"]), adoption_allowed=False,
                        retest_required=True, private=SECRET)
            edit.update(getattr(self, "tamper", {}))
            return ok(**args, version="v1", content="Local fixture", candidate=edit, private=SECRET)
        if name != "recipe_feedback":
            return super().call(name, args)
        trial, review = map(self.context["resolve_evidence"], args["evidence_ids"])
        data = dict(submitted=True, skill_id=args["skill_id"], version=args["version"],
                    candidate_id="a"*64, adoption_allowed=True, private=SECRET,
                    source_ref=digest(dict(trial=trial, review=review)),
                    retested_sha256=review["retested_sha256"])
        data.update(getattr(self, "reply", {}))
        return ok(**data)


class LocalInspector(Fixture):
    """Share synthetic process records across two independent stdio processes."""

    def __init__(self, root):
        super().__init__()
        self.root = root

    def call(self, name, args):
        result = super().call(name, args)
        if name in ("bench_run", "check_run"):
            eid = result["data"]["evidence_id"]
            (self.root / eid).write_text(json.dumps(super().inspect(eid)))
            result["data"]["summary"].update(passed=True)
        return result

    def inspect(self, evidence_id):
        return json.loads((self.root / evidence_id).read_text())


def serve():
    import anyio
    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server

    async def run():
        path = Path(sys.argv[-1])
        if len(sys.argv) > 2:
            from agent_framework.experience import create_backend as factory
        else:
            factory = Library
        async with stdio_server() as streams:
            server = make_server(fixture_service(path, LocalInspector(path.parent), experience_factory=factory))
            await server.run(*streams, server.create_initialization_options())

    anyio.run(run)


def settings(root):
    return dict(config(root), experience=dict(allow_code=True, profile={"task": "count"},
                mode="rehearsal", purpose="development", current=TARGET.copy(), expires_at=time.time() + 120,
                history=True, learning=True, blind=False, cold_start=False))


def build(rev):
    return [("env_build", dict(request_id="build"+rev, revision_id=rev)),
            ("env_verify", dict(request_id="verify"+rev, revision_id=rev, build_id="b"+rev))]


def steps():
    run = dict(revision_id="r1", build_id="br1", workload_id="example")
    return [("source_apply", EDIT_ARGS), *build("r1"),
            ("check_run", dict(request_id="quick", mode="quick", **run)),
            ("bench_run", dict(request_id="time", **run)),
            ("check_run", dict(request_id="normal", mode="normal", **run))]


BASE = dict(request_id="base", revision_id="r0", build_id="br0", workload_id="example")


def attach(root, cfg, candidate, **tamper):
    common = {k: cfg[k] for k in ("task_id", "run_id", "attempt_id")}
    common.update(authorized=True, simulated=False, observed_at=time.time(), expires_at=time.time()+120)
    reuse = {k: candidate[k] for k in ("version", "candidate_id")}
    reuse["skill_id"] = candidate["skill_id"].removeprefix("recipe:")
    measured = dict(build_id="br1", revision_id="r1", workload_sha256=TARGET["workload_sha256"])
    trial = dict(common, **measured, kind="trial", evidence_id="ev-time", attempted=True, reuse=reuse,
                 profile_sha256=candidate["profile_sha256"], baseline_run_id="before", candidate_run_id="after",
                 method="group", baseline_ns=100, candidate_ns=50, edit_sha256=digest(EDIT), share_code=False)
    trial.update(tamper.get("trial", {}))
    review = dict(common, kind="review", evidence_id="ev-normal", independent=True, correct=True,
                  comparable=True, decision="keep", trial_sha256=digest(trial), mode="normal",
                  timing_id="ev-time", retested_sha256=digest(measured))
    review.update(tamper.get("review", {}))
    for name, data in (("ev-time", trial), ("ev-normal", review)):
        path = root / name
        row = json.loads(path.read_text())
        row.update(experience=data)
        path.write_text(json.dumps(row))


class BoundEvidenceTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = settings(self.root)
        self.path = write_config(self.root, self.cfg)
        self.service = fixture_service(self.path, LocalInspector(self.root), experience_factory=Library)
        self.backend = self.service.backends["experience"]
        for tool, args in [*build("r0"), ("bench_run", BASE), ("recipe_match", {})]:
            self.call(tool, args)

    def call(self, tool, args, reject=False):
        result = self.service.call(tool, args)
        self.assertNotIn(SECRET, json.dumps(result))
        self.assertEqual(result["ok"], not reject, result)
        return result.get("data")

    def prepare(self):
        self.edit = self.call("skills_read", {"skill_id": "recipe:demo"})["candidate"]
        for tool, args in steps():
            self.call(tool, args)
        attach(self.root, self.cfg, self.edit)

    def test_invalid_offer_or_unverified_build_does_not_release_code(self):
        for change in ({"skill_id": "new"}, {"after": "changed"}, {"version": "v2"},
                       {"profile_sha256": "0"*64}, {"target_sha256": "0"*64},
                       {"adoption_allowed": True}, {"retest_required": False}, {"source_ref": "bad"}):
            self.backend.tamper = change
            self.call("skills_read", {"skill_id": "recipe:demo"}, True)
        self.backend.tamper = {}
        self.call("env_build", dict(request_id="new", revision_id="r0"))
        self.call("skills_read", {"skill_id": "recipe:demo"}, True)

    def test_missing_or_unrelated_retest_cannot_authorize(self):
        self.prepare()
        for index, change in enumerate((
            {"trial": {"attempt_id": "other"}}, {"trial": {"build_id": "br0"}},
            {"trial": {"task_id": "other"}}, {"trial": {"revision_id": "r0"}},
            {"trial": {"workload_sha256": "0"*64}}, {"trial": {"observed_at": 1}},
            {"trial": {"reuse": {}}}, {"trial": {"edit_sha256": "0"*64}},
            {"trial": {"simulated": True}}, {"trial": {"share_code": True}},
            {"review": {"expires_at": 1}}, {"review": {"mode": "quick"}},
            {"review": {"independent": False}}, {"review": {"trial_sha256": "0"*64}},
            {"review": {"timing_id": "ev-base"}}, {"review": {"retested_sha256": "0"*64}},
        )):
            with self.subTest(change=change):
                attach(self.root, self.cfg, self.edit, **change)
                self.call("recipe_feedback", {**SKILL, **FEEDBACK, "request_id": str(index)}, True)

    def test_receipt_must_be_live_and_independently_bound(self):
        self.prepare()
        for index, change in enumerate(({"submitted": False}, {"adoption_allowed": False},
                                       {"version": "v2"}, {"candidate_id": "0"*64}, {"frozen": True},
                                       {"source_ref": "0"*64}, {"retested_sha256": "0"*64})):
            self.backend.reply = change
            self.call("recipe_feedback", {**SKILL, **FEEDBACK, "request_id": str(index)}, True)
        self.backend.reply = {}
        args = dict(SKILL, **FEEDBACK)
        self.assertTrue(self.call("recipe_feedback", args)["adoption_allowed"])
        self.assertIsNone(self.backend.context["resolve_evidence"]("ev-time"))
        self.assertTrue(self.call("recipe_feedback", args)["adoption_allowed"])
        self.call("request_status", {"request_id": "accept"}, True)
        self.call("env_verify", dict(request_id="again", revision_id="r1", build_id="br1"))
        self.call("recipe_feedback", args, True)


@unittest.skipUnless(HAS_SDK, "MCP protocol client is optional")
class RetestProtocol(unittest.IsolatedAsyncioTestCase):
    async def test_two_clients_share_code_and_recheck_replays(self):
        with TemporaryDirectory(dir="/tmp") as directory:
            root = Path(directory)
            await self.exercise(root, settings(root), CLI)

    async def test_two_clients_with_installed_experience(self):
        try:
            from agent_framework.experience import create_backend
            from test_experience_replay import context, evidence, ok, register
        except ModuleNotFoundError as exc:
            if exc.name not in ("agent_framework.experience", "test_experience_replay"):
                raise
            self.skipTest("Run with the experience module and its rehearsal fixtures")
        with TemporaryDirectory(dir="/tmp") as directory:
            root = Path(directory)
            origin, records = context(root, "origin")
            ids = evidence(origin, records, "history", edit=digest(EDIT))
            ok(create_backend(origin), "recipe_register", **register(ids))
            ctx, _ = context(root, "consumer")
            cfg = config(root)
            for key in ("task_id", "run_id", "attempt_id", "state_dir", "experience"):
                cfg[key] = ctx[key]
            cfg["experience"].update(allow_code=True, current=TARGET.copy())
            await self.exercise(root, cfg, CLI + ["installed"])

    async def exercise(self, root, cfg, cli):
        from agent_framework.optimizer_tools.smoke import clients

        path = write_config(root, cfg)
        async with clients(path, cli) as (sdk, raw, listing):
            self.assertEqual(len(listing), 21)

            async def both(name, args, reject=False):
                first = await sdk(name, **args)
                self.assertEqual(first, await raw.call(name, **args))
                self.assertNotIn(SECRET, json.dumps(first))
                self.assertEqual(first["ok"], not reject, (name, first))
                return first.get("data")

            for name, args in [*build("r0"), ("bench_run", BASE)]:
                await both(name, args)
            item, = (await both("recipe_match", {"limit": 20}))["items"]
            skill = dict(skill_id=item["skill_id"], version=item["version"])
            self.assertTrue(skill["skill_id"].startswith("recipe:"))
            card = await both("skills_read", {"skill_id": skill["skill_id"]})
            edit = card["candidate"]
            self.assertEqual(edit["after"], EDIT["after"])
            self.assertEqual(edit["skill_id"], skill["skill_id"])
            self.assertEqual(edit["version"], skill["version"])
            self.assertTrue(edit["retest_required"])
            self.assertFalse(edit["adoption_allowed"])
            self.assertNotIn("environment", edit)
            for name, args in steps():
                await both(name, args)
            feedback = dict(skill, **FEEDBACK)
            for index, extra in enumerate(({}, {"adoption_allowed": True}, {"candidate_id": edit["candidate_id"]},
                                           {"version": "other"}, {"evidence_ids": ["ev-time", "ev-quick"]},
                                           {"evidence_ids": ["ev-base", "ev-normal"]})):
                await both("recipe_feedback", {**feedback, **extra, "request_id": "bad"+str(index)}, True)
            attach(root, cfg, edit)
            self.assertEqual(await both("recipe_feedback", feedback),
                             dict(candidate_id=edit["candidate_id"], submitted=True, adoption_allowed=True))
            await both("recipe_feedback", feedback)
            await both("request_status", {"request_id": feedback["request_id"]}, True)
            attach(root, cfg, edit, review={"independent": False})
            await both("recipe_feedback", feedback, True)

        async with clients(path, cli) as (sdk, raw, _):
            await both("skills_read", {"skill_id": skill["skill_id"]}, True)
            await both("recipe_feedback", feedback, True)
        cfg["experience"]["blind"] = True
        write_config(root, cfg)
        async with clients(path, cli) as (sdk, raw, _):
            await both("recipe_match", {}, True)
            await both("skills_read", {"skill_id": skill["skill_id"]}, True)
            await both("recipe_feedback", feedback, True)
