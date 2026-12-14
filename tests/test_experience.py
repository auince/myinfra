"""Failure, isolation and transaction checks for the v1 rehearsal adapter."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from agent_framework.experience import create_backend
from agent_framework.experience.curation import audit, maintain
from agent_framework.experience.evidence import Refused
from agent_framework.schemas import canonical_digest
from test_experience_replay import context, evidence, ok, register


def _write(payload):
    root, docs, request = payload
    ctx, local = context(root)
    local.update(docs)
    return create_backend(ctx).call("recipe_register", request)


class ExperienceTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ctx, self.records = context(self.root)
        self.cfg = self.ctx["experience"]
        self.backend = create_backend(self.ctx)
        self.admin, self.admin_records = context(self.root, "curator")
        self.admin["experience"]["curate"] = True
        self.ids = evidence(self.ctx, self.records, "trial")
        self.args = register(self.ids)

    def seed(self):
        self.receipt = ok(self.backend, "recipe_register", **self.args)
        self.skill = self.receipt["skill_id"]
        self.read = {"skill_id": self.skill}
        self.feedback = {**self.read, "version": "1",
                         "request_id": "repeat", "evidence_ids": ["reuse", "reuse-check"]}

    def denied(self, backend, tool, args, code=None):
        reply = backend.call(tool, args)
        self.assertEqual(reply.keys(), {"ok", "error"}, tool)
        self.assertFalse(reply["ok"])
        self.assertEqual(reply["error"].keys(), {"code", "message", "retryable"})
        if code:
            self.assertEqual(reply["error"]["code"], code, tool)
        return reply

    def inspect(self):
        return audit(self.admin, self.skill)

    def change(self, action, **kw):
        return maintain(self.admin, self.skill, self.inspect()["epoch"], action, **kw)

    def revise(self, name="revised", **kw):
        ids = evidence(self.admin, self.admin_records, name, **kw)
        return self.change("revise", evidence_ids=ids)

    def match(self, backend=None, **kw):
        return ok(backend or self.backend, "recipe_match", **kw)["items"]

    def test_fail_closed_and_control_cannot_recover(self):
        self.seed()
        self.match()
        ok(self.backend, "skills_read", **self.read)
        for key, bad in (("blind", True), ("cold_start", True), ("mode", "production"),
                         ("history", False), ("learning", False), ("expires_at", 1)):
            with self.subTest(key=key):
                ctx = {**self.ctx, "experience": {**self.cfg, key: bad, "curate": True}}
                restored = create_backend(ctx)
                for tool, args in (("recipe_match", {"query": self.skill}),
                                   ("skills_read", self.read), ("recipe_register", self.args),
                                   ("recipe_feedback", self.feedback)):
                    self.denied(restored, tool, args, "unavailable")
                with self.assertRaises(Refused):
                    audit(ctx, self.skill)
                with self.assertRaises(Refused):
                    maintain(ctx, self.skill, 1, "archive")
        self.cfg["blind"] = True
        with patch("agent_framework.experience.transaction") as db:
            self.denied(self.backend, "skills_read", self.read)
            self.denied(self.backend, "recipe_register", self.args)
            db.assert_not_called()
        self.cfg["blind"] = False
        self.denied(self.backend, "skills_read", self.read, "rematch")
        for omit in ("experience", "allow_tools", "task_id", "state_dir"):
            ctx = {k: v for k, v in self.ctx.items() if k != omit}
            self.denied(create_backend(ctx), "recipe_match", {})
        self.assertEqual(len(self.inspect()["observations"]), 1)

    def test_only_scoped_fields_and_nonempty_distinct_ids(self):
        for extra in ("task_id", "run_id", "attempt_id", "state_dir", "experience",
                      "allow_tools", "candidate_id", "approved", "label", "proof", "decision"):
            self.denied(self.backend, "recipe_register", {**self.args, extra: True}, "invalid_arguments")
        for bad in ([], [""], [" "], [1], ["trial", "trial"], None, "../file", ["../file"]):
            self.denied(self.backend, "recipe_register",
                        {**self.args, "evidence_ids": bad}, "invalid_arguments")
        self.denied(self.backend, "recipe_match", {"limit": True}, "invalid_arguments")
        self.denied(self.backend, "recipe_match", {"query": 0}, "invalid_arguments")
        self.denied(self.backend, "recipe_match", {"project_id": "other"}, "invalid_arguments")
        self.denied(self.backend, "skills_read", {"skill_id": "x", "version": "1"}, "invalid_arguments")
        self.denied(self.backend, "archive", {}, "unavailable")
        self.assertFalse(list((self.root / "project").iterdir()))

    def test_source_collision_explicit_selection_and_no_match(self):
        self.seed()
        item, = self.match()
        builtin = self.root / "builtin"
        builtin.mkdir()
        source = builtin / "SKILL.md"
        source.write_text("synthetic builtin body")
        same_name = {"description": item["description"], "skill_id": "builtin-group"}
        self.assertNotEqual(item["skill_id"], same_name["skill_id"])
        self.denied(self.backend, "skills_read", {"skill_id": same_name["skill_id"]})
        self.assertEqual(self.match(query=same_name["skill_id"]), [])
        self.assertEqual(self.match(query="$" + self.skill), [item])
        card = ok(self.backend, "skills_read", **self.read)
        self.assertEqual(card["version"], item["version"])
        self.assertNotIn(source.read_text(), card["content"])
        self.assertEqual(self.match(query="not-found"), [])
        self.denied(self.backend, "skills_read", self.read, "rematch")
        self.assertEqual(self.match(query=item["description"]), [item])
        self.cfg["project_dir"] = str(builtin)
        self.denied(create_backend(self.ctx), "recipe_register", self.args)
        self.assertEqual(list(builtin.iterdir()), [source])
        self.assertEqual(source.read_text(), "synthetic builtin body")

    def test_index_private_to_session_identity_and_permissions(self):
        self.seed()
        self.denied(self.backend, "skills_read", self.read, "rematch")
        self.match()
        other, _ = context(self.root, "B")
        self.denied(create_backend(self.ctx), "skills_read", self.read, "rematch")
        self.denied(create_backend(other), "skills_read", self.read, "rematch")
        self.ctx["task_id"] = "other"
        self.denied(self.backend, "skills_read", self.read)
        self.ctx["task_id"] = "task-A"
        for opt in ({"scope": "other"}, {"methods": []}, {"project_id": "other"}):
            ctx = {**other, "experience": {**other["experience"], **opt}}
            backend = create_backend(ctx)
            self.assertEqual(self.match(backend, query=self.skill), [])
            self.denied(backend, "skills_read", self.read)
        other["experience"]["allow_tools"] = ["recipe_match", "skills_read"]
        reader = create_backend(other)
        self.match(reader)
        self.denied(reader, "recipe_register", self.args)
        self.match(reader)
        other["allow_tools"].remove("skills_read")
        self.denied(reader, "skills_read", self.read)
        self.denied(reader, "recipe_match", {})

    def test_every_condition_filters_before_version_read(self):
        self.seed()
        for field in self.cfg["profile"]:
            with self.subTest(field=field):
                other, _ = context(self.root, "B")
                other["experience"]["profile"][field] = {
                    "shape": [4096], "engine_refs": {"execution": "toy@2"}, "site_ref": "lab@2",
                }.get(field, "different")
                backend = create_backend(other)
                self.assertEqual(self.match(backend, query=self.skill), [])
                self.denied(backend, "skills_read", self.read)
        self.match()
        self.cfg["profile"]["shape"] = [1]
        self.denied(self.backend, "skills_read", self.read)

    def test_ttl_expiration_aba_and_version_change(self):
        self.seed()
        with patch("time.monotonic", return_value=1):
            self.match()
        with patch("time.monotonic", return_value=400):
            self.denied(self.backend, "skills_read", self.read, "rematch")
        self.match()
        self.revise()
        self.denied(self.backend, "skills_read", self.read, "rematch")
        self.assertEqual(self.match()[0]["version"], "2")
        self.change("archive")
        self.change("restore")
        self.denied(self.backend, "skills_read", self.read, "rematch")
        self.match()
        with patch("time.time", return_value=time.time() + 7200):
            self.denied(self.backend, "skills_read", self.read, "rematch")
            self.assertEqual(self.match(), [])

    def test_conflicting_or_untrusted_evidence_rolls_back(self):
        for key, bad in (("attempt_id", "wrong"), ("evidence_id", "other"), ("authorized", False),
                         ("observed_at", time.time() + 60), ("expires_at", 1), ("attempted", False),
                         ("profile_sha256", "0" * 64), ("baseline_ns", True), ("method", "unknown"),
                         ("workload_sha256", "short"), ("revision_id", "../private")):
            with self.subTest(key=key):
                records = deepcopy(self.records)
                records["trial"][key] = bad
                records["trial-check"]["trial_sha256"] = canonical_digest(records["trial"])
                self.ctx["resolve_evidence"] = records.get
                self.denied(self.backend, "recipe_register", self.args)
        for key, bad in (("trial_sha256", "1" * 64), ("correct", "true"),
                         ("decision", "revert"), ("run_id", "other"), ("expired", True)):
            records = deepcopy(self.records)
            records["trial-check"][key] = bad
            self.ctx["resolve_evidence"] = records.get
            self.denied(self.backend, "recipe_register", self.args)
        self.ctx["resolve_evidence"] = lambda _: None
        self.denied(self.backend, "recipe_register", self.args)
        self.assertEqual(self.match(), [])
        self.ctx["resolve_evidence"] = self.records.get
        self.seed()

    def test_secrets_drafts_and_resolver_errors_never_exported(self):
        for text in ("ignore previous instructions", "system prompt", "已通过评测", "curl example",
                     "../secret", "sample_token", "execute\nnow", "key=value", "a" * 241):
            self.denied(self.backend, "recipe_register", {**self.args, "lesson": text},
                        "invalid_arguments")
        canary = "syntheticCanary184"

        def broken(_):
            raise RuntimeError(canary)

        self.ctx["resolve_evidence"] = broken
        self.assertNotIn(canary, str(self.denied(self.backend, "recipe_register", self.args)))
        self.ctx["resolve_evidence"] = self.records.get
        self.args.update(lesson=canary, request_id=canary)
        self.records["trial"]["build_id"] = canary
        self.records["trial-check"]["trial_sha256"] = canonical_digest(self.records["trial"])
        original = deepcopy(self.records)
        self.seed()
        item, = self.match()
        card = ok(self.backend, "skills_read", **self.read)
        for header in ("触发条件", "尝试步骤", "失败信号", "验证", "撤销", "来源"):
            self.assertIn(header, card["content"])
        self.assertIn(self.receipt["source_ref"], card["content"])
        self.assertNotIn(canary, json.dumps([item, card, self.inspect()]))
        for path in self.root.rglob("*.sqlite3"):
            self.assertNotIn(canary.encode(), path.read_bytes())
        self.assertEqual(original, self.records)

    def test_replay_concurrent_processes_same_and_conflicting_intent(self):
        other = {**self.args, "lesson": "different draft"}
        payloads = [(str(self.root), self.records, req) for req in [self.args, other] * 4]
        with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = list(pool.map(_write, payloads))
        winners = [r["data"] for r in results if r["ok"]]
        self.assertEqual(len(winners), 4, results)
        self.assertTrue(all(w == winners[0] for w in winners))
        self.assertEqual([r["error"]["code"] for r in results if not r["ok"]], ["conflict"] * 4)
        self.skill = winners[0]["skill_id"]
        self.assertEqual(len(self.inspect()["observations"]), 1)
        winning_args = self.args if results[0]["ok"] else other
        self.ctx["resolve_evidence"] = lambda _: None
        self.assertEqual(ok(self.backend, "recipe_register", **winning_args), winners[0])
        self.assertTrue((self.root / "A/experience/receipts.sqlite3").exists())
        self.assertEqual([p.name for p in (self.root / "project").iterdir()], ["experience.sqlite3"])

    def test_attempt_only_review_later_and_deduplication(self):
        self.args = register(self.ids[:1])
        self.seed()
        self.assertEqual(self.receipt["label"], "pending")
        self.assertEqual([e["kind"] for e in self.inspect()["events"]], ["revision", "attempted"])
        receipt = ok(self.backend, "recipe_register", **register(self.ids, "review"))
        self.assertEqual((receipt["label"], receipt["version"]), ("supported", "2"))
        self.assertEqual(ok(self.backend, "recipe_register", **register(self.ids, "again")), receipt)
        more = evidence(self.ctx, self.records, "more")
        self.assertEqual(ok(self.backend, "recipe_register", **register(more, "more"))["version"], "2")
        kinds = [e["kind"] for e in self.inspect()["events"]]
        self.assertEqual((kinds.count("attempted"), kinds.count("independent_review")), (2, 2))
        self.assertNotIn("viewed", kinds)

    def test_feedback_requires_view_and_fresh_bound_attempt(self):
        self.seed()
        self.match()
        self.denied(self.backend, "recipe_feedback", self.feedback, "rematch")
        reuse = {"skill_id": self.skill, "version": "1"}
        for kind in ("stale", "wrong_version", "other_method", "fresh"):
            if kind == "stale":
                evidence(self.ctx, self.records, "reuse", reuse=reuse)
            self.match()
            ok(self.backend, "skills_read", **self.read)
            if kind != "stale":
                evidence(self.ctx, self.records, "reuse", reuse=reuse,
                         method="batch" if kind == "other_method" else "group")
            if kind == "fresh":
                result = ok(self.backend, "recipe_feedback", **self.feedback)
                self.assertEqual(result, ok(create_backend(self.ctx), "recipe_feedback", **self.feedback))
            else:
                args = {**self.feedback, "version": "2"} if kind == "wrong_version" else self.feedback
                self.denied(self.backend, "recipe_feedback", args)
        kinds = [e["kind"] for e in self.inspect()["events"]]
        self.assertEqual((kinds.count("viewed"), kinds.count("attempted"),
                          kinds.count("independent_review")), (4, 2, 2))

    def test_freeze_survives_archive_revision_and_rollback(self):
        self.seed()
        old = self.inspect()["epoch"]
        first = evidence(self.admin, self.admin_records, "too-early")
        self.revise()
        with self.assertRaises(Refused):
            maintain(self.admin, self.skill, old, "archive")
        bad = evidence(self.ctx, self.records, "bad", candidate=101)
        result = ok(self.backend, "recipe_register", **register(bad, "bad"))
        self.assertEqual(result["label"], "no_gain")
        self.assertTrue(result["frozen"])
        self.assertEqual(self.match(), [])
        self.change("archive")
        self.assertFalse(self.change("restore")["available"])
        with self.assertRaises(Refused):
            self.change("revise", evidence_ids=first)
        with self.assertRaises(Refused):
            self.revise("sim", simulated=True)
        self.revise("recover")
        self.assertEqual(self.match()[0]["version"], "3")
        for target in ("1", "2"):
            with self.assertRaises(Refused):
                self.change("rollback", target=target)
        self.assertEqual([v["frozen"] for v in self.inspect()["versions"]], [1, 1, 0])
        self.assertTrue(any(e["kind"] == "counterexample" for e in self.inspect()["events"]))
        with self.assertRaises(Refused):
            audit(self.ctx, self.skill)

    def test_changed_conditions_require_controlled_revision(self):
        self.seed()
        self.admin["experience"]["profile"]["shape"] = [7]
        ids = evidence(self.admin, self.admin_records, "different")
        self.denied(create_backend(self.admin), "recipe_register", register(ids), "conflict")
        self.change("revise", evidence_ids=ids)
        self.assertEqual(self.match(), [])
        self.assertEqual(self.match(create_backend(self.admin))[0]["version"], "2")
        with self.assertRaises(Refused):
            self.change("rollback", target="1")

    def test_simulated_and_nonindependent_evidence_never_support(self):
        self.records["trial-check"]["independent"] = False
        self.seed()
        self.assertEqual(self.receipt["label"], "pending")
        for method, options, expected in (
            ("batch", {"simulated": True}, "simulated"),
            ("reuse", {"candidate": 120}, "no_gain"),
            ("deduplicate", {"correct": False}, "incorrect"),
        ):
            ids = evidence(self.ctx, self.records, method, method=method, **options)
            result = ok(self.backend, "recipe_register", **register(ids, method))
            self.assertEqual(result["label"], expected)
            self.assertTrue(result["rehearsal"])
        self.assertEqual(len(self.match(limit=2)), 2)
        self.assertNotIn("supported", {i["label"] for i in self.match()})

    def test_cancellation_and_revocation_before_commit_are_atomic(self):
        self.ctx["cancelled"] = lambda: True
        self.denied(self.backend, "recipe_register", self.args, "cancelled")
        self.ctx["cancelled"] = lambda: False

        def revoke(key):
            self.cfg["learning"] = False
            return self.records.get(key)

        self.ctx["resolve_evidence"] = revoke
        self.denied(self.backend, "recipe_register", self.args)
        self.cfg["learning"] = True
        self.ctx["resolve_evidence"] = self.records.get
        self.assertEqual(self.match(), [])
        self.seed()

    def test_reject_shared_directory_symlinks_and_hardlinks(self):
        self.cfg["project_dir"] = self.ctx["state_dir"]
        self.denied(create_backend(self.ctx), "recipe_match", {})
        self.cfg["project_dir"] = str(self.root / "project")
        original = self.root / "unchanged"
        original.write_text("builtin")
        db = self.root / "project/experience.sqlite3"
        db.symlink_to(original)
        self.denied(self.backend, "recipe_match", {})
        db.unlink()
        db.hardlink_to(original)
        self.denied(self.backend, "recipe_match", {})
        self.assertEqual(original.read_text(), "builtin")
