"""Candidate mode replays synthetic CPU work; no model adjudicates adoption."""

import hashlib
import json
import random
from tempfile import TemporaryDirectory
import unittest

from agent_framework.experience import create_backend
from agent_framework.schemas import canonical_digest
from test_experience_replay import _trial, context, ok, register


EDIT = canonical_digest({"before": "{k: xs.count(k) for k in set(xs)}",
                         "after": "dict(Counter(xs))"})


class CandidateTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        producer, records = context(temporary.name, "producer")
        values = random.Random(5).choices(range(512), k=8192)
        ids, measured = _trial(producer, records, "group", values, edit=EDIT)
        self.assertTrue(measured["qualified"])
        self.original = ok(create_backend(producer), "recipe_register", **register(ids))
        self.ctx, self.records = context(temporary.name, "consumer")
        self.values = random.Random(17).choices(range(512), k=8192)
        self.cfg = self.ctx["experience"]
        self.cfg.update(allow_code=True, purpose="development", current={
            "revision_id": "r0",
            "build_id": "build-r0",
            "workload_sha256": canonical_digest({"input": self.values}),
        })
        self.skill = self.original["skill_id"]

    def read(self):
        self.backend = create_backend(self.ctx)
        item, = ok(self.backend, "recipe_match", query=self.skill)["items"]
        self.assertNotIn("candidate", item)
        result = ok(self.backend, "skills_read", skill_id=self.skill)
        self.reuse = {"skill_id": self.skill, "version": item["version"]}
        if "candidate" in result:
            self.reuse["candidate_id"] = result["candidate"]["candidate_id"]
        return result

    def feedback(self, ids):
        return self.backend.call("recipe_feedback", {
            "skill_id": self.skill, "version": "1", "request_id": "retest", "evidence_ids": ids,
        })

    def test_untested_history_is_only_a_candidate(self):
        candidate = self.read()["candidate"]
        self.assertFalse(candidate["adoption_allowed"])
        self.assertTrue(candidate["retest_required"])
        self.assertEqual(candidate["source_ref"], self.original["source_ref"])
        self.assertEqual(candidate["environment"], self.cfg["profile"])
        self.assertEqual(candidate["version"], "1")
        self.assertEqual(candidate["after"], "dict(Counter(xs))")
        self.assertFalse(self.feedback(["missing"])["ok"])
        self.read()
        ids, _ = _trial(self.ctx, self.records, "group", self.values, self.reuse, edit=EDIT)
        pending = self.feedback(ids[:1])["data"]
        self.assertEqual(pending["label"], "pending")
        self.assertFalse(pending["adoption_allowed"])

    def test_independent_current_success_and_replay_revocation(self):
        self.read()
        ids, measured = _trial(self.ctx, self.records, "group", self.values, self.reuse, edit=EDIT)
        self.assertTrue(measured["qualified"])
        result = self.feedback(ids)
        self.assertTrue(result["data"]["submitted"])
        self.assertTrue(result["data"]["adoption_allowed"])
        self.assertEqual(self.feedback(ids), result)
        self.assertNotEqual(result["data"]["source_ref"], self.original["source_ref"])
        self.assertEqual(result["data"]["candidate_id"], self.reuse["candidate_id"])
        self.records.pop(ids[-1])
        self.assertFalse(self.feedback(ids)["ok"])
        self.cfg["blind"] = True
        self.assertFalse(self.feedback(ids)["ok"])
        self.backend = create_backend(self.ctx)
        self.assertFalse(self.feedback(ids)["ok"])

    def test_matched_but_incorrect_retest_retires_history(self):
        self.read()
        ids, measured = _trial(self.ctx, self.records, "group", self.values,
                               self.reuse, inject=True, edit=EDIT)
        self.assertFalse(measured["correct"])
        result = self.feedback(ids)["data"]
        self.assertFalse(result["adoption_allowed"])
        self.assertEqual(result["label"], "incorrect")
        self.assertTrue(result["frozen"])
        self.assertEqual(ok(self.backend, "recipe_match")["items"], [])

    def test_no_implicit_code_access_or_condition_override(self):
        for opt in ({"allow_code": False}, {"allow_code": "true"}):
            with self.subTest(opt=opt):
                self.cfg.update(allow_code=True, purpose="development")
                self.cfg.update(opt)
                result = self.read()
                self.assertNotIn("candidate", result)
                self.assertNotIn("Counter", result["content"])
        self.cfg.update(allow_code=True, purpose="development")
        self.cfg["profile"]["engine_refs"]["execution"] = "toy@2"
        self.assertEqual(ok(create_backend(self.ctx), "recipe_match", query=self.skill)["items"], [])

    def test_origin_must_release_that_specific_verified_change(self):
        for altered in ({"share_code": False}, {"edit_sha256": "0" * 64}):
            with self.subTest(altered=altered), TemporaryDirectory() as directory:
                producer, records = context(directory, "origin")
                ids, _ = _trial(producer, records, "group", self.values, edit=EDIT)
                records[ids[0]].update(altered)
                records[ids[1]]["trial_sha256"] = canonical_digest(records[ids[0]])
                ok(create_backend(producer), "recipe_register", **register(ids))
                self.ctx, self.records = context(directory, "consumer")
                self.ctx["experience"].update(allow_code=True, purpose="development",
                                              current=self.cfg["current"])
                self.assertNotIn("candidate", self.read())

    def test_cost_regression_and_cached_permission_cannot_adopt(self):
        self.read()
        ids, _ = _trial(self.ctx, self.records, "group", self.values, self.reuse, edit=EDIT)
        self.records[ids[0]]["candidate_ns"] = self.records[ids[0]]["baseline_ns"] + 1
        self.records[ids[1]].update(decision="revert", trial_sha256=canonical_digest(self.records[ids[0]]))
        result = self.feedback(ids)["data"]
        self.assertFalse(result["adoption_allowed"])
        self.assertEqual(result["label"], "no_gain")
        self.assertTrue(result["frozen"])
        self.cfg["allow_code"] = False
        self.assertFalse(self.feedback(ids)["ok"])

    def test_wrong_change_attempt_software_or_input_cannot_adopt(self):
        for field, value in (("candidate_id", "other"), ("version", "2"),
                             ("skill_id", "builtin"), ("edit_sha256", "0" * 64),
                             ("revision_id", "other"), ("build_id", "other"),
                             ("workload_sha256", "0" * 64), ("attempt_id", "other")):
            with self.subTest(field=field):
                self.read()
                ids, _ = _trial(self.ctx, self.records, "group", self.values,
                                self.reuse.copy(), edit=EDIT)
                trial = self.records[ids[0]]
                if field in self.reuse:
                    trial["reuse"][field] = value
                else:
                    trial[field] = value
                self.records[ids[1]]["trial_sha256"] = canonical_digest(trial)
                self.assertFalse(self.feedback(ids)["ok"])

    def test_target_drift_and_simulated_retest(self):
        self.read()
        ids, _ = _trial(self.ctx, self.records, "group", self.values, self.reuse, edit=EDIT)
        self.cfg["current"]["build_id"] = "new"
        self.assertFalse(self.feedback(ids)["ok"])
        self.cfg["current"]["build_id"] = "build-r0"
        self.read()
        ids, _ = _trial(self.ctx, self.records, "group", self.values, self.reuse, edit=EDIT)
        self.records[ids[1]]["simulated"] = True
        reply = self.feedback(ids)["data"]
        self.assertEqual(reply["label"], "simulated")
        self.assertFalse(reply["adoption_allowed"])

    def test_missing_purpose_blind_and_revoked_feedback(self):
        for purpose in (None, "blind", "evaluation"):
            self.cfg.pop("purpose", None)
            if purpose:
                self.cfg["purpose"] = purpose
            self.assertFalse(create_backend(self.ctx).call("recipe_match", {})["ok"])
        self.cfg["purpose"] = "development"
        self.ctx["allow_tools"].remove("recipe_feedback")
        self.assertNotIn("candidate", self.read())

    def test_service_scoped_fields_reauthorization_and_new_build(self):
        # Service composition may inject allow_tools inside experience only.
        self.cfg["allow_tools"] = self.ctx.pop("allow_tools")
        self.backend = create_backend(self.ctx)

        def lookup():
            item, = ok(self.backend, "recipe_match", query=self.skill, limit=20)["items"]
            self.assertEqual(item["skill_id"], self.skill)
            self.assertEqual(item["version"], "1")
            return ok(self.backend, "skills_read", skill_id=item["skill_id"])["candidate"]

        def digest(obj):
            return hashlib.sha256(json.dumps(obj, separators=(",", ":")).encode()).hexdigest()

        first = lookup()
        again = lookup()
        self.assertEqual(first, again)
        self.assertEqual(first["profile_sha256"], canonical_digest(self.cfg["profile"]))
        self.assertEqual(first["target_sha256"], digest({
            "build_id": "build-r0", "revision_id": "r0",
            "workload_sha256": self.cfg["current"]["workload_sha256"],
        }))
        self.assertEqual(first["edit_sha256"], digest({"after": first["after"], "before": first["before"]}))
        reuse = {key: first[key] for key in ("skill_id", "version", "candidate_id")}
        ids, _ = _trial(self.ctx, self.records, "group", self.values, reuse, edit=EDIT)
        receipt = self.feedback(ids)["data"]
        self.assertTrue(receipt["submitted"] and receipt["adoption_allowed"])
        self.assertEqual(receipt["candidate_id"], first["candidate_id"])
        self.assertEqual(receipt["retested_sha256"], self.records[ids[1]]["retested_sha256"])
        self.assertNotEqual(receipt["retested_sha256"], first["target_sha256"])

    def test_only_normal_check_of_current_timing_and_new_build_can_authorize(self):
        for field, value in (("mode", "quick"), ("timing_id", "wrong"),
                             ("retested_sha256", "f" * 64), ("mode", None),
                             ("revision_id", "r0"), ("build_id", "build-r0"),
                             ("workload_sha256", "f" * 64)):
            with self.subTest(field=field):
                self.read()
                ids, _ = _trial(self.ctx, self.records, "group", self.values, self.reuse, edit=EDIT)
                trial, review = (self.records[key] for key in ids)
                if field in self.cfg["current"]:
                    trial[field] = value
                    review["trial_sha256"] = canonical_digest(trial)
                    review["retested_sha256"] = canonical_digest({k: trial[k] for k in self.cfg["current"]})
                elif value is None:
                    for k in ("mode", "timing_id", "retested_sha256"):
                        del review[k]
                else:
                    review[field] = value
                self.assertFalse(self.feedback(ids)["ok"])
