"""Scope regression: a reviewed non-counting edit across independent attempts."""

from copy import deepcopy
import json
import random
from tempfile import TemporaryDirectory
import unittest

from agent_framework.experience import create_backend
from agent_framework.experience.curation import audit
from agent_framework.schemas import canonical_digest
from test_experience_replay import _body, _measure, context, evidence, ok


# These are the only functions timed. Never evaluate returned snippets.
def _sort_first(xs):
    return sorted(xs)[0]


def _minimum(xs):
    return min(xs)


def _measure_selection(ctx, records, values, reuse=None, corrupt=False):
    expected = values[0]
    for x in values[1:]:
        if x < expected:
            expected = x
    original, baseline_ns = _measure(_sort_first, values)
    result, candidate_ns = _measure(_minimum, values)
    if original != expected:
        raise AssertionError("invalid original")
    if corrupt:
        result += 1
    edit = canonical_digest({"before": _body(_sort_first), "after": _body(_minimum)})
    return evidence(ctx, records, "timing", "select", workload=values, reuse=reuse, edit=edit,
                    baseline=baseline_ns, candidate=candidate_ns, correct=result == expected)


def _session(root, name):
    ctx, records = context(root, name)
    cfg = ctx["experience"]
    cfg["methods"] = ["select", "batch"]
    cfg["profile"].update(task="extremum", bottleneck="full_sort",
                          engine_refs={"execution": "syntheticArray@3.2"},
                          dependencies="syntheticDependency")
    return ctx, records


class SelectionTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.producer, self.history = _session(directory.name, "author")
        self.ctx, self.records = _session(directory.name, "reader")
        self.cfg = self.ctx["experience"]
        self.values = random.Random(17).sample(range(-50000, 50000), 8192)
        self.approval = {"method": "select", "profile_sha256": canonical_digest(self.cfg["profile"]),
                         "before": ["sort", "first"], "after": ["min"]}
        self.cfg.update(allow_code=True, approved_edits=[self.approval], current={
            "revision_id": "r0", "build_id": "build-r0",
            "workload_sha256": canonical_digest({"input": self.values}),
        })

    def seed(self, *, share=True, simulated=False):
        values = random.Random(91).sample(range(-50000, 50000), 8192)
        ids = _measure_selection(self.producer, self.history, values)
        trial, review = (self.history[key] for key in ids)
        trial.update(share_code=share, simulated=simulated)
        review.update(simulated=simulated, trial_sha256=canonical_digest(trial))
        original = deepcopy(self.history)
        self.receipt = ok(create_backend(self.producer), "recipe_register", request_id="save",
                          evidence_ids=ids, lesson="syntheticDraftCanary")
        self.assertEqual(self.history, original)
        self.assertEqual(self.receipt["label"], "simulated" if simulated else "supported")
        self.assertNotEqual(trial["workload_sha256"], self.cfg["current"]["workload_sha256"])
        self.skill = self.receipt["skill_id"]
        # The reader has no resolver for the author's raw records.
        del self.history, self.producer["resolve_evidence"]
        self.backend = create_backend(self.ctx)

    def read(self):
        item, = ok(self.backend, "recipe_match", query=self.skill)["items"]
        self.assertNotIn("candidate", item)
        data = ok(self.backend, "skills_read", skill_id=item["skill_id"])
        self.assertEqual(data["version"], item["version"])
        for private in ("syntheticDraftCanary", "syntheticArray", "syntheticDependency", "计数任务"):
            self.assertNotIn(private, json.dumps(data, ensure_ascii=False))
        return data

    def feedback(self, candidate, *, corrupt=False):
        reuse = {k: candidate[k] for k in ("skill_id", "version", "candidate_id")}
        ids = _measure_selection(self.ctx, self.records, self.values, reuse, corrupt)
        self.args = {"skill_id": self.skill, "version": candidate["version"],
                     "request_id": "retest", "evidence_ids": ids}
        return ok(self.backend, "recipe_feedback", **self.args)

    def test_scoped_selection_retested_before_comparison(self):
        self.seed()
        candidate = self.read()["candidate"]
        self.assertEqual(candidate, self.read()["candidate"])
        self.assertEqual(candidate["source_ref"], self.receipt["source_ref"])
        self.assertEqual(candidate["profile_sha256"], self.approval["profile_sha256"])
        self.assertEqual((candidate["before"], candidate["after"]), ("sorted(xs)[0]", "min(xs)"))
        self.assertFalse(candidate["adoption_allowed"])
        self.assertTrue(candidate["retest_required"])
        result = self.feedback(candidate)
        self.assertTrue(result["submitted"] and result["adoption_allowed"])
        self.assertEqual(result["candidate_id"], candidate["candidate_id"])
        self.assertNotEqual(result["retested_sha256"], candidate["target_sha256"])
        self.assertNotEqual(result["source_ref"], candidate["source_ref"])
        self.cfg["approved_edits"] = []
        self.assertFalse(self.backend.call("recipe_feedback", self.args)["ok"])
        self.backend = create_backend(self.ctx)
        self.assertNotIn("candidate", self.read())
        self.assertFalse(self.backend.call("recipe_feedback", self.args)["ok"])

    def test_selection_retest_failure_freezes_and_keeps_counterexample(self):
        self.seed()
        candidate = self.read()["candidate"]
        result = self.feedback(candidate, corrupt=True)
        self.assertTrue(result["frozen"])
        self.assertFalse(result["adoption_allowed"])
        self.assertEqual(result["label"], "incorrect")
        self.assertEqual(ok(self.backend, "recipe_match")["items"], [])
        self.producer["experience"]["curate"] = True
        facts = audit(self.producer, self.skill)
        self.assertTrue(any(e["kind"] == "counterexample" and
                            e["details"]["source"] == result["source_ref"] for e in facts["events"]))

    def test_author_must_release_the_edit(self):
        self.seed(share=False)
        self.assertNotIn("candidate", self.read())

    def test_simulation_cannot_release_the_edit(self):
        self.seed(simulated=True)
        self.assertNotIn("candidate", self.read())

    def test_another_approved_edit_cannot_substitute_for_the_offer(self):
        self.cfg["approved_edits"].insert(0, {**self.approval, "before": ["sort", "last"],
                                             "after": ["max"]})
        self.seed()
        candidate = self.read()["candidate"]
        self.assertEqual(candidate["after"], "min(xs)")
        reuse = {k: candidate[k] for k in ("skill_id", "version", "candidate_id")}
        other_digest = canonical_digest({"before": "sorted(xs)[-1]", "after": "max(xs)"})
        ids = evidence(self.ctx, self.records, "other", "select", workload=self.values,
                       reuse=reuse, edit=other_digest)
        reply = self.backend.call("recipe_feedback", {"skill_id": self.skill, "version": "1",
                                                     "request_id": "wrong", "evidence_ids": ids})
        self.assertFalse(reply["ok"])

    def test_exact_policy_software_and_fresh_grant(self):
        self.seed()
        for mismatch in ({"method": "batch"}, {"profile_sha256": "0" * 64},
                         {"before": ["sort", "last"], "after": ["max"]}):
            with self.subTest(mismatch=mismatch):
                self.cfg["approved_edits"] = [{**self.approval, **mismatch}]
                self.backend = create_backend(self.ctx)
                self.assertNotIn("candidate", self.read())
        self.cfg["approved_edits"] = [self.approval]
        self.backend = create_backend(self.ctx)
        self.assertIn("candidate", self.read())
        self.cfg["profile"]["engine_refs"]["execution"] = "syntheticArray@3.3"
        self.assertFalse(self.backend.call("skills_read", {"skill_id": self.skill})["ok"])
        self.assertEqual(ok(create_backend(self.ctx), "recipe_match", query=self.skill)["items"], [])

    def test_arbitrary_fragments_and_blind_restore_are_denied(self):
        self.seed()
        for bad in ("min(xs)", ["min(xs)"], ["unknown"], ["sort", "../private"],
                    ["first", {"code": "expression"}], [], ["list"] * 5):
            with self.subTest(bad=bad):
                self.cfg["approved_edits"] = [{**self.approval, "after": bad}]
                reply = create_backend(self.ctx).call("recipe_match", {})
                self.assertFalse(reply["ok"])
                self.assertNotIn("private", str(reply))
        self.cfg["approved_edits"] = [self.approval]
        self.read()
        self.cfg["blind"] = True
        for backend in (self.backend, create_backend(self.ctx)):
            self.assertFalse(backend.call("skills_read", {"skill_id": self.skill})["ok"])
            self.assertFalse(backend.call("recipe_match", {})["ok"])
