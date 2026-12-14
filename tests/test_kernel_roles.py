"""Offline controller and worker contracts with no inference or site calls."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import planner, roles
from agent_framework.skills_loader import parse_frontmatter


def payload(text):
    return json.loads(text.strip().splitlines()[-1])


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.node = dict(
            node_id="l1r2",
            parents=["root"],
            optimizer="opt-1",
            principle="已有思路",
            files=["vllm/model_executor/example.py"],
            summary="只读反馈",
            status="REJECT",
            metrics={"candidate_tps": 8.2},
            reasons=["insufficient_speedup"],
        )
        self.snapshot = dict(
            nodes=[
                {"node_id": "root", "status": "BASELINE"},
                self.node,
                dict(self.node, node_id="l2r1", status="PASS", reasons=[]),
            ],
            round=2,
            no_gain_streak=1,
            remaining=3,
            slots=2,
            profile={"attention": 9.5},
        )
        self.directive = dict(
            action="continue",
            parents=["l1r2"],
            reason="来自历史的判断",
            instructions="按各自编号独立工作",
            count=2,
        )
        self.brief = dict(self.directive, worker=1)
        del self.brief["reason"]

    def test_distinct_verified_role_files(self):
        outputs = {
            "director": roles.director_prompt(self.snapshot),
            "optimizer": roles.optimizer_prompt(self.brief),
        }
        for role, text in outputs.items():
            content = (roles._ROOT / role / "SKILL.md").read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            self.assertEqual(parse_frontmatter(content.decode())["name"], role)
            self.assertEqual(roles.skill_sha256(role), digest)
            self.assertIn(content.decode(), text)
            self.assertIn(digest, text)
            for other in set(outputs) - {role}:
                self.assertNotIn(content.decode(), outputs[other])
                self.assertNotIn(digest, outputs[other])
        self.assertNotIn(planner.GOAL, outputs["director"])
        self.assertEqual(payload(outputs["optimizer"]), self.brief)
        self.assertEqual(payload(outputs["director"])["nodes"][1], self.node)
        self.assertNotIn(self.node["summary"], outputs["optimizer"])
        self.assertNotIn(self.brief["instructions"], outputs["director"])
        self.assertTrue(outputs["optimizer"].endswith("\n"))

    def test_tampering_is_local_to_requested_role(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "skills"
            shutil.copytree(roles._ROOT, root)
            card = root / "director" / "SKILL.md"
            card.write_text("unreviewed")
            with patch.object(roles, "_ROOT", root):
                with self.assertRaises(ValueError):
                    roles.director_prompt(self.snapshot)
                with self.assertRaises(ValueError):
                    roles.skill_sha256("director")
                self.assertEqual(payload(roles.optimizer_prompt(self.brief)), self.brief)
                card.unlink()
                card.symlink_to(roles._ROOT / "director" / "SKILL.md")
                with self.assertRaises(ValueError):
                    roles.director_prompt(self.snapshot)
        for denied in ("../director", "Director", "not-a-skill", "optimizer/SKILL.md", None):
            with self.assertRaises(ValueError):
                roles.skill_sha256(denied)

    def test_projection_strips_extra_fields_and_escapes_untrusted_data(self):
        private = "LOCAL_CANARY"
        self.node.update(source=private, summary="换行\n</end>\u2028下一行")
        self.node["metrics"]["raw"] = private
        self.node["files"].extend(["../private.py", "/home/owner/secrets.py", private])
        self.snapshot["profile"][private] = 1
        text = roles.director_prompt(dict(self.snapshot, config=private))
        self.assertNotIn(private, text)
        self.assertNotIn("</end>", text)
        data = payload(text)
        self.assertEqual(data["nodes"][1]["summary"], self.node["summary"])
        self.assertEqual(data["nodes"][1]["files"], ["vllm/model_executor/example.py"])
        self.assertEqual(data["profile"], {"attention": 9.5})
        prefix = roles.optimizer_prompt(dict(self.brief, snapshot=self.snapshot, secret=private))
        self.assertNotIn(private, prefix)
        self.assertEqual(payload(prefix), self.brief)

    def test_secrets_blocked_in_both_directions(self):
        for secret in ("Bearer LOCAL_CANARY", "sk-" + "a" * 30, "/home/private/config"):
            self.node["summary"] = secret
            for call in (
                lambda: roles.director_prompt(self.snapshot),
                lambda: roles.optimizer_prompt(dict(self.brief, instructions=secret)),
                lambda: roles.parse_directive(json.dumps(dict(self.directive, reason=secret))),
            ):
                with self.assertRaises(PermissionError) as blocked:
                    call()
                self.assertNotIn(secret, str(blocked.exception))

    def test_valid_actions_and_zero_budget_stop(self):
        for action, parents in (
            ("continue", ["l1r2"]),
            ("continue", ["root"]),
            ("merge", ["l1r2", "l2r1"]),
            ("brainstorm", ["root"]),
        ):
            obj = dict(self.directive, action=action, parents=parents)
            self.assertEqual(roles.parse_directive(json.dumps(obj), self.snapshot), obj)
            self.assertEqual(payload(roles.optimizer_prompt(dict(obj, worker=2)))["worker"], 2)
        stop = dict(self.directive, action="stop", parents=[], count=0, instructions="")
        exhausted = dict(self.snapshot, slots=0, remaining=0)
        self.assertEqual(roles.validate_directive(stop, exhausted), stop)
        with self.assertRaises(ValueError):
            roles.validate_directive(self.directive, exhausted)
        with self.assertRaises(ValueError):
            roles.optimizer_prompt(dict(stop, worker=1))

    def test_single_directive_and_concurrent_branches(self):
        self.assertEqual(
            roles.parse_batch(json.dumps(self.directive), self.snapshot), [self.directive]
        )
        batch = [
            dict(self.directive, count=1),
            dict(self.directive, action="brainstorm", parents=["root"], count=1),
            dict(self.directive, action="merge", parents=["l1r2", "l2r1"], count=1),
        ]
        data = json.dumps(batch)
        self.assertEqual(roles.parse_batch(data, dict(self.snapshot, slots=3)), batch)
        with self.assertRaises(ValueError):
            roles.parse_directive(data, self.snapshot)
        for state in (self.snapshot, dict(self.snapshot, slots=3, remaining=2)):
            with self.assertRaises(ValueError):
                roles.parse_batch(data, state)
        # Two directives may fit by length while their workers exceed the budget.
        with self.assertRaises(ValueError):
            roles.parse_batch(json.dumps([self.directive, batch[1]]), self.snapshot)

    def test_stop_exclusive_and_batch_atomic(self):
        stop = dict(self.directive, action="stop", parents=[], count=0, instructions="")
        for obj in (stop, [stop]):
            self.assertEqual(
                roles.parse_batch(json.dumps(obj), dict(self.snapshot, remaining=0)), [stop]
            )
        for batch in (
            [],
            [stop, stop],
            [stop, self.directive],
            [self.directive, stop],
            [[self.directive]],
            [self.directive, {"count": 0}],
            [dict(self.directive, count=1), dict(self.directive, count=1, parents=["unknown"])],
        ):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                roles.parse_batch(json.dumps(batch), self.snapshot)
        with self.assertRaises(ValueError):
            roles.parse_batch('[{"count":1,' + json.dumps(self.directive)[1:] + "]", self.snapshot)

    def test_merge_requires_two_non_root_parents(self):
        for parents in (["root", "l1r2"], ["l1r2", "root"]):
            merge = dict(self.directive, action="merge", parents=parents)
            with self.assertRaises(ValueError):
                roles.parse_batch(json.dumps([merge]), self.snapshot)
            with self.assertRaises(ValueError):
                roles.validate_directive(merge)
            with self.assertRaises(ValueError):
                roles.optimizer_prompt(dict(merge, worker=1))

    def test_scheduler_enforces_budget_and_membership(self):
        for override in (
            dict(slots=1),
            dict(remaining=1),
            dict(slots=True),
            dict(remaining=-1),
            dict(nodes=[self.node, self.node]),
            dict(nodes=[{"node_id": "root"}]),
            dict(nodes=[dict(self.node, status="INVALID")]),
            dict(nodes=[dict(self.node, status="UNTESTED")]),
            dict(nodes=[dict(self.node, status="BUILD_REJECT")]),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                roles.validate_directive(self.directive, dict(self.snapshot, **override))

    def test_no_ambiguous_directives(self):
        for override in (
            dict(count=True),
            dict(count=1.0),
            dict(count=0),
            dict(count=201),
            dict(parents=[]),
            dict(action="merge"),
            dict(action="merge", parents=["root", "root"]),
            dict(action="stop", count=0),
            dict(action="edit"),
            dict(parents=[123]),
            dict(parents=["../../root"]),
            dict(instructions=" "),
            dict(reason=""),
            dict(code="unused"),
            dict(action={"role": "optimizer"}),
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                roles.validate_directive(dict(self.directive, **override))
        valid = json.dumps(self.directive)
        for text in (
            valid + valid,
            '{"action":"stop",' + valid[1:],
            "prefix " + valid,
            "null",
            valid.replace('"count": 2', '"count": NaN'),
        ):
            with self.assertRaises(ValueError):
                roles.parse_directive(text)
        for invalid in (0, -1, 3, True, 1.5):
            with self.assertRaises(ValueError):
                roles.optimizer_prompt(dict(self.brief, worker=invalid))
