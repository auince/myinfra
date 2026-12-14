"""Trusted local adapter and delivery tests, without either live client."""

from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from agent_framework.skills_loader import (
    SkillContext, SkillGrant, SkillsBackend, audit_skills_no_leakage,
    install_skills_to_home, list_skills, read_skill,
)


KERNEL = "kernel-utilization-analysis"
GENERIC = frozenset({"action-ladder", "fusion-patterns", "tiered-profiling",
                     "measurement-and-fingerprints", "numerics-validation", KERNEL})
INFER = "l40-vllm-fast-paths"
TRAIN = "l40-trl-grpo-fast-paths"
ALL = GENERIC | {TRAIN, INFER}


class SkillTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source"
        shutil.copytree(Path(__file__).resolve().parents[1] / "skills", self.src)
        self.dst = self.root / "home" / "skills"
        self.context = SkillContext("first", "l40-frp@r1", "pilot-vllm-infer", "S4")
        self.grant = SkillGrant(self.context, ALL)
        self.api = self.backend()
        self.cli = self.backend()

    def backend(self):
        return SkillsBackend(self.src, self.context, lambda: self.grant)

    def both(self, name="skills_list", **args):
        first = self.api.call(name, args)
        self.assertEqual(first, self.cli.call(name, args))
        self.assertNotIn(str(self.root), json.dumps(first))
        return first

    def names(self):
        result = self.both()
        self.assertTrue(result["ok"], result)
        return {row["skill_id"] for row in result["data"]["skills"]}

    def switch(self, names=ALL, **changes):
        self.context = replace(self.context, **changes)
        self.grant = SkillGrant(self.context, names)
        self.api, self.cli = self.backend(), self.backend()

    def test_catalog_and_baseline(self):
        self.assertEqual(audit_skills_no_leakage(self.src, strict=True), [])
        index = json.loads((self.src / "index.json").read_text())
        self.assertEqual(index["version"], "2.0")
        self.assertEqual(len(index["skills"]), 8)
        self.assertEqual({s["name"] for s in index["skills"] if s["scope"] == "generic"}, GENERIC)
        for workload, card in (("pilot-vllm-infer", INFER), ("pilot-trl-grpo", TRAIN)):
            self.switch(workload=workload)
            self.assertEqual(self.names(), GENERIC | {card})
            for name in self.names():
                body = self.both("skills_read", skill_id=name)["data"]["content"]
                self.assertEqual(body, (self.src / name / "SKILL.md").read_text())
            self.assertIn("torch==2.13.0+cu129", body := self.both("skills_read", skill_id=card)["data"]["content"])
            self.assertIn("vllm@5df63a7203", body)
            if card == TRAIN:
                self.assertIn("trl@3dc70fba", body)

    def test_list_reads_index_only_and_details_are_lazy(self):
        calls = []
        original = Path.read_bytes

        def track(path):
            calls.append(str(path.relative_to(self.src)))
            return original(path)

        with patch.object(Path, "read_bytes", track), patch.object(Path, "read_text", side_effect=AssertionError):
            self.assertEqual(self.names(), GENERIC | {INFER})
            self.assertEqual(calls, ["index.json"] * 2)
            calls.clear()
            self.assertTrue(self.api.call("skills_read", {"skill_id": "action-ladder"})["ok"])
            self.assertEqual(calls, ["index.json", "action-ladder/SKILL.md"])
            calls.clear()
            self.assertEqual(self.both("skills_read", skill_id=TRAIN)["error"]["code"], "not_found")
            self.assertEqual(calls, ["index.json"] * 2)

    def test_no_index_no_body_scan_or_reuse(self):
        self.api.install(self.dst)
        (self.src / "index.json").unlink()
        with patch.object(Path, "read_bytes", side_effect=AssertionError), \
                patch.object(Path, "read_text", side_effect=AssertionError):
            self.assertEqual(self.both(), {"ok": False, "error": {"code": "unavailable"}})
            self.assertEqual(self.both("skills_read", skill_id=INFER), self.both())
        with self.assertRaises(ValueError):
            self.api.install(self.dst)
        self.assertFalse(self.dst.exists())
        self.assertTrue(audit_skills_no_leakage(self.src))

    def test_site_id_alone_is_not_authority(self):
        self.assertEqual(list_skills(self.src, site_id="l40-frp"), [])
        with self.assertRaises(PermissionError):
            read_skill(self.src, "tiered-profiling", site_id="l40-frp")
        self.assertEqual(install_skills_to_home(self.src, self.dst), [])
        self.assertFalse(self.dst.exists())
        for extra in (dict(site_id="l40-frp"), dict(task_id="second"), dict(scope="generic"),
                      dict(stage="S4"), dict(workload="pilot-trl-grpo"), dict(grant="all")):
            self.assertEqual(self.both(**extra)["error"]["code"], "invalid_arguments")
            self.assertEqual(self.both("skills_read", skill_id=TRAIN, **extra)["error"]["code"],
                             "invalid_arguments")

    def test_foreign_scope_and_recipe_ids(self):
        for name in ("recipe:action-ladder", "../index.json", TRAIN, "unknown"):
            self.assertEqual(self.both("skills_read", skill_id=name),
                             {"ok": False, "error": {"code": "not_found"}})
        for changes in (dict(site_id="other"), dict(stage="S3"), dict(stage="S8"),
                        dict(site_id="l40-frp@r2"), dict(workload="unknown")):
            self.switch(site_id="l40-frp", workload="pilot-vllm-infer", stage="S4")
            self.switch(**changes)
            self.assertEqual(self.names(), GENERIC)
            self.assertEqual(self.both("skills_read", skill_id=INFER)["error"]["code"], "not_found")

    def test_grant_binding_and_revocation(self):
        self.assertIn(INFER, self.names())
        for field in ("task_id", "stage", "workload", "site_id"):
            self.grant = SkillGrant(replace(self.context, **{field: "changed"}), ALL)
            self.assertEqual(self.both()["error"]["code"], "unavailable")
            self.assertEqual(self.both("skills_read", skill_id=INFER)["error"]["code"], "unavailable")
        self.grant = SkillGrant(self.context, frozenset({"action-ladder"}))
        self.assertEqual(self.names(), {"action-ladder"})
        self.assertEqual(self.both("skills_read", skill_id=INFER)["error"]["code"], "not_found")
        for self.grant in (None, SkillGrant(self.context, frozenset())):
            self.assertEqual(self.both()["error"]["code"], "unavailable")
            self.assertEqual(self.both("skills_read", skill_id="action-ladder")["error"]["code"], "unavailable")

    def test_filtered_install_replaces_previous_task_site_and_scope(self):
        (self.src / KERNEL / "scripts" / "unlisted").write_text("unlisted")
        old = self.api
        old.install(self.dst)
        self.assertFalse((self.dst / KERNEL / "scripts" / "unlisted").exists())
        self.assertTrue((self.dst / KERNEL / "scripts" / "kernel_util.py").is_file())
        self.assertTrue((self.dst / INFER / "SKILL.md").exists())
        self.switch(task_id="second", workload="pilot-trl-grpo")
        self.assertFalse(old.call("skills_list", {})["ok"])
        self.cli.install(self.dst)
        self.assertFalse((self.dst / INFER).exists())
        self.assertTrue((self.dst / TRAIN).is_dir())
        self.assertNotIn(INFER, (self.dst / "index.json").read_text())
        self.switch(site_id="other")
        self.cli.install(self.dst)
        self.assertFalse((self.dst / TRAIN).exists())
        self.switch(names=frozenset({"fusion-patterns"}))
        self.cli.install(self.dst)
        self.assertEqual({p.parent.name for p in self.dst.glob("*/SKILL.md")}, self.names())
        self.assertFalse((self.dst / KERNEL).exists())
        self.assertEqual(len(json.loads((self.dst / "index.json").read_text())["skills"]), 1)
        self.grant = None
        self.assertEqual(self.api.install(self.dst), [])
        self.assertFalse(self.dst.exists())

    def test_delivery_matches_adapter_for_subset_and_missing_script(self):
        self.cli.install(self.dst, [KERNEL])
        self.assertEqual((self.dst / KERNEL / "SKILL.md").read_text(),
                         self.both("skills_read", skill_id=KERNEL)["data"]["content"])
        index = json.loads((self.dst / "index.json").read_text())
        self.assertEqual([e["name"] for e in index["skills"]], [KERNEL])
        with self.assertRaises(PermissionError):
            self.cli.install(self.dst, [TRAIN])
        self.assertFalse(self.dst.exists())
        self.api.install(self.dst)
        (self.src / KERNEL / "scripts" / "kernel_util.py").unlink()
        self.assertEqual(self.both("skills_read", skill_id=KERNEL)["error"]["code"], "unavailable")
        with self.assertRaises(ValueError):
            self.api.install(self.dst)
        self.assertFalse(self.dst.exists())

    def test_revocation_during_call_and_install(self):
        for action in ("skills_list", "skills_read", "install"):
            grants = iter((self.grant, None))
            backend = SkillsBackend(self.src, self.context, lambda: next(grants))
            if action == "install":
                with self.assertRaises(PermissionError):
                    backend.install(self.dst)
                self.assertFalse(self.dst.exists())
            else:
                result = backend.call(action, {"skill_id": INFER} if action == "skills_read" else {})
                self.assertEqual(result, {"ok": False, "error": {"code": "unavailable"}})

    def test_index_and_card_tampering(self):
        card = self.src / "action-ladder" / "SKILL.md"
        card.write_text("unauthorized body")
        self.assertEqual(self.both("skills_read", skill_id="action-ladder")["error"]["code"], "unavailable")
        self.assertTrue(audit_skills_no_leakage(self.src))
        index = self.src / "index.json"
        data = json.loads(index.read_text())
        data["skills"][-1]["scope"] = "generic"
        data["skills"][-1]["path"] = "../other"
        index.write_text(json.dumps(data))
        self.assertEqual(self.both()["error"]["code"], "unavailable")
        self.assertEqual(self.both("skills_read", skill_id=TRAIN)["error"]["code"], "unavailable")

    def test_links_and_unmanaged_destinations(self):
        other = self.root / "unmanaged"
        other.mkdir()
        flag = other / "marker"
        flag.write_text("unrelated")
        self.dst.parent.mkdir()
        self.dst.symlink_to(other, target_is_directory=True)
        for dest in (self.dst, other, self.src, self.src.parent, self.src / "card"):
            with self.assertRaises(ValueError):
                self.api.install(dest)
        self.assertEqual(flag.read_text(), "unrelated")
        card = self.src / INFER / "SKILL.md"
        card.unlink()
        card.symlink_to(flag)
        self.assertFalse(self.both("skills_read", skill_id=INFER)["ok"])
        with self.assertRaises(ValueError):
            self.api.install(self.root / "new")
        self.assertFalse((self.root / "new").exists())
