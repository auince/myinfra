"""Test the real pinned catalog, including declared scripts. No GPU or API."""

import hashlib
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework import skills_loader
from agent_framework.pilots.kernel_loop import methods
from agent_framework.pilots.kernel_loop.layers import LAYERS


class MethodTests(unittest.TestCase):
    def test_replay_every_selection_from_the_reviewed_source(self):
        for layer in ["flat", *(item.key for item in LAYERS)]:
            for role in ("director", "optimizer"):
                with self.subTest(layer=layer, role=role):
                    selected = methods.select_methods(role, layer)
                    self.assertTrue(0 < len(selected) <= 2)
                    self.assertLess(len(json.dumps(selected, ensure_ascii=False)), 1200)
                    for record in selected:
                        self.assertEqual(set(record), {"skill_id", "sha256", "lines", "text"})
                        self.assertFalse(record["skill_id"].startswith("l40-"))
                        path = methods._ROOT / record["skill_id"] / "SKILL.md"
                        content = path.read_bytes()
                        self.assertEqual(hashlib.sha256(content).hexdigest(), record["sha256"])
                        first, last = record["lines"]
                        text = "\n".join(content.decode().splitlines()[first - 1 : last])
                        self.assertEqual(record["text"], text)
                        self.assertNotIn("skills/", text)
                        self.assertNotIn("GRPO", text)
                        self.assertNotIn("scripts/", text)
                        self.assertNotIn("python3", text)

    def test_different_guidance_for_coordinator_and_implementer(self):
        def body(role, layer):
            return "\n".join(r["text"] for r in methods.select_methods(role, layer))

        for layer in ["flat", *(item.key for item in LAYERS)]:
            director = body("director", layer)
            self.assertIn("frozen task's speedup rule", director)
            self.assertNotIn("SwiGLU", director)
            self.assertNotIn("register pressure", director)
            self.assertNotEqual(director, body("optimizer", layer))
        self.assertIn("drill top-down", body("director", "flat"))
        self.assertIn("idle gaps", body("optimizer", "flat"))
        self.assertIn("token-for-token", body("optimizer", "semantics"))
        self.assertIn("SwiGLU", body("optimizer", "subgraph"))
        self.assertIn("SM count", body("optimizer", "hardware"))
        self.assertIn("no benchmark or correctness verdict", body("director", "hardware"))

    def test_no_client_paths_or_ambient_site_permission(self):
        for invalid in ("", "S4", "../../skills", "l40-trl-grpo-fast-paths", None, []):
            with self.assertRaises(ValueError):
                methods.select_methods("director", invalid)
            with self.assertRaises(ValueError):
                methods.select_methods(invalid, "logic")
        with patch.object(skills_loader, "list_skills", return_value=[]) as listing:
            with self.assertRaises(PermissionError):
                methods.select_methods("optimizer", "logic")
            context = listing.call_args.kwargs["context"]
            grant = listing.call_args.kwargs["grant"]
            self.assertEqual(context.workload, "pilot-vllm-infer")
            self.assertEqual(context, grant.context)
            self.assertEqual(grant.names, {"tiered-profiling", "measurement-and-fingerprints"})

    def test_tampered_card_index_and_script_each_block_delivery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "methods"
            shutil.copytree(methods._ROOT, root)
            with patch.object(methods, "_ROOT", root):
                for name in (
                    "index.json",
                    "kernel-utilization-analysis/SKILL.md",
                    "kernel-utilization-analysis/scripts/kernel_util.py",
                ):
                    with self.subTest(name=name):
                        file = root / name
                        data = file.read_bytes()
                        self.assertTrue(methods.select_methods("optimizer", "hardware"))
                        file.write_bytes(data + b" unreviewed")
                        with self.assertRaises(ValueError):
                            methods.select_methods("optimizer", "hardware")
                        file.write_bytes(data)

    def test_catalog_rotation_and_sensitive_excerpts_fail_closed(self):
        with patch.object(skills_loader, "INDEX_SHA256", "0" * 64):
            with self.assertRaises(ValueError):
                methods.select_methods("director", "logic")
        for source in ("short", "/home/private/marker\n" * 60):
            with patch.object(skills_loader, "read_skill", return_value=source):
                with self.assertRaises((PermissionError, ValueError)) as failure:
                    methods.select_methods("director", "logic")
                self.assertNotIn("marker", str(failure.exception))
