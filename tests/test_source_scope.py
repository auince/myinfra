"""Explicit source permissions must survive planning, tool calls and materialization."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_framework.pilots.source_overlay import SourceScope, _interface_preserved
from agent_framework.pilots import unified_loop as loop
from agent_framework.pilots.transformers_loop import evaluator, loop as tf
from agent_framework.task_registry import GenericWorkloadSpec, TaskAdapter


class SourceScopeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.repo = self.root / "checkout"
        self.calls = []
        self.default = tf.DEFAULT_TARGETS
        self.other = "transformers/other.py"
        self.window = "transformers/window.py"
        self.new = "transformers/_myinfra_kernels/op.py"
        for name in (*self.default, self.other, self.window, "transformers/__init__.py"):
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("def step(x):\n    return x * 1\n")
        (self.repo / self.other).write_text("def hidden(x):\n    return x * 1\n")
        (self.repo / self.window).write_text("def window(x):\n    return x * 1\n")
        self.generic = GenericWorkloadSpec(self.repo, "transformers", run_arm_fn=Mock(), judge_bcb_fn=Mock())
        self.tf = evaluator.TransformersWorkloadSpec("", "", str(self.repo), min_free_mem_mib=0)
        self.adapter = TaskAdapter()
        self.adapter.default_targets = self.default
        self.enterContext(patch.object(tf, "record_run_snapshot", return_value={}))
        self.enterContext(patch.object(loop, "complete_with_retry", self.reply))

    def test_catalog_round_robin_and_restricted_scope(self):
        target = "transformers/models/target.py"
        (self.repo / "transformers/models").mkdir(parents=True, exist_ok=True)
        for index in range(200):
            path = self.repo / f"transformers/models/model_{index:03}.py"
            path.write_text("")
        (self.repo / target).write_text("")
        others = ["transformers/alpha/a.py", "transformers/beta/b.py",
                  "transformers/deep/nested/c.py"]
        for name in others:
            path = self.repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")
        extra_path = self.root / "pipeline.py"
        extra_path.write_text("")
        extras = {"_pipeline/pipeline.py": extra_path}
        targets = [target, target]
        scope = SourceScope(self.repo, "transformers", targets, restricted=False, extra_sources=extras)
        self.assertEqual(scope.package_files[:2], [target, *extras])
        self.assertEqual(len(scope.package_files), 160)
        self.assertEqual(len(set(scope.package_files)), 160)
        self.assertTrue(set(others).issubset(scope.package_files))
        self.assertEqual(scope.package_files[2], "transformers/models/model_000.py")
        restricted = SourceScope(self.repo, "transformers", targets, restricted=True, extra_sources=extras)
        self.assertEqual(restricted.package_files, [target])
        self.assertEqual(restricted.allowed_files, frozenset([target]))

    def test_private_module_helper_signature_can_change(self):
        before = "def _forward_kernel(x, unused):\n    return x\n"
        after = "def _forward_kernel(x):\n    return x\n"
        self.assertTrue(_interface_preserved(before, after))
        self.assertFalse(_interface_preserved(
            "def forward(x, unused):\n    return x\n",
            "def forward(x):\n    return x\n"))
        self.assertFalse(_interface_preserved(
            "class Kernel:\n    def __call__(self, x, unused):\n        return x\n",
            "class Kernel:\n    def __call__(self, x):\n        return x\n"))

    def reply(self, config, prompt, *args, **kwargs):
        body = json.loads(prompt.splitlines()[-1])
        self.calls.append(body)
        if "node_id" in body:
            if self.action == "read" or self.action == "open" and not body["windows"]:
                return json.dumps(dict(action="read", file=self.window, start_line=1, end_line=2))
            changes = {} if self.action == "new" else {self.other: [dict(old="x * 1", new="x")]}
            additions = {} if self.action == "edit" else {self.new: "tile = 1\n"}
            return json.dumps(dict(name="trial", file_edits=changes, new_files=additions))
        if not body["inspect_results"]:
            return json.dumps(dict(action="inspect", reason="source", queries=[
                dict(tool="query_source_window", file=n) for n in (self.default[0], self.other)]))
        branch = dict(focus=self.other, hypothesis="simplify", instructions="try", target_files=[self.other])
        return json.dumps(dict(action="branch", parent_id="base", reason="scope",
                               target_files=[self.other], branches=[branch]))

    def exercise(self, pilot, action):
        self.action = action
        self.calls.clear()
        work = self.root / f"{pilot}-{action}"
        options = dict(max_rounds=1, branches_per_wave=1, config_dir=self.root)
        if action != "open":
            # Identical to the adapter defaults. The caller's explicit choice is what matters.
            options["targets"] = self.default
        measure = Mock(side_effect=ValueError("end of offline test"))
        if pilot == "tf":
            with patch.object(tf, "evaluate_transformers_bcb", measure):
                result = tf.run_transformers_loop(self.tf, work, **options)
        else:
            with patch.object(self.adapter, "_preflight"):
                spec, prepared = self.adapter.prepare(dict(options, spec=self.generic), work)
            result = self.adapter.run_loop(spec, work_dir=work, **prepared, measure_fn=measure,
                                           snapshot_fn=lambda *a, **kw: {})
        return result["history"][0], measure

    def test_explicit_scope_limits_catalog_inspector_optimizer_and_overlay(self):
        for pilot in ("unified", "tf"):
            for action in ("read", "edit", "new"):
                with self.subTest(pilot=pilot, action=action):
                    row, measure = self.exercise(pilot, action)
                    measure.assert_not_called()
                    self.assertEqual(row["status"], "INVALID")
                    self.assertIsNone(row["stage1_screen"])
                    self.assertEqual(self.calls[1]["inspect_results"][1]["error"], "ValueError")
                    self.assertIn("def step", self.calls[1]["inspect_results"][0]["result"]["text"])
                    for context in self.calls:
                        self.assertEqual(context["package_files"], list(self.default))
                        self.assertNotIn("allowed_new_file_prefix", context)
                        self.assertNotIn("def hidden", json.dumps(context))
                        self.assertNotIn("def window", json.dumps(context))
                        if "node_id" in context:
                            self.assertEqual(list(context["sources"]), list(self.default))
                            self.assertEqual(context["target_files"], list(self.default))

    def test_implicit_defaults_preserve_package_reads_edits_and_new_modules(self):
        for pilot in ("unified", "tf"):
            with self.subTest(pilot=pilot):
                _, measure = self.exercise(pilot, "open")
                measure.assert_called_once()
                self.assertIn(self.other, self.calls[0]["package_files"])
                self.assertIn("def hidden", self.calls[1]["inspect_results"][1]["result"]["text"])
                self.assertIn("def hidden", self.calls[-1]["sources"][self.other])
                self.assertIn("def window", self.calls[-1]["windows"][0]["lines"])
                self.assertTrue(self.new.startswith(self.calls[-1]["allowed_new_file_prefix"]))
