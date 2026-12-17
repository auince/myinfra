"""Offline tests for the unified package sandbox, evaluation and wave orchestration."""

import json
import subprocess
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from agent_framework.pilots import unified_loop as loop
from agent_framework.pilots.adapters.open_eval import Food, Retrieval, SFT
from agent_framework.pilots.kernel_loop.materialize import _guard
from agent_framework.pilots.source_overlay import (
    apply_overlay, is_allowed_package_file, list_package_files, merge_overlays,
)
from agent_framework.pilots.stage_gate import PrematureStop, resolve_parent_ids, validate_director_plan
from agent_framework.task_registry import GenericWorkloadSpec


BRANCH = dict(focus="ops", hypothesis="speed", instructions="try")


def edit(name, old, new):
    return dict(name="change", file_edits={name: [dict(old=old, new=new)]})


class Sandbox(unittest.TestCase):
    def test_calls_and_delete(self):
        _guard("", "model.eval()\ndel tmp\ndel x, y")
        for code in ("eval(s)", "exec(s)", "compile(s)", "open(s)", "__import__(s)",
                     "builtins.eval(s)", "obj.exec(s)", "del obj.x", "del x, y[0]", "del __x"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                _guard("", code)
        with self.assertRaises(ValueError):
            _guard("import builtins as b", "import builtins as b\nb.eval(s)")

    def test_imports(self):
        for path in ("ultralytics/nn/modules/head.py", "nn/modules/head.py"):
            opts = dict(allowed_package="ultralytics", source_rel_path=path)
            for code in ("import ultralytics.nn", "from ultralytics.utils import f",
                         "from .foo import f", "from ..utils import f", "from ... import f"):
                _guard("", code, **opts)
            for code in ("from ....utils import x", "from . import os", "from ..sys import f",
                         "import ultralytics._myinfra_judge2", "from ultralytics import judge",
                         "import ultralytics.agent_framework", "import ultralytics2", "import pathlib"):
                with self.subTest(code=code), self.assertRaises(ValueError):
                    _guard("", code, **opts)

    def test_pipeline_permissions(self):
        opts = dict(is_pipeline=True, source_rel_path="_pipeline/run.py", allowed_package="pkg")
        _guard("", "from queue import Queue\nstream.synchronize()", **opts)
        for code in ("from .ops import run", "from queue import threading", "open(p)"):
            with self.assertRaises(ValueError):
                _guard("", code, **opts)

    def test_parents(self):
        parents = ["base", "A1", "A2"]
        plan = dict(action="branch", parent_ids=["A1", "A2"], reason="combine", branches=[BRANCH])
        validate_director_plan(plan, parents)
        self.assertEqual(resolve_parent_ids(dict(parent_id="base", merge_with="A2"), parents), ["A2"])
        for selection in (dict(parent_ids=["A1", "A2"]), dict(parent_id="A1", merge_with="A2")):
            validate_director_plan(dict(plan, branches=[dict(BRANCH, **selection)]), parents)
        for selection in (dict(parent_ids=[]), dict(parent_ids=parents), dict(parent_ids=["A2", "A2"]),
                          dict(parent_id="A1", merge_with="A1"), dict(parent_id="bad"), dict(merge_with="bad")):
            with self.assertRaises(ValueError):
                validate_director_plan(dict(plan, branches=[dict(BRANCH, **selection)]), parents)
            with self.assertRaises(ValueError):
                validate_director_plan(dict(plan, **selection), parents)

    def test_devices(self):
        rows = [dict(index=str(i), compute_cap=cap) for i, cap in enumerate(("6.1", "sm_61", "8.0"))]
        devices = loop._device_context(dict(gpus=dict(devices=rows)), range(3))
        self.assertFalse(any(d["triton_supported"] or d["bf16_tensor_cores"] for d in devices[:2]))
        self.assertTrue(devices[2]["bf16_tensor_cores"])
        self.assertEqual(loop._device_context({}, ("0",)), [])


class EvaluationTests(unittest.TestCase):
    def test_direction(self):
        spec = SimpleNamespace(max_p95_ratio=1.05)
        for adapter in (Retrieval(), Food(), SFT()):
            row = {k: 0.5 for k in (*adapter.absolute, *adapter.relative, *adapter.latency)}
            row.update(inputs="x", **{adapter.rate: 1}, **dict.fromkeys(adapter.exact, 1))
            for key in (*adapter.absolute, *adapter.relative):
                if key == "grad_norm":
                    continue
                better = 0.6 if key in adapter.absolute else 0.4
                result, reasons = adapter.compare(spec, row, dict(row, **{key: better}), row)
                self.assertFalse(reasons)
                info = result["metric_comparisons"][key]
                self.assertTrue(info["passed"])
                self.assertAlmostEqual(info["delta"], better - 0.5)
                self.assertAlmostEqual(info["relative_delta"], 2 * (better - 0.5))
                self.assertEqual(info["direction"], "higher_is_better" if better > .5 else "lower_is_better")
                _, reasons = adapter.compare(spec, row, dict(row, **{key: 1 - better}), row)
                self.assertEqual(reasons, [key + "_regression"])

    def test_spread(self):
        sft = SFT()
        row = dict(inputs="x", loss=[1], grad_norm=[1], held_out_nll=1, supervised_tokens_per_s=2,
                   **dict.fromkeys(sft.exact, 1))
        rollback = dict(row, grad_norm=[1.2], inputs="y", input_tokens=2)
        result, reasons = sft.compare(None, row, dict(row, grad_norm=[1.25]), rollback)
        self.assertEqual(reasons, ["unstable_baseline", "grad_norm_regression"])
        self.assertEqual(result["unstable_fields"], ["inputs", "input_tokens", "grad_norm"])
        self.assertFalse(result["metric_comparisons"]["grad_norm"]["passed"])
        for grad in (0, 1.31):
            self.assertIn("grad_norm_regression", sft.compare(None, row, dict(row, grad_norm=[grad]), rollback)[1])
        for grad in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sft.compare(None, row, dict(row, grad_norm=[grad]), row)


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = self.root / "source"
        (self.source / "pkg").mkdir(parents=True)
        (self.source / "pkg/__init__.py").touch()
        self.target, self.other = "pkg/model.py", "pkg/ops.py"
        (self.source / self.target).write_text("x = 1\n")
        (self.source / self.other).write_text("a = 1\nb = 2\ndef fn(): return a + b\n")
        self.pipe = "_pipeline/go.py"
        path = self.root / "go.py"
        path.write_text("def main(): return 0\n")
        self.options = dict(package_name="pkg", extra_sources={self.pipe: path})

    def apply(self, label, proposal, **kwargs):
        out = self.root / label
        apply_overlay(self.source, proposal, out, [self.target], **self.options, **kwargs)
        return out

    def test_paths_and_limits(self):
        for path in ("pkg/../a.py", "/pkg/a.py", "pkg/.git/x.py", "pkg/tests/x.py", "pkg/__pycache__/a.py",
                     "pkg/agent_framework/x.py", "pkg/_myinfra_judge1.py", "_pipeline/unlisted.py"):
            self.assertFalse(is_allowed_package_file(path, **self.options))
        (self.source / "pkg/link.py").symlink_to(self.root / "go.py")
        self.assertEqual(list_package_files(self.source, **self.options),
                         [self.pipe, "pkg/__init__.py", self.target, self.other])
        proposal = edit(self.other, "a = 1", "a = 3")
        with self.assertRaises(ValueError):
            self.apply("strict", proposal)
        with self.assertRaises(ValueError):
            self.apply("cap", dict(proposal, new_files={"pkg/_myinfra_kernels/k.py": "x=2"}),
                       allow_package_edits=True, max_files=1)
        for name, old in ((self.other, "fn()"), (self.pipe, "main()")):
            with self.assertRaisesRegex(ValueError, "interface"):
                self.apply("bad", edit(name, old, old[:-1] + "x)"), allow_package_edits=True)

    def test_package_windows(self):
        context = dict(package_name="pkg", node_id="A1")
        for name in (self.other, "../go.py", self.pipe):
            request = dict(action="read", requests=[dict(file=name, start_line=1, end_line=2)])
            with patch.object(loop, "_complete", side_effect=[request, dict(action="skip")]):
                if name == self.other:
                    loop._optimize(None, None, self.source, [self.target], context, None, 0, allow_package_reads=True)
                    self.assertIn("b = 2", context["windows"][0]["lines"])
                else:
                    with self.assertRaisesRegex(ValueError, "unapproved"):
                        loop._optimize(None, None, self.source, [self.target], context, None, 0)

    def test_merge(self):
        kernel = "pkg/_myinfra_kernels/k.py"
        left = self.apply("a", dict(edit(self.other, "a = 1", "a = 3"), new_files={kernel: "x=1"}),
                          allow_package_edits=True)
        proposal = edit(self.other, "b = 2", "b = 4")
        proposal["file_edits"].update(edit(self.pipe, "return 0", "return 1")["file_edits"])
        right = self.apply("b", proposal, allow_package_edits=True)
        out = self.root / "merged"
        info = merge_overlays(self.source, left, right, out, **self.options)
        self.assertEqual(info["merged_files"], sorted([kernel, self.other, self.pipe]))
        self.assertTrue((out / self.other).read_text().startswith("a = 3\nb = 4"))
        self.assertIn("return 1", (out / self.pipe).read_text())
        (right / self.other).write_text("a = 7\n")
        with self.assertRaisesRegex(ValueError, self.other):
            merge_overlays(self.source, left, right, self.root / "conflict", **self.options)

    def test_concurrent_planning_serial_trials_and_merge(self):
        barrier = threading.Barrier(2)
        trials = []
        contexts = []

        def reply(config, prompt, *args, **kwargs):
            body = json.loads(prompt.splitlines()[-1])
            if prompt.startswith(loop.UNIFIED_DIRECTOR_PROMPT):
                contexts.append(body)
                branches = [BRANCH, BRANCH] if len(contexts) == 1 else [dict(BRANCH, parent_ids=["A1", "A2"])]
                return json.dumps(dict(action="branch", parent_id="base", reason="test",
                                       target_files=[self.other], branches=branches))
            self.assertIn(self.other, body["sources"])
            if body["node_id"].startswith("A"):
                barrier.wait(timeout=3)
                return json.dumps(edit(self.other, "a = 1", "a = 3") if body["node_id"] == "A1"
                                  else edit(self.target, "x = 1", "x = 2"))
            self.assertIn("a = 3", body["sources"][self.other])
            self.assertIn("x = 2", body["sources"][self.target])
            return json.dumps(edit(self.other, "b = 2", "b = 5"))

        def measure(adapter, spec, root, overlay, node, label, *args):
            self.assertIs(threading.current_thread(), threading.main_thread())
            trials.append(node["node_id"])
            if node["node_id"] == "B1":
                (root / "c").mkdir()
                (root / "c/driver.log").write_text("noise\nTraceback (most recent call last):\nValueError: bad cache")
                raise subprocess.CalledProcessError(1, "driver")
            return dict(status="PASS", reasons=[], speedup=1.1, correctness_ok=True, device="cuda:0")

        with patch.object(loop, "complete_with_retry", reply):
            summary = loop.run_unified_loop(
                GenericWorkloadSpec(self.source, "pkg", devices=("0",)), self.root / "work", self.root,
                targets=[self.target, self.other], branches_per_wave=2, max_rounds=3,
                snapshot_fn=lambda *a, **kw: {}, measure_fn=measure)
        self.assertEqual(trials, ["A1", "A1", "A2", "A2", "B1"])
        self.assertEqual(len(contexts[1]["mergeable_pass_parents"]), 2)
        last = summary["history"][-1]
        self.assertEqual(last["parent_ids"], ["A1", "A2"])
        self.assertIn("ValueError: bad cache", last["traceback_excerpt"])
        self.assertNotIn("noise", last["traceback_excerpt"])

    def test_stop_after_failed_attempts(self):
        planner = loop.WavePlanner(self.root, self.root / "traces", None, 0)
        history = [dict(node_id=f"A{i}", layer="L1", gpu_attempted=True, stage1_screen=None) for i in range(6)]
        args = dict(task_id="x", history=history, hardware=[], workload={}, best_id="base", parents=["base"], slots=1)
        stop = dict(action="stop", branches=[], parent_id="base", reason="A1 unstable")
        with patch.object(loop, "complete_with_retry", return_value=json.dumps(stop)):
            with self.assertRaises(PrematureStop):
                planner.plan(**args)
            history[-1].update(layer="L5", stage1_screen=dict(status="INVALID", reasons=["unstable_baseline"]))
            with self.assertRaises(PrematureStop):
                planner.plan(**args)
            self.assertEqual(planner.layer_state()["gpu_attempted_nodes"], 6)
        stop.update(stop_kind="blocked", evidence_ids=["A5"], reason="baseline measurements diverged")
        with patch.object(loop, "complete_with_retry", return_value=json.dumps(stop)):
            history[:] = history[-1:]
            self.assertFalse(planner.plan(**args))
