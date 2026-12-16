"""Offline coverage for source overlays, layer accounting and frozen drivers."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from agent_framework import studio_data, task_skills
from agent_framework.pilots import unified_loop
from agent_framework.pilots.adapters.base import Workload
from agent_framework.pilots.adapters.open_eval import Food, Retrieval, SFT, Serving
from agent_framework.pilots.eval_drivers import common, resnet_food101_driver
from agent_framework.pilots.kernel_loop.materialize import _guard, explain_preflight
from agent_framework.pilots.kernel_loop.methods import select_methods
from agent_framework.pilots.source_overlay import _interface_preserved, apply_overlay, validate_targets
from agent_framework.pilots.stage_gate import LAYERS, normalize_layer, validate_director_plan
from agent_framework.task_registry import GenericWorkloadSpec


class OverlayTests(unittest.TestCase):
    target = "pkg/model.py"
    kernel = "pkg/_myinfra_kernels/fused_ops.py"
    pipeline = "_pipeline/train.py"
    original = "class Model(Base):\n    @staticmethod\n    def step(x: int = 1): return x\n"

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = self.root / "repo"
        (self.source / "pkg").mkdir(parents=True)
        (self.source / "pkg/__init__.py").touch()
        (self.source / self.target).write_text(self.original)
        self.pipe = self.root / "train.py"
        self.pipe.write_text("def train(): return 1\n")
        self.extras = {self.pipeline: self.pipe}

    def apply(self, source, dest, **patches):
        output = self.root / dest
        apply_overlay(source, dict(name="test", **patches), output, [self.target, self.pipeline],
                      package_name="pkg", extra_sources=self.extras)
        return output

    def test_scope_and_signatures(self):
        helpers = ("import triton\n@triton.jit\ndef _helper(x): return x\n"
                   "class _CustomFn(torch.autograd.Function): pass\n")
        self.assertTrue(_interface_preserved(self.original, helpers + self.original))
        self.apply(self.source, "ok", file_edits={self.target: [dict(old="class Model", new=helpers+"class Model")]})
        for old, new in (("int", "float"), ("= 1", "= 2"), ("staticmethod", "classmethod"),
                         ("Base", "Other"), ("step", "_step"), ("return x", "return x\n    def foo(): pass"),
                         ("return x", "return x\ndef __foo(): pass"), ("return x", "return x\ndef foo(): pass")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "changed public interface"):
                self.apply(self.source, "bad", file_edits={self.target: [dict(old=old, new=new)]})

    def test_kernel_creation_and_collisions(self):
        new = {self.kernel: "import triton\n@triton.jit\ndef fused(x): return x\n"}
        text = "from pkg._myinfra_kernels.fused_ops import fused\nclass Model"
        parent = self.apply(self.source, "parent", new_files=new,
                            file_edits={self.target: [dict(old="class Model", new=text)]})
        self.assertTrue((parent / self.kernel).with_name("__init__.py").is_file())
        self.assertEqual((parent / self.kernel).read_text(), new[self.kernel])
        for name in (self.kernel, "pkg/other.py", "pkg/_myinfra_kernels/__init__.py", "../bad.py"):
            with self.assertRaises(ValueError):
                self.apply(parent, "bad", new_files={name: "x = 1"})
        for text in ("", "a\0", "return", "import os", "é" * 131073):
            with self.assertRaises(ValueError):
                self.apply(self.source, "bad", new_files={self.kernel: text})
        for proposal in ({}, {"file_edits": []}, {"new_files": None}, {"new_files": new, "extra": True}):
            with self.assertRaises(ValueError):
                self.apply(self.source, "bad", **proposal)

    def test_pipeline_inheritance(self):
        text = """import torch
import PIL.Image
from torch.utils.data import DataLoader
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")
def train():
    return DataLoader(PIL.Image.open(p), num_workers=2, pin_memory=True)
"""
        parent = self.apply(self.source, "parent", file_edits={self.pipeline: [dict(old=self.pipe.read_text(), new=text)]})
        child = self.apply(parent, "child", file_edits={self.target: [dict(old="return x", new="return x+1")]})
        self.assertEqual((child / self.pipeline).read_text(), text)
        grandchild = self.apply(child, "next", file_edits={self.pipeline: [dict(old="workers=2", new="workers=3")]})
        self.assertIn("workers=3", (grandchild / self.pipeline).read_text())
        link = self.root / "link.py"
        link.symlink_to(self.pipe)
        with self.assertRaises(ValueError):
            validate_targets(self.source, [self.pipeline], "pkg", {self.pipeline: link})

    def test_runtime_authority(self):
        _guard("", "import torchvision.io\nfrom PIL import Image\nImage.open(x).convert('RGB')",
               allow_runtime_tuning=True)
        _guard("", "import custom", extra_imports=("custom",))
        edits = [dict(old="pass", new="import torch.optim")]
        self.assertIsNone(explain_preflight("pass", edits, allow_runtime_tuning=True))
        self.assertIsNone(explain_preflight("pass", edits, guard=lambda a, b: None))
        self.assertIsNotNone(explain_preflight("pass", edits))
        for code in ("import os", "import subprocess", "import sys", "open(p)", "benchmark()",
                     "x = benchmark", "judge()", "cudnn.benchmark()", "obj.open(x)",
                     "import torch\ndef f(torch): torch.set_float32_matmul_precision('high')",
                     "from PIL import Image\ndef f(Image): Image.open(x)",
                     "from .pkg._myinfra_kernels import foo", "import pkg._myinfra_kernels.__bad",
                     "getattr(x, y)", "hasattr(x, y)", "eval(x)", "compile(x)", "x='/proc/x'", "x='..'"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                _guard("", code, allow_runtime_tuning=True, allowed_package="pkg", extra_imports=("os",))
        before = "from PIL import Image as I\nI.open(p)"
        with self.assertRaises(ValueError):
            _guard(before, before.replace("from PIL", "from torch"), allow_runtime_tuning=True)

    def test_layers_in_studio(self):
        contexts = []
        work = self.root / "run"

        def reply(config, prompt, *args, **kwargs):
            ctx = json.loads(prompt.splitlines()[-1])
            if prompt.startswith(unified_loop.UNIFIED_DIRECTOR_PROMPT):
                contexts.append(ctx["layer_state"])
                branch = dict(focus="ops", hypothesis="speed", instructions="try")
                if len(contexts) == 6:
                    branch["layer"] = "hardware"
                return json.dumps(dict(action="branch", parent_id="base", reason="test",
                                       layer="logic" if len(contexts) == 6 else f"l{len(contexts)}",
                                       branches=[branch]))
            self.assertEqual(ctx["allowed_new_file_prefix"], "pkg/_myinfra_kernels/")
            self.assertEqual(ctx["layer"], f"L{len(contexts)}")
            return json.dumps(dict(name="kernel", new_files={self.kernel: "x = 1"}))

        def measure(*args):
            return dict(status="PASS", speedup=1.1, correctness_ok=True, reasons=[])

        with patch.object(unified_loop, "complete_with_retry", reply):
            summary = unified_loop.run_unified_loop(
                GenericWorkloadSpec(self.source, "pkg"), work, self.root, targets=[self.target],
                max_rounds=6, branches_per_wave=1, measure_fn=measure, snapshot_fn=lambda *a, **kw: {})
        self.assertEqual([r["layer"] for r in summary["history"]], list(LAYERS))
        self.assertEqual(contexts[-1]["unexplored_layers"], ["L6"])
        self.assertEqual(contexts[-1]["layers_tried"]["L1"], 1)
        self.assertEqual(contexts[-1]["layers_passed"]["L5"], 1)
        for name in ("summary.json", "monitor.json"):
            data = json.loads((work / name).read_text())
            self.assertEqual(data["active_layer"], "L6")
            self.assertEqual(data["layers_tried"], dict.fromkeys(LAYERS, 1))
            self.assertEqual(data["layers_passed"], data["layers_tried"])
        detail = studio_data.detail("generic", work, "session", [])
        self.assertEqual(detail["task"]["active_layer"], "L6")
        self.assertEqual(studio_data.overview([detail], [], {}, [])["layers"], dict.fromkeys(LAYERS, 1))

    def test_names_and_skills(self):
        self.assertEqual(normalize_layer("L2_SEMANTICS"), "L2")
        self.assertIsNone(normalize_layer("L2_logic"))
        with self.assertRaisesRegex(ValueError, "invalid optimization layer"):
            validate_director_plan({"layer": "L7"}, {})
        names = {x["name"] for x in task_skills.list_skill_catalog()}
        self.assertGreaterEqual(len(names), 20)
        self.assertTrue({"cuda-launch-occupancy-and-memory", "mixed-precision-and-numeric-safety",
                         "pytorch-training-pipeline-and-dataloader", "six-layer-optimization-strategy",
                         "torch-compile-and-cuda-graphs", "triton-kernel-engineering",
                         "vllm-serving-and-engine-tuning"} <= names)
        self.assertEqual(len(select_methods("optimizer", "operator")), 2)

    def test_driver_arms_and_loader(self):
        spec = Workload(self.source, self.root, self.root)
        commands = []

        def run(cmd, *, cwd, **kwargs):
            commands.append(cmd)
            (cwd / "metrics.json").write_text("{}")

        for adapter in (Food(), Retrieval(), SFT(), Serving()):
            name, = adapter.extra_sources(spec)
            self.assertIn(name, adapter.targets(spec, None))
            self.assertTrue(adapter.extra_sources(spec)[name].is_file())
        candidate = self.root / "candidate"
        path = candidate / name
        path.parent.mkdir(parents=True)
        path.write_text("import sys\nregistered = __name__ in sys.modules")
        with patch.dict(sys.modules):
            self.assertTrue(common.load_pipeline(SimpleNamespace(root=candidate, pipeline=path), "unused").registered)
        with self.assertRaises(ValueError):
            common.load_pipeline(SimpleNamespace(root=candidate, pipeline=self.pipe), "unused")
        with patch("subprocess.run", run):
            for arm, overlay in (("b1", None), ("c", candidate), ("b2", None)):
                adapter.run_arm(spec, self.root / arm, overlay)
        self.assertEqual(["--pipeline" in cmd for cmd in commands], [False, True, False])
        self.assertIn(str(path), commands[1])

    def test_untouched_weights(self):
        torch = MagicMock()
        torch.any.return_value = False
        pipeline = MagicMock()
        pipeline.run_training.side_effect = lambda model, rows, device: dict(model=model, batches=[1])
        with (patch.dict(sys.modules, torch=torch, torchvision=MagicMock(), PIL=MagicMock()),
              patch.object(resnet_food101_driver, "samples", return_value=([("x", 0)], [])),
              patch.object(resnet_food101_driver, "load_pipeline", return_value=pipeline),
              self.assertRaisesRegex(ValueError, "weights_not_updated")):
            resnet_food101_driver.run(SimpleNamespace(stage=1, data="data", device="cpu", model="model"))
