"""Offline coverage for source overlays, layer accounting and frozen drivers."""

import hashlib
import json
import os
import shutil
import subprocess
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
from agent_framework.pilots.grpo_loop import loop as grpo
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
        self.enterContext(patch("agent_framework.pilots.worker_launch._gpu_inventory",
                                return_value=[(f"GPU-abc{i}", str(i)) for i in range(8)]))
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
                      package_name="pkg", extra_sources=self.extras, allow_package_edits=True)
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

    def test_replay_steps_apply_to_parent_including_new_kernel(self):
        work = self.root / "run"
        branch = dict(focus="ops", hypothesis="speed", instructions="try")
        replies = [
            dict(action="branch", parent_id="base", reason="test", branches=[branch]),
            dict(name="parent", file_edits={self.target: [dict(old="return x", new="return x+1")]}),
            dict(action="branch", parent_id="A1", reason="test", branches=[branch]),
            dict(name="child", file_edits={self.target: [dict(old="return x+1", new="return x+2")]},
                 new_files={self.kernel: "def fused(x): return x"}),
        ]
        with patch.object(unified_loop, "complete_with_retry", side_effect=map(json.dumps, replies)):
            summary = unified_loop.run_unified_loop(
                GenericWorkloadSpec(self.source, "pkg"), work, self.root, max_rounds=2, branches_per_wave=1,
                measure_fn=lambda *a: dict(status="PASS", speedup=1.1, correctness_ok=True, reasons=[]),
                snapshot_fn=lambda *a, **kw: {})
        replay = shutil.copytree(self.source, self.root / "replay")
        self.assertEqual([r["node_id"] for r in summary["history"]], ["A1", "B1"])
        for row in summary["history"]:
            root = work / row["node_id"]
            step = json.loads((root / "replay_step.json").read_bytes())
            self.assertEqual(step["schema"], "myinfra-replay-step/v1")
            for key in ("task_id", "node_id", "parent_ids", "layer", "round", "wave"):
                self.assertEqual(step[key], row[key])
            self.assertEqual(step["proposal_sha256"], hashlib.sha256((root / "proposal.json").read_bytes()).hexdigest())
            for name in step["modified_files"]:
                path = replay / name
                digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
                self.assertEqual(step["files"][name]["before_sha256"], digest)
            subprocess.run(["git", "apply", root / "patch.diff"], cwd=replay, check=True, capture_output=True)
            for name in step["modified_files"]:
                data = (replay / name).read_bytes()
                self.assertEqual(data, (root / "overlay" / name).read_bytes())
                self.assertEqual(step["files"][name]["after_sha256"], hashlib.sha256(data).hexdigest())
        self.assertEqual(set(step["modified_files"]), {self.target, self.kernel, "pkg/_myinfra_kernels/__init__.py"})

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

    def test_director_retries_in_same_wave(self):
        valid = dict(action="branch", parent_id="base", reason="test",
                     branches=[dict(focus="ops", hypothesis="speed", instructions="try")])
        for i, malformed in enumerate(("{", json.dumps(dict(valid, parent_id="unknown")))):
            traces = self.root / f"traces{i}"
            traces.mkdir()
            planner = unified_loop.WavePlanner(self.root, traces, None, 0)
            with patch.object(unified_loop.transport, "complete",
                              side_effect=[malformed, json.dumps(valid)]) as complete:
                self.assertTrue(planner.plan(task_id="task", history=[], hardware=[], workload={},
                                             best_id="base", parents=["base"], slots=1))
            first, second = complete.call_args_list
            self.assertEqual(first.args[2], traces / "director_0001")
            self.assertEqual(second.args[2], traces / "director_0001_attempt_2")
            ctx = json.loads(second.args[1].splitlines()[-1])
            self.assertEqual((ctx["wave"], ctx["attempt"]), (1, 2))
            self.assertTrue(ctx["retry_feedback"])
            self.assertEqual(planner.pending, valid["branches"])

    def test_director_failure_streak_and_immediate_errors(self):
        history = []
        for wave in range(1, 6):
            if wave == 3:
                history.append(dict(reasons=[]))
            row, fatal = unified_loop.planning_failure("task", history, wave, ValueError("bad plan"))
            self.assertEqual(fatal, "director_failed" if wave == 5 else None)
            history.append(row)
        permanent = unified_loop.transport.TransportError(next(iter(unified_loop.transport.PERMANENT_ERRORS)))
        self.assertEqual(unified_loop.planning_failure("task", [], 1, permanent)[1], "provider_failed")
        for error in (permanent, unified_loop._Expired()):
            request = MagicMock(side_effect=error)
            with self.assertRaises(type(error)):
                unified_loop.request_decision(request, {}, [])
            request.assert_called_once()

    def test_layer_depth(self):
        branch = dict(focus="ops", hypothesis="speed", instructions="try")
        plan = dict(action="branch", parent_id="base", reason="test", layer="L2", branches=[branch] * 3)
        edit = json.dumps(dict(name="kernel", new_files={self.kernel: "x = 1"}))
        replies = [json.dumps(plan), "{}", edit, edit]
        results = [dict(status="REJECT", speedup=1.05, correctness_ok=True, reasons=["insufficient_speedup"]),
                   dict(status="REJECT", speedup=1.05, correctness_ok=False, reasons=["quality_regression"])]
        with patch.object(unified_loop, "complete_with_retry", side_effect=replies):
            summary = unified_loop.run_unified_loop(
                GenericWorkloadSpec(self.source, "pkg"), self.root / "depth", self.root,
                max_rounds=3, branches_per_wave=3, measure_fn=MagicMock(side_effect=results),
                snapshot_fn=lambda *a, **kw: {})
        self.assertEqual([r["status"] for r in summary["history"]], ["INVALID", "REJECT", "REJECT"])
        self.assertEqual(summary["layers_evaluated"], dict(dict.fromkeys(LAYERS, 0), L2=2))
        self.assertEqual(summary["layers_near_miss"], dict(dict.fromkeys(LAYERS, 0), L2=1))
        self.assertNotIn("min_evals_per_layer", summary)

    def test_runtime_compile_and_indexing(self):
        for code in ("import torch\ntorch.compile(model)", "import torch as t\nt.compile(model)", "x[i]"):
            _guard("", code, allow_runtime_tuning=True)
        _guard("", "import torch\ntorch.compile(model)")
        for code in ("compile(x)", "from builtins import compile", "foo.compile()",
                     "import torch\ndef f(torch): torch.compile(model)", "import torch\nf = torch.compile",
                     "x.__getitem__(i)"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                _guard("", code, allow_runtime_tuning=True)

    def test_queue_pipeline_scope(self):
        for code in ("import queue\nq = queue.Queue()", "from queue import Queue, Empty",
                     "from queue import SimpleQueue, LifoQueue, PriorityQueue, Full"):
            _guard("", code, allow_runtime_tuning=True, is_pipeline=True)
            for runtime, pipeline in ((True, False), (False, True), (False, False)):
                with self.assertRaises(ValueError):
                    _guard("", code, allow_runtime_tuning=runtime, is_pipeline=pipeline)
        with self.assertRaises(ValueError):
            _guard("", "from queue import threading", allow_runtime_tuning=True, is_pipeline=True)
        with self.assertRaises(ValueError):
            self.apply(self.source, "queue_kernel", new_files={self.kernel: "import queue"})

    def test_short_arm_tmpdir(self):
        spec = Workload(self.source, self.source, self.source, stage=2)
        raw_parent = Path(self.enterContext(TemporaryDirectory(dir="/tmp"))) / "short"
        parent = raw_parent.resolve()
        for fail in (False, True):
            work = self.root / ("w" * 70) / str(fail)
            expected = parent / f"myi_{hashlib.sha256(os.fsencode(work)).hexdigest()[:10]}"

            def run(cmd, *, env, cwd, **kwargs):
                self.assertEqual(env["TMPDIR"], str(expected))
                self.assertLessEqual(len(env["TMPDIR"]), 64)
                self.assertEqual(expected.stat().st_mode & 0o777, 0o700)
                self.assertEqual(env["HOME"], str(work))
                self.assertEqual(env["XDG_CACHE_HOME"], str(work / "xdg"))
                end = cmd.index("--")
                self.assertEqual(cmd[end - 3:end], ["--bind", str(expected), str(expected)])
                (expected / "child").touch()
                if fail:
                    raise subprocess.CalledProcessError(1, cmd)
                (cwd / "metrics.json").write_text("{}")

            with patch.dict(os.environ, TMPDIR=str(raw_parent)), patch("subprocess.run", run):
                if fail:
                    with self.assertRaises(subprocess.CalledProcessError):
                        Food().run_arm(spec, work, None, bwrap=True)
                else:
                    self.assertEqual(Food().run_arm(spec, work, None, bwrap=True), {})
            self.assertFalse(expected.exists())
            self.assertTrue(parent.is_dir())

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
                GenericWorkloadSpec(self.source, "pkg"), work, self.root,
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
        spec = Workload(self.source, self.source, self.source)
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
        with patch.object(adapter, "extra_packages", return_value={}), patch("subprocess.run", run):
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

    def test_new_private_class_methods(self):
        helpers = """class _ImageDataset(Dataset):
    def __init__(self, rows):
        super().__init__()
        self.rows = rows
    def __len__(self): return len(self.rows)
    def __getitem__(self, i): return self.rows[i]

class _LoraFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return x
    @staticmethod
    def backward(ctx, grad): return grad
"""
        self.apply(self.source, "private", file_edits={
            self.target: [dict(old=self.original, new=helpers + self.original)]
        })
        self.assertTrue(_interface_preserved("", "class _Outer:\n    class Inner:\n        def run(self): pass"))
        self.assertFalse(_interface_preserved("class _Old: pass", "class _Old:\n    def run(self): pass"))

    def test_package_public_additions(self):
        before = "class Qwen3RMSNorm: pass\n"
        (self.source / self.target).write_text(before)
        for new in ("class Qwen3RMSNorm:\n    def forward(self): pass", before + "class PublicHelper: pass",
                    before + "def public_helper(): pass", before + "class _Bad:\n    def __reduce__(self): pass"):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, "changed public interface"):
                self.apply(self.source, "bad", file_edits={self.target: [dict(old=before, new=new)]})

    def test_pipeline_public_helpers_and_entrypoint(self):
        code = """from concurrent.futures import ThreadPoolExecutor
class Worker:
    def finish(self): stream.synchronize()
def public_helper(): return Worker()
def train(): return public_helper()
"""
        edits = [dict(old=self.pipe.read_text(), new=code)]
        self.apply(self.source, "public", file_edits={self.pipeline: edits})
        edits[0]["new"] = code.replace("train()", "train(x)")
        with self.assertRaisesRegex(ValueError, "changed public interface"):
            self.apply(self.source, "bad", file_edits={self.pipeline: edits})

    def test_runtime_dunder_limits(self):
        for name in ("init", "len", "getitem", "iter", "next", "call", "enter", "exit"):
            method = f"def __{name}__(self): pass"
            _guard("", "class C:\n    " + method, allow_runtime_tuning=True)
            with self.assertRaises(ValueError):
                _guard("", "class C:\n    " + method)
            with self.assertRaises(ValueError):
                _guard("", method, allow_runtime_tuning=True)
        for name in ("getattr", "getattribute", "setattr", "delattr", "del", "new", "reduce",
                     "reduce_ex", "import", "subclasses"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _guard("", f"class C:\n    def __{name}__(self): pass", allow_runtime_tuning=True)
        for code in ("obj.__init__()", "super().__init__", "obj.__dict__", "super().__reduce__()"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                _guard("", code, allow_runtime_tuning=True, is_pipeline=True)

    def test_literal_getattr_is_limited_to_safe_attribute_names(self):
        for code in (
                "def read(self): return getattr(self, '_myinfra_selective_ckpt_done', False)",
                "def read(self): return getattr(self, 'state')",
        ):
            with self.subTest(code=code):
                _guard("", code, allow_runtime_tuning=True)
        for code in (
                "def read(self, name): return getattr(self, name)",
                "def read(self): return getattr(self, '__globals__')",
                "def read(self): return getattr(builtins, 'open')",
        ):
            with self.subTest(code=code), self.assertRaises(ValueError):
                _guard("", code, allow_runtime_tuning=True)

    def test_relative_kernel_imports(self):
        opts = dict(allow_runtime_tuning=True, allowed_package="transformers",
                    source_rel_path="transformers/models/qwen3/modeling_qwen3.py")
        good = "from ..._myinfra_kernels.fused_ops import _op"
        self.assertIsNone(explain_preflight("pass", [dict(old="pass", new=good)], **opts))
        for module in (".torch", "...other"):
            _guard("", f"from {module} import x", **opts)
        for module in (".os", "._myinfra_kernels", ".._myinfra_kernels", "...._myinfra_kernels",
                       "...agent_framework", "..._myinfra_kernels.os", "..._myinfra_kernels_extra"):
            with self.subTest(module=module), self.assertRaises(ValueError):
                _guard("", f"from {module} import x", **opts)
        for change in (dict(allow_runtime_tuning=False), dict(source_rel_path=None),
                       dict(allowed_package="other")):
            with self.assertRaises(ValueError):
                _guard("", good, **(opts | change))
        self.apply(self.source, "relative", file_edits={self.target: [
            dict(old="class Model", new="from ._myinfra_kernels import fused_ops\nclass Model")
        ]}, new_files={self.kernel: "from . import helper"})

    def test_pipeline_permissions(self):
        opts = dict(allow_runtime_tuning=True, is_pipeline=True)
        for code in ("from concurrent.futures import ThreadPoolExecutor as Pool, as_completed, wait, "
                     "Future, FIRST_COMPLETED, ALL_COMPLETED", "torch.cuda.synchronize()",
                     "stream.synchronize()", "event.synchronize()"):
            _guard("", code, **opts)
            for partial in (dict(allow_runtime_tuning=True), dict(is_pipeline=True)):
                with self.subTest(code=code), self.assertRaises(ValueError):
                    _guard("", code, **partial)
        for code in ("import concurrent.futures", "from concurrent.futures import ThreadPoolExecutor, unknown",
                     "from concurrent.futures import ProcessPoolExecutor as Pool", "ProcessPoolExecutor()",
                     "from concurrent.futures import wait as judge", "x = stream.synchronize", "synchronize()",
                     "torch.manual_seed(1)", "open(p)", "hasattr(x,y)", "getattr(x,y)", "setattr(x,y,z)",
                     "eval(x)", "exec(x)", "compile(x)", "judge()", "harness()", "verdict()"):
            with self.subTest(code=code), self.assertRaises(ValueError):
                _guard("", code, **opts)
        for module in ("os", "sys", "subprocess", "socket", "pathlib", "shutil", "tempfile", "agent_framework"):
            with self.subTest(module=module), self.assertRaises(ValueError):
                _guard("", "import " + module, **opts)

    def test_child_cannot_capture_call_only_attributes(self):
        for target in ("stream.synchronize", "super().__init__"):
            with self.subTest(target=target), self.assertRaisesRegex(ValueError, "unsupported symbol"):
                _guard(target + "()", "alias = " + target, allow_runtime_tuning=True, is_pipeline=True)

    def test_preflight_identifies_violation(self):
        for code, token in (("from concurrent.futures import ProcessPoolExecutor", "ProcessPoolExecutor"),
                            ("from ...other import x", "...other"), ("x.__dict__", "__dict__"),
                            ("torch.manual_seed(1)", "manual_seed")):
            feedback = explain_preflight("pass", [dict(old="pass", new=code)], allow_runtime_tuning=True,
                                         is_pipeline=True, allowed_package="pkg", source_rel_path=self.pipeline)
            self.assertIn(token, feedback[1])
            self.assertIn(": ", feedback[1])

    def test_grpo_edit_diagnostics(self):
        target = "trl/trainer/utils.py"
        path = self.source / target
        path.parent.mkdir(parents=True)
        path.write_text("pass")
        for old, new, message in (("pass", "x.__dict__", "__dict__"), ("pass", "if", "invalid Python syntax"),
                                  ("missing", "x", "anchor must occur exactly once")):
            proposal = grpo.GrpoProposal("test", target, [dict(old=old, new=new)])
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, message):
                grpo.apply_overlay(self.source, proposal, self.root / "grpo")

    def test_grpo_new_file_diagnostics(self):
        proposal = grpo.GrpoProposal("test", new_files={"trl/kernels/test.py": "torch.manual_seed(1)"})
        with self.assertRaisesRegex(ValueError, "trl/kernels/test.py.*manual_seed"):
            grpo.apply_overlay(self.source, proposal, self.root / "grpo")


class ScoreTests(unittest.TestCase):
    def test_food_noise_and_direction(self):
        row = dict(inputs="x", loss=1, train_loss=1, images_per_s=1)
        for x, y, z, count, reject in (
            (.5, .6, .52, 202, False), (.5, .5, .52, 202, False), (.5, .485, .5, None, False),
            (.5, .484, .5, 202, True), (.5, .486, .52, 202, True), (.5, .485, .52, 202, True),
            (.5, .48, .5, 40, True), (0, -.001, 0, 202, True), (.5, float("nan"), .5, 202, True),
            (.5, 1.1, .5, 202, True),
        ):
            with self.subTest(x=x, y=y, z=z, count=count):
                _, reasons = Food().compare(None, dict(row, top1=x), dict(row, top1=y, validation=count),
                                            dict(row, top1=z))
                self.assertEqual(reasons, ["top1_regression"] if reject else [])

    def test_other_metric_limits(self):
        for adapter in (Food(), Retrieval(), SFT(), Serving()):
            row = {k: 1 for k in (*adapter.relative, *adapter.absolute, *adapter.latency, *adapter.exact)}
            row.update(inputs="x", **{adapter.rate: 1})
            for key in row.keys() - {"inputs", adapter.rate, "top1"}:
                tolerance = .001 if key in adapter.absolute else .01
                if key in adapter.close:
                    tolerance = adapter.close[key]
                elif key in adapter.latency:
                    tolerance = .05
                if key in adapter.exact:
                    tolerance = 0
                suffix = "_mismatch" if key in adapter.exact else "_regression"
                with self.subTest(key=key):
                    spec = SimpleNamespace(max_p95_ratio=1.05)
                    for delta, expected in ((tolerance * .9, []), (tolerance + .001, [key + suffix])):
                        proposed = 1 - delta if key in adapter.absolute else 1 + delta
                        _, reasons = adapter.compare(spec, row, dict(row, **{key: proposed}), row)
                        self.assertEqual(reasons, expected)
