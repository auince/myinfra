"""Local checks for package-wide proposals and isolated inference pipelines."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_framework.pilots.grpo_loop import loop as grpo
from agent_framework.pilots.vision_pilot import yolo_driver, yolo_loop as yolo
from agent_framework.task_registry import YoloAdapter


class SandboxTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("agent_framework.pilots.worker_launch._gpu_inventory",
                                return_value=[(f"GPU-abc{i}", str(i)) for i in range(8)]))
        self.root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parent)))
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.repo = self.root / "checkout"
        self.overlay = self.root / "overlay"
        for package in ("trl", "ultralytics"):
            folder = self.repo / package
            folder.mkdir(parents=True)
            (folder / "__init__.py").touch()
            (folder / "extra.py").write_text("def step(x):\n    return x + 1\n")
        self.weights = self.root / "model.pt"
        self.weights.touch()
        self.spec = yolo.YoloWorkloadSpec(str(self.repo), str(self.weights))

    def edit(self, name, old, new):
        proposal = dict(name="edit", file_edits={name: [dict(old=old, new=new)]})
        if name.startswith("trl/"):
            grpo.apply_overlay(self.repo, grpo.GrpoProposal(**proposal), self.overlay)
        else:
            yolo.apply_overlay(self.repo, proposal, self.overlay, (name,))

    def test_mounts_match_driver_paths_across_storage_aliases(self):
        from dataclasses import replace
        alias = self.root / "alias"
        alias.symlink_to(self.repo, target_is_directory=True)
        (self.repo / "images").mkdir()
        (self.repo / "weights").touch()
        spec = replace(self.spec, weights=str(alias / "weights"), images_dir=str(alias / "images"))

        def execute(cmd, **kwargs):
            mounts = cmd[:cmd.index("--")]
            for option in ("--weights", "--images-dir"):
                value = cmd[cmd.index(option) + 1]
                self.assertIn(value, mounts)
                self.assertEqual(value, str(Path(value).resolve()))
            Path(cmd[cmd.index("--out") + 1]).write_text("{}")

        with patch.object(subprocess, "run", execute):
            yolo.run_yolo_subprocess(spec, self.root / "arm", bwrap=True)

    def test_yolo_pipeline(self):
        judge = Path(yolo_driver.__file__)
        frozen = judge.read_bytes()
        adapter = YoloAdapter()
        self.assertIn(yolo.PIPELINE, adapter.default_targets)
        adapter.validate(self.spec, ("ultralytics/extra.py", yolo.PIPELINE))
        original = adapter.extra_sources(self.spec)[yolo.PIPELINE].read_bytes()
        self.edit(yolo.PIPELINE, "verbose=False", "verbose=True")
        model = Mock()
        package = Mock()
        package.YOLO.return_value = model
        with patch.dict(sys.modules, ultralytics=package):
            for path, verbose in ((None, False), (self.overlay / yolo.PIPELINE, True)):
                pipeline = yolo_driver._load_pipeline(path)
                result = pipeline.predict_batch(pipeline.load_model("w"), [1, 2], imgsz=64,
                                                device="cuda:0", half=True)
                self.assertIs(result, model.predict.return_value)
                self.assertEqual(model.predict.call_args.kwargs["verbose"], verbose)
                self.assertEqual(model.predict.call_args.kwargs["batch"], 2)
        self.assertEqual(judge.read_bytes(), frozen)
        self.assertEqual(adapter.extra_sources(self.spec)[yolo.PIPELINE].read_bytes(), original)
        self.assertFalse((self.overlay / "yolo_driver.py").exists())

    def test_expanded_packages(self):
        for package in ("ultralytics", "trl"):
            self.overlay = self.root / package
            path = f"{package}/extra.py"
            self.edit(path, "+ 1", "+ 2")
            self.assertIn("+ 2", (self.overlay / path).read_text())
            self.assertIn("+ 1", (self.repo / path).read_text())

    def test_blocked_paths_imports_and_signatures(self):
        for name in ("_pipeline/yolo_driver.py", "agent_framework/pilots/vision_pilot/yolo_driver.py",
                     "ultralytics/../trl/extra.py", "trl/../ultralytics/extra.py", "trl/judge.py"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.edit(name, "+ 1", "+ 2")
        with self.assertRaisesRegex(ValueError, "interface"):
            self.edit(yolo.PIPELINE, "weights: str", "weights: bytes")
        for name in ("ultralytics/extra.py", "trl/extra.py"):
            with self.assertRaisesRegex(ValueError, "interface"):
                self.edit(name, "step(x)", "step(x, y)")
            for module in ("os", "sys", "agent_framework"):
                with self.subTest(name=name, module=module), self.assertRaises(ValueError):
                    self.edit(name, "return", f"import {module}\n    return")

    def test_grpo_read_outside_initial_targets(self):
        target = "trl/extra.py"
        proposer = grpo.astra_proposer(self.root, self.repo, inline_source_limit_bytes=0)
        proposer.set_node_context(dict(target_files=["trl/__init__.py"]))
        replies = [
            json.dumps(dict(action="read", requests=[dict(file=target, start_line=1, end_line=2)])),
            json.dumps(dict(name="edit", target_file=target, edits=[dict(old="+ 1", new="+ 2")])),
        ]
        with patch.object(grpo, "complete_with_retry", side_effect=replies) as api:
            proposal = proposer(1, [], ("trl/__init__.py", target))
        body = json.loads(api.call_args.args[1].splitlines()[-1])
        self.assertIn(target, body["package_files"])
        self.assertIn("return x + 1", body["opened_windows"][target][0]["content"])
        self.assertEqual(proposal.target_file, target)

    def test_grpo_kernel_and_catalog_on_crash(self):
        kernel = "trl/_myinfra_kernels/reduce.py"
        proposal = grpo.GrpoProposal("tile", "trl/extra.py", [dict(old="+ 1", new="+ 2")],
                                     new_files={kernel: "tile = 4\n"})
        proposer = Mock(return_value=proposal)
        spec = grpo.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="synthetic")

        def crash(spec, directory, overlay):
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "driver.log").write_text("Traceback (most recent call last):\nValueError: bad tile")
            raise subprocess.CalledProcessError(1, ["driver"])

        with (patch.object(grpo, "run_trl_subprocess", crash),
              patch.object(grpo, "record_run_snapshot", return_value={})):
            summary = grpo.run_grpo_loop(spec, self.root / "run", proposer,
                                         config=grpo.GrpoLoopConfig(max_rounds=1))
        self.assertIn("trl/extra.py", proposer.set_node_context.call_args.args[0]["package_files"])
        self.assertIn("bad tile", summary.history[0]["traceback_excerpt"])
        self.assertTrue((self.root / "run/round_01/overlay" / kernel).is_file())

    def test_yolo_log_on_crash(self):
        def crash(cmd, *, stdout, **kwargs):
            stdout.write("Traceback (most recent call last):\nRuntimeError: invalid shape")
            stdout.flush()
            raise subprocess.CalledProcessError(1, cmd)

        with patch.object(subprocess, "run", crash), self.assertRaises(subprocess.CalledProcessError) as caught:
            yolo.run_yolo_subprocess(self.spec, self.root / "trial")
        self.assertIn("invalid shape", caught.exception.stderr)
