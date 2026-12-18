"""Verify each public registry entry actually reaches the shared controller."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from agent_framework import task_registry
from agent_framework.pilots import unified_loop
from agent_framework.pilots.grpo_loop import GrpoWorkloadSpec
from agent_framework.pilots.transformers_loop.evaluator import TransformersWorkloadSpec
from agent_framework.pilots.vision_pilot.adapter import YoloWorkloadSpec


class OneController(TestCase):
    def test_registered_routes_share_one_controller(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            specs = {
                "grpo": GrpoWorkloadSpec("", "", folder, "python", mode="synthetic"),
                "transformers": TransformersWorkloadSpec("", "", folder),
                "yolo": YoloWorkloadSpec(folder, "model"),
            }
            names = set(task_registry.list_adapters())
            self.assertTrue({"grpo", "transformers", "yolo", "whisper", "embed_retrieval",
                             "resnet_food101", "sft_lora", "generic", "vllm_serve"} <= names)
            for name in names:
                with self.subTest(name=name):
                    task = task_registry.get_adapter(name)
                    spec = specs.get(name, SimpleNamespace(source_root=root))
                    returned = dict(rounds_run=0, passes=0, rejects=0, invalids=0, history=[],
                                    best_node_id="base", best_speedup=0., termination="max_rounds")
                    with patch.object(unified_loop, "run_unified_loop", return_value=returned) as run:
                        task.run_loop(spec, work_dir=root / "out", config_dir=root, device_pool=("1",),
                                      rolling_replenish=False, live_observe=False, resume_from=root / "prior")
                    run.assert_called_once()
                    self.assertEqual(run.call_args.kwargs["adapter"].name, name)
                    self.assertEqual(run.call_args.kwargs["device_pool"], ("1",))
                    self.assertIs(run.call_args.kwargs["rolling_replenish"], False)
                    self.assertIs(run.call_args.kwargs["live_observe"], False)
                    self.assertEqual(run.call_args.kwargs["resume_from"], root / "prior")
