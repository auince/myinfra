"""A planner sees evidence for the selected devices, independent of its interpreter."""

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_framework import task_skills
from agent_framework.pilots import unified_loop as loop
from agent_framework.pilots.proposal_api import parse_json_reply
from agent_framework.pilots.unified_loop import _device_context
from agent_framework.task_registry import GenericWorkloadSpec


class DeviceEvidenceTests(unittest.TestCase):
    def test_target_package_and_controller_driver_are_not_worker_support(self):
        snapshot = dict(
            gpus=dict(devices=[dict(index=i, compute_cap="8.9") for i in range(2)]),
            runtime=dict(target_python={"triton.__version__": "3.2.0"},
                         controller_python={"triton.__version__": "2.0.0"}),
        )
        probe = Mock(return_value=SimpleNamespace(backend="cuda"))
        runtime = SimpleNamespace(driver=SimpleNamespace(active=SimpleNamespace(get_current_target=probe)))
        with patch.dict(sys.modules, {"triton.runtime": runtime}):
            observed = _device_context(snapshot, ["0", "1"])
        with patch.dict(sys.modules, {"triton.runtime": None}):
            self.assertEqual(observed, _device_context(snapshot, ["0", "1"]))
        probe.assert_not_called()
        self.assertEqual(len(observed), 2)
        for device in observed:
            self.assertEqual(device["target_triton_version"], "3.2.0")
            self.assertIsNone(device["triton_supported"])
            self.assertEqual(device["capability_sources"]["triton_supported"], "unknown")
            self.assertIs(device["bf16_tensor_cores"], True)
            self.assertEqual(device["capability_sources"]["bf16_tensor_cores"], "compute_cap_estimate")

    def test_per_device_evidence_follows_selected_order_and_excludes_identifiers(self):
        snapshot = dict(gpus=dict(devices=[
            dict(index="0", name="zero", compute_cap="8.9", triton_supported=False,
                 bf16_tensor_cores=False, uuid="private"),
            dict(index="1", name="unselected"),
            dict(index="2", name="two", compute_cap="8.9", triton_supported=True),
        ]))
        rows = _device_context(snapshot, (2, 0))
        self.assertEqual([r["index"] for r in rows], ["2", "0"])
        self.assertEqual([r["triton_supported"] for r in rows], [True, False])
        self.assertEqual([r["bf16_tensor_cores"] for r in rows], [True, False])
        self.assertEqual(rows[1]["capability_sources"]["bf16_tensor_cores"], "device_snapshot")
        self.assertNotIn("uuid", rows[1])

    def test_no_evidence_stays_unknown(self):
        snapshot = dict(gpus=dict(devices=[
            dict(index="0", triton_supported="false", bf16_tensor_cores=1),
            dict(index="1", compute_cap="N/A"),
        ]), runtime=dict(target_python=None))
        for device in _device_context(snapshot, (0, 1)):
            self.assertIsNone(device["triton_supported"])
            self.assertIsNone(device["bf16_tensor_cores"])
            self.assertIsNone(device["target_triton_version"])
        self.assertEqual(_device_context(snapshot, ()), [])
        self.assertEqual(_device_context(None, (0,)), [])

    def test_local_rolling_uses_pool_and_validates_callback_receipts(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", root / "locks"))
        repo = root / "source"
        (repo / "pkg").mkdir(parents=True)
        (repo / "pkg/__init__.py").touch()
        target = "pkg/a.py"
        (repo / target).write_text("def f(x):\n    return x * 1\n")
        plan = dict(action="branch", parent_id="base", reason="measure",
                    branches=[dict(focus="step", hypothesis="copy", instructions="remove")])
        proposal = dict(name="identity", file_edits={target: [dict(old="x * 1", new="x")]})
        leases = []

        def run_arm(settings, arm, overlay):
            leases.append(settings.devices)
            return dict(device=device)

        def judge(settings, trial, overlay):
            for path in (None, overlay, None):
                trial(path)
            return dict(status="REJECT", device=device, speedup=.9, correctness_ok=True, reasons=["slow"])

        spec = GenericWorkloadSpec(repo, "pkg", run_arm, judge, devices=("0",))
        for device in ("cuda:0", "cpu"):
            leases.clear()
            with (patch.dict(sys.modules, torch=None),
                  patch.object(loop.GpuPowerMonitor, "_sample", return_value=None),
                  patch.object(loop, "complete_with_retry", side_effect=map(json.dumps, (plan, proposal)))):
                result = loop.run_unified_loop(
                    spec, root / device, root, targets=(target,), branches_per_wave=1,
                    max_rounds=1, live_observe=False, rolling_replenish=True, device_pool=("1",),
                    snapshot_fn=lambda *a, **kw: {})
            row = result["history"][0]
            if device == "cpu":
                self.assertEqual(leases, [("1",)])
                self.assertEqual(row["reasons"], ["cuda_unavailable"])
                self.assertEqual(row["status"], "INVALID")
            else:
                self.assertEqual(leases, [("1",)] * 3)
                self.assertEqual(row["leased_devices"], ["1"])
                self.assertEqual(row["status"], "REJECT")


class InspectSelectionTests(unittest.TestCase):
    def test_inspect_keeps_director_selection_and_executes_queries(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for name, role in (("plan", "director"), ("edit", "optimizer")):
            folder = root / "tasks" / name
            folder.mkdir(parents=True)
            (folder / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: example\nroles: [{role}]\n---\n{name} body\n")
        with patch.object(task_skills, "SKILLS_ROOT", root):
            planner = loop.WavePlanner(root, root / "api-traces", None, 0)
        inspector = Mock(live_tracker=None)
        inspector.execute_queries.return_value = [{"answer": 12}]
        queries = [dict(tool="query_source_window", file="pkg/a.py")]
        inspect = dict(action="inspect", reason="source", queries=queries, director_skills=["plan", "edit"])
        plan = dict(action="branch", parent_id="base", reason="test", optimizer_skills=["plan", "edit"],
                    branches=[dict(focus="step", hypothesis="copy", instructions="remove")])
        with patch.object(loop, "complete_with_retry", side_effect=map(json.dumps, (inspect, plan))) as call:
            planner.plan(task_id="example", history=[], hardware=[], workload={}, best_id="base",
                         parents=["base"], slots=1, inspector=inspector)
        inspector.execute_queries.assert_called_once_with(queries)
        ctx = json.loads(call.call_args.args[1].splitlines()[-1])
        self.assertEqual(ctx["inspect_results"], [{"answer": 12}])
        self.assertEqual(ctx["loaded_director_skills"], {"plan": "plan body"})
        self.assertEqual(ctx["skill_issues"], {"edit": "role_mismatch"})
        meta, inputs = planner.take()
        self.assertEqual(inputs["assigned_skills"], {"edit": "edit body"})
        self.assertEqual(meta["selected_skills"]["skill_issues"]["optimizer"], {"plan": "role_mismatch"})

    def test_inspection_batch_cannot_drop_or_override_selection(self):
        inspect = dict(action="inspect", queries=[dict(tool="query_source_window", file="a.py")], reason="read")
        selection = json.dumps(dict(inspect, director_skills=[]))
        result = parse_json_reply(json.dumps(inspect) + selection, allow_inspects=True)
        self.assertEqual(result["director_skills"], [])
        for conflicting in (dict(director_skills=["other"]), dict(optimizer_skills=[]), dict(director_skills="x")):
            with self.assertRaises(ValueError):
                parse_json_reply(selection + json.dumps(dict(inspect, **conflicting)), allow_inspects=True)
