"""Offline coverage for direct layer entry and proof-free fast rejects."""

import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework.pilots.kernel_loop import council, layers
from agent_framework.pilots.kernel_loop.planner import load


OP = "vllm/model_executor/layers/demo.py"


class KernelStartLayer(unittest.TestCase):
    def test_start_layer_opens_directly_at_subgraph_and_rejects_invalid(self):
        data = dict(decisions=[], nodes=[])
        stage = layers.stage_view(data, [OP], start_layer="subgraph")
        self.assertEqual(stage["key"], "subgraph")
        self.assertEqual(stage["closed"], ["logic", "semantics", "graph"])
        self.assertIn(OP, stage["eligible_files"])
        with self.assertRaisesRegex(ValueError, "unknown layer: missing"):
            layers.stage_view(data, [OP], start_layer="missing")

    def test_start_layer_advances_cleanly_to_hardware(self):
        data = dict(decisions=[dict(decision_id="d1", action="advance")], nodes=[])
        state = layers.annotate(data, start_layer="operator")
        self.assertEqual(state["current_layer"], "hardware")
        self.assertEqual(state["decisions"][0]["layer"], "operator")
        self.assertEqual(layers.stage_view(data, [OP], start_layer="operator")["next"], "")

    def fixture(self):
        f = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.enterContext(redirect_stdout(StringIO()))
        return f

    def test_council_start_layer_dispatches_in_target_layer(self):
        f = self.fixture()
        src = f.root / "vllm" / OP
        src.parent.mkdir(parents=True)
        src.write_bytes((f.root / "vllm" / f.file).read_bytes())
        f.file = OP
        f.index[OP] = council.sha(src)
        council.run(f.path, [f.site], f.root / "cfg", [], 1, 1, memory=False, start_layer="operator")
        stage = load(f.path / "director1/snapshot.json")["stage"]
        self.assertEqual(stage["key"], "operator")
        self.assertEqual(f.finished, 1)
        self.assertEqual(load(f.path / "summary.json")["current_layer"], "operator")

    def test_council_fast_reject_records_reject_without_proof_file(self):
        evaluate = council.evaluate
        f = self.fixture()

        def prebuild(job, *_):
            key, work, _ = job
            repo = work / "repo"
            repo.mkdir()
            (work / ("build-" + key)).mkdir()
            (work / (key + ".json")).touch()
            return (*job, (key, repo, {}))

        row = dict(status="REJECT", fast_rejected=True, reasons=["slow"],
                   baseline_tps=100, candidate_tps=98, speedup=0.98)
        with (
            patch.object(council, "prebuild", side_effect=prebuild),
            patch.object(council, "evaluate", evaluate),
            patch.object(council, "recover", return_value=None),
            patch.object(council, "run_one", return_value=(row, "UBF1")) as run_one,
            patch.object(council, "replay") as replay,
            patch.object(council, "patch_record") as parent,
        ):
            reason = council.run(
                f.path, [f.site], f.root / "cfg", [], 1, 1, memory=False, fast_reject_margin=0.005
            )
        self.assertEqual(reason, "budget")
        self.assertEqual(run_one.call_args.kwargs, {"fast_reject_margin": 0.005})
        replay.assert_not_called()
        parent.assert_not_called()
        with council.Ledger(f.path / "tree.db", f.path.name) as ledger:
            node = ledger.snapshot()["nodes"][-1]
        self.assertEqual(node["status"], "REJECT")
        self.assertEqual(node["review"], dict(status="REJECT", replayed=False, fast_rejected=True))
        self.assertEqual(node["metrics"], dict(baseline_tps=100, candidate_tps=98, speedup=0.98))
        self.assertEqual(node["reasons"], ["slow"])
