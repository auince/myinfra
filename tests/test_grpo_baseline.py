"""CPU-only GRPO contract, accounting and local export checks."""

import copy
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from agent_framework.pilots.grpo_baseline import config
from agent_framework.pilots.grpo_baseline.archive import benchmark_id, record, replay, staging
from agent_framework.pilots.grpo_baseline.capture import analyze
from agent_framework.pilots.grpo_baseline.config import METRIC, preflight, same_objective_pair
from agent_framework.pilots.grpo_baseline.events import project, simulated_r7
from agent_framework.pilots.grpo_baseline.example import example_rows, fixture
from agent_framework.pilots.grpo_baseline.provenance import bind_processes
from agent_framework.pilots.grpo_baseline.source import AttemptWriter, encode, read_jsonl, trl_log
from agent_framework.schemas import canonical_digest


def packed(rows):
    return b"".join(encode(row) + b"\n" for row in rows)


class GrpoTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = fixture(self.root / "inputs")
        self.plan = preflight(self.config, "sync")
        self.rows = example_rows(self.plan)
        self.store = self.root / "staging"

    def test_controls_and_frozen_identity(self):
        control = preflight(self.config, "async")
        centered = preflight(self.config, "centered")
        self.assertTrue(same_objective_pair(self.plan, control))
        self.assertFalse(same_objective_pair(self.plan, centered))
        self.assertTrue(centered["spec"]["score_centering"])
        self.assertNotEqual(centered["spec"]["workload_id"], self.plan["spec"]["workload_id"])
        self.assertEqual(self.plan["spec"]["timing_boundary"], "job_start_to_final_save")
        with self.assertRaisesRegex(ValueError, "wrong arm"):
            analyze(control, self.rows)
        for key in ("data_seed", "seed", "train_token_budget", "per_rank_batch", "top_k"):
            with self.subTest(key=key):
                altered = copy.deepcopy(self.config)
                altered["params"][key] += 1
                self.assertFalse(same_objective_pair(self.plan, preflight(altered, "async")))
        for key in ("scorer", "rollout_build", "train_file", "data_order", *config.EVAL):
            path = Path(self.config["paths"][key])
            content = path.read_bytes()
            path.write_bytes(content + b"\n")
            self.assertFalse(same_objective_pair(self.plan, preflight(self.config, "async")))
            path.write_bytes(content)

    def test_no_implicit_fallback_or_download(self):
        bad = self.root / "train_mixed.jsonl"
        bad.write_bytes(b"exists")
        self.config["paths"]["train_file"] = str(bad)
        with self.assertRaisesRegex(ValueError, "data/"):
            preflight(self.config, "async")
        with patch.object(config.util, "find_spec", return_value=None), \
                patch.object(config, "git_head", side_effect=OSError):
            issues = config.runtime_checks("async", bad)
            self.assertTrue(any("kernels" in issue for issue in issues))
            self.assertTrue(any("data/" in issue for issue in issues))
            self.assertFalse(any("kernels" in issue for issue in config.runtime_checks("sync", bad)))
        self.config["data_kind"] = "live"
        with self.assertRaisesRegex(ValueError, "offline"):
            preflight(self.config, "sync")

    def test_offline_paths_do_not_load_runtime_or_monitor(self):
        code = """
import sys
from agent_framework.pilots.grpo_baseline.archive import record, replay
from agent_framework.pilots.grpo_baseline.source import AttemptWriter
assert not {"trl", "torch", "vllm", "agent_framework.pilots.grpo_baseline.events"} & sys.modules.keys()
"""
        subprocess.run([sys.executable, "-B", "-c", code], check=True)
        with self.assertRaisesRegex(ValueError, "simulated"):
            config.load_trainer_types(self.plan)

    def test_process_receipts_are_checked_before_import_or_writing(self):
        # A synthetic unit test of the site boundary, never entered into B0.
        plan = copy.deepcopy(self.plan)
        plan["data_kind"] = "replay"
        with self.assertRaisesRegex(ValueError, "source_lock"):
            config.load_trainer_types(plan, run_id="R", attempt_id="A")
        inputs = plan["spec"]["task_profile"]["inputs"]
        plan["git_commits"]["torch"] = "c" * 40
        packages = {name: {"source_root": f"/fixture/{name}", "commit": plan["git_commits"][name],
                           "build_sha256": "f" * 64} for name in ("trl", "torch", "vllm")}
        packages["vllm"]["build_sha256"] = inputs["sha256"]["rollout_build"]
        slots = {"trainer:0": ["trl", "torch"], "trainer:1": ["trl", "torch"],
                 "rollout:0": ["trl", "torch", "vllm"]}
        inputs["source_lock"] = {"frameworks": packages, "processes": slots}
        receipts = {slot: {"run_id": "R", "attempt_id": "A", "process_id": "mock-" + slot,
                           "verified": True, "binding_sha256": canonical_digest(plan),
                           "proof_sha256": "b" * 64, "frameworks": {k: packages[k] for k in names}}
                    for slot, names in slots.items()}
        self.assertEqual(bind_processes(plan, "R", "A", receipts), canonical_digest(receipts))
        with self.assertRaisesRegex(ValueError, "simulated"):
            bind_processes(self.plan, "R", "A", receipts)
        for fault in ("missing", "stale", "unverified", "pid", "source_root", "build_sha256",
                      "commit", "missing_torch", "proof"):
            wrong = copy.deepcopy(receipts)
            worker = wrong["rollout:0"]
            if fault == "missing":
                del wrong["rollout:0"]
            elif fault == "stale":
                worker["attempt_id"] = "other"
            elif fault == "unverified":
                worker["verified"] = False
            elif fault == "pid":
                worker["process_id"] = wrong["trainer:0"]["process_id"]
            elif fault == "missing_torch":
                del worker["frameworks"]["torch"]
            elif fault == "proof":
                del worker["proof_sha256"]
            else:
                worker["frameworks"]["vllm"][fault] = "changed"
            with self.subTest(fault=fault), patch("importlib.import_module") as loader:
                with self.assertRaises(ValueError):
                    config.load_trainer_types(plan, run_id="R", attempt_id="A", receipts=wrong)
                loader.assert_not_called()
                stream = io.BytesIO()
                with self.assertRaises(ValueError):
                    AttemptWriter(stream, plan, "R", "A", receipts=wrong)
                self.assertEqual(stream.getvalue(), b"")
        stream = io.BytesIO()
        AttemptWriter(stream, plan, "R", "A", receipts=receipts)
        self.assertEqual(next(read_jsonl(stream.getvalue()))["source_receipts"], receipts)

    def test_trl_log_projection_and_conflict(self):
        expected = analyze(self.plan, copy.deepcopy(self.rows))
        del self.rows[1]["loss"]
        del self.rows[4]["eval_loss"]
        self.assertEqual(analyze(self.plan, read_jsonl(packed(self.rows))), expected)
        self.rows[1]["loss"] = 0.9
        with self.assertRaisesRegex(ValueError, "conflicting TRL"):
            list(read_jsonl(packed(self.rows)))

    def test_bad_rollout_and_objective(self):
        for name, value in (("seed", True), ("loss_type", "different"),
                            ("num_sampler_logprobs", 0), ("num_sampler_logprobs", 2),
                            ("quantization", "int8"), ("temperature", float("nan"))):
            with self.subTest(name=name), self.assertRaises(ValueError):
                altered = copy.deepcopy(self.config)
                altered["params"][name] = value
                preflight(altered, "centered")
        path = Path(self.config["paths"]["frozen_rollout"])
        rows = list(read_jsonl(path.read_bytes()))
        rows[0]["policy_version"] = 1
        path.write_bytes(packed(rows))
        with self.assertRaisesRegex(ValueError, "mixed-version"):
            preflight(self.config, "async")

    def test_tokens_save_denominator_and_raw_quantities(self):
        trace = analyze(self.plan, self.rows)
        values = trace.training
        self.assertEqual(values["loss_completion_tokens"], 8)  # Not cumulative num_tokens=400.
        self.assertEqual(values["wall_s"], 6)  # Includes saves, excludes post-save exit.
        self.assertEqual(values[METRIC], 8 / 6)
        self.assertEqual([s["wall_s"] for s in trace.steps], [2, 4])
        self.assertEqual(values["policy_lag_histogram"], {"0": 2, "1": 2})
        self.assertEqual(values["stale_drop_fraction"], 2 / 6)
        self.assertEqual(trace.memory["sim-0"]["device_peak"], 2)
        self.assertEqual(trace.steps[1]["learning_rate"], 0)
        self.assertEqual(trace.evaluations[0]["eval_loss"], 0.5)
        self.assertFalse(trace.incomplete)

    def test_uncommitted_checkpoint_and_budget_do_not_earn_success(self):
        self.rows.pop(-2)
        result = record(staging(self.store, create=True), self.config, "sync", packed(self.rows))
        self.assertEqual(result["status"], "invalid")
        self.assertIn("save_schedule_mismatch", result["incomplete"])
        self.assertIsNone(result["training"][METRIC])
        self.assertIsNone(result["training"]["wall_s"])
        self.config["params"]["train_token_budget"] += 1
        arm = preflight(self.config, "async")
        result = record(staging(self.store), self.config, "async", packed(example_rows(arm)))
        self.assertIn("token_budget_mismatch", result["incomplete"])
        self.assertEqual(result["status"], "invalid")

    def test_missing_intermediate_save_cannot_be_hidden_by_final_save(self):
        self.rows.pop(2)
        trace = analyze(self.plan, self.rows)
        self.assertEqual(trace.training["wall_s"], 6)
        self.assertIsNone(trace.training[METRIC])
        self.assertIsNone(trace.steps[0][METRIC])
        self.assertEqual(trace.steps[0]["missing_reasons"][METRIC], "missing_committed_save")

    def test_retry_cannot_cross_arms(self):
        registry = staging(self.store, create=True)
        failed = [self.rows[0], dict(self.rows[-1], status="failed_retryable",
                                     failure_reason="initialization_failed")]
        result = record(registry, self.config, "sync", packed(failed))
        self.assertIsNone(result["training"]["wall_s"])
        self.assertIsNone(result["training"]["loss_completion_tokens"])
        other = example_rows(preflight(self.config, "async"))
        other[0].update(run_id=self.rows[0]["run_id"], attempt_id="A2")
        with self.assertRaisesRegex(ValueError, "retry changed"):
            record(registry, self.config, "async", packed(other))
        self.rows[0]["attempt_id"] = "A2"
        retry = record(registry, self.config, "sync", packed(self.rows))
        self.assertEqual(retry["status"], "succeeded")
        self.assertEqual(len(registry.list_benchmark_results()), 2)

    def test_tp_pp_ownership_and_reconsumption(self):
        items = self.rows[1]["completions"]
        items.append(dict(items[0], pp_rank=1))
        self.assertEqual(analyze(self.plan, self.rows).training["loss_completion_tokens"], 8)
        for change in ({}, {"dp_rank": 1}, {"pp_rank": 2, "loss_mask": [1] * 5}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.rows)
                rows[1]["completions"].append(dict(items[0], **change))
                analyze(self.plan, rows)
        self.rows[3]["completions"] = items
        with self.assertRaisesRegex(ValueError, "reconsumed"):
            analyze(self.plan, self.rows)
        self.rows[1]["completions"] = items[:2]
        with self.assertRaisesRegex(ValueError, "missing DP"):
            analyze(self.plan, self.rows)

    def test_missing_unknown_and_measured_zero(self):
        step = self.rows[1]
        for name in ("completions", "loss", "policy_version", "drop_counts_by_reason",
                     "memory_by_gpu_mib"):
            del step[name]
        step["trl_log"].pop("loss")
        step["learning_rate"] = step["trl_log"]["learning_rate"] = 0
        trace = analyze(self.plan, self.rows)
        for name in (METRIC, "stale_drop_fraction", "policy_lag_histogram", "loss_completion_tokens"):
            self.assertIsNone(trace.training[name])
        self.assertIsNone(trace.memory["sim-1"]["device_peak"])
        self.assertIn("missing_loss_masks", trace.incomplete)
        registry = staging(self.store, create=True)
        result = record(registry, self.config, "sync", packed(self.rows))
        events = project(result, trace)["page"]["events"]
        self.assertIsNone(events[0]["value"])
        self.assertEqual(events[0]["missing_reason"], "not_reported")
        self.assertEqual(events[1]["value"], 0)
        self.assertNotIn("missing_reason", events[1])
        self.assertIsNone(events[2]["value"])

    def test_anomalies(self):
        for index, name, value in (
            (1, "monotonic_ns", 0), (3, "global_step", 99), (3, "attempt_id", "other"),
            (3, "timestamp_utc", "2026-01-01"), (3, "learning_rate", -1),
            (1, "loss", True), (1, "loss", float("inf")), (1, "policy_version", -1),
            (1, "drop_counts_by_reason", {"stale": -1}), (1, "memory_by_gpu_mib", {"foreign": {}}),
            (2, "start_ns", 0), (5, "checkpoint_sha256", "short"),
        ):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                rows = copy.deepcopy(self.rows)
                rows[index][name] = value
                analyze(self.plan, rows)
        for invalid in (b'{"loss":0,"loss":1}', b'{"loss":NaN}', b'{"loss":1e999}'):
            with self.assertRaises(ValueError):
                list(read_jsonl(invalid))

    def test_attempt_resume_requires_exact_checkpoint_and_no_double_spend(self):
        registry = staging(self.store, create=True)
        first = self.rows[:3] + [dict(self.rows[2], kind="end", status="failed_retryable",
                                      failure_reason="interrupted")]
        failed = record(registry, self.config, "sync", packed(first))
        self.assertEqual(failed["status"], "failed_retryable")
        resumed = [dict(self.rows[0], attempt_id="A2", timestamp_utc=first[-1]["timestamp_utc"],
                        resumed_from={"attempt_id": "A1", "global_step": 1,
                                      "checkpoint_sha256": "a" * 64})] + self.rows[3:]
        for bad in ("checkpoint", "cursor", "tokens", "version"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                altered = copy.deepcopy(resumed)
                if bad == "checkpoint":
                    altered[0]["resumed_from"]["checkpoint_sha256"] = "c" * 64
                if bad == "cursor":
                    altered[1]["global_step"] = 1
                if bad == "tokens":
                    altered[1]["completions"] = first[1]["completions"]
                if bad == "version":
                    altered[1]["policy_version"] = 0
                record(registry, self.config, "sync", packed(altered))
        result = record(registry, self.config, "sync", packed(resumed))
        self.assertNotEqual(failed["run_id"], result["run_id"])
        self.assertIsNone(result["training"][METRIC])
        self.assertIn("continuation_only", result["incomplete"])
        rebuilt, trace = replay(staging(self.store), result["run_id"])
        self.assertEqual(rebuilt, result)
        self.assertEqual(project(result, trace)["page"]["events"][0]["kind"], "resume")

    def test_replay_pending_judge_conflict_and_corruption(self):
        registry = staging(self.store, create=True)
        results = {}
        for arm in config.ARMS:
            raw = packed(example_rows(preflight(self.config, arm)))
            result = record(registry, self.config, arm, raw)
            self.assertEqual(record(registry, self.config, arm, raw), result)
            self.assertEqual(result["judge"]["verdict"], "pending")
            self.assertEqual(replay(staging(self.store), result["run_id"])[0], result)
            results[arm] = result["run_id"]
        for alternative in ("async", "centered"):
            comp = registry.compare_runs(results["sync"], results[alternative])
            self.assertFalse(comp["comparable"])
            self.assertIsNone(comp["training"][METRIC]["speedup"])
            self.assertEqual(comp["workload_ref"]["matched"], alternative == "async")
        self.rows[1]["extra"] = 1
        with self.assertRaisesRegex(ValueError, "conflicting attempt"):
            record(registry, self.config, "sync", packed(self.rows))
        item = registry.get_artifact(result["evidence_refs"][1]["artifact_id"])
        Path(item["path"]).write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "corrupt"):
            replay(registry, result["run_id"])
        with self.assertRaisesRegex(ValueError, "dedicated"):
            staging(self.root, create=True)

    def test_replacing_jsonl_with_in_memory_source_preserves_summary(self):
        expected = analyze(self.plan, read_jsonl(packed(self.rows)))
        switched = analyze(self.plan, (dict(row) for row in self.rows))
        self.assertEqual(switched, expected)
        with self.assertRaises(ValueError):
            trl_log(2, {"step": 1}, phase="train")
        stream = io.BytesIO()
        writer = AttemptWriter(stream, self.plan, "cpu", "A1")
        for row in self.rows[1:-1]:
            if row["kind"] == "save":
                writer.committed(row["global_step"], time.monotonic_ns(),
                                 row["checkpoint_sha256"], row["policy_version"])
            else:
                fields = {k: row[k] for k in ("completions", "policy_version",
                                              "memory_by_gpu_mib", "drop_counts_by_reason") if k in row}
                writer.on_log(row["global_step"], row["trl_log"],
                              phase="train" if row["kind"] == "step" else "eval", **fields)
        writer.finish("succeeded")
        written = analyze(self.plan, read_jsonl(stream.getvalue()))
        self.assertEqual(written.training["loss_completion_tokens"], 8)
        self.assertEqual(written.steps[0]["loss"], 0.8)
        self.assertFalse(written.incomplete)

    def test_cli_without_monitor_and_with_opt_in_projection(self):
        cli = [sys.executable, "-B", "-m", "agent_framework.pilots.grpo_baseline"]
        log = self.root / "input.jsonl"
        log.write_bytes(packed(self.rows))
        cfg = log.parent / "inputs/fixture.json"
        report = json.loads(subprocess.check_output([*cli, "preflight", "sync", "--config", cfg]))
        self.assertEqual(report["binding_sha256"], self.rows[0]["binding_sha256"])
        result = json.loads(subprocess.check_output([*cli, "record", self.store, "sync", cfg, log]))
        self.assertEqual(result["run_id"], benchmark_id("sim-sync", "A1"))
        self.assertNotIn("monitor", [r["kind"] for r in result["evidence_refs"]])
        output = self.root / "display.json"
        checked = subprocess.check_output(
            [*cli, "replay", self.store, result["run_id"], "--events", output]
        )
        self.assertEqual(json.loads(checked), result)
        display = json.loads(output.read_bytes())
        self.assertEqual(display["detail"]["summary"]["optimization_result"], "unevaluated")
        self.assertNotIn("completion_id", output.read_text())
        throughput = display["page"]["events"][2]
        self.assertEqual([throughput["wall_s"], throughput["loss_completion_tokens"]], [2, 4])
        self.assertEqual(throughput["timestamp_utc"], self.rows[2]["timestamp_utc"])
        self.assertEqual(display["page"]["events"][-1]["window"],
                         {"start": self.rows[2]["timestamp_utc"], "end": self.rows[5]["timestamp_utc"]})

    def test_sparse_r7_is_display_only(self):
        display = simulated_r7()
        detail = display["detail"]
        self.assertIsNone(detail["summary"]["progress"]["total"])
        self.assertTrue(detail["attempts"][0]["retryable"])
        self.assertIsNone(detail["final_result"])
        page = display["pages"]["A2"]
        self.assertEqual(page["data_kind"], "simulated")
        self.assertEqual([e["seq"] for e in page["events"]], [1, 2, 3, 4])
        resume, train, evaluation, missing = page["events"]
        self.assertEqual(resume["resumed_from"], {"attempt_id": "A1", "global_step": 40})
        self.assertEqual((train["value"], evaluation["value"]), (0.62, 0.71))
        self.assertIsNone(missing["value"])
        self.assertEqual(missing["global_step"], 43)
        self.assertEqual(missing["missing_reason"], "sample_gap")


if __name__ == "__main__":
    unittest.main()
