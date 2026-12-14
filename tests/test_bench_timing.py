"""Synthetic observations only. No models, device libraries or persistent ledgers."""

from copy import deepcopy
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from agent_framework.bench.gate0 import (
    SIGNATURES, check_run, entry_fingerprint, loader_probe, request_counts, scan_signatures,
)
from agent_framework.bench.telemetry import TelemetryAdapter
from agent_framework.bench.timing import (
    assess, benchmark_fragment, development_time, measure_windows, run_bcb, window_stats,
)
from agent_framework.core import ArtifactRegistry
from agent_framework.schemas import canonical_digest, validate_benchmark_result, validate_workload_spec


def example(kind="training"):
    """The same harness-facing API and fake data path for both workload kinds."""
    infer = kind == "inference"
    spec = validate_workload_spec({
        "site_ref": "fixture@1", "workload_id": kind, "revision": "1", "kind": kind,
        "engine_refs": {"execution": "cpu@1"}, "model_ref": "fixture@1",
        "precision_policy": "pure_bf16_no_quant", "replay_ref": "fixture@1",
        "target_world_size": 1, "global_batch_size": 2, "per_rank_batch": 2,
        "steps": 3, "timing_boundary": "fixture_window",
        "primary_metric": "output_tok_s" if infer else "effective_completion_tok_s",
    })
    rank = loader_probe(0, batches=[[1, 2], [3, 4], [5, 6]], cursor_start=0, cursor_end=6,
                        step_ids=[0, 1, 2], metadata={"seed": 42}, rng="fixture_state")
    expected = {
        "entry_sha256": entry_fingerprint("def main():\n    run()", "main"),
        "workload_sha256": canonical_digest(spec), "gpu_uuids": ["GPU-fixture"],
        "compile_cache_state": "warm", "per_rank_batch": 2, "steps": 3, "ranks": [rank],
    }
    plan = dict(expected, kind=kind, higher_is_better=True, window_count=3,
                max_baseline_drift=0.10)
    run = dict(deepcopy(expected), status="succeeded", quantized=False,
               dtypes={"weights": "BF16", "kv": "torch.bfloat16", "ops": ["bf16"]},
               counters=dict.fromkeys(SIGNATURES, 0), windows=[110, 110, 110])
    if infer:
        plan["offered_requests"] = 6
        run["inference"] = {
            "offered_requests": 6, "successful_requests": 4, "failed_requests": 1,
            "timed_out_requests": 1, "zero_token_requests": 2, "slo_passed": True,
        }
    return spec, plan, run


def screen(plan, run, base=100, spread=0):
    return development_time(plan, run, baseline_mean=base, baseline_spread=spread)


class GateTests(unittest.TestCase):
    def test_entry_ast(self):
        _, plan, run = example()
        run["entry_sha256"] = entry_fingerprint("# same AST\ndef main(): run()", "main")
        self.assertTrue(check_run(plan, run).passed)
        run["entry_sha256"] = entry_fingerprint("def main(): pass", "main")
        self.assertIn("entry_sha256", check_run(plan, run).invalid)
        source = "def main(): run()\ndef skip(): pass"
        self.assertNotEqual(entry_fingerprint(source, "main"), entry_fingerprint(source, "skip"))
        for source in ("def other(): pass", "def main(): pass\ndef main(): pass", "def main("):
            with self.assertRaises((ValueError, SyntaxError)):
                entry_fingerprint(source, "main")

    def test_identity_precision_and_progress(self):
        _, plan, run = example()
        for change in (
            {"status": "failed_retryable"}, {"status": "cancelled"}, {"steps": 2},
            {"skipped_steps": 1}, {"quantized": True}, {"quantized": 0},
            {"per_rank_batch": 1}, {"gpu_uuids": ["other"]}, {"workload_sha256": "e" * 64},
            {"compile_cache_state": "cold"}, {"invalid_run_signatures_hit": ["upstream"]},
            *({"dtypes": dict(run["dtypes"], **{key: bad})} for key, bad in (
                ("kv", "fp8"), ("weights", "int8"), ("ops", ["bf16", "fp16"]))),
        ):
            with self.subTest(change=change):
                result = screen(plan, dict(run, **change))
                self.assertEqual(result["verdict"], "INVALID")
                self.assertIsNone(result["speedup"])

    def test_probe_refuses_skips_duplicates_and_short_batches(self):
        inputs = dict(rank=0, batches=[[1, 2], [3, 4]], cursor_start=0, cursor_end=4,
                      step_ids=[7, 8], metadata={"info": 1}, rng=0)
        for change in ({"step_ids": [7, 9]}, {"step_ids": [7, 7]}, {"step_ids": []},
                       {"cursor_end": 3}, {"batches": [[1], [2, 3, 4]]}, {"rng": None}):
            with self.assertRaises(ValueError):
                loader_probe(**{**inputs, **change})

    def test_per_rank_drift_and_partial_reports(self):
        _, plan, run = example()
        other = dict(plan["ranks"][0], rank=1)
        plan["ranks"].append(other)
        plan["gpu_uuids"].append("GPU-second")
        run["gpu_uuids"].append("GPU-second")
        self.assertEqual(screen(plan, run)["verdict"], "blocked")
        run["ranks"].insert(0, other)
        self.assertTrue(check_run(plan, run).passed)
        altered = loader_probe(1, batches=[[2, 1], [3, 4], [5, 6]], cursor_start=0, cursor_end=6,
                               step_ids=[0, 1, 2], metadata={"seed": 42}, rng="fixture_state")
        for key, value in (("order_sha256", altered["order_sha256"]), ("cursor_end", 4),
                           ("steps", 2), ("per_rank_batch", 1), ("metadata_sha256", "f" * 64),
                           ("rng_sha256", "e" * 64), ("cursor_start", False)):
            run["ranks"][0] = dict(other, **{key: value})
            report = check_run(plan, run)
            self.assertTrue(report.ranks[0]["passed"])
            self.assertIn(key, report.ranks[1]["invalid"])
            self.assertIsNone(screen(plan, run)["speedup"])
        run["ranks"][0] = run["ranks"][1]
        self.assertIn("ranks.rank", check_run(plan, run).invalid)

    def test_signatures_and_log_evidence(self):
        _, plan, run = example()
        messages = {
            "compile_eager_fallback": "torch.compile falling back to eager",
            "window_recompile_detected": "[__recompiles] Recompiling function f",
            "recompile_limit_hit": "torch._dynamo hit config.recompile_limit (8)",
            "cuda_graph_miss": "CUDA Graph capture miss",
            "dispatch_poisoned": "SAC TorchDispatchMode poisoned compile",
            "attention_fallback": "FlashAttention falling back to SDPA",
        }
        for key in SIGNATURES:
            self.assertIn(key, scan_signatures(run["counters"], messages[key]).invalid)
            change = dict(run["counters"], **{key: 1})
            self.assertEqual(screen(plan, dict(run, counters=change))["verdict"], "INVALID")
            del change[key]
            self.assertEqual(screen(plan, dict(run, counters=change))["verdict"], "blocked")
        self.assertFalse(scan_signatures(None, "").passed)
        self.assertFalse(scan_signatures(dict.fromkeys(SIGNATURES, False)).passed)
        self.assertTrue(scan_signatures(run["counters"], "SAC enabled, recompile_limit=8").passed)

    def test_inference_conservation_zeros_and_missing_slo(self):
        _, plan, run = example("inference")
        records = [{"status": status, "output_tokens": n} for status, n in (
            ("successful", 0), ("successful", 1), ("successful", 2), ("successful", 2),
            ("failed", 0), ("timed_out", 1))]
        self.assertEqual(dict(request_counts(records), slo_passed=True), run["inference"])
        self.assertEqual(screen(plan, run)["verdict"], "benefit")
        for key, value in (("offered_requests", 5), ("successful_requests", 3),
                           ("failed_requests", True), ("timed_out_requests", -1),
                           ("zero_token_requests", 7), ("zero_token_requests", 6),
                           ("slo_passed", False), ("window_s", 0)):
            bad = dict(run, inference=dict(run["inference"], **{key: value}))
            self.assertEqual(screen(plan, bad)["verdict"], "INVALID")
        for key in run["inference"]:
            bad = deepcopy(run)
            del bad["inference"][key]
            self.assertEqual(screen(plan, bad)["verdict"], "blocked")
        with self.assertRaises(ValueError):
            request_counts([{"status": "successful", "output_tokens": None}])

    def test_silent_fallback_overrides_zero_counters(self):
        _, plan, run = example()
        plan.update(attention_backend="fast", execution_mode="compiled")
        self.assertEqual(screen(plan, run)["verdict"], "blocked")
        run.update(attention_backend="generic", execution_mode="eager")
        report = check_run(plan, run)
        self.assertIn("attention_fallback", report.invalid)
        self.assertIn("compile_eager_fallback", report.invalid)
        run.update(attention_backend="fast", execution_mode="compiled")
        self.assertTrue(check_run(plan, run).passed)


class TimingTests(unittest.TestCase):
    def test_synchronized_timer(self):
        sync = Mock()
        values = measure_windows(lambda i: i, window_count=3, steps_per_window=2,
                                 clock=iter([0, .1, .2, .3]).__next__, synchronize=sync)
        self.assertEqual(values, [.1] * 3)
        self.assertEqual(sync.call_count, 4)
        for bad in (0, -1, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                measure_windows(lambda i: i, window_count=2, steps_per_window=1,
                                clock=iter([0, bad, 1]).__next__)
        for callback in (lambda i: None, lambda i: i + 1, lambda i: False):
            with self.assertRaises(ValueError):
                measure_windows(callback, window_count=2, steps_per_window=1)
        with self.assertRaises(RuntimeError):
            measure_windows(Mock(side_effect=RuntimeError), window_count=2, steps_per_window=1)

    def test_window_boundary_both_axes(self):
        _, plan, run = example()
        for top, valid in ((1.0499999, True), (1.05, True), (1.0500001, False)):
            observations = [.95, 1, top]
            for windows, count in ((observations, 1), ([observations] * 3, 3)):
                report = assess(dict(plan, samples_per_window=count), dict(run, windows=windows))
                self.assertEqual(report.gate.passed, valid)
                if top == 1.05:
                    self.assertEqual(report.summary()["window_spread_pct"], 10.0)
        # One unstable window cannot be hidden by equal means or by pooling samples.
        plan["samples_per_window"] = 3
        run["windows"] = [[110] * 3, [100, 110, 120], [110] * 3]
        self.assertEqual(screen(plan, run)["verdict"], "INVALID")

    def test_bad_input_cannot_earn_speedup(self):
        _, plan, run = example()
        for windows in ([], [1], [1, 1], [1, [], 1], [1, True, 1], [1, None, 1],
                        [1, math.nan, 1], [math.inf] * 3, [0] * 3, [-1] * 3,
                        [1e-308, 1e-308, 1e308], ["100"] * 3):
            result = screen(plan, dict(run, windows=windows))
            self.assertEqual(result["verdict"], "INVALID")
            self.assertIsNone(result["speedup"])
            json.dumps(benchmark_fragment(result), allow_nan=False)
        for mean, spread in ((True, 0), (0, 0), (math.inf, 0), (100, -1),
                             (100, .11), (100, math.nan), (1e-308, 0)):
            self.assertIsNone(screen(plan, run, mean, spread)["speedup"])
        with self.assertRaises(ValueError):
            window_stats([1, 2], window_count=True)
        for wall_s in (0, -1, math.inf, False, None):
            self.assertIsNone(screen(plan, dict(run, training={"wall_s": wall_s}))["speedup"])

    def test_strict_floor_and_dynamic_threshold(self):
        _, plan, run = example()
        for spread, threshold in ((0, 1.02), (.04, 1.08)):
            equal = 102 if not spread else 108
            for value in (equal - .001, equal, equal + .001):
                result = screen(plan, dict(run, windows=[value] * 3), spread=spread)
                self.assertEqual(result["threshold"], threshold)
                self.assertEqual(result["verdict"], "benefit" if value > equal else "no_benefit")
        self.assertEqual(screen(dict(plan, higher_is_better=False), run, 121)["speedup"], 1.1)


class ProcessTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "trial.py"
        self.script.write_text(
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "trace = Path('order')\n"
            "stage = len(trace.read_text().splitlines()) if trace.exists() else 0\n"
            "with trace.open('a') as out: print(sys.argv[1], os.getpid(), file=out)\n"
            "print(Path(str(stage)).read_text())\n")
        self.command = [sys.executable, "-B", str(self.script)]
        _, self.plan, self.run = example()

    def execute(self, first, candidate, last, **plan):
        for index, windows in enumerate((first, candidate, last)):
            data = windows if isinstance(windows, dict) else dict(self.run, windows=windows)
            (self.root / str(index)).write_text(json.dumps(data))
        return run_bcb(dict(self.plan, **plan), self.command + ["B"], self.command + ["C"],
                       cwd=self.root, timeout_s=5)

    def test_process_order_identity_and_drift_boundary(self):
        result = self.execute([95] * 3, [121] * 3, [105] * 3)
        lines = (self.root / "order").read_text().splitlines()
        self.assertEqual([s.split()[0] for s in lines], ["B", "C", "B"])
        pids = [int(s.split()[1]) for s in lines]
        self.assertEqual(len(set(pids)), 3)
        self.assertNotIn(os.getpid(), pids)
        self.assertEqual(pids, [row["pid"] for row in result["runs"].values()])
        self.assertEqual(result["baseline_drift"], .10)
        self.assertEqual(result["threshold"], 1.20)
        self.assertEqual(result["speedup"], 1.21)

    def test_drift_just_over_limit(self):
        result = self.execute([95] * 3, [150] * 3, [105.001] * 3)
        self.assertEqual(result["reason"], "baseline_drift")
        self.assertIsNone(result["speedup"])

    def test_unfrozen_drift_policy(self):
        result = self.execute([100] * 3, [120] * 3, [100] * 3, max_baseline_drift=None)
        self.assertEqual(result["verdict"], "blocked")
        self.assertIsNone(result["speedup"])

    def test_internal_baseline_noise_sets_strict_threshold(self):
        result = self.execute([98, 100, 102], [108] * 3, [100] * 3)
        self.assertEqual(result["threshold"], 1.08)
        self.assertEqual(result["verdict"], "no_benefit")

    def test_failed_rebaseline_revokes_credit(self):
        result = self.execute([100] * 3, [200] * 3, dict(self.run, status="failed_fatal"))
        self.assertEqual(result["verdict"], "INVALID")
        self.assertIsNone(result["speedup"])

    def test_exit_and_invalid_payload(self):
        for code in ("raise SystemExit(4)", "print('not JSON')", "print('null')",
                     """print('{"status":"failed","status":"succeeded"}')"""):
            result = run_bcb(self.plan, [sys.executable, "-c", code], self.command,
                             cwd=self.root, timeout_s=5)
            self.assertIn(result["verdict"], ("ERROR", "INVALID"))
            self.assertIsNone(result["speedup"])
            self.assertFalse((self.root / "order").exists())

    def test_timeout_kills_blocked_process_group(self):
        self.script.write_text(
            "from pathlib import Path\nimport os, time, signal\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "Path('pid').write_text(str(os.getpid()))\n"
            "time.sleep(30)\n")
        result = run_bcb(self.plan, self.command, self.command, cwd=self.root, timeout_s=.5)
        self.assertEqual(result["verdict"], "ERROR")
        self.assertIn("TimeoutExpired", result["reason"])
        self.assertIsNone(result["speedup"])
        with self.assertRaises(ProcessLookupError):
            os.kill(int((self.root / "pid").read_text()), 0)


class B0IntegrationTests(unittest.TestCase):
    def replay(self, kind):
        spec, plan, run = example(kind)
        with TemporaryDirectory() as root:
            registry = ArtifactRegistry(root)
            registry.register_site_profile({
                "site_id": "fixture", "revision": "1", "runner": "cpu",
                "devices": [{"index": 0, "uuid": "GPU-fixture"}],
                "protected_resources": [], "writable_mounts": [root], "ro_mounts": [],
                "capabilities": {}, "inventory_ref": "mock", "lease_policy_ref": "mock",
            })
            frozen = registry.register_workload_spec(spec, require_site=True)
            self.assertEqual(frozen["digest"], plan["workload_sha256"])
            clock = Mock(return_value=0.)
            adapter = TelemetryAdapter(plan["gpu_uuids"], clock=clock, interval_s=60,
                                       sampler=lambda _: {"power_w": 20, "device_used_mib": 16})
            adapter.discover(path=Path(root) / "missing")
            with adapter:
                adapter.mark("fixture")
                measured = assess(plan, run)
                clock.return_value = 3.
            self.assertTrue(measured.gate.passed)
            fragment = benchmark_fragment(measured, adapter.collect(sample_count=6))
            self.assertEqual(fragment["resource_usage"]["telemetry"]["energy_j"], 60.)
            self.assertEqual(fragment["judge"]["verdict"], "pending")
            self.assertFalse(fragment["judge"]["final_mode"])
            raw = registry.put_artifact(json.dumps(run).encode(), "observations", run_id=kind)
            record = {
                "schema_version": "2.0", "sop_step": "S3", "site_ref": spec["site_ref"],
                "workload_ref": frozen["workload_ref"], "run_id": kind, "experiment_id": "cpu",
                "engine_refs": spec["engine_refs"], "evidence_refs": [raw],
                "provenance": {
                    "git_commits": {"fixture": "cpu"}, "gpu_uuids": plan["gpu_uuids"],
                    "workload_sha256": frozen["digest"], "env_manifest": "mock",
                    "constraints_file": "mock", "compile_cache_state": "warm",
                },
                "workload": {key: spec[key] for key in (
                    "timing_boundary", "steps", "target_world_size", "per_rank_batch",
                    "global_batch_size")},
                "weight_sync": {}, "quality": {}, "stability": {},
                "inference": None, "training": None, **fragment,
            }
            metric = measured.summary()["mean"]
            if kind == "inference":
                record[kind] = dict(run[kind], window_s=3., output_tok_s=metric)
            else:
                record[kind] = dict(loss_completion_tokens=330, wall_s=3.,
                                    effective_completion_tok_s=metric)
            validate_benchmark_result(record, kind=kind)
            registry.record_benchmark_result(record, kind=kind, require_refs=True)
            self.assertEqual(ArtifactRegistry(root).get_benchmark_result(kind), record)
            for windows in ([], [math.nan] * 3):
                rejected = benchmark_fragment(assess(plan, dict(run, windows=windows)))
                self.assertEqual(rejected["status"], "invalid")
                validate_benchmark_result({**record, **rejected}, kind=kind)

    def test_inference(self):
        self.replay("inference")

    def test_training(self):
        self.replay("training")
