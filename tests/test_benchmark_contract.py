import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent_framework.core import ArtifactRegistry
from agent_framework.schemas import (
    ContractError,
    canonical_digest,
    load_schema,
    validate_benchmark_result,
    validate_finite_number,
    validate_ref,
    validate_sha256,
    validate_site_profile,
    validate_workload_spec,
)
from agent_framework.store import Store


def _make_site_profile() -> dict:
    return {
        "site_id": "l40-frp",
        "revision": "r1",
        "site_ref": "l40-frp@r1",
        "runner": "bwrap_local",
        "devices": [
            {
                "index": 0,
                "uuid": "GPU-313623be-222e-e1ca-f83e-cccbbabff10f",
                "memory_mib": 46068,
                "numa_node": 3,
            },
            {
                "index": 1,
                "uuid": "GPU-11111111-2222-3333-4444-555555555555",
                "memory_mib": 46068,
                "numa_node": 2,
            },
        ],
        "protected_resources": ["gpu-2-3-sglang-tp2"],
        "writable_mounts": ["/data/lch/worktrees", "/data/lch/tmp"],
        "ro_mounts": ["/data/lch/Projects/GRPO", "/data/ycj/projects/ckpts"],
        "capabilities": {"bwrap": True, "rm_profiling_admin_only": True},
        "resource_window": "exclusive-gpu-0-1",
        "inventory_ref": "/data/lch/Projects/MyInfra/artifacts/myinfra_env_manifest.txt",
        "lease_policy_ref": "l40-frp-flock-ipc-v1",
    }


def _make_infer_workload() -> dict:
    return {
        "workload_id": "pilot-vllm-infer",
        "revision": "r1",
        "workload_ref": "pilot-vllm-infer@r1",
        "kind": "inference",
        "engine_refs": {"rollout": "vllm@5df63a7203"},
        "model_ref": "qwen3-4b@bf16",
        "replay_ref": "replay-infer-v1@sha256:" + ("a" * 64),
        "precision_policy": "pure_bf16_no_quant",
        "target_world_size": 1,
        "global_batch_size": 32,
        "per_rank_batch": 32,
        "timing_boundary": "steady_state_window_to_last_token",
        "primary_metric": "output_tok_s",
        "site_ref": "l40-frp@r1",
    }


def _make_train_workload() -> dict:
    return {
        "workload_id": "pilot-trl-grpo",
        "revision": "r1",
        "workload_ref": "pilot-trl-grpo@r1",
        "kind": "training",
        "engine_refs": {
            "trainer": "trl@3dc70fba",
            "rollout": "vllm@5df63a7203",
        },
        "model_ref": "qwen3-4b@bf16",
        "replay_ref": "/data/lch/Projects/GRPO/data/train_mixed.jsonl",
        "precision_policy": "pure_bf16_no_quant",
        "target_world_size": 2,
        "global_batch_size": 16,
        "per_rank_batch": 8,
        "timing_boundary": "job_start_to_final_save",
        "primary_metric": "effective_completion_tok_s",
        "site_ref": "l40-frp@r1",
        "score_centering": True,
    }


def _make_infer_result(
    run_id: str,
    *,
    output_tok_s: float = 1200.5,
    ttft_p95_ms: float = 42.0,
    tpot_p95_ms: float = 12.5,
    verdict: str = "PASS",
    tier_measured: str | None = "N0",
    status: str = "succeeded",
) -> dict:
    return {
        "schema_version": "2.0",
        "sop_step": "S3",
        "site_ref": "l40-frp@r1",
        "workload_ref": "pilot-vllm-infer@r1",
        "experiment_id": "vllm-l40-baseline",
        "run_id": run_id,
        "engine_refs": {"rollout": "vllm@5df63a7203"},
        "comparison_run_id": None,
        "provenance": {
            "git_commits": {"vllm": "5df63a7203"},
            "gpu_uuids": ["GPU-313623be-222e-e1ca-f83e-cccbbabff10f"],
            "env_manifest": "/data/lch/Projects/MyInfra/artifacts/myinfra_env_manifest.txt",
            "constraints_file": "/data/lch/Projects/MyInfra/artifacts/constraints_cu129.txt",
            "compile_cache_state": "warm",
        },
        "workload": {
            "steps": None,
            "target_world_size": 1,
            "global_batch_size": 32,
            "per_rank_batch": 32,
            "timing_boundary": "steady_state_window_to_last_token",
        },
        "training": None,
        "inference": {
            "window_s": 60.0,
            "offered_requests": 200,
            "successful_requests": 197,
            "failed_requests": 2,
            "timed_out_requests": 1,
            "zero_token_requests": 1,
            "error_rate": 0.015,
            "output_tok_s": output_tok_s,
            "ttft_p50_ms": 20.0,
            "ttft_p95_ms": ttft_p95_ms,
            "ttft_p99_ms": 58.0,
            "tpot_p50_ms": 8.0,
            "tpot_p95_ms": tpot_p95_ms,
            "tpot_p99_ms": 16.0,
            "slo_passed": True,
            "greedy_exact_match_rate": 1.0,
            "logprob_cos_sim_min": 0.9999,
        },
        "memory_by_gpu_mib": {"0": {"device_peak": 28400}},
        "weight_sync": {},
        "quality": {"noninferiority_by_task": {}},
        "stability": {"repeat_run_index": 0, "oom_hang_nan": False},
        "judge": {
            "verdict": verdict,
            "tier_measured": tier_measured,
            "evaluator_sha256": "b" * 64,
            "final_mode": True,
            "window_spread_pct": 2.4,
            "invalid_run_signatures_hit": [],
        },
        "evidence_refs": ["runs/infer/check.json"],
        "status": status,
    }


def _make_train_result(
    run_id: str,
    *,
    effective_completion_tok_s: float = 3400.0,
    wall_s: float = 180.0,
    verdict: str = "PASS",
    tier_measured: str | None = "N1",
    status: str = "succeeded",
) -> dict:
    return {
        "schema_version": "2.0",
        "sop_step": "S5",
        "site_ref": "l40-frp@r1",
        "workload_ref": "pilot-trl-grpo@r1",
        "experiment_id": "grpo-l40-async",
        "run_id": run_id,
        "engine_refs": {
            "trainer": "trl@3dc70fba",
            "rollout": "vllm@5df63a7203",
        },
        "comparison_run_id": None,
        "provenance": {
            "git_commits": {"trl": "3dc70fba", "vllm": "5df63a7203"},
            "gpu_uuids": [
                "GPU-313623be-222e-e1ca-f83e-cccbbabff10f",
                "GPU-11111111-2222-3333-4444-555555555555",
            ],
            "env_manifest": "/data/lch/Projects/MyInfra/artifacts/myinfra_env_manifest.txt",
            "constraints_file": "/data/lch/Projects/MyInfra/artifacts/constraints_cu129.txt",
            "compile_cache_state": "cold",
        },
        "workload": {
            "steps": 120,
            "target_world_size": 2,
            "global_batch_size": 16,
            "per_rank_batch": 8,
            "timing_boundary": "job_start_to_final_save",
        },
        "training": {
            "loss_completion_tokens": 612000,
            "wall_s": wall_s,
            "effective_completion_tok_s": effective_completion_tok_s,
            "rollouts_per_s": 12.5,
            "step_mean_s": 1.5,
            "step_p90_s": 1.8,
            "clip_fraction": 0.04,
            "stale_drop_fraction": 0.01,
        },
        "inference": None,
        "memory_by_gpu_mib": {"0": {"device_peak": 34200}, "1": {"device_peak": 34050}},
        "weight_sync": {"unique_payload_bytes": 4194304, "publish_to_ready_ms": 11.2},
        "quality": {"noninferiority_by_task": {"gsm8k": {"delta_pp": 0.4}}},
        "stability": {"repeat_run_index": 0, "oom_hang_nan": False},
        "judge": {
            "verdict": verdict,
            "tier_measured": tier_measured,
            "evaluator_sha256": "c" * 64,
            "final_mode": False,
            "window_spread_pct": 3.1,
            "invalid_run_signatures_hit": [],
        },
        "evidence_refs": ["runs/grpo/check.json"],
        "status": status,
    }


class BenchmarkContractTest(unittest.TestCase):
    def test_bundled_json_schemas_load(self):
        for name in ("site_profile", "workload_spec", "benchmark_result_v2"):
            schema = load_schema(name)
            self.assertEqual(schema["type"], "object")
            self.assertIn("properties", schema)
            self.assertIn("required", schema)

    def test_primitive_validators(self):
        self.assertEqual(validate_ref("l40-frp@r1"), "l40-frp@r1")
        self.assertEqual(validate_ref("pilot-vllm-infer@v1.0"), "pilot-vllm-infer@v1.0")
        for bad_ref in ("l40-frp", "@r1", "l40-frp@", "a@b@c", "bad ref@r1", ".bad@r1", 123):
            with self.assertRaises(ContractError):
                validate_ref(bad_ref)

        self.assertEqual(validate_sha256("a" * 64), "a" * 64)
        self.assertEqual(validate_sha256("0123456789ABCDEF" * 4), "0123456789ABCDEF" * 4)
        for bad_sha in ("a" * 63, "a" * 65, "z" * 64, "sha256:" + ("a" * 64), None):
            with self.assertRaises(ContractError):
                validate_sha256(bad_sha)

        self.assertEqual(validate_finite_number(0), 0)
        self.assertEqual(validate_finite_number(-1.25), -1.25)
        self.assertEqual(validate_finite_number(10**400), 10**400)
        for bad_num in (True, False, float("nan"), float("inf"), float("-inf"), "1.0", None):
            with self.assertRaises(ContractError):
                validate_finite_number(bad_num)

    def test_roundtrip_site_workloads_and_results(self):
        site = _make_site_profile()
        infer_spec = _make_infer_workload()
        train_spec = _make_train_workload()
        infer_res = _make_infer_result("run-infer-base")
        train_res = _make_train_result("run-train-base")

        with TemporaryDirectory() as tmpdir:
            registry = ArtifactRegistry(tmpdir)

            reg_site = registry.register_site_profile(site)
            self.assertEqual(reg_site["site_ref"], "l40-frp@r1")
            self.assertEqual(reg_site["digest"], canonical_digest(site))
            self.assertEqual(registry.register_site_profile(site), reg_site)
            self.assertEqual(registry.get_site_profile("l40-frp@r1"), site)

            reg_infer = registry.register_workload_spec(infer_spec, require_site=True)
            self.assertEqual(reg_infer["workload_ref"], "pilot-vllm-infer@r1")
            self.assertEqual(registry.register_workload_spec(infer_spec), reg_infer)
            self.assertEqual(registry.get_workload_spec("pilot-vllm-infer@r1"), infer_spec)

            reg_train = registry.register_workload_spec(train_spec, require_site=True)
            self.assertEqual(reg_train["workload_ref"], "pilot-trl-grpo@r1")
            self.assertEqual(registry.get_workload_spec("pilot-trl-grpo@r1"), train_spec)

            rec_infer = registry.record_benchmark_result(
                infer_res, kind="inference", require_refs=True
            )
            self.assertEqual(rec_infer["run_id"], "run-infer-base")
            self.assertEqual(
                registry.record_benchmark_result(infer_res, kind="inference"),
                rec_infer,
            )

            rec_train = registry.record_benchmark_result(
                train_res, kind="training", require_refs=True
            )
            self.assertEqual(rec_train["run_id"], "run-train-base")

            # Re-open SQLite from disk to verify durable repeatable read-back
            reopened = ArtifactRegistry(tmpdir)
            self.assertEqual(reopened.get_site_profile("l40-frp@r1"), site)
            self.assertEqual(reopened.get_workload_spec("pilot-vllm-infer@r1"), infer_spec)
            self.assertEqual(reopened.get_workload_spec("pilot-trl-grpo@r1"), train_spec)
            self.assertEqual(reopened.get_benchmark_result("run-infer-base"), infer_res)
            self.assertEqual(reopened.get_benchmark_result("run-train-base"), train_res)

            all_results = reopened.list_benchmark_results()
            self.assertEqual(
                [item["run_id"] for item in all_results],
                ["run-infer-base", "run-train-base"],
            )
            self.assertEqual(
                [
                    item["run_id"]
                    for item in reopened.list_benchmark_results(
                        workload_ref="pilot-trl-grpo@r1"
                    )
                ],
                ["run-train-base"],
            )

            # Conflicting revision overwrite must fail with ValueError / ContractError
            mutated_site = copy.deepcopy(site)
            mutated_site["runner"] = "slurm"
            with self.assertRaises(ValueError):
                reopened.register_site_profile(mutated_site)

            mutated_spec = copy.deepcopy(infer_spec)
            mutated_spec["per_rank_batch"] = 16
            mutated_spec["global_batch_size"] = 16
            with self.assertRaises(ValueError):
                reopened.register_workload_spec(mutated_spec)

            mutated_run = copy.deepcopy(infer_res)
            mutated_run["inference"]["output_tok_s"] = 9999.0
            with self.assertRaises(ValueError):
                reopened.record_benchmark_result(mutated_run, kind="inference")

    def test_failure_and_invalid_results_are_first_class_records(self):
        invalid_res = _make_infer_result(
            "run-invalid-compile",
            verdict="INVALID",
            tier_measured=None,
            status="invalid",
        )
        invalid_res["inference"] = {
            "offered_requests": None,
            "successful_requests": None,
            "failed_requests": None,
            "timed_out_requests": None,
            "zero_token_requests": None,
            "output_tok_s": None,
        }
        invalid_res["judge"]["invalid_run_signatures_hit"] = [
            "window_recompile_detected"
        ]
        invalid_res["judge"]["window_spread_pct"] = 14.5

        fatal_res = _make_train_result(
            "run-fatal-oom",
            verdict="ERROR",
            tier_measured=None,
            status="failed_fatal",
        )
        fatal_res["training"] = None
        fatal_res["stability"]["oom_hang_nan"] = True

        blocked_res = _make_infer_result(
            "run-blocked-gpu",
            verdict="pending",
            tier_measured=None,
            status="blocked",
        )
        blocked_res["inference"] = None

        with TemporaryDirectory() as tmpdir:
            registry = ArtifactRegistry(tmpdir)
            for doc, kind in (
                (invalid_res, "inference"),
                (fatal_res, "training"),
                (blocked_res, "inference"),
            ):
                validate_benchmark_result(doc, kind=kind)
                registry.record_benchmark_result(doc, kind=kind)

            self.assertEqual(
                registry.get_benchmark_result("run-invalid-compile"), invalid_res
            )
            self.assertEqual(registry.get_benchmark_result("run-fatal-oom"), fatal_res)
            self.assertEqual(
                registry.get_benchmark_result("run-blocked-gpu"), blocked_res
            )
            self.assertEqual(
                [
                    item["run_id"]
                    for item in registry.list_benchmark_results(verdict="INVALID")
                ],
                ["run-invalid-compile"],
            )
            self.assertEqual(
                [
                    item["run_id"]
                    for item in registry.list_benchmark_results(status="failed_fatal")
                ],
                ["run-fatal-oom"],
            )

    def test_concurrent_replays_keep_one_receipt_per_identity(self):
        with TemporaryDirectory() as tmpdir, ThreadPoolExecutor(max_workers=6) as pool:
            registry = ArtifactRegistry(tmpdir)
            site = _make_site_profile()
            spec = _make_infer_workload()
            result = _make_infer_result("same-run")

            def register(_):
                return (
                    registry.register_site_profile(site),
                    registry.register_workload_spec(spec, require_site=True),
                    registry.record_benchmark_result(result, require_refs=True),
                )

            receipts = list(pool.map(register, range(12)))
            self.assertEqual(receipts, [receipts[0]] * len(receipts))
            self.assertEqual(registry.list_benchmark_results(), [result])

    def test_validation_rejections(self):
        # 1. Batch invariant violation
        bad_batch = _make_train_workload()
        bad_batch["per_rank_batch"] = 4
        with self.assertRaises(ContractError):
            validate_workload_spec(bad_batch)

        # 2. Invalid site_ref and mismatched site_ref / workload_ref
        bad_site_ref_spec = _make_infer_workload()
        bad_site_ref_spec["site_ref"] = "l40-frp"
        with self.assertRaises(ContractError):
            validate_workload_spec(bad_site_ref_spec)

        mismatch_site = _make_site_profile()
        mismatch_site["site_ref"] = "l40-frp@r2"
        with self.assertRaises(ContractError):
            validate_site_profile(mismatch_site)

        mismatch_workload = _make_infer_workload()
        mismatch_workload["workload_ref"] = "pilot-vllm-infer@r2"
        with self.assertRaises(ContractError):
            validate_workload_spec(mismatch_workload)

        bad_result_site_ref = _make_infer_result("run-bad-site-ref")
        bad_result_site_ref["site_ref"] = "invalid site ref"
        with self.assertRaises(ContractError):
            validate_benchmark_result(bad_result_site_ref, kind="inference")

        # 3. Inference request conservation mismatch
        bad_conservation = _make_infer_result("run-bad-conservation")
        bad_conservation["inference"]["failed_requests"] = 1
        with self.assertRaises(ContractError):
            validate_benchmark_result(bad_conservation, kind="inference")
        with self.assertRaises(ContractError):
            validate_benchmark_result(bad_conservation)

        # 4. zero_token_requests must be non-negative int (not bool)
        bad_zero_tok = _make_infer_result("run-bad-zero-tok")
        bad_zero_tok["inference"]["zero_token_requests"] = -1
        with self.assertRaises(ContractError):
            validate_benchmark_result(bad_zero_tok, kind="inference")

        bool_zero_tok = _make_infer_result("run-bool-zero-tok")
        bool_zero_tok["inference"]["zero_token_requests"] = True
        with self.assertRaises(ContractError):
            validate_benchmark_result(bool_zero_tok, kind="inference")

        # 5. logprob_cos_sim_min range check
        bad_cos = _make_infer_result("run-bad-cos")
        bad_cos["inference"]["logprob_cos_sim_min"] = 1.05
        with self.assertRaises(ContractError):
            validate_benchmark_result(bad_cos, kind="inference")

        # 6. NaN / Inf / -Inf rejection
        for non_finite in (float("nan"), float("inf"), float("-inf")):
            bad_nan = _make_infer_result("run-nan")
            bad_nan["inference"]["output_tok_s"] = non_finite
            with self.assertRaises(ContractError):
                validate_benchmark_result(bad_nan, kind="inference")
            with self.assertRaises(ContractError):
                canonical_digest(bad_nan)

        # 7. tier_measured outside N0..N5
        bad_tier = _make_infer_result("run-bad-tier", tier_measured="N6")
        with self.assertRaises(ContractError):
            validate_benchmark_result(bad_tier, kind="inference")

        # 8. Device index bool rejection in SiteProfile
        bad_device = _make_site_profile()
        bad_device["devices"][0]["index"] = False
        with self.assertRaises(ContractError):
            validate_site_profile(bad_device)

    def test_artifact_put_get_verify_and_tamper_detection(self):
        with TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "registry"
            src_dir = Path(tmpdir) / "src"
            src_dir.mkdir()
            sample_file = src_dir / "check.json"
            sample_bytes = b'{"status":"PASS","speedup":1.24}\n'
            sample_file.write_bytes(sample_bytes)

            registry = ArtifactRegistry(root)

            art_bytes = registry.put_artifact(
                sample_bytes,
                "judge_check",
                run_id="run-infer-cand",
                filename="check.json",
                metadata={"window": 1},
            )
            expected_sha = hashlib.sha256(sample_bytes).hexdigest()
            self.assertEqual(art_bytes["sha256"], expected_sha)
            self.assertEqual(art_bytes["size_bytes"], len(sample_bytes))
            self.assertEqual(art_bytes["kind"], "judge_check")
            self.assertTrue(
                art_bytes["path"].endswith(f"blobs/{expected_sha[:2]}/{expected_sha}")
            )
            self.assertTrue(registry.verify_artifact(art_bytes["artifact_id"]))

            fetched = registry.get_artifact(art_bytes["artifact_id"])
            self.assertIsNotNone(fetched)
            self.assertEqual(fetched["sha256"], expected_sha)
            self.assertEqual(fetched["filename"], "check.json")
            self.assertEqual(fetched["metadata"], {"window": 1})

            # Path input defaults filename and deduplicates identical content blob
            art_path = registry.put_artifact(
                sample_file, "judge_check_copy", run_id="run-infer-base"
            )
            self.assertNotEqual(art_path["artifact_id"], art_bytes["artifact_id"])
            self.assertEqual(art_path["path"], art_bytes["path"])
            self.assertEqual(
                registry.get_artifact(art_path["artifact_id"])["filename"],
                "check.json",
            )
            self.assertTrue(registry.verify_artifact(art_path["artifact_id"]))

            # Unknown artifact returns None / False
            self.assertIsNone(registry.get_artifact("missing-artifact-id"))
            self.assertFalse(registry.verify_artifact("missing-artifact-id"))

            # Tamper detection on disk
            Path(art_bytes["path"]).write_bytes(b"tampered-content")
            self.assertFalse(registry.verify_artifact(art_bytes["artifact_id"]))
            self.assertFalse(registry.verify_artifact(art_path["artifact_id"]))

            # Missing blob file returns False
            Path(art_bytes["path"]).unlink()
            self.assertFalse(registry.verify_artifact(art_bytes["artifact_id"]))

    def _replay_pair(self, spec, baseline, candidate):
        with TemporaryDirectory() as tmpdir:
            site = _make_site_profile()
            registry = ArtifactRegistry(tmpdir)
            registry.register_site_profile(site)
            workload = registry.register_workload_spec(spec, require_site=True)
            candidate["comparison_run_id"] = baseline["run_id"]
            receipts = {}
            for result in (baseline, candidate):
                run_id = result["run_id"]
                artifact = registry.put_artifact(run_id.encode(), "fixture", run_id=run_id)
                result["evidence_refs"] = [
                    {key: artifact[key] for key in ("artifact_id", "sha256", "size_bytes")}
                ]
                result["provenance"]["workload_sha256"] = workload["digest"]
                receipts[run_id] = registry.record_benchmark_result(result, require_refs=True)

            reopened = ArtifactRegistry(tmpdir)
            self.assertEqual(reopened.get_site_profile(site["site_ref"]), site)
            self.assertEqual(reopened.get_workload_spec(spec["workload_ref"]), spec)
            self.assertEqual(reopened.list_benchmark_results(), [baseline, candidate])
            for result in (baseline, candidate):
                run_id = result["run_id"]
                self.assertEqual(reopened.record_benchmark_result(result, require_refs=True),
                                 receipts[run_id])
                artifact_id = result["evidence_refs"][0]["artifact_id"]
                self.assertTrue(reopened.verify_artifact(artifact_id))
                self.assertEqual(reopened.get_artifact(artifact_id)["run_id"], run_id)
            with self.assertRaises(ValueError):
                reopened.compare_runs("missing-run", candidate["run_id"])
            comparison = reopened.compare_runs(baseline["run_id"], candidate["run_id"])
            self.assertTrue(comparison["comparable"], comparison["reasons"])
            return comparison

    def test_replay_inference(self):
        infer_base = _make_infer_result(
            "run-infer-b0",
            output_tok_s=1000.0,
            ttft_p95_ms=50.0,
            tpot_p95_ms=20.0,
        )
        infer_cand = _make_infer_result(
            "run-infer-c1",
            output_tok_s=1500.0,
            ttft_p95_ms=40.0,
            tpot_p95_ms=10.0,
        )
        infer_cand["judge"]["window_spread_pct"] = 1.9

        comparison = self._replay_pair(_make_infer_workload(), infer_base, infer_cand)
        self.assertEqual(comparison["verdicts"], {"baseline": "PASS", "candidate": "PASS"})
        self.assertEqual(comparison["tier_measured"], {"baseline": "N0", "candidate": "N0"})
        self.assertEqual(comparison["window_spread_pct"], {"baseline": 2.4, "candidate": 1.9})
        metrics = comparison["inference"]
        self.assertAlmostEqual(metrics["output_tok_s"]["delta"], 500.0)
        self.assertAlmostEqual(metrics["output_tok_s"]["speedup"], 1.5)
        self.assertAlmostEqual(metrics["ttft_p95_ms"]["delta"], -10.0)
        self.assertAlmostEqual(metrics["ttft_p95_ms"]["speedup"], 1.25)
        self.assertAlmostEqual(metrics["tpot_p95_ms"]["speedup"], 2.0)
        self.assertIsNone(comparison["training"])

    def test_replay_training(self):
        train_base = _make_train_result(
            "run-train-b0",
            effective_completion_tok_s=2000.0,
            wall_s=200.0,
            tier_measured="N0",
        )
        train_cand = _make_train_result(
            "run-train-c1",
            effective_completion_tok_s=3000.0,
            wall_s=125.0,
            tier_measured="N1",
        )

        comparison = self._replay_pair(_make_train_workload(), train_base, train_cand)
        self.assertEqual(comparison["tier_measured"], {"baseline": "N0", "candidate": "N1"})
        metrics = comparison["training"]
        self.assertAlmostEqual(metrics["effective_completion_tok_s"]["delta"], 1000.0)
        self.assertAlmostEqual(metrics["effective_completion_tok_s"]["speedup"], 1.5)
        self.assertAlmostEqual(metrics["wall_s"]["delta"], -75.0)
        self.assertAlmostEqual(metrics["wall_s"]["speedup"], 1.6)
        self.assertIsNone(comparison["inference"])

    def test_scalar_metrics_share_schema_bounds(self):
        rules = load_schema("benchmark_result_v2")["properties"]
        for kind, factory in (("training", _make_train_result), ("inference", _make_infer_result),
                              ("weight_sync", _make_train_result), ("stability", _make_train_result)):
            for key, field in rules[kind]["properties"].items():
                if "minimum" not in field:
                    continue
                for bad in (False, "123", field["minimum"] - 1):
                    with self.subTest(kind=kind, metric=key, value=bad):
                        result = factory("bad")
                        result[kind][key] = bad
                        with self.assertRaises(ContractError):
                            validate_benchmark_result(result)

    def test_registered_run_must_match_frozen_workload(self):
        with TemporaryDirectory() as tmp:
            registry = ArtifactRegistry(tmp)
            site = _make_site_profile()
            registry.register_site_profile(site)
            registry.register_site_profile(dict(site, site_id="other", site_ref="other@r1"))
            registry.register_workload_spec(_make_infer_workload())
            registry.register_workload_spec(_make_train_workload())
            for section, field, value in (
                (None, "site_ref", "other@r1"),
                (None, "workload_ref", "pilot-trl-grpo@r1"),
                (None, "engine_refs", {"rollout": "unrelated"}),
                (None, "inference", None),
                (None, "status", "invalid"),
                ("inference", "output_tok_s", None),
                ("provenance", "gpu_uuids", []),
                ("provenance", "gpu_uuids", ["GPU-elsewhere"]),
                ("provenance", "gpu_uuids", [d["uuid"] for d in site["devices"]]),
                ("provenance", "gpu_uuids", [site["devices"][0]["uuid"]] * 2),
                ("provenance", "workload_sha256", "0" * 64),
                ("provenance", "workload_snapshot", True),
                ("workload", "timing_boundary", "exclude_prefill"),
                ("judge", "invalid_run_signatures_hit", ["recompile"]),
                ("judge", "verdict", "INVALID"),
                ("judge", "verdict", "ERROR"),
                ("judge", "real_path_passed", "false"),
                (None, "comparison_run_id", ""),
            ):
                with self.subTest(field=field, value=value):
                    result = _make_infer_result("rejected")
                    (result[section] if section else result)[field] = value
                    with self.assertRaises(ContractError):
                        registry.record_benchmark_result(result, require_refs=True)
            with self.assertRaises(ContractError):
                registry.record_benchmark_result(_make_infer_result("rejected"), kind="training")
            self.assertEqual(registry.list_benchmark_results(), [])
            blocked = _make_train_result("not-started", status="blocked", verdict="pending")
            blocked["training"] = None
            blocked["provenance"]["gpu_uuids"] = []
            blocked["provenance"]["workload_sha256"] = "0" * 64
            with self.assertRaisesRegex(ContractError, "workload_sha256"):
                registry.record_benchmark_result(blocked, require_refs=True)
            del blocked["provenance"]["workload_sha256"]
            registry.record_benchmark_result(blocked, require_refs=True)

    def test_site_reservations_block_scores_but_preserve_diagnostics(self):
        with TemporaryDirectory() as tmp:
            registry = ArtifactRegistry(tmp)
            site = _make_site_profile()
            old = _make_infer_result("legacy-reserved")
            registry.record_benchmark_result(old)
            site["devices"][0]["protected"] = "false"
            with self.assertRaises(ContractError):
                registry.register_site_profile(site)
            site["devices"][0]["protected"] = True
            registry.register_site_profile(site)
            registry.register_workload_spec(_make_infer_workload())
            result = _make_infer_result("reserved")
            with self.assertRaisesRegex(ContractError, "protected"):
                registry.record_benchmark_result(result, require_refs=True)
            eligible = _make_infer_result("eligible")
            eligible["provenance"]["gpu_uuids"] = [site["devices"][1]["uuid"]]
            registry.record_benchmark_result(eligible, require_refs=True)
            comparison = registry.compare_runs("eligible", "legacy-reserved")
            self.assertTrue(any("protected site device" in reason for reason in comparison["reasons"]))
            self.assertIsNone(comparison["inference"]["output_tok_s"]["speedup"])
            blocked = _make_infer_result("reserved", status="blocked", verdict="pending")
            blocked["inference"] = None
            registry.record_benchmark_result(blocked, require_refs=True)

    def test_non_comparable_runs_keep_raw_values_without_credit(self):
        with TemporaryDirectory() as tmp:
            registry = ArtifactRegistry(tmp)
            registry.record_benchmark_result(_make_infer_result("base", output_tok_s=100))
            for section, field, value, reason in (
                (None, "workload_ref", "other@r1", "workload_ref mismatch"),
                (None, "site_ref", "other@r1", "site_ref mismatch"),
                ("judge", "verdict", "no_benefit", "candidate.verdict=no_benefit"),
                ("judge", "final_mode", False, "judge.final_mode mismatch"),
                ("judge", "window_spread_pct", 10.01, "candidate.window_spread_pct>10"),
                ("provenance", "gpu_uuids", ["GPU-second"], "provenance.gpu_uuids mismatch"),
                ("provenance", "compile_cache_state", "cold", "provenance.compile_cache_state mismatch"),
                ("inference", "slo_passed", False, "candidate.slo_failed"),
                ("workload", "timing_boundary", "decode_only", "workload.timing_boundary mismatch"),
                (None, "status", "invalid", "candidate.status=invalid"),
            ):
                with self.subTest(field=field):
                    run = _make_infer_result(field, output_tok_s=200)
                    (run[section] if section else run)[field] = value
                    if field == "status":
                        run["judge"]["verdict"] = "INVALID"
                    registry.record_benchmark_result(run)
                    comparison = registry.compare_runs("base", field)
                    self.assertFalse(comparison["comparable"])
                    self.assertIn(reason, comparison["reasons"])
                    metric = comparison["inference"]["output_tok_s"]
                    self.assertEqual(metric["candidate"], 200)
                    self.assertEqual(metric["baseline"], 100)
                    self.assertIsNone(metric["delta"])
                    self.assertIsNone(metric["speedup"])

    def test_unregistered_or_unusable_runs_never_compute_credit(self):
        with TemporaryDirectory() as tmpdir:
            registry = ArtifactRegistry(tmpdir)
            baseline = _make_infer_result("base", output_tok_s=100.0)
            registry.record_benchmark_result(baseline)
            orphan = _make_infer_result("orphan", output_tok_s=10**400)
            registry.record_benchmark_result(orphan)
            comparison = registry.compare_runs("base", "orphan")
            self.assertIn("candidate: site_ref is not registered", comparison["reasons"])
            self.assertIn("candidate: workload_ref is not registered", comparison["reasons"])
            self.assertFalse(comparison["comparable"])
            self.assertEqual(comparison["inference"]["output_tok_s"], {
                "baseline": 100.0, "candidate": 10**400, "delta": None, "speedup": None,
            })

            registry.register_site_profile(_make_site_profile())
            registry.register_workload_spec(_make_infer_workload(), require_site=True)
            for status, verdict in (("blocked", "pending"), ("failed_fatal", "ERROR"),
                                    ("failed_retryable", "ERROR"), ("invalid", "INVALID")):
                with self.subTest(status=status):
                    rejected = _make_infer_result(status, output_tok_s=200,
                                                  status=status, verdict=verdict)
                    registry.record_benchmark_result(rejected, require_refs=True)
                    reopened = ArtifactRegistry(tmpdir)
                    self.assertEqual(reopened.get_benchmark_result(status), rejected)
                    comparison = reopened.compare_runs("base", status)
                    self.assertIn(f"candidate.status={status}", comparison["reasons"])
                    self.assertFalse(comparison["comparable"])
                    self.assertEqual(comparison["inference"]["output_tok_s"], {
                        "baseline": 100.0, "candidate": 200, "delta": None, "speedup": None,
                    })

    def test_comparison_checks_declared_baseline_snapshot_and_gates(self):
        with TemporaryDirectory() as tmpdir:
            registry = ArtifactRegistry(tmpdir)
            registry.register_site_profile(_make_site_profile())
            spec = dict(_make_infer_workload(), slo={"ttft_p95_ms": 100})
            registry.register_workload_spec(spec, require_site=True)
            baseline = _make_infer_result("base", output_tok_s=100)
            baseline["provenance"]["workload_snapshot"] = {"prompt_tokens": 128}
            registry.record_benchmark_result(baseline, require_refs=True)
            for section, field, value, reason in (
                (None, "comparison_run_id", "other-base", "candidate.comparison_run_id mismatch"),
                ("provenance", "workload_snapshot", {"prompt_tokens": 256},
                 "provenance.workload_snapshot mismatch"),
                ("inference", "slo_passed", None, "candidate.slo_unverified"),
                ("judge", "real_path_passed", False, "candidate.real_path_failed"),
            ):
                with self.subTest(field=field):
                    candidate = copy.deepcopy(baseline)
                    candidate.update(run_id=field, comparison_run_id="base")
                    candidate["inference"]["output_tok_s"] = 200
                    (candidate[section] if section else candidate)[field] = value
                    registry.record_benchmark_result(candidate, require_refs=True)
                    comparison = registry.compare_runs("base", field)
                    self.assertIn(reason, comparison["reasons"])
                    self.assertFalse(comparison["comparable"])
                    self.assertIsNone(comparison["inference"]["output_tok_s"]["delta"])
                    self.assertIsNone(comparison["inference"]["output_tok_s"]["speedup"])
            eligible = copy.deepcopy(baseline)
            eligible.update(run_id="eligible", comparison_run_id="base")
            eligible["inference"]["output_tok_s"] = 200
            eligible["provenance"]["git_commits"]["vllm"] = "e" * 40
            registry.record_benchmark_result(eligible, require_refs=True)
            comparison = registry.compare_runs("base", "eligible")
            self.assertTrue(comparison["comparable"], comparison["reasons"])
            self.assertEqual(comparison["inference"]["output_tok_s"]["speedup"], 2.0)
            same = registry.compare_runs("base", "base")
            self.assertIn("run_id must differ", same["reasons"])
            self.assertIsNone(same["inference"]["output_tok_s"]["speedup"])

    def test_finite_inputs_cannot_emit_nonfinite_comparison_values(self):
        with TemporaryDirectory() as tmpdir:
            registry = ArtifactRegistry(tmpdir)
            registry.register_site_profile(_make_site_profile())
            registry.register_workload_spec(_make_infer_workload(), require_site=True)
            for name, value in (("tiny", 1e-308), ("large", 1e308), ("huge", 10**400)):
                registry.record_benchmark_result(
                    _make_infer_result(name, output_tok_s=value), require_refs=True
                )
            comparison = registry.compare_runs("tiny", "large")
            self.assertEqual(comparison["inference"]["output_tok_s"]["delta"], 1e308)
            self.assertIsNone(comparison["inference"]["output_tok_s"]["speedup"])
            comparison = registry.compare_runs("large", "huge")
            self.assertIsNone(comparison["inference"]["output_tok_s"]["delta"])
            self.assertIsNone(comparison["inference"]["output_tok_s"]["speedup"])

    def test_specialized_detection_is_scoped_to_model_task_and_shape(self):
        with TemporaryDirectory() as tmp:
            registry = ArtifactRegistry(tmp)
            registry.register_site_profile(_make_site_profile())
            spec = dict(_make_infer_workload(), workload_id="yolo", workload_ref="yolo@r1",
                        model_ref="detector@s", engine_refs={"execution": "torch@local"},
                        replay_ref="validation@fixed", timing_boundary="input_to_boxes",
                        primary_metric={"name": "images_s", "higher_is_better": True},
                        task_profile={"task": "detection", "model_source": "local@v1",
                                      "weights_sha256": "d" * 64, "inputs": {"size": [640, 640]}})
            digest = registry.register_workload_spec(spec, require_site=True)["digest"]
            base = _make_infer_result("small")
            base.update(workload_ref=spec["workload_ref"], engine_refs=spec["engine_refs"],
                        inference={"images_s": 100})
            base["workload"]["timing_boundary"] = spec["timing_boundary"]
            with self.assertRaises(ContractError):
                registry.record_benchmark_result(base, require_refs=True)
            base["provenance"]["workload_sha256"] = digest
            registry.record_benchmark_result(base, require_refs=True)
            candidate = dict(base, run_id="same-shape", inference={"images_s": 125})
            registry.record_benchmark_result(candidate, require_refs=True)
            match = registry.compare_runs("small", "same-shape")
            self.assertTrue(match["comparable"])
            self.assertEqual(match["inference"]["images_s"]["speedup"], 1.25)

            for key, value in (("model_source", "other@v2"), ("task", "segmentation"),
                               ("weights_sha256", "e" * 64), ("inputs", {"size": [1280, 1280]})):
                changed = copy.deepcopy(spec)
                changed["task_profile"][key] = value
                self.assertNotEqual(canonical_digest(changed), digest)
                with self.assertRaises(ContractError):
                    registry.register_workload_spec(changed)
            changed.update(workload_ref="yolo@r2", revision="r2")
            other_hash = registry.register_workload_spec(changed)["digest"]
            large = copy.deepcopy(candidate)
            large.update(workload_ref="yolo@r2", run_id="large")
            with self.assertRaises(ContractError):
                registry.record_benchmark_result(large, require_refs=True)
            large["provenance"]["workload_sha256"] = other_hash
            registry.record_benchmark_result(large, require_refs=True)
            comparison = registry.compare_runs("small", "large")
            self.assertFalse(comparison["comparable"])
            self.assertIsNone(comparison["inference"]["images_s"]["delta"])
            self.assertIsNone(comparison["inference"]["images_s"]["speedup"])

    def test_interactive_segmentation_and_generation_use_task_specific_latency(self):
        with TemporaryDirectory() as tmp:
            registry = ArtifactRegistry(tmp)
            registry.register_site_profile(_make_site_profile())
            for name, task, inputs in (
                ("sam", "mask_decode", {"points": 2, "embedding_cache": "warm"}),
                ("flux", "text_to_image", {"pixels": [1024, 1024], "steps": 20}),
                ("sdxl", "image_to_image", {"pixels": [768, 1024], "steps": 15}),
                ("krea", "text_to_image", {"pixels": [768, 768], "steps": 24}),
            ):
                with self.subTest(model=name):
                    # Synthetic inputs and hashes test contracts only, never published model scores.
                    spec = dict(_make_infer_workload(), workload_id=name, workload_ref=name + "@r1",
                                model_ref=name + "@fixture", engine_refs={"execution": "torch@local"},
                                replay_ref="fixtures@fixed", timing_boundary="request_to_result",
                                primary_metric={"name": "latency_ms", "higher_is_better": False},
                                task_profile={"task": task, "model_source": name + "@local",
                                              "weights_sha256": "a" * 64, "inputs": inputs})
                    digest = registry.register_workload_spec(spec, require_site=True)["digest"]
                    for suffix, latency in (("-base", 20), ("-opt", 16)):
                        run = _make_infer_result(name + suffix)
                        run.update(workload_ref=spec["workload_ref"], engine_refs=spec["engine_refs"],
                                   inference={"latency_ms": latency})
                        run["provenance"]["workload_sha256"] = digest
                        run["workload"]["timing_boundary"] = spec["timing_boundary"]
                        registry.record_benchmark_result(run, require_refs=True)
                    result = registry.compare_runs(name + "-base", name + "-opt")
                    self.assertEqual(result["inference"]["latency_ms"]["speedup"], 1.25)
            result = registry.compare_runs("flux-base", "krea-opt")
            self.assertIsNone(result["inference"]["latency_ms"]["speedup"])

    def test_registered_artifacts_stream_and_are_rechecked(self):
        with TemporaryDirectory() as tmp:
            registry = ArtifactRegistry(tmp)
            registry.register_site_profile(_make_site_profile())
            registry.register_workload_spec(_make_infer_workload())
            record = _make_infer_result("trace")
            path = Path(tmp) / "trace.bin"
            path.write_bytes(b"x" * (2**20 + 5))
            with patch.object(Path, "read_bytes", side_effect=AssertionError("whole-file read")):
                art = registry.put_artifact(path, "trace", run_id="trace")
            other = registry.put_artifact(path, "trace", run_id="another-run")
            self.assertEqual(other["sha256"], art["sha256"])
            for ref in ({"artifact_id": "missing"}, dict(art, sha256="0" * 64),
                        dict(art, path="wrong"), dict(art, kind="judge"), other):
                record["evidence_refs"] = [ref]
                with self.assertRaises(ContractError):
                    registry.record_benchmark_result(record, require_refs=True)
            record["evidence_refs"] = [art]
            registry.record_benchmark_result(record, require_refs=True)
            registry.record_benchmark_result(_make_infer_result("baseline"), require_refs=True)
            self.assertTrue(registry.compare_runs("baseline", "trace")["comparable"])
            with patch.object(Path, "open", side_effect=PermissionError):
                unreadable = registry.compare_runs("baseline", "trace")
            self.assertIn("candidate: missing or corrupt evidence artifact", unreadable["reasons"])
            Path(art["path"]).write_bytes(b"changed")
            changed = registry.compare_runs("baseline", "trace")
            self.assertFalse(changed["comparable"])
            self.assertIsNone(changed["inference"]["output_tok_s"]["delta"])
            self.assertIsNone(changed["inference"]["output_tok_s"]["speedup"])

    def test_get_a0_status_delegates_to_a0_store(self):
        with TemporaryDirectory() as tmpdir:
            reg_dir = Path(tmpdir) / "registry"
            a0_dir = Path(tmpdir) / "a0_store"

            unconfigured = ArtifactRegistry(reg_dir)
            with self.assertRaises(ValueError):
                unconfigured.get_a0_status(str(uuid4()))

            store = Store(a0_dir)
            running_job = str(uuid4())
            done_job = str(uuid4())
            self.assertTrue(store.claim(running_job, "api"))
            self.assertTrue(store.claim(done_job, "codex"))
            store.finish(
                {
                    "job_id": done_job,
                    "status": "succeeded",
                    "error_code": None,
                    "harness_unchanged": True,
                }
            )

            registry = ArtifactRegistry(reg_dir, a0_store_dir=a0_dir)
            running_status = registry.get_a0_status(running_job)
            self.assertEqual(running_status["job_id"], running_job)
            self.assertEqual(running_status["driver"], "api")
            self.assertEqual(running_status["status"], "running")
            self.assertFalse(running_status["cancel_requested"])

            done_status = registry.get_a0_status(done_job)
            self.assertEqual(done_status["job_id"], done_job)
            self.assertEqual(done_status["status"], "succeeded")
            self.assertTrue(done_status["harness_unchanged"])

            self.assertIsNone(registry.get_a0_status(str(uuid4())))


if __name__ == "__main__":
    unittest.main()
