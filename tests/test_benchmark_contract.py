import copy
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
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
        "replay_ref": "/data/lch/Projects/GRPO/train_mixed.jsonl",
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

    def test_compare_runs_inference_and_training(self):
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

        with TemporaryDirectory() as tmpdir:
            registry = ArtifactRegistry(tmpdir)
            for doc in (infer_base, infer_cand, train_base, train_cand):
                registry.record_benchmark_result(doc)

            infer_cmp = registry.compare_runs("run-infer-b0", "run-infer-c1")
            self.assertEqual(infer_cmp["verdicts"], {"baseline": "PASS", "candidate": "PASS"})
            self.assertEqual(infer_cmp["tier_measured"], {"baseline": "N0", "candidate": "N0"})
            self.assertEqual(
                infer_cmp["window_spread_pct"], {"baseline": 2.4, "candidate": 1.9}
            )
            self.assertAlmostEqual(infer_cmp["inference"]["output_tok_s"]["delta"], 500.0)
            self.assertAlmostEqual(infer_cmp["inference"]["output_tok_s"]["speedup"], 1.5)
            self.assertAlmostEqual(infer_cmp["inference"]["ttft_p95_ms"]["delta"], -10.0)
            self.assertAlmostEqual(infer_cmp["inference"]["ttft_p95_ms"]["speedup"], 1.25)
            self.assertAlmostEqual(infer_cmp["inference"]["tpot_p95_ms"]["speedup"], 2.0)
            self.assertIsNone(infer_cmp["training"])

            train_cmp = registry.compare_runs("run-train-b0", "run-train-c1")
            self.assertEqual(train_cmp["tier_measured"], {"baseline": "N0", "candidate": "N1"})
            self.assertAlmostEqual(
                train_cmp["training"]["effective_completion_tok_s"]["delta"], 1000.0
            )
            self.assertAlmostEqual(
                train_cmp["training"]["effective_completion_tok_s"]["speedup"], 1.5
            )
            self.assertAlmostEqual(train_cmp["training"]["wall_s"]["delta"], -75.0)
            self.assertAlmostEqual(train_cmp["training"]["wall_s"]["speedup"], 1.6)
            self.assertIsNone(train_cmp["inference"])

            with self.assertRaises(ValueError):
                registry.compare_runs("missing-run", "run-infer-c1")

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
