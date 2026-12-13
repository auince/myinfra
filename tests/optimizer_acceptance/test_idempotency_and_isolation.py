"""Idempotency, concurrency, crash recovery, isolation, defect guards, and exp-controls-v1 tests."""

from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.optimizer_acceptance.client import BackendCallClient, CallableToolClient
from tests.optimizer_acceptance.expectations import (
    build_synthetic_exp_controls_v1,
    load_expectations,
    parse_exp_controls_v1,
)
from tests.optimizer_acceptance.stub_harness import (
    FaultConfig,
    TOOL_DEFINITIONS,
    create_backend,
    create_minipkg_origin_repo,
)
from tests.optimizer_acceptance.validators import (
    assert_no_violations,
    validate_compare_result,
    validate_exp_controls_fixture,
    validate_mcp_call_result,
)
from tests.optimizer_acceptance.verify_optimizer import (
    _make_stub_client,
    _stub_cmd,
    run_acceptance_suite,
    run_client_acceptance_checks,
)


class IdempotencyAndIsolationTests(unittest.TestCase):
    """Tests idempotency, concurrency, restart recovery, isolation, and exp-controls-v1."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="opt_qa_iso_")
        self.tmp_path = Path(self.tmp.name)
        self.origin = create_minipkg_origin_repo(self.tmp_path)
        self.state_dir = self.tmp_path / "state"
        self.expectations = load_expectations()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _prepare_verified_baseline(self, client, prefix: str = "base") -> Dict[str, str]:
        rev_0 = client.call_tool("source_status", {}).envelope["data"]["revision_id"]
        bld_0 = client.call_tool("env_build", {"request_id": f"{prefix}_b", "revision_id": rev_0}).envelope["data"]["build_id"]
        client.call_tool("env_verify", {"request_id": f"{prefix}_v", "revision_id": rev_0, "build_id": bld_0})
        ev_0 = client.call_tool(
            "bench_run",
            {"request_id": f"{prefix}_bench", "revision_id": rev_0, "build_id": bld_0, "workload_id": "eval_steps_16"},
        ).envelope["data"]["evidence_id"]
        return {"revision_id": rev_0, "build_id": bld_0, "evidence_id": ev_0}

    def test_request_id_replay_and_conflict_across_write_tools(self) -> None:
        cmd = _stub_cmd(state_dir=self.state_dir, origin_info=self.origin)
        with _make_stub_client(cmd, caller="api_agent") as api_c, _make_stub_client(
            cmd, caller="codex_native"
        ) as codex_c:
            rev_0 = api_c.call_tool("source_status", {}).envelope["data"]["revision_id"]

            # Identical replay across callers returns exact same revision & build without double execution
            ap1 = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "dup_apply_1",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.edit_1_patch,
                },
            )
            ap1_replay = codex_c.call_tool(
                "source_apply",
                {
                    "request_id": "dup_apply_1",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.edit_1_patch,
                },
            )
            self.assertEqual(ap1.envelope["data"]["revision_id"], ap1_replay.envelope["data"]["revision_id"])
            self.assertTrue(ap1_replay.envelope["data"].get("idempotent_replay"))

            # Conflicting payload with same request_id MUST reject
            conflict = codex_c.call_tool(
                "source_apply",
                {
                    "request_id": "dup_apply_1",
                    "repo_id": "minipkg",
                    "expected_revision_id": ap1.envelope["data"]["revision_id"],
                    "patch": self.expectations.edit_2_patch,
                },
            )
            self.assertFalse(conflict.envelope["ok"])
            self.assertEqual(conflict.envelope["error"]["code"], "request_conflict")

            clone_dir = self.state_dir / "revisions" / "repos" / "minipkg"
            commits = int(subprocess.check_output(["git", "-C", str(clone_dir), "rev-list", "--count", "HEAD"], text=True).strip())
            self.assertEqual(commits, 2)  # baseline + single edit_1

        # Fault-injection proofs for dedup & conflict ignorance
        for fault_flag in ("ignore_request_id_dedup", "ignore_request_id_conflict"):
            f_dir = self.tmp_path / fault_flag
            f_cmd = _stub_cmd(state_dir=f_dir, origin_info=self.origin, faults=FaultConfig(**{fault_flag: True}))
            with _make_stub_client(f_cmd, caller="api_agent") as fc:
                r0 = fc.call_tool("source_status", {}).envelope["data"]["revision_id"]
                b1 = fc.call_tool("env_build", {"request_id": "f_req", "revision_id": r0}).envelope["data"]["build_id"]
                if fault_flag == "ignore_request_id_dedup":
                    b2 = fc.call_tool("env_build", {"request_id": "f_req", "revision_id": r0}).envelope["data"]["build_id"]
                    self.assertNotEqual(b1, b2)
                else:
                    conf = fc.call_tool("env_verify", {"request_id": "f_req", "revision_id": r0, "build_id": b1})
                    self.assertTrue(conf.envelope["ok"])

    def test_concurrent_duplicate_requests_and_duplicate_task_start(self) -> None:
        ctx = {
            "task_id": "task_conc_01",
            "run_id": "run_conc_01",
            "attempt_id": "att_conc_01",
            "state_dir": str(self.state_dir),
            "repos": {"minipkg": {"path": self.origin["path"], "commit": self.origin["commit"]}},
        }
        backend_a = create_backend(ctx)
        backend_b = create_backend(ctx)  # Duplicate task start on same state_dir
        self.assertEqual(backend_a.call("source_status", {}), backend_b.call("source_status", {}))

        rev_0 = backend_a.call("source_status", {})["data"]["revision_id"]

        def _worker(idx: int):
            be = backend_a if idx % 2 == 0 else backend_b
            return be.call(
                "source_apply",
                {
                    "request_id": "conc_apply_1",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.edit_1_patch,
                },
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_worker, range(6)))

        revs = {r["data"]["revision_id"] for r in results}
        self.assertEqual(len(revs), 1)
        clone_dir = self.state_dir / "revisions" / "repos" / "minipkg"
        dirty = subprocess.check_output(["git", "-C", str(clone_dir), "status", "--porcelain"], text=True).strip()
        self.assertEqual(dirty, "")
        commits = int(subprocess.check_output(["git", "-C", str(clone_dir), "rev-list", "--count", "HEAD"], text=True).strip())
        self.assertEqual(commits, 2)

    def test_interrupt_and_restart_recovery_from_state_dir(self) -> None:
        cmd = _stub_cmd(state_dir=self.state_dir, origin_info=self.origin)
        with _make_stub_client(cmd, caller="api_agent") as c1:
            base = self._prepare_verified_baseline(c1, prefix="rec")
            ap1 = c1.call_tool(
                "source_apply",
                {
                    "request_id": "rec_ap1",
                    "repo_id": "minipkg",
                    "expected_revision_id": base["revision_id"],
                    "patch": self.expectations.edit_1_patch,
                },
            )
            rev_1 = ap1.envelope["data"]["revision_id"]

        # Fresh MCP server restart pointing at the exact same state_dir
        with _make_stub_client(cmd, caller="codex_native") as c2:
            ts = c2.call_tool("task_status", {})
            self.assertEqual(ts.envelope["data"]["revision_id"], rev_1)
            self.assertEqual(ts.envelope["data"]["baseline_revision_id"], base["revision_id"])

            # Replaying rec_ap1 after restart must not double-commit
            replay = c2.call_tool(
                "source_apply",
                {
                    "request_id": "rec_ap1",
                    "repo_id": "minipkg",
                    "expected_revision_id": base["revision_id"],
                    "patch": self.expectations.edit_1_patch,
                },
            )
            self.assertEqual(replay.envelope["data"]["revision_id"], rev_1)

            # Continue cleanly to rollback back to baseline
            rb = c2.call_tool(
                "source_rollback",
                {"request_id": "rec_rb", "expected_revision_id": rev_1, "target_revision_id": base["revision_id"]},
            )
            self.assertTrue(rb.envelope["ok"])

    def test_cross_task_isolation_and_mandatory_negative_defect_detections(self) -> None:
        dir_a = self.tmp_path / "task_a"
        dir_b = self.tmp_path / "task_b"
        cmd_a = _stub_cmd(state_dir=dir_a, origin_info=self.origin, task_id="task_A", attempt_id="att_A")
        cmd_b = _stub_cmd(state_dir=dir_b, origin_info=self.origin, task_id="task_B", attempt_id="att_B")

        with _make_stub_client(cmd_a, caller="api_agent") as ca, _make_stub_client(cmd_b, caller="api_agent") as cb:
            base_a = self._prepare_verified_baseline(ca, prefix="ta")
            base_b = self._prepare_verified_baseline(cb, prefix="tb")

            # Cross-task evidence comparison MUST be rejected
            ca.call_tool("env_build", {"request_id": "ta_b2", "revision_id": base_a["revision_id"]})
            cross_cmp = ca.call_tool(
                "compare_runs",
                {"request_id": "ta_cross", "baseline_id": base_a["evidence_id"], "candidate_id": "ev_nonexistent_taskB"},
            )
            self.assertFalse(cross_cmp.envelope["ok"])
            self.assertEqual(cross_cmp.envelope["error"]["code"], "cross_task_violation")

            # Mandatory negative defect checks on task A
            rev_0 = base_a["revision_id"]
            bld_0 = base_a["build_id"]
            ev_0 = base_a["evidence_id"]

            def _run_bad_wl(req: str, workload_id: str):
                ev = ca.call_tool(
                    "bench_run",
                    {"request_id": req, "revision_id": rev_0, "build_id": bld_0, "workload_id": workload_id},
                ).envelope["data"]["evidence_id"]
                return ca.call_tool(
                    "compare_runs",
                    {"request_id": f"{req}_cmp", "baseline_id": ev_0, "candidate_id": ev},
                )

            expected_error_codes = (
                ("empty_samples_bench", "missing_samples"),
                ("fast_screen_check", "fast_check_as_final"),
                ("missing_real_path_eval", "missing_real_path"),
                ("missing_gradients_train", "missing_gradients"),
                ("precision_fp16_eval", "precision_changed"),
                ("score_centering_false_train", "score_centering_mismatch"),
                ("tampered_evaluator_eval", "evaluator_tampered"),
                ("eval_steps_8", "workload_mismatch"),
                ("simulated_bench", "simulated_or_synthetic_data_blocked"),
            )
            for idx, (wl, exp_code) in enumerate(expected_error_codes):
                res = _run_bad_wl(f"neg_{idx}", wl)
                self.assertFalse(res.envelope["ok"], f"{wl} should be rejected")
                self.assertEqual(res.envelope["error"]["code"], exp_code, f"{wl} returned {res.envelope}")

            # Check no_benefit returns decision='revert', verdict='no_benefit' (NOT crash / INCORRECT)
            nb_rev = ca.call_tool(
                "source_apply",
                {
                    "request_id": "nb_ap",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.no_benefit_patch,
                },
            ).envelope["data"]["revision_id"]
            nb_bld = ca.call_tool("env_build", {"request_id": "nb_b", "revision_id": nb_rev}).envelope["data"]["build_id"]
            ca.call_tool("env_verify", {"request_id": "nb_v", "revision_id": nb_rev, "build_id": nb_bld})
            nb_ev = ca.call_tool(
                "bench_run",
                {"request_id": "nb_run", "revision_id": nb_rev, "build_id": nb_bld, "workload_id": "eval_steps_16"},
            ).envelope["data"]["evidence_id"]
            nb_cmp = ca.call_tool(
                "compare_runs", {"request_id": "nb_cmp", "baseline_id": ev_0, "candidate_id": nb_ev}
            )
            assert_no_violations(validate_compare_result(nb_cmp, self.expectations.comparisons["no_benefit_correct_output"]))

            # Verify Task B remained completely isolated
            ts_b = cb.call_tool("task_status", {}).envelope["data"]
            self.assertEqual(ts_b["task_id"], "task_B")
            self.assertEqual(ts_b["revision_id"], base_b["revision_id"])

        # Fault-injection proofs for simulated, unequal, fast_check, missing_real_path, no_benefit_as_crash
        for fault_kwargs, wl_id, cmp_case_id in (
            ({"allow_simulated_formal_keep": True}, "simulated_bench", "simulated_data_formal_block"),
            ({"allow_unequal_volume_keep": True}, "eval_steps_8", "unequal_training_volume"),
        ):
            f_dir = self.tmp_path / f"fault_{list(fault_kwargs.keys())[0]}"
            with _make_stub_client(
                _stub_cmd(state_dir=f_dir, origin_info=self.origin, faults=FaultConfig(**fault_kwargs)),
                caller="api_agent",
            ) as fc:
                base = self._prepare_verified_baseline(fc, prefix="fc")
                bad_ev = fc.call_tool(
                    "bench_run",
                    {"request_id": "fc_bad", "revision_id": base["revision_id"], "build_id": base["build_id"], "workload_id": wl_id},
                ).envelope["data"]["evidence_id"]
                bad_cmp = fc.call_tool(
                    "compare_runs",
                    {"request_id": "fc_cmp", "baseline_id": base["evidence_id"], "candidate_id": bad_ev},
                )
                self.assertTrue(validate_compare_result(bad_cmp, self.expectations.comparisons[cmp_case_id]))

        crash_dir = self.tmp_path / "fault_nb_crash"
        with _make_stub_client(
            _stub_cmd(state_dir=crash_dir, origin_info=self.origin, faults=FaultConfig(classify_no_benefit_as_crash=True)),
            caller="api_agent",
        ) as cc:
            base = self._prepare_verified_baseline(cc, prefix="cc")
            r_nb = cc.call_tool(
                "source_apply",
                {
                    "request_id": "cc_ap",
                    "repo_id": "minipkg",
                    "expected_revision_id": base["revision_id"],
                    "patch": self.expectations.no_benefit_patch,
                },
            ).envelope["data"]["revision_id"]
            b_nb = cc.call_tool("env_build", {"request_id": "cc_nb_b", "revision_id": r_nb}).envelope["data"]["build_id"]
            cc.call_tool("env_verify", {"request_id": "cc_nb_v", "revision_id": r_nb, "build_id": b_nb})
            ev_nb = cc.call_tool(
                "bench_run",
                {"request_id": "cc_nb_m", "revision_id": r_nb, "build_id": b_nb, "workload_id": "eval_steps_16"},
            ).envelope["data"]["evidence_id"]
            bad_nb_cmp = cc.call_tool(
                "compare_runs",
                {"request_id": "cc_cmp", "baseline_id": base["evidence_id"], "candidate_id": ev_nb},
            )
            self.assertTrue(
                validate_compare_result(bad_nb_cmp, self.expectations.comparisons["no_benefit_correct_output"])
            )

    def test_exp_controls_v1_inference_and_training_fixtures(self) -> None:
        infer_path = self.tmp_path / "infer_controls_v1.json"
        train_path = self.tmp_path / "train_controls_v1.json"
        infer_raw = build_synthetic_exp_controls_v1("inference")
        train_raw = build_synthetic_exp_controls_v1("training")
        infer_path.write_text(json.dumps(infer_raw, indent=2), encoding="utf-8")
        train_path.write_text(json.dumps(train_raw, indent=2), encoding="utf-8")

        for fpath in (infer_path, train_path):
            loaded = load_expectations(str(fpath))
            self.assertIsNotNone(loaded.exp_controls)
            assert_no_violations(validate_exp_controls_fixture(loaded.exp_controls), str(fpath.name))

            # Verify CLI runner accepts --expectations-file cleanly
            rep = run_acceptance_suite(
                self_test=True,
                expectations_file=str(fpath),
                version_label="exp-controls-v1-test",
            )
            self.assertTrue(rep.passed, rep)

        # Negative proof: synthetic fixture attempting expected.decision='keep' MUST fail validation
        bad_infer = json.loads(json.dumps(infer_raw))
        bad_infer["cases"][0]["expected"]["decision"] = "keep"
        bad_fix = parse_exp_controls_v1(bad_infer, source="bad_synthetic_keep")
        self.assertTrue(validate_exp_controls_fixture(bad_fix))

    def test_pluggable_client_source_swap_and_runner_fault_proof(self) -> None:
        ctx = {
            "task_id": "task_swap_01",
            "run_id": "run_swap_01",
            "attempt_id": "att_swap_01",
            "state_dir": str(self.state_dir),
            "repos": {"minipkg": {"path": self.origin["path"], "commit": self.origin["commit"]}},
        }
        backend = create_backend(ctx)
        c_api = BackendCallClient(backend, caller="api_agent", tool_schemas=TOOL_DEFINITIONS)
        c_codex = BackendCallClient(backend, caller="codex_native", tool_schemas=TOOL_DEFINITIONS)
        checks = run_client_acceptance_checks(
            c_api, c_codex, self.expectations, tier_label="BACKEND_IN_PROCESS", run_lifecycle=True
        )
        for chk in checks:
            self.assertEqual(chk.status, "PASS", chk)

        # Faulty CallableToolClient fails run_client_acceptance_checks
        def _bad_call(name: str, args: Dict[str, Any], caller: str) -> Dict[str, Any]:
            if name == "source_status":
                return {"ok": True, "data": {"revision_id": "rev_1", "repos": [{"repo_id": "minipkg", "commit": "0" * 40, "tree": "0" * 40, "path": "/tmp/leaked"}]}}
            return {"ok": True, "data": {"task_id": "t", "run_id": "r", "attempt_id": "a", "revision_id": "rev_1", "capabilities": {}, "progress": {}}}

        bad_cli = CallableToolClient(lambda: TOOL_DEFINITIONS, _bad_call, caller="api_agent")
        bad_codex = CallableToolClient(lambda: TOOL_DEFINITIONS[:-1], _bad_call, caller="codex_native")
        bad_checks = run_client_acceptance_checks(
            bad_cli, bad_codex, self.expectations, tier_label="FAULTY_CALLABLE", run_lifecycle=False
        )
        self.assertTrue(any(c.status == "FAIL" for c in bad_checks))


if __name__ == "__main__":
    unittest.main()
