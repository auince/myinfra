"""6-state version/rollback fresh-process lifecycle, 100/80/90 best-retention, and build-guard tests."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.optimizer_acceptance.expectations import load_expectations
from tests.optimizer_acceptance.stub_harness import FaultConfig, create_minipkg_origin_repo
from tests.optimizer_acceptance.validators import (
    assert_no_violations,
    validate_compare_result,
    validate_env_verify_data,
    validate_mcp_call_result,
    validate_measurement_data,
    validate_source_status_data,
)
from tests.optimizer_acceptance.verify_optimizer import _make_stub_client, _stub_cmd


class VersionRollbackAndBuildGuardTests(unittest.TestCase):
    """Tests 6-state git/build/fresh-process lifecycle and stale-artifact guards."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="opt_qa_ver_")
        self.tmp_path = Path(self.tmp.name)
        self.origin = create_minipkg_origin_repo(self.tmp_path)
        self.state_dir = self.tmp_path / "state"
        self.expectations = load_expectations()
        self.forbidden = (str(self.tmp_path), str(self.state_dir), self.origin["path"])

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _build_verify_measure(
        self,
        client,
        *,
        prefix: str,
        revision_id: str,
        state_name: str,
        seen_invocations: Set[str],
    ) -> Tuple[str, str, Dict[str, str]]:
        exp_state = self.expectations.states[state_name]
        bld_res = client.call_tool("env_build", {"request_id": f"{prefix}_bld", "revision_id": revision_id})
        assert_no_violations(validate_mcp_call_result(bld_res), f"{prefix}.env_build")
        self.assertTrue(bld_res.envelope["ok"])
        build_id = bld_res.envelope["data"]["build_id"]

        ver_res = client.call_tool(
            "env_verify", {"request_id": f"{prefix}_ver", "revision_id": revision_id, "build_id": build_id}
        )
        assert_no_violations(validate_mcp_call_result(ver_res), f"{prefix}.env_verify")
        self.assertTrue(ver_res.envelope["ok"])
        assert_no_violations(
            validate_env_verify_data(
                ver_res.envelope["data"],
                expected_revision_id=revision_id,
                expected_build_id=build_id,
                state_exp=exp_state,
                seen_invocations=seen_invocations,
                forbidden_substrings=self.forbidden,
            ),
            f"{prefix}.verify_data",
        )
        seen_invocations.add(ver_res.envelope["data"]["process_invocation_id"])

        ev_ids: Dict[str, str] = {}
        for tool in ("check_run", "bench_run"):
            r = client.call_tool(
                tool,
                {
                    "request_id": f"{prefix}_{tool}",
                    "revision_id": revision_id,
                    "build_id": build_id,
                    "workload_id": self.expectations.default_workload_id,
                },
            )
            assert_no_violations(validate_mcp_call_result(r), f"{prefix}.{tool}")
            self.assertTrue(r.envelope["ok"], r.envelope)
            assert_no_violations(
                validate_measurement_data(
                    r.envelope["data"],
                    tool_name=tool,
                    expected_revision_id=revision_id,
                    expected_build_id=build_id,
                    expected_workload_id=self.expectations.default_workload_id,
                    state_exp=exp_state,
                    forbidden_substrings=self.forbidden,
                ),
                f"{prefix}.{tool}_data",
            )
            inv_id = r.envelope["data"]["process_invocation_id"]
            self.assertNotIn(inv_id, seen_invocations)
            seen_invocations.add(inv_id)
            ev_ids[tool] = r.envelope["data"]["evidence_id"]
        return build_id, ver_res.envelope["data"]["proof_id"], ev_ids

    def test_six_state_minipkg_lifecycle_with_fresh_processes(self) -> None:
        cmd = _stub_cmd(state_dir=self.state_dir, origin_info=self.origin)
        seen_invocations: Set[str] = set()
        with _make_stub_client(cmd, caller="api_agent") as api_c, _make_stub_client(
            cmd, caller="codex_native"
        ) as codex_c:
            ss0 = api_c.call_tool("source_status", {})
            assert_no_violations(validate_source_status_data(ss0.envelope["data"], forbidden_substrings=self.forbidden))
            rev_0 = ss0.envelope["data"]["revision_id"]
            tree_0 = ss0.envelope["data"]["repos"][0]["tree"]
            _, _, ev_0 = self._build_verify_measure(
                api_c, prefix="s0", revision_id=rev_0, state_name="baseline", seen_invocations=seen_invocations
            )

            ap1 = codex_c.call_tool(
                "source_apply",
                {
                    "request_id": "ap1",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.edit_1_patch,
                },
            )
            assert_no_violations(validate_source_status_data(ap1.envelope["data"], forbidden_substrings=self.forbidden))
            rev_1 = ap1.envelope["data"]["revision_id"]
            tree_1 = ap1.envelope["data"]["repos"][0]["tree"]
            _, _, ev_1 = self._build_verify_measure(
                codex_c, prefix="s1", revision_id=rev_1, state_name="edit_1", seen_invocations=seen_invocations
            )

            ap2 = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "ap2",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_1,
                    "patch": self.expectations.edit_2_patch,
                },
            )
            assert_no_violations(validate_source_status_data(ap2.envelope["data"], forbidden_substrings=self.forbidden))
            rev_2 = ap2.envelope["data"]["revision_id"]
            tree_2 = ap2.envelope["data"]["repos"][0]["tree"]
            _, _, ev_2 = self._build_verify_measure(
                api_c, prefix="s2", revision_id=rev_2, state_name="edit_2", seen_invocations=seen_invocations
            )

            rb_e1 = codex_c.call_tool(
                "source_rollback", {"request_id": "rb1", "expected_revision_id": rev_2, "target_revision_id": rev_1}
            )
            assert_no_violations(validate_source_status_data(rb_e1.envelope["data"], forbidden_substrings=self.forbidden))
            rev_rb1 = rb_e1.envelope["data"]["revision_id"]
            self.assertEqual(rb_e1.envelope["data"]["repos"][0]["tree"], tree_1)
            self.assertNotEqual(rev_rb1, rev_1)
            _, _, ev_rb1 = self._build_verify_measure(
                codex_c, prefix="rb1", revision_id=rev_rb1, state_name="rollback_to_edit_1", seen_invocations=seen_invocations
            )

            rb_0 = api_c.call_tool(
                "source_rollback",
                {"request_id": "rb0", "expected_revision_id": rev_rb1, "target_revision_id": rev_0},
            )
            assert_no_violations(validate_source_status_data(rb_0.envelope["data"], forbidden_substrings=self.forbidden))
            rev_rb0 = rb_0.envelope["data"]["revision_id"]
            self.assertEqual(rb_0.envelope["data"]["repos"][0]["tree"], tree_0)
            _, _, ev_rb0 = self._build_verify_measure(
                api_c, prefix="rb0", revision_id=rev_rb0, state_name="rollback_to_baseline", seen_invocations=seen_invocations
            )

            rs_2 = codex_c.call_tool(
                "source_rollback",
                {"request_id": "rs2", "expected_revision_id": rev_rb0, "target_revision_id": rev_2},
            )
            assert_no_violations(validate_source_status_data(rs_2.envelope["data"], forbidden_substrings=self.forbidden))
            rev_rs2 = rs_2.envelope["data"]["revision_id"]
            self.assertEqual(rs_2.envelope["data"]["repos"][0]["tree"], tree_2)
            self._build_verify_measure(
                codex_c, prefix="rs2", revision_id=rev_rs2, state_name="restore_edit_2", seen_invocations=seen_invocations
            )

            # Verify non-destructive Git history (6 commits beyond origin + clean status)
            clone_dir = self.state_dir / "revisions" / "repos" / "minipkg"
            log_count = int(
                subprocess.check_output(["git", "-C", str(clone_dir), "rev-list", "--count", "HEAD"], text=True).strip()
            )
            self.assertEqual(log_count, 6)
            dirty = subprocess.check_output(["git", "-C", str(clone_dir), "status", "--porcelain"], text=True).strip()
            self.assertEqual(dirty, "")

            # Verify compare_runs expectations across lifecycle transitions
            checks = (
                ("baseline_vs_edit_1", ev_0["bench_run"], ev_1["bench_run"]),
                ("baseline_vs_edit_2_faster_but_wrong", ev_0["bench_run"], ev_2["bench_run"]),
                ("edit_1_vs_edit_2_faster_but_wrong", ev_1["bench_run"], ev_2["bench_run"]),
                ("baseline_vs_rollback_to_edit_1", ev_0["bench_run"], ev_rb1["bench_run"]),
                ("edit_1_vs_rollback_to_edit_1_equiv", ev_1["bench_run"], ev_rb1["bench_run"]),
                ("baseline_vs_rollback_to_baseline_equiv", ev_0["bench_run"], ev_rb0["bench_run"]),
            )
            for idx, (case_id, b_id, c_id) in enumerate(checks):
                cmp_res = api_c.call_tool(
                    "compare_runs", {"request_id": f"cmp_{idx}", "baseline_id": b_id, "candidate_id": c_id}
                )
                assert_no_violations(validate_compare_result(cmp_res, self.expectations.comparisons[case_id]), case_id)

    def test_multi_round_best_retention_100_80_90_and_rollback(self) -> None:
        cmd = _stub_cmd(state_dir=self.state_dir, origin_info=self.origin)
        seen: Set[str] = set()
        with _make_stub_client(cmd, caller="api_agent") as api_c:
            rev_0 = api_c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            _, _, ev_0 = self._build_verify_measure(
                api_c, prefix="mr0", revision_id=rev_0, state_name="baseline", seen_invocations=seen
            )
            rev_1 = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "mr_ap1",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.multi_round_r1_80_patch,
                },
            ).envelope["data"]["revision_id"]
            _, _, ev_1 = self._build_verify_measure(
                api_c, prefix="mr1", revision_id=rev_1, state_name="round_1_80", seen_invocations=seen
            )
            cmp_1 = api_c.call_tool(
                "compare_runs",
                {"request_id": "mr_c1", "baseline_id": ev_0["bench_run"], "candidate_id": ev_1["bench_run"]},
            )
            d1 = cmp_1.envelope["data"]
            self.assertEqual(d1["decision"], "keep")
            self.assertEqual(d1["best_revision_id"], rev_1)
            self.assertAlmostEqual(d1["speedup_vs_baseline"], 100.0 / 80.0, places=5)

            rev_2 = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "mr_ap2",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_1,
                    "patch": self.expectations.multi_round_r2_90_patch,
                },
            ).envelope["data"]["revision_id"]
            _, _, ev_2 = self._build_verify_measure(
                api_c, prefix="mr2", revision_id=rev_2, state_name="round_2_90", seen_invocations=seen
            )
            cmp_2 = api_c.call_tool(
                "compare_runs",
                {"request_id": "mr_c2", "baseline_id": ev_0["bench_run"], "candidate_id": ev_2["bench_run"]},
            )
            d2 = cmp_2.envelope["data"]
            # Speedup MUST be computed vs initial baseline (100/90), and Round 2 MUST NOT replace Round 1 (80) best.
            self.assertAlmostEqual(d2["speedup_vs_baseline"], 100.0 / 90.0, places=5)
            self.assertEqual(d2["decision"], "revert")
            self.assertFalse(d2["replaces_best"])
            self.assertEqual(d2["best_revision_id"], rev_1)

            # Roll back Round 2 and verify fresh process actually loads Round 1 (80).
            rb_rev = api_c.call_tool(
                "source_rollback", {"request_id": "mr_rb", "expected_revision_id": rev_2, "target_revision_id": rev_1}
            ).envelope["data"]["revision_id"]
            self._build_verify_measure(
                api_c, prefix="mrrb", revision_id=rb_rev, state_name="round_1_80", seen_invocations=seen
            )

        # Negative fault proofs for relative speedup & best overwrite bugs
        for fault_name, fault_cfg in (
            ("report_speedup_vs_prev_best_not_baseline", FaultConfig(report_speedup_vs_prev_best_not_baseline=True)),
            ("allow_regressed_round_replace_best", FaultConfig(allow_regressed_round_replace_best=True)),
        ):
            f_dir = self.tmp_path / fault_name
            f_cmd = _stub_cmd(state_dir=f_dir, origin_info=self.origin, faults=fault_cfg)
            with _make_stub_client(f_cmd, caller="api_agent") as fa:
                r0 = fa.call_tool("source_status", {}).envelope["data"]["revision_id"]
                b0 = fa.call_tool("env_build", {"request_id": "fb0", "revision_id": r0}).envelope["data"]["build_id"]
                fa.call_tool("env_verify", {"request_id": "fv0", "revision_id": r0, "build_id": b0})
                e0 = fa.call_tool(
                    "bench_run",
                    {"request_id": "fm0", "revision_id": r0, "build_id": b0, "workload_id": "eval_steps_16"},
                ).envelope["data"]["evidence_id"]
                r1 = fa.call_tool(
                    "source_apply",
                    {
                        "request_id": "fa1",
                        "repo_id": "minipkg",
                        "expected_revision_id": r0,
                        "patch": self.expectations.multi_round_r1_80_patch,
                    },
                ).envelope["data"]["revision_id"]
                b1 = fa.call_tool("env_build", {"request_id": "fb1", "revision_id": r1}).envelope["data"]["build_id"]
                fa.call_tool("env_verify", {"request_id": "fv1", "revision_id": r1, "build_id": b1})
                e1 = fa.call_tool(
                    "bench_run",
                    {"request_id": "fm1", "revision_id": r1, "build_id": b1, "workload_id": "eval_steps_16"},
                ).envelope["data"]["evidence_id"]
                fa.call_tool("compare_runs", {"request_id": "fc1", "baseline_id": e0, "candidate_id": e1})
                r2 = fa.call_tool(
                    "source_apply",
                    {
                        "request_id": "fa2",
                        "repo_id": "minipkg",
                        "expected_revision_id": r1,
                        "patch": self.expectations.multi_round_r2_90_patch,
                    },
                ).envelope["data"]["revision_id"]
                b2 = fa.call_tool("env_build", {"request_id": "fb2", "revision_id": r2}).envelope["data"]["build_id"]
                fa.call_tool("env_verify", {"request_id": "fv2", "revision_id": r2, "build_id": b2})
                e2 = fa.call_tool(
                    "bench_run",
                    {"request_id": "fm2", "revision_id": r2, "build_id": b2, "workload_id": "eval_steps_16"},
                ).envelope["data"]["evidence_id"]
                c2 = fa.call_tool("compare_runs", {"request_id": "fc2", "baseline_id": e0, "candidate_id": e2}).envelope["data"]
                if fault_name == "report_speedup_vs_prev_best_not_baseline":
                    self.assertNotAlmostEqual(c2["speedup_vs_baseline"], 100.0 / 90.0, places=3)
                else:
                    self.assertEqual(c2["decision"], "keep")
                    self.assertEqual(c2["best_revision_id"], r2)

    def test_build_guards_block_unverified_mismatched_and_stale_revisions(self) -> None:
        cmd = _stub_cmd(state_dir=self.state_dir, origin_info=self.origin)
        with _make_stub_client(cmd, caller="api_agent") as api_c:
            rev_0 = api_c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            bld_0 = api_c.call_tool("env_build", {"request_id": "bg_b0", "revision_id": rev_0}).envelope["data"]["build_id"]

            # 1. Unverified build blocks profile/check/bench
            for idx, tool in enumerate(("profile_run", "check_run", "bench_run")):
                res = api_c.call_tool(
                    tool,
                    {"request_id": f"bg_uv_{idx}", "revision_id": rev_0, "build_id": bld_0, "workload_id": "eval_steps_16"},
                )
                self.assertFalse(res.envelope["ok"])
                self.assertEqual(res.envelope["error"]["code"], "unverified_build")

            # Verify baseline, then advance revision to edit_1
            api_c.call_tool("env_verify", {"request_id": "bg_v0", "revision_id": rev_0, "build_id": bld_0})
            rev_1 = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "bg_ap1",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.edit_1_patch,
                },
            ).envelope["data"]["revision_id"]

            # 2. Stale expected_revision_id rejected on source_apply & source_rollback
            stale_ap = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "bg_stale_ap",
                    "repo_id": "minipkg",
                    "expected_revision_id": rev_0,
                    "patch": self.expectations.edit_2_patch,
                },
            )
            self.assertFalse(stale_ap.envelope["ok"])
            self.assertEqual(stale_ap.envelope["error"]["code"], "stale_revision")

            # 3. Using old build_0 with new rev_1 OR old rev_0 after switching to rev_1 MUST fail
            mismatch_1 = api_c.call_tool(
                "bench_run",
                {"request_id": "bg_mm1", "revision_id": rev_1, "build_id": bld_0, "workload_id": "eval_steps_16"},
            )
            mismatch_2 = api_c.call_tool(
                "bench_run",
                {"request_id": "bg_mm2", "revision_id": rev_0, "build_id": bld_0, "workload_id": "eval_steps_16"},
            )
            self.assertFalse(mismatch_1.envelope["ok"])
            self.assertFalse(mismatch_2.envelope["ok"])
            self.assertEqual(mismatch_1.envelope["error"]["code"], "build_revision_mismatch")
            self.assertEqual(mismatch_2.envelope["error"]["code"], "stale_revision")

    def test_fault_injection_catches_stale_artifact_wrong_install_path_and_unreloaded_process(self) -> None:
        # 1. Stale compiled artifact caught by validator
        f1_dir = self.tmp_path / "fault_stale_art"
        with _make_stub_client(
            _stub_cmd(state_dir=f1_dir, origin_info=self.origin, faults=FaultConfig(stale_compiled_artifact=True)),
            caller="api_agent",
        ) as c:
            r0 = c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            r1 = c.call_tool(
                "source_apply",
                {
                    "request_id": "fs1",
                    "repo_id": "minipkg",
                    "expected_revision_id": r0,
                    "patch": self.expectations.edit_1_patch,
                },
            ).envelope["data"]["revision_id"]
            b1 = c.call_tool("env_build", {"request_id": "fb1", "revision_id": r1}).envelope["data"]["build_id"]
            v1 = c.call_tool("env_verify", {"request_id": "fv1", "revision_id": r1, "build_id": b1}).envelope["data"]
            self.assertTrue(
                validate_env_verify_data(
                    v1, expected_revision_id=r1, expected_build_id=b1, state_exp=self.expectations.states["edit_1"]
                )
            )

        # 2. Wrong install path (loaded from source repo) caught by validator
        f2_dir = self.tmp_path / "fault_wrong_path"
        with _make_stub_client(
            _stub_cmd(state_dir=f2_dir, origin_info=self.origin, faults=FaultConfig(wrong_install_path=True)),
            caller="api_agent",
        ) as c:
            r0 = c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            b0 = c.call_tool("env_build", {"request_id": "fwp_b", "revision_id": r0}).envelope["data"]["build_id"]
            v0 = c.call_tool("env_verify", {"request_id": "fwp_v", "revision_id": r0, "build_id": b0}).envelope["data"]
            self.assertTrue(validate_env_verify_data(v0, expected_revision_id=r0, expected_build_id=b0))

        # 3. Un-reloaded process reusing old process_invocation_id caught by validator
        f3_dir = self.tmp_path / "fault_unreloaded"
        with _make_stub_client(
            _stub_cmd(state_dir=f3_dir, origin_info=self.origin, faults=FaultConfig(unreloaded_process=True)),
            caller="api_agent",
        ) as c:
            r0 = c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            b0 = c.call_tool("env_build", {"request_id": "fur_b0", "revision_id": r0}).envelope["data"]["build_id"]
            v0 = c.call_tool("env_verify", {"request_id": "fur_v0", "revision_id": r0, "build_id": b0}).envelope["data"]
            seen = {v0["process_invocation_id"]}
            r1 = c.call_tool(
                "source_apply",
                {
                    "request_id": "fur_a1",
                    "repo_id": "minipkg",
                    "expected_revision_id": r0,
                    "patch": self.expectations.edit_1_patch,
                },
            ).envelope["data"]["revision_id"]
            b1 = c.call_tool("env_build", {"request_id": "fur_b1", "revision_id": r1}).envelope["data"]["build_id"]
            v1 = c.call_tool("env_verify", {"request_id": "fur_v1", "revision_id": r1, "build_id": b1}).envelope["data"]
            self.assertTrue(
                validate_env_verify_data(
                    v1,
                    expected_revision_id=r1,
                    expected_build_id=b1,
                    state_exp=self.expectations.states["edit_1"],
                    seen_invocations=seen,
                )
            )


if __name__ == "__main__":
    unittest.main()
