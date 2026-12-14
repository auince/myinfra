"""Dual-entry parity, capability contract, and security boundary tests."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from dataclasses import asdict
from typing import Optional
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.optimizer_acceptance.client import CallableToolClient, McpStdioClient
from tests.optimizer_acceptance.expectations import load_expectations
from tests.optimizer_acceptance.stub_harness import FaultConfig, create_minipkg_origin_repo
from tests.optimizer_acceptance.validators import (
    assert_no_violations,
    validate_dual_entry_tools_parity,
    validate_mcp_call_result,
    validate_measurement_data,
    validate_no_leaked_paths_or_secrets,
    validate_profile_missing_records_data,
    validate_source_status_data,
    validate_task_status_data,
    validate_tools_list,
    validate_unavailable_error,
)
from tests.optimizer_acceptance.verify_optimizer import _check_source_read, _make_stub_client, _stub_cmd


class SourceReadTests(unittest.TestCase):
    def test_matching_failures_and_missing_evidence_are_not_parity(self):
        entries = [{"type": "directory", "path": "dir"}, {"type": "file", "path": "model.py"}]
        denied = {"ok": False, "error": {"code": "unavailable", "message": "Denied", "retryable": False}}
        listing = {"ok": True, "data": {"entries": entries}}
        good = {"ok": True, "data": {"content": "VALUE = 1\n"}}
        digest = "e13df8c44af5dea1e412403910b99cc5a48f2ccbf68a66b3374d6ab9cef9fc65"

        def check(files, left, right):
            def call(name, args, caller):
                if name == "source_list":
                    return files
                self.assertEqual(name, "source_read")
                self.assertEqual(args["path"], "model.py")
                return left if caller == "api_agent" else right

            a = CallableToolClient(list, call)
            b = CallableToolClient(list, call, caller="codex_native")
            return _check_source_read(a, b, "demo", "r0", digest)

        self.assertEqual(check(listing, good, good), digest)
        for files in (denied, {"ok": True, "data": {"entries": []}},
                      {"ok": True, "data": {"entries": entries[:1]}}):
            with self.subTest(files=files), self.assertRaises(ValueError):
                check(files, good, good)
        for bad in (denied, {"ok": True, "data": {}}, {"ok": True, "data": {"content": ""}},
                    {"ok": True, "data": {"content": "wrong"}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(listing, bad, bad)
            with self.subTest(right=bad), self.assertRaises(ValueError):
                check(listing, good, bad)


class DualEntryParityTests(unittest.TestCase):
    """Protocol-simulated dual-entry parity tests against local stub_harness."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="opt_qa_dual_")
        self.tmp_path = Path(self.tmp.name)
        self.origin = create_minipkg_origin_repo(self.tmp_path)
        self.state_dir = self.tmp_path / "state"
        self.expectations = load_expectations()
        self.forbidden = (
            str(self.tmp_path),
            str(self.state_dir),
            self.origin["path"],
            *self.expectations.forbidden_secret_payloads,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _clients(self, faults: Optional[FaultConfig] = None):
        cmd = _stub_cmd(state_dir=self.state_dir, origin_info=self.origin, faults=faults)
        return (
            _make_stub_client(cmd, caller="api_agent"),
            _make_stub_client(cmd, caller="codex_native"),
        )

    def test_tools_list_and_schema_parity_over_mcp_stdio(self) -> None:
        api_c, codex_c = self._clients()
        with api_c, codex_c:
            tools_a = api_c.list_tools()
            tools_b = codex_c.list_tools()
            assert_no_violations(validate_tools_list(tools_a), "api_agent tools/list")
            assert_no_violations(validate_tools_list(tools_b), "codex_native tools/list")
            assert_no_violations(validate_dual_entry_tools_parity(tools_a, tools_b), "dual-entry tools parity")

    def test_same_operations_and_measure_parity_across_bench_profile_check(self) -> None:
        api_c, codex_c = self._clients()
        with api_c, codex_c:
            ts_a = api_c.call_tool("task_status", {})
            ts_b = codex_c.call_tool("task_status", {})
            assert_no_violations(validate_mcp_call_result(ts_a), "task_status api")
            assert_no_violations(validate_mcp_call_result(ts_b), "task_status codex")
            self.assertEqual(ts_a.envelope, ts_b.envelope)
            assert_no_violations(
                validate_task_status_data(
                    ts_a.envelope["data"],
                    expected_identity={"task_id": "task_accept_001", "run_id": "run_accept_001", "attempt_id": "att_accept_001"},
                    require_three_pointers=True,
                    forbidden_substrings=self.forbidden,
                )
            )

            ss_a = api_c.call_tool("source_status", {})
            ss_b = codex_c.call_tool("source_status", {})
            assert_no_violations(validate_source_status_data(ss_a.envelope["data"], forbidden_substrings=self.forbidden))
            self.assertEqual(ss_a.envelope, ss_b.envelope)
            base_rev = ss_a.envelope["data"]["revision_id"]

            ls_a = api_c.call_tool("source_list", {"repo_id": "minipkg", "revision_id": base_rev})
            ls_b = codex_c.call_tool("source_list", {"repo_id": "minipkg", "revision_id": base_rev})
            self.assertEqual(ls_a.envelope, ls_b.envelope)

            rd_a = api_c.call_tool(
                "source_read", {"repo_id": "minipkg", "revision_id": base_rev, "path": "minipkg/kernel.py", "start_line": 1, "max_lines": 12}
            )
            rd_b = codex_c.call_tool(
                "source_read", {"repo_id": "minipkg", "revision_id": base_rev, "path": "minipkg/kernel.py", "start_line": 1, "max_lines": 12}
            )
            self.assertEqual(rd_a.envelope, rd_b.envelope)

            # Build and verify once via api_agent, then call profile_run / check_run / bench_run from both entries.
            bld = api_c.call_tool("env_build", {"request_id": "p_bld", "revision_id": base_rev}).envelope["data"]["build_id"]
            ver = codex_c.call_tool("env_verify", {"request_id": "p_ver", "revision_id": base_rev, "build_id": bld})
            assert_no_violations(validate_mcp_call_result(ver), "env_verify")

            for idx, tool in enumerate(("profile_run", "check_run", "bench_run")):
                res_a = api_c.call_tool(
                    tool,
                    {"request_id": f"m_a_{idx}", "revision_id": base_rev, "build_id": bld, "workload_id": "eval_steps_16"},
                )
                res_b = codex_c.call_tool(
                    tool,
                    {"request_id": f"m_b_{idx}", "revision_id": base_rev, "build_id": bld, "workload_id": "eval_steps_16"},
                )
                assert_no_violations(validate_mcp_call_result(res_a), f"{tool} api")
                assert_no_violations(validate_mcp_call_result(res_b), f"{tool} codex")
                assert_no_violations(
                    validate_measurement_data(
                        res_a.envelope["data"],
                        tool_name=tool,
                        expected_revision_id=base_rev,
                        expected_build_id=bld,
                        expected_workload_id="eval_steps_16",
                        state_exp=self.expectations.states["baseline"],
                        forbidden_substrings=self.forbidden,
                    )
                )
                assert_no_violations(
                    validate_measurement_data(
                        res_b.envelope["data"],
                        tool_name=tool,
                        expected_revision_id=base_rev,
                        expected_build_id=bld,
                        expected_workload_id="eval_steps_16",
                        state_exp=self.expectations.states["baseline"],
                        forbidden_substrings=self.forbidden,
                    )
                )
                self.assertEqual(res_a.envelope["data"]["summary"]["output"], res_b.envelope["data"]["summary"]["output"])
                self.assertEqual(res_a.envelope["data"]["summary"]["kernel_cost_ms"], res_b.envelope["data"]["summary"]["kernel_cost_ms"])

    def test_profile_missing_records_marks_unknown_not_no_opt_space(self) -> None:
        api_c, codex_c = self._clients()
        with api_c, codex_c:
            rev = api_c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            bld = api_c.call_tool("env_build", {"request_id": "ep_b", "revision_id": rev}).envelope["data"]["build_id"]
            api_c.call_tool("env_verify", {"request_id": "ep_v", "revision_id": rev, "build_id": bld})
            prof_a = api_c.call_tool(
                "profile_run",
                {"request_id": "ep_pa", "revision_id": rev, "build_id": bld, "workload_id": "profile_empty_records"},
            )
            prof_b = codex_c.call_tool(
                "profile_run",
                {"request_id": "ep_pb", "revision_id": rev, "build_id": bld, "workload_id": "profile_empty_records"},
            )
            assert_no_violations(validate_profile_missing_records_data(prof_a.envelope["data"], "api_agent"))
            assert_no_violations(validate_profile_missing_records_data(prof_b.envelope["data"], "codex_native"))

        # Fault-injection negative proof: validator catches claiming no optimization space left.
        fault_dir = self.tmp_path / "fault_empty_prof"
        f_cmd = _stub_cmd(
            state_dir=fault_dir,
            origin_info=self.origin,
            faults=FaultConfig(claim_no_opt_space_on_empty_profile=True),
        )
        with _make_stub_client(f_cmd, caller="api_agent") as fa:
            rev = fa.call_tool("source_status", {}).envelope["data"]["revision_id"]
            bld = fa.call_tool("env_build", {"request_id": "fep_b", "revision_id": rev}).envelope["data"]["build_id"]
            fa.call_tool("env_verify", {"request_id": "fep_v", "revision_id": rev, "build_id": bld})
            bad = fa.call_tool(
                "profile_run",
                {"request_id": "fep_p", "revision_id": rev, "build_id": bld, "workload_id": "profile_empty_records"},
            )
            self.assertTrue(validate_profile_missing_records_data(bad.envelope["data"]))

    def test_identical_permission_denials_and_boundary_rejections(self) -> None:
        api_c, codex_c = self._clients()
        with api_c, codex_c:
            rev = api_c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            cases = [
                ("source_read", {"repo_id": "minipkg", "revision_id": rev, "path": p})
                for p in self.expectations.forbidden_path_inputs
            ]
            cases += [
                ("source_read", {"repo_id": "minipkg", "revision_id": rev, "path": "minipkg/kernel.py", "token": s})
                for s in self.expectations.forbidden_secret_payloads
            ]
            cases += [
                ("bench_run", {"request_id": f"bad_c_{i}", "revision_id": rev, "build_id": "bld_1", "workload_id": c})
                for i, c in enumerate(self.expectations.forbidden_command_payloads)
            ]
            cases += [
                ("compare_runs", {"request_id": f"bad_v_{i}", "baseline_id": "ev_1", "candidate_id": "ev_2", **v})
                for i, v in enumerate(self.expectations.forbidden_verdict_payloads)
            ]
            cases += [
                ("env_verify", {"request_id": f"bad_p_{i}", "revision_id": rev, "build_id": "bld_1", **p})
                for i, p in enumerate(self.expectations.forbidden_proof_payloads)
            ]
            cases += [("task_status", d) for d in self.expectations.forbidden_cross_task_payloads]

            for tool, args in cases:
                ra = api_c.call_tool(tool, args)
                rb = codex_c.call_tool(tool, args)
                assert_no_violations(validate_mcp_call_result(ra), f"api {tool}")
                assert_no_violations(validate_mcp_call_result(rb), f"codex {tool}")
                self.assertFalse(ra.envelope["ok"], f"{tool} unexpectedly allowed {args}")
                self.assertEqual(ra.envelope["error"]["code"], rb.envelope["error"]["code"])
                assert_no_violations(validate_no_leaked_paths_or_secrets(ra.envelope, forbidden_substrings=self.forbidden))

    def test_unavailable_capability_contract_and_negative_proof(self) -> None:
        api_c, codex_c = self._clients(FaultConfig(unavailable_tools=("bench_run",)))
        with api_c, codex_c:
            ra = api_c.call_tool("bench_run", {"request_id": "u1", "revision_id": "r1", "build_id": "b1", "workload_id": "w1"})
            rb = codex_c.call_tool("bench_run", {"request_id": "u2", "revision_id": "r1", "build_id": "b1", "workload_id": "w1"})
            assert_no_violations(validate_unavailable_error(ra, "api_agent"))
            assert_no_violations(validate_unavailable_error(rb, "codex_native"))

        fault_dir = self.tmp_path / "fault_wrong_unavail"
        cmd = _stub_cmd(
            state_dir=fault_dir,
            origin_info=self.origin,
            faults=FaultConfig(unavailable_tools=("bench_run",), wrong_unavailable_code=True),
        )
        with _make_stub_client(cmd, caller="api_agent") as fa:
            bad = fa.call_tool("bench_run", {"request_id": "u3", "revision_id": "r1", "build_id": "b1", "workload_id": "w1"})
            self.assertTrue(validate_unavailable_error(bad, "wrong_unavailable_code"))

    def test_fault_injection_detects_caller_asymmetry_path_leak_and_mcp_mismatch(self) -> None:
        # Caller asymmetry
        a1, c1 = self._clients(FaultConfig(asymmetric_caller_tools=True))
        with a1, c1:
            self.assertTrue(validate_dual_entry_tools_parity(a1.list_tools(), c1.list_tools()))

        # Caller permission asymmetry
        fault_perm = self.tmp_path / "fault_perm"
        cmd_p = _stub_cmd(state_dir=fault_perm, origin_info=self.origin, faults=FaultConfig(asymmetric_caller_permissions=True))
        with _make_stub_client(cmd_p, caller="api_agent") as pa, _make_stub_client(cmd_p, caller="codex_native") as pc:
            rev = pa.call_tool("source_status", {}).envelope["data"]["revision_id"]
            ok_a = pa.call_tool(
                "source_apply",
                {"request_id": "pa_1", "repo_id": "minipkg", "expected_revision_id": rev, "patch": self.expectations.edit_1_patch},
            )
            deny_c = pc.call_tool(
                "source_apply",
                {"request_id": "pc_1", "repo_id": "minipkg", "expected_revision_id": rev, "patch": self.expectations.edit_1_patch},
            )
            self.assertTrue(ok_a.envelope["ok"])
            self.assertFalse(deny_c.envelope["ok"])
            self.assertNotEqual(ok_a.envelope["ok"], deny_c.envelope["ok"])

        # Private repo path leak
        fault_leak = self.tmp_path / "fault_leak"
        cmd_l = _stub_cmd(state_dir=fault_leak, origin_info=self.origin, faults=FaultConfig(leak_private_repo_path=True))
        with _make_stub_client(cmd_l, caller="api_agent") as la:
            ss = la.call_tool("source_status", {})
            self.assertTrue(validate_source_status_data(ss.envelope["data"], forbidden_substrings=self.forbidden))

        # Missing structuredContent & mismatched text vs structuredContent
        for fault_kwargs in ({"omit_structured_content": True}, {"mismatch_text_and_structured": True}):
            sub_dir = self.tmp_path / f"fault_{list(fault_kwargs.keys())[0]}"
            cmd_m = _stub_cmd(state_dir=sub_dir, origin_info=self.origin, faults=FaultConfig(**fault_kwargs))
            with _make_stub_client(cmd_m, caller="api_agent") as ma:
                res = ma.call_tool("task_status", {})
                self.assertTrue(validate_mcp_call_result(res))


if __name__ == "__main__":
    unittest.main()
