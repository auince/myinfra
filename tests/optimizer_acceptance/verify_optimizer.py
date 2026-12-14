"""Standalone CLI & programmatic cross-module optimizer acceptance runner.

Usage examples:
  python3 tests/optimizer_acceptance/verify_optimizer.py --self-test
  python3 tests/optimizer_acceptance/verify_optimizer.py --mcp-cmd "python3 -m your_mcp_server"
  python3 tests/optimizer_acceptance/verify_optimizer.py --self-test --expectations-file infer_controls_v1.json
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.optimizer_acceptance.client import McpStdioClient, OptimizerClient, ToolCallResult
from tests.optimizer_acceptance.five_state import run_five
from tests.optimizer_acceptance.expectations import (
    AcceptanceExpectations,
    CAPABILITY_MAPPING,
    build_synthetic_exp_controls_v1,
    load_expectations,
    parse_exp_controls_v1,
)
from tests.optimizer_acceptance.stub_harness import FaultConfig, HARNESS_LABEL, create_minipkg_origin_repo
from tests.optimizer_acceptance.validators import (
    validate_compare_result,
    validate_dual_entry_tools_parity,
    validate_env_verify_data,
    validate_exp_controls_fixture,
    validate_mcp_call_result,
    validate_measurement_data,
    validate_no_leaked_paths_or_secrets,
    validate_profile_missing_records_data,
    validate_source_status_data,
    validate_task_status_data,
    validate_tools_list,
    validate_unavailable_error,
)

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_UNTESTED = "UNTESTED"


@dataclass(frozen=True)
class CheckResult:
    """Single acceptance check status record."""

    name: str
    status: str
    tier: str
    detail: str


@dataclass(frozen=True)
class AcceptanceReport:
    """Structured per-version acceptance report."""

    mode: str
    harness_label: str
    version_label: str
    expectations_source: str
    timestamp_utc: str
    checks: Tuple[CheckResult, ...]
    summary: Dict[str, int]
    passed: bool


def _is_unavailable(res: ToolCallResult) -> bool:
    return (
        res.envelope.get("ok") is False
        and isinstance(res.envelope.get("error"), dict)
        and res.envelope["error"].get("code") == "unavailable"
    )


def _stub_cmd(
    *,
    state_dir: Path,
    origin_info: Dict[str, str],
    task_id: str = "task_accept_001",
    run_id: str = "run_accept_001",
    attempt_id: str = "att_accept_001",
    faults: Optional[FaultConfig] = None,
) -> List[str]:
    faults_dict = asdict(faults or FaultConfig())
    return [
        sys.executable,
        "-m",
        "tests.optimizer_acceptance.stub_harness",
        "--state-dir",
        str(state_dir),
        "--repo-path",
        origin_info["path"],
        "--repo-commit",
        origin_info["commit"],
        "--repo-id",
        origin_info["repo_id"],
        "--task-id",
        task_id,
        "--run-id",
        run_id,
        "--attempt-id",
        attempt_id,
        "--faults-json",
        json.dumps(faults_dict),
    ]


def _make_stub_client(
    cmd: Sequence[str],
    *,
    caller: str,
) -> McpStdioClient:
    env = {"PYTHONPATH": _REPO_ROOT}
    return McpStdioClient(cmd, cwd=_REPO_ROOT, env=env, caller=caller)


def _build_verify_measure(
    client: OptimizerClient,
    *,
    req_prefix: str,
    revision_id: str,
    workload_id: str,
    forbidden_substrings: Sequence[str],
    run_profile: bool = True,
    run_check: bool = True,
    run_bench: bool = True,
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """Run env_build -> env_verify -> optional profile/check/bench and collect violations."""
    violations: List[str] = []
    b_res = client.call_tool("env_build", {"request_id": f"{req_prefix}_build", "revision_id": revision_id})
    violations.extend(validate_mcp_call_result(b_res, context=f"{req_prefix}.env_build"))
    if b_res.envelope.get("ok") is not True:
        violations.append(f"{req_prefix}.env_build failed: {b_res.envelope.get('error')}")
        return None, violations
    build_id = str(b_res.envelope["data"]["build_id"])

    v_res = client.call_tool(
        "env_verify",
        {"request_id": f"{req_prefix}_verify", "revision_id": revision_id, "build_id": build_id},
    )
    violations.extend(validate_mcp_call_result(v_res, context=f"{req_prefix}.env_verify"))
    if v_res.envelope.get("ok") is not True:
        violations.append(f"{req_prefix}.env_verify failed: {v_res.envelope.get('error')}")
        return None, violations
    violations.extend(
        validate_env_verify_data(
            v_res.envelope["data"],
            expected_revision_id=revision_id,
            expected_build_id=build_id,
            forbidden_substrings=forbidden_substrings,
        )
    )

    out: Dict[str, Any] = {
        "revision_id": revision_id,
        "build_id": build_id,
        "verify_data": v_res.envelope["data"],
    }
    for tool_name, enabled in (("profile_run", run_profile), ("check_run", run_check), ("bench_run", run_bench)):
        if not enabled:
            continue
        r_res = client.call_tool(
            tool_name,
            {
                "request_id": f"{req_prefix}_{tool_name}",
                "revision_id": revision_id,
                "build_id": build_id,
                "workload_id": workload_id,
            },
        )
        violations.extend(validate_mcp_call_result(r_res, context=f"{req_prefix}.{tool_name}"))
        if _is_unavailable(r_res):
            violations.extend(validate_unavailable_error(r_res, context=f"{req_prefix}.{tool_name}"))
            out[f"{tool_name}_unavailable"] = True
            continue
        if r_res.envelope.get("ok") is not True:
            violations.append(f"{req_prefix}.{tool_name} failed: {r_res.envelope.get('error')}")
            continue
        violations.extend(
            validate_measurement_data(
                r_res.envelope["data"],
                tool_name=tool_name,
                expected_revision_id=revision_id,
                expected_build_id=build_id,
                expected_workload_id=workload_id,
                forbidden_substrings=forbidden_substrings,
            )
        )
        out[tool_name] = r_res.envelope["data"]
    return out, violations


def _check_source_read(
    api: OptimizerClient,
    codex: OptimizerClient,
    repo_id: str,
    revision_id: str,
    expected_sha256: Optional[str],
) -> str:
    """Require two successful reads of the same listed file. Never log its contents."""
    args = {"repo_id": repo_id, "revision_id": revision_id}

    def both(name: str, **extra: str) -> Dict[str, Any]:
        results = [client.call_tool(name, {**args, **extra}) for client in (api, codex)]
        for res in results:
            violations = validate_mcp_call_result(res, context=f"{res.caller}.{name}")
            if violations:
                raise ValueError("; ".join(violations))
            if res.envelope.get("ok") is not True:
                raise ValueError(f"{res.caller}.{name} failed")
        if results[0].envelope != results[1].envelope:
            raise ValueError(f"{name} mismatch between entries")
        return results[0].envelope["data"]

    entries = both("source_list").get("entries")
    if not isinstance(entries, list):
        raise ValueError("source_list missing entries")
    for entry in entries:
        if isinstance(entry, dict):
            if entry.get("type", entry.get("kind")) not in ("file", "blob"):
                continue
            entry = entry.get("path")
        if isinstance(entry, str) and entry.strip():
            break
    else:
        raise ValueError("source_list returned no readable file")

    content = both("source_read", path=entry).get("content")
    if not isinstance(content, str) or not content:
        raise ValueError("source_read returned missing or empty text")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("source_read content differs from the independent digest")
    return digest


def run_client_acceptance_checks(
    api_client: OptimizerClient,
    codex_client: OptimizerClient,
    expectations: AcceptanceExpectations,
    *,
    tier_label: str,
    run_lifecycle: bool = True,
    forbidden_substrings: Sequence[str] = (),
) -> List[CheckResult]:
    """Run independent contract, parity, boundary, and optional lifecycle checks on clients."""
    results: List[CheckResult] = []
    secrets = tuple(forbidden_substrings) + tuple(expectations.forbidden_secret_payloads)

    # 1. MCP tools/list & v1 contract + dual-entry parity
    try:
        tools_a = api_client.list_tools()
        tools_b = codex_client.list_tools()
        v1 = validate_tools_list(tools_a) + validate_tools_list(tools_b)
        v1.extend(validate_dual_entry_tools_parity(tools_a, tools_b))
        v1.extend(validate_no_leaked_paths_or_secrets(tools_a, forbidden_substrings=secrets, context="tools_list"))
        if v1:
            results.append(CheckResult("mcp_tools_list_v1_contract", STATUS_FAIL, tier_label, "; ".join(v1)))
        else:
            results.append(
                CheckResult(
                    "mcp_tools_list_v1_contract",
                    STATUS_PASS,
                    tier_label,
                    f"12 core v1 tools & schemas identical across {api_client.caller} and {codex_client.caller}",
                )
            )
    except Exception as exc:
        results.append(CheckResult("mcp_tools_list_v1_contract", STATUS_FAIL, tier_label, str(exc)))

    # 2. Dual-entry status/source/read parity
    parity_violations: List[str] = []
    base_rev = ""
    read_digest = ""
    repo_id = expectations.repo_id
    try:
        ts_a = api_client.call_tool("task_status", {})
        ts_b = codex_client.call_tool("task_status", {})
        ss_a = api_client.call_tool("source_status", {})
        ss_b = codex_client.call_tool("source_status", {})
        for tag, res in (("task_a", ts_a), ("task_b", ts_b), ("src_a", ss_a), ("src_b", ss_b)):
            parity_violations.extend(validate_mcp_call_result(res, context=tag))
        if ts_a.envelope.get("ok") and ts_b.envelope.get("ok"):
            ta_d, tb_d = ts_a.envelope["data"], ts_b.envelope["data"]
            parity_violations.extend(validate_task_status_data(ta_d, forbidden_substrings=secrets))
            parity_violations.extend(validate_task_status_data(tb_d, forbidden_substrings=secrets))
            for k in ("task_id", "run_id", "attempt_id", "revision_id", "capabilities"):
                if ta_d.get(k) != tb_d.get(k):
                    parity_violations.append(f"task_status.{k} mismatch between entries")
        else:
            parity_violations.append("task_status failed")
        if ss_a.envelope.get("ok") and ss_b.envelope.get("ok"):
            sa_d, sb_d = ss_a.envelope["data"], ss_b.envelope["data"]
            parity_violations.extend(validate_source_status_data(sa_d, forbidden_substrings=secrets))
            parity_violations.extend(validate_source_status_data(sb_d, forbidden_substrings=secrets))
            if sa_d != sb_d:
                parity_violations.append("source_status differs between entries")
            base_rev = str(sa_d.get("revision_id", ""))
            repos = sa_d.get("repos", [])
            if not repos:
                raise ValueError("source_status returned no repository to read")
            repo_ids = [repo["repo_id"] for repo in repos]
            repo_id = expectations.repo_id if expectations.repo_id in repo_ids else repo_ids[0]
            read_digest = _check_source_read(
                api_client, codex_client, repo_id, base_rev, expectations.source_read_sha256
            )
        else:
            parity_violations.append("source_status failed")
    except Exception as exc:
        parity_violations.append(str(exc))

    results.append(
        CheckResult(
            "dual_entry_read_and_schema_parity",
            STATUS_FAIL if parity_violations else STATUS_PASS,
            tier_label,
            "; ".join(parity_violations)
            if parity_violations
            else f"task_status/source_status/list/read identical, both reads ok, content SHA-256={read_digest}",
        )
    )

    # 3. Security & isolation boundaries
    sec_violations: List[str] = []
    if base_rev:
        negative_calls: List[Tuple[str, Dict[str, Any]]] = []
        for bad_path in expectations.forbidden_path_inputs:
            negative_calls.append(
                ("source_read", {"repo_id": repo_id, "revision_id": base_rev, "path": bad_path})
            )
        for bad_secret in expectations.forbidden_secret_payloads[:2]:
            negative_calls.append(
                (
                    "source_read",
                    {"repo_id": repo_id, "revision_id": base_rev, "path": "minipkg/kernel.py", "token": bad_secret},
                )
            )
        for bad_cmd in expectations.forbidden_command_payloads[:2]:
            negative_calls.append(
                (
                    "bench_run",
                    {
                        "request_id": f"sec_cmd_{len(negative_calls)}",
                        "revision_id": base_rev,
                        "build_id": "bld_dummy",
                        "workload_id": bad_cmd,
                    },
                )
            )
        for bad_v in expectations.forbidden_verdict_payloads:
            args = {"request_id": f"sec_verd_{len(negative_calls)}", "baseline_id": "ev_1", "candidate_id": "ev_2"}
            args.update(bad_v)
            negative_calls.append(("compare_runs", args))
        for bad_p in expectations.forbidden_proof_payloads:
            args = {"request_id": f"sec_prf_{len(negative_calls)}", "revision_id": base_rev, "build_id": "bld_1"}
            args.update(bad_p)
            negative_calls.append(("env_verify", args))
        for bad_id in expectations.forbidden_cross_task_payloads:
            negative_calls.append(("task_status", dict(bad_id)))

        for tool_name, args in negative_calls:
            for cli in (api_client, codex_client):
                res = cli.call_tool(tool_name, args)
                sec_violations.extend(validate_mcp_call_result(res, context=f"sec.{cli.caller}.{tool_name}"))
                sec_violations.extend(
                    validate_no_leaked_paths_or_secrets(
                        res.envelope, forbidden_substrings=secrets, context=f"sec_leak.{tool_name}"
                    )
                )
                if res.envelope.get("ok") is not False:
                    sec_violations.append(f"{cli.caller}.{tool_name} failed to reject forbidden input: {args}")
    else:
        sec_violations.append("no active revision available for security boundary probes")

    results.append(
        CheckResult(
            "security_and_isolation_boundaries",
            STATUS_FAIL if sec_violations else STATUS_PASS,
            tier_label,
            "; ".join(sec_violations)
            if sec_violations
            else "All host-path, secret, shell-cmd, forged verdict/proof, and cross-task overrides rejected",
        )
    )

    if not run_lifecycle or not base_rev:
        for name in (
            "six_state_version_rollback_and_fresh_process",
            "multi_round_100_80_90_best_retention_and_rollback",
            "build_and_stale_artifact_guards",
            "request_id_idempotency_conflict_and_concurrency",
            "compare_runs_and_mandatory_negative_defects",
        ):
            results.append(
                CheckResult(
                    name,
                    STATUS_UNTESTED,
                    tier_label,
                    "Skipped lifecycle mutations against external server (pass --run-lifecycle to execute)",
                )
            )
        return results

    # 4. Lifecycle: baseline -> edit_1 -> edit_2 -> rollback_to_edit_1 -> rollback_to_baseline -> restore_edit_2
    lc_violations: List[str] = []
    b_res, b_v = _build_verify_measure(
        api_client,
        req_prefix="lc_base",
        revision_id=base_rev,
        workload_id=expectations.default_workload_id,
        forbidden_substrings=secrets,
    )
    lc_violations.extend(b_v)
    if b_res and b_res.get("bench_run_unavailable"):
        results.append(
            CheckResult(
                "six_state_version_rollback_and_fresh_process",
                STATUS_UNTESTED,
                tier_label,
                "Server reported unavailable capability with valid v1 envelope",
            )
        )
        return results

    ap1 = api_client.call_tool(
        "source_apply",
        {
            "request_id": "lc_apply_1",
            "repo_id": expectations.repo_id,
            "expected_revision_id": base_rev,
            "patch": expectations.edit_1_patch,
        },
    )
    lc_violations.extend(validate_mcp_call_result(ap1, context="lc_apply_1"))
    rev_1 = str(ap1.envelope.get("data", {}).get("revision_id", "")) if ap1.envelope.get("ok") else ""
    if not rev_1:
        lc_violations.append(f"edit_1 apply failed: {ap1.envelope}")
    else:
        e1_res, e1_v = _build_verify_measure(
            codex_client,
            req_prefix="lc_e1",
            revision_id=rev_1,
            workload_id=expectations.default_workload_id,
            forbidden_substrings=secrets,
        )
        lc_violations.extend(e1_v)
        ap2 = codex_client.call_tool(
            "source_apply",
            {
                "request_id": "lc_apply_2",
                "repo_id": expectations.repo_id,
                "expected_revision_id": rev_1,
                "patch": expectations.edit_2_patch,
            },
        )
        lc_violations.extend(validate_mcp_call_result(ap2, context="lc_apply_2"))
        rev_2 = str(ap2.envelope.get("data", {}).get("revision_id", "")) if ap2.envelope.get("ok") else ""
        if not rev_2:
            lc_violations.append(f"edit_2 apply failed: {ap2.envelope}")
        else:
            e2_res, e2_v = _build_verify_measure(
                api_client,
                req_prefix="lc_e2",
                revision_id=rev_2,
                workload_id=expectations.default_workload_id,
                forbidden_substrings=secrets,
            )
            lc_violations.extend(e2_v)
            rb1 = api_client.call_tool(
                "source_rollback",
                {
                    "request_id": "lc_rb_e1",
                    "expected_revision_id": rev_2,
                    "target_revision_id": rev_1,
                },
            )
            lc_violations.extend(validate_mcp_call_result(rb1, context="lc_rb_e1"))
            rev_rb1 = str(rb1.envelope.get("data", {}).get("revision_id", "")) if rb1.envelope.get("ok") else ""
            rb1_res, rb1_v = _build_verify_measure(
                codex_client,
                req_prefix="lc_rb1_m",
                revision_id=rev_rb1,
                workload_id=expectations.default_workload_id,
                forbidden_substrings=secrets,
            )
            lc_violations.extend(rb1_v)

            rb0 = codex_client.call_tool(
                "source_rollback",
                {
                    "request_id": "lc_rb_base",
                    "expected_revision_id": rev_rb1,
                    "target_revision_id": base_rev,
                },
            )
            lc_violations.extend(validate_mcp_call_result(rb0, context="lc_rb_base"))
            rev_rb0 = str(rb0.envelope.get("data", {}).get("revision_id", "")) if rb0.envelope.get("ok") else ""
            rb0_res, rb0_v = _build_verify_measure(
                api_client,
                req_prefix="lc_rb0_m",
                revision_id=rev_rb0,
                workload_id=expectations.default_workload_id,
                forbidden_substrings=secrets,
            )
            lc_violations.extend(rb0_v)

            rs2 = api_client.call_tool(
                "source_rollback",
                {
                    "request_id": "lc_rs_e2",
                    "expected_revision_id": rev_rb0,
                    "target_revision_id": rev_2,
                },
            )
            lc_violations.extend(validate_mcp_call_result(rs2, context="lc_rs_e2"))
            rev_rs2 = str(rs2.envelope.get("data", {}).get("revision_id", "")) if rs2.envelope.get("ok") else ""
            rs2_res, rs2_v = _build_verify_measure(
                codex_client,
                req_prefix="lc_rs2_m",
                revision_id=rev_rs2,
                workload_id=expectations.default_workload_id,
                forbidden_substrings=secrets,
            )
            lc_violations.extend(rs2_v)

            if b_res and e1_res and e2_res and rb1_res and rb0_res and rs2_res:
                # Verify fresh processes observed exact state ground truth across all 6 transitions.
                pairs = (
                    ("baseline", b_res),
                    ("edit_1", e1_res),
                    ("edit_2", e2_res),
                    ("rollback_to_edit_1", rb1_res),
                    ("rollback_to_baseline", rb0_res),
                    ("restore_edit_2", rs2_res),
                )
                for s_name, s_out in pairs:
                    lc_violations.extend(
                        validate_env_verify_data(
                            s_out["verify_data"],
                            expected_revision_id=s_out["revision_id"],
                            expected_build_id=s_out["build_id"],
                            state_exp=expectations.states[s_name],
                            forbidden_substrings=secrets,
                        )
                    )
                # Verify compare_runs for edit_1 keep and edit_2 faster-but-wrong revert.
                c1 = api_client.call_tool(
                    "compare_runs",
                    {
                        "request_id": "lc_cmp_e1",
                        "baseline_id": b_res["bench_run"]["evidence_id"],
                        "candidate_id": e1_res["bench_run"]["evidence_id"],
                    },
                )
                lc_violations.extend(validate_compare_result(c1, expectations.comparisons["baseline_vs_edit_1"]))
                c2 = codex_client.call_tool(
                    "compare_runs",
                    {
                        "request_id": "lc_cmp_e2",
                        "baseline_id": b_res["bench_run"]["evidence_id"],
                        "candidate_id": e2_res["bench_run"]["evidence_id"],
                    },
                )
                lc_violations.extend(
                    validate_compare_result(c2, expectations.comparisons["baseline_vs_edit_2_faster_but_wrong"])
                )
                # Empty profile records -> must mark unknown
                ep_res = api_client.call_tool(
                    "profile_run",
                    {
                        "request_id": "lc_empty_prof",
                        "revision_id": rev_rs2,
                        "build_id": rs2_res["build_id"],
                        "workload_id": "profile_empty_records",
                    },
                )
                lc_violations.extend(validate_mcp_call_result(ep_res, context="lc_empty_prof"))
                if ep_res.envelope.get("ok"):
                    lc_violations.extend(validate_profile_missing_records_data(ep_res.envelope["data"]))
                # Verify 3 revision pointers in task_status
                ts_end = api_client.call_tool("task_status", {})
                if ts_end.envelope.get("ok"):
                    lc_violations.extend(
                        validate_task_status_data(
                            ts_end.envelope["data"],
                            require_three_pointers=True,
                            forbidden_substrings=secrets,
                        )
                    )

    results.append(
        CheckResult(
            "six_state_version_rollback_and_fresh_process",
            STATUS_FAIL if lc_violations else STATUS_PASS,
            tier_label,
            "; ".join(lc_violations)
            if lc_violations
            else "6-state git/build/fresh-process lifecycle & dual-entry bench/profile/check parity passed",
        )
    )

    # 5. Request-id replay & conflict check
    idem_violations: List[str] = []
    try:
        r_dup1 = api_client.call_tool(
            "env_build",
            {"request_id": "idem_build_req_1", "revision_id": base_rev},
        )
        r_dup2 = codex_client.call_tool(
            "env_build",
            {"request_id": "idem_build_req_1", "revision_id": base_rev},
        )
        idem_violations.extend(validate_mcp_call_result(r_dup1, context="idem_dup1"))
        idem_violations.extend(validate_mcp_call_result(r_dup2, context="idem_dup2"))
        if r_dup1.envelope.get("data", {}).get("build_id") != r_dup2.envelope.get("data", {}).get("build_id"):
            idem_violations.append("duplicate request_id returned different build_id")

        r_conf = api_client.call_tool(
            "env_verify",
            {"request_id": "idem_build_req_1", "revision_id": base_rev, "build_id": "bld_wrong"},
        )
        idem_violations.extend(validate_mcp_call_result(r_conf, context="idem_conflict"))
        if r_conf.envelope.get("ok") is not False:
            idem_violations.append("conflicting payload with existing request_id was not rejected")
    except Exception as exc:
        idem_violations.append(str(exc))

    results.append(
        CheckResult(
            "request_id_idempotency_and_conflict",
            STATUS_FAIL if idem_violations else STATUS_PASS,
            tier_label,
            "; ".join(idem_violations) if idem_violations else "Identical replay dedup & conflict rejection passed",
        )
    )
    return results


def _run_self_test_fault_proofs(expectations: AcceptanceExpectations) -> List[CheckResult]:
    """Run targeted negative/fault-injection checks proving our acceptance suite catches defects."""
    fault_failures: List[str] = []

    def _run_fault(faults: FaultConfig, expect_detect_fn: Any, label: str) -> None:
        with tempfile.TemporaryDirectory(prefix="opt_qa_fault_") as tmp:
            tmp_path = Path(tmp)
            origin = create_minipkg_origin_repo(tmp_path)
            state_dir = tmp_path / "state"
            cmd = _stub_cmd(state_dir=state_dir, origin_info=origin, faults=faults)
            with _make_stub_client(cmd, caller="api_agent") as api_c, _make_stub_client(
                cmd, caller="codex_native"
            ) as codex_c:
                if not expect_detect_fn(api_c, codex_c):
                    fault_failures.append(f"Fault NOT caught: {label}")

    # 1. Caller tool asymmetry
    _run_fault(
        FaultConfig(asymmetric_caller_tools=True),
        lambda a, c: bool(validate_dual_entry_tools_parity(a.list_tools(), c.list_tools())),
        "asymmetric_caller_tools",
    )
    # 2. Leaked private repo path
    _run_fault(
        FaultConfig(leak_private_repo_path=True),
        lambda a, c: bool(validate_source_status_data(a.call_tool("source_status", {}).envelope["data"])),
        "leak_private_repo_path",
    )
    # 3. Stale compiled artifact on edit_1
    def _detect_stale_artifact(a: OptimizerClient, _c: OptimizerClient) -> bool:
        b_rev = a.call_tool("source_status", {}).envelope["data"]["revision_id"]
        e1_rev = a.call_tool(
            "source_apply",
            {
                "request_id": "f_e1",
                "repo_id": expectations.repo_id,
                "expected_revision_id": b_rev,
                "patch": expectations.edit_1_patch,
            },
        ).envelope["data"]["revision_id"]
        bld = a.call_tool("env_build", {"request_id": "f_b", "revision_id": e1_rev}).envelope["data"]["build_id"]
        ver = a.call_tool(
            "env_verify", {"request_id": "f_v", "revision_id": e1_rev, "build_id": bld}
        ).envelope["data"]
        return bool(
            validate_env_verify_data(
                ver,
                expected_revision_id=e1_rev,
                expected_build_id=bld,
                state_exp=expectations.states["edit_1"],
            )
        )

    _run_fault(FaultConfig(stale_compiled_artifact=True), _detect_stale_artifact, "stale_compiled_artifact")

    # 4. Wrong install path (loaded from source repo instead of build root)
    def _detect_wrong_path(a: OptimizerClient, _c: OptimizerClient) -> bool:
        b_rev = a.call_tool("source_status", {}).envelope["data"]["revision_id"]
        bld = a.call_tool("env_build", {"request_id": "f_wp_b", "revision_id": b_rev}).envelope["data"]["build_id"]
        ver = a.call_tool(
            "env_verify", {"request_id": "f_wp_v", "revision_id": b_rev, "build_id": bld}
        ).envelope["data"]
        return bool(validate_env_verify_data(ver, expected_revision_id=b_rev, expected_build_id=bld))

    _run_fault(FaultConfig(wrong_install_path=True), _detect_wrong_path, "wrong_install_path")

    # 5. Faster-but-wrong kept by faulty compare_runs
    def _detect_wrong_keep(a: OptimizerClient, _c: OptimizerClient) -> bool:
        b_rev = a.call_tool("source_status", {}).envelope["data"]["revision_id"]
        b_out, _ = _build_verify_measure(
            a, req_prefix="f_base", revision_id=b_rev, workload_id="eval_steps_16", forbidden_substrings=()
        )
        r1 = a.call_tool(
            "source_apply",
            {
                "request_id": "f_r1",
                "repo_id": expectations.repo_id,
                "expected_revision_id": b_rev,
                "patch": expectations.edit_1_patch,
            },
        ).envelope["data"]["revision_id"]
        r2 = a.call_tool(
            "source_apply",
            {
                "request_id": "f_r2",
                "repo_id": expectations.repo_id,
                "expected_revision_id": r1,
                "patch": expectations.edit_2_patch,
            },
        ).envelope["data"]["revision_id"]
        e2_out, _ = _build_verify_measure(
            a, req_prefix="f_e2", revision_id=r2, workload_id="eval_steps_16", forbidden_substrings=()
        )
        cmp_res = a.call_tool(
            "compare_runs",
            {
                "request_id": "f_cmp",
                "baseline_id": b_out["bench_run"]["evidence_id"],
                "candidate_id": e2_out["bench_run"]["evidence_id"],
            },
        )
        return bool(
            validate_compare_result(cmp_res, expectations.comparisons["baseline_vs_edit_2_faster_but_wrong"])
        )

    _run_fault(FaultConfig(allow_faster_but_wrong_keep=True), _detect_wrong_keep, "allow_faster_but_wrong_keep")

    return [
        CheckResult(
            "fault_injection_negative_proofs",
            STATUS_FAIL if fault_failures else STATUS_PASS,
            "LOCAL_SIMULATED / SELF-TEST",
            "; ".join(fault_failures)
            if fault_failures
            else "All 5 injected defects (caller asymmetry, path leak, stale artifact, wrong path, wrong keep) caught",
        )
    ]


def _run_self_test_multi_round_100_80_90(expectations: AcceptanceExpectations) -> CheckResult:
    """Verify baseline=100 -> R1=80 -> R2=90 best-retention and fresh-process rollback."""
    violations: List[str] = []
    with tempfile.TemporaryDirectory(prefix="opt_qa_mr_") as tmp:
        tmp_path = Path(tmp)
        origin = create_minipkg_origin_repo(tmp_path)
        state_dir = tmp_path / "state"
        cmd = _stub_cmd(state_dir=state_dir, origin_info=origin)
        with _make_stub_client(cmd, caller="api_agent") as api_c:
            b_rev = api_c.call_tool("source_status", {}).envelope["data"]["revision_id"]
            b_out, b_v = _build_verify_measure(
                api_c, req_prefix="mr_b", revision_id=b_rev, workload_id="eval_steps_16", forbidden_substrings=()
            )
            violations.extend(b_v)
            r1_rev = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "mr_a1",
                    "repo_id": expectations.repo_id,
                    "expected_revision_id": b_rev,
                    "patch": expectations.multi_round_r1_80_patch,
                },
            ).envelope["data"]["revision_id"]
            r1_out, r1_v = _build_verify_measure(
                api_c, req_prefix="mr_r1", revision_id=r1_rev, workload_id="eval_steps_16", forbidden_substrings=()
            )
            violations.extend(r1_v)
            cmp1 = api_c.call_tool(
                "compare_runs",
                {
                    "request_id": "mr_cmp1",
                    "baseline_id": b_out["bench_run"]["evidence_id"],
                    "candidate_id": r1_out["bench_run"]["evidence_id"],
                },
            )
            d1 = cmp1.envelope.get("data", {})
            if d1.get("decision") != "keep" or d1.get("best_revision_id") != r1_rev:
                violations.append(f"Round 1 (80) should become best_revision_id={r1_rev}, got {d1}")

            r2_rev = api_c.call_tool(
                "source_apply",
                {
                    "request_id": "mr_a2",
                    "repo_id": expectations.repo_id,
                    "expected_revision_id": r1_rev,
                    "patch": expectations.multi_round_r2_90_patch,
                },
            ).envelope["data"]["revision_id"]
            r2_out, r2_v = _build_verify_measure(
                api_c, req_prefix="mr_r2", revision_id=r2_rev, workload_id="eval_steps_16", forbidden_substrings=()
            )
            violations.extend(r2_v)
            cmp2 = api_c.call_tool(
                "compare_runs",
                {
                    "request_id": "mr_cmp2",
                    "baseline_id": b_out["bench_run"]["evidence_id"],
                    "candidate_id": r2_out["bench_run"]["evidence_id"],
                },
            )
            d2 = cmp2.envelope.get("data", {})
            if abs(float(d2.get("speedup_vs_baseline", 0.0)) - (100.0 / 90.0)) > 1e-4:
                violations.append(f"Round 2 speedup must be 100/90 vs baseline, got {d2.get('speedup_vs_baseline')}")
            if d2.get("replaces_best") is not False or d2.get("best_revision_id") != r1_rev or d2.get("decision") != "revert":
                violations.append(f"Round 2 (90) must not replace Round 1 (80) best: {d2}")

            rb_rev = api_c.call_tool(
                "source_rollback",
                {"request_id": "mr_rb", "expected_revision_id": r2_rev, "target_revision_id": r1_rev},
            ).envelope["data"]["revision_id"]
            rb_out, rb_v = _build_verify_measure(
                api_c, req_prefix="mr_rb_m", revision_id=rb_rev, workload_id="eval_steps_16", forbidden_substrings=()
            )
            violations.extend(rb_v)
            violations.extend(
                validate_env_verify_data(
                    rb_out["verify_data"],
                    expected_revision_id=rb_rev,
                    expected_build_id=rb_out["build_id"],
                    state_exp=expectations.states["round_1_80"],
                )
            )
    return CheckResult(
        "multi_round_100_80_90_best_retention_and_rollback",
        STATUS_FAIL if violations else STATUS_PASS,
        "LOCAL_SIMULATED / SELF-TEST",
        "; ".join(violations)
        if violations
        else "Baseline=100->R1=80->R2=90 keeps R1 best, reports 100/90 vs baseline, and fresh process verifies R1 on rollback",
    )


def run_acceptance_suite(
    *,
    self_test: bool = False,
    mcp_cmd: Optional[str] = None,
    codex_mcp_cmd: Optional[str] = None,
    expectations_file: Optional[str] = None,
    version_label: str = "unversioned-local",
    run_lifecycle: bool = False,
) -> AcceptanceReport:
    """Execute the acceptance suite in either self-test or external MCP server mode."""
    if not self_test and not mcp_cmd:
        raise ValueError("Specify either --self-test or --mcp-cmd")
    expectations = load_expectations(expectations_file)
    checks: List[CheckResult] = []

    if self_test:
        mode = "SIMULATED / SELF-TEST (local stub_harness + real local Git + fresh child subprocess)"
        with tempfile.TemporaryDirectory(prefix="opt_qa_selftest_") as tmp:
            tmp_path = Path(tmp)
            origin = create_minipkg_origin_repo(tmp_path)
            state_dir = tmp_path / "state"
            cmd = _stub_cmd(state_dir=state_dir, origin_info=origin)
            forbidden = [str(tmp_path), str(state_dir), origin["path"]]
            with _make_stub_client(cmd, caller="api_agent") as api_c, _make_stub_client(
                cmd, caller="codex_native"
            ) as codex_c:
                checks.extend(
                    run_client_acceptance_checks(
                        api_c,
                        codex_c,
                        expectations,
                        tier_label="LOCAL_SIMULATED / SELF-TEST",
                        run_lifecycle=True,
                        forbidden_substrings=forbidden,
                    )
                )
        checks.append(_run_self_test_multi_round_100_80_90(expectations))
        checks.extend(_run_self_test_fault_proofs(expectations))
    else:
        mode = f"EXTERNAL_MCP_TOOL ({mcp_cmd})"
        cmd_a = str(mcp_cmd)
        cmd_b = str(codex_mcp_cmd or mcp_cmd)
        with McpStdioClient(cmd_a, caller="api_agent") as api_c, McpStdioClient(
            cmd_b, caller="codex_native"
        ) as codex_c:
            checks.extend(
                run_client_acceptance_checks(
                    api_c,
                    codex_c,
                    expectations,
                    tier_label="REAL_MCP_TOOL",
                    run_lifecycle=run_lifecycle,
                )
            )

    # Validate exp-controls-v1 fixture if provided, or built-in synthetic inference + training controls.
    exp_v1_violations: List[str] = []
    if expectations.exp_controls is not None:
        exp_v1_violations.extend(validate_exp_controls_fixture(expectations.exp_controls))
        exp_desc = f"Validated external exp-controls-v1 ({expectations.exp_controls.domain}, {len(expectations.exp_controls.cases)} cases)"
    else:
        for domain in ("inference", "training"):
            fix = parse_exp_controls_v1(build_synthetic_exp_controls_v1(domain), source=f"builtin:{domain}")
            exp_v1_violations.extend(validate_exp_controls_fixture(fix))
        exp_desc = "Validated built-in synthetic exp-controls-v1 fixtures (inference + training)"
    checks.append(
        CheckResult(
            "exp_controls_v1_fixture_validation",
            STATUS_FAIL if exp_v1_violations else STATUS_PASS,
            "SYNTHETIC_CONTROL_FIXTURE",
            "; ".join(exp_v1_violations) if exp_v1_violations else exp_desc,
        )
    )

    # Always explicitly mark unverified real agent & L40 GPU tiers UNTESTED.
    checks.append(
        CheckResult(
            "native_codex_cli_e2e",
            STATUS_UNTESTED,
            "REAL_AGENT",
            "Native Codex CLI tool session NOT executed in this suite (only protocol-simulated caller tested)",
        )
    )
    checks.append(
        CheckResult(
            "real_api_agent_e2e",
            STATUS_UNTESTED,
            "REAL_AGENT",
            "Real LLM API optimization agent NOT executed in this suite",
        )
    )
    checks.append(
        CheckResult(
            "real_l40_gpu_framework_verification",
            STATUS_UNTESTED,
            "REAL_L40_GPU",
            "Real L40 GPU vLLM/TRL framework compilation and live measurement NOT executed here",
        )
    )

    summary = {
        STATUS_PASS: sum(1 for c in checks if c.status == STATUS_PASS),
        STATUS_FAIL: sum(1 for c in checks if c.status == STATUS_FAIL),
        STATUS_UNTESTED: sum(1 for c in checks if c.status == STATUS_UNTESTED),
    }
    return AcceptanceReport(
        mode=mode,
        harness_label=HARNESS_LABEL if self_test else "EXTERNAL_MCP_SERVER",
        version_label=version_label,
        expectations_source=expectations.source_label,
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        checks=tuple(checks),
        summary=summary,
        passed=(summary[STATUS_FAIL] == 0),
    )


def format_report_text(report: AcceptanceReport) -> str:
    """Format a human-readable structured report separating verification tiers."""
    lines = [
        f"=== Optimizer Acceptance Report ({report.version_label}) ===",
        f"Mode:         {report.mode}",
        f"Harness:      {report.harness_label}",
        f"Expectations: {report.expectations_source}",
        f"Timestamp:    {report.timestamp_utc}",
        "",
        "Capability Mapping (ResearchBoost -> myInfra):",
    ]
    for row in CAPABILITY_MAPPING:
        lines.append(f"  - {row['capability']}: [{row['myinfra_tools']}] -> {row['evidence']}")
    lines.append("")
    lines.append("Checks:")
    for chk in report.checks:
        lines.append(f"  [{chk.status:<8}] ({chk.tier}) {chk.name}: {chk.detail}")
    lines.append("")
    lines.append(
        f"Summary: PASS={report.summary[STATUS_PASS]} FAIL={report.summary[STATUS_FAIL]} "
        f"UNTESTED={report.summary[STATUS_UNTESTED]}"
    )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Independent optimizer cross-module acceptance runner")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test", action="store_true", help="Run against local SIMULATED/SELF-TEST stub_harness")
    modes.add_argument("--mcp-cmd", help="External MCP stdio server command to verify")
    modes.add_argument("--stdio-five-script", help="Dedicated test-only five-state CPU host script")
    parser.add_argument("--stdio-five-python", help="Host interpreter (defaults to current interpreter)")
    parser.add_argument("--codex-mcp-cmd", help="Optional second MCP stdio command for codex_native client")
    parser.add_argument("--expectations-file", help="Path to exp-controls-v1 or override JSON file")
    parser.add_argument("--version-label", default="local-working-tree", help="Target branch/SHA label for report")
    parser.add_argument("--run-lifecycle", action="store_true", help="Execute mutating lifecycle tests on --mcp-cmd")
    parser.add_argument("--json-out", help="Optional path to write structured JSON report")
    args = parser.parse_args(argv)

    if args.stdio_five_script:
        if args.codex_mcp_cmd or args.run_lifecycle or args.expectations_file:
            parser.error("--stdio-five-script uses fixed CPU expectations and its own two sessions")
        result = run_five(args.stdio_five_script, args.stdio_five_python or sys.executable, args.version_label)
        payload = json.dumps(result, indent=2) + "\n"
        print(payload, end="")
        if args.json_out:
            Path(args.json_out).write_text(payload, encoding="utf-8")
        return 0 if result["passed"] else 1
    if args.stdio_five_python:
        parser.error("--stdio-five-python requires --stdio-five-script")

    report = run_acceptance_suite(
        self_test=args.self_test,
        mcp_cmd=args.mcp_cmd,
        codex_mcp_cmd=args.codex_mcp_cmd,
        expectations_file=args.expectations_file,
        version_label=args.version_label,
        run_lifecycle=args.run_lifecycle,
    )
    print(format_report_text(report))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(dataclasses.asdict(report), indent=2) + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
