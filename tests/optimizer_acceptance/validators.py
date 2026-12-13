"""Contract, invariant, and independent gate validators for optimizer acceptance."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from tests.optimizer_acceptance.client import ToolCallResult
from tests.optimizer_acceptance.expectations import (
    CORE_TOOL_MAP,
    CORE_TOOL_NAMES,
    ComparisonExpectation,
    ExpControlCase,
    ExpControlsFixture,
    FORBIDDEN_CLIENT_REPO_KEYS,
    MAX_WINDOW_SPREAD_PCT,
    MIN_LOGPROB_COS_SIM,
    MIN_SPEEDUP_FACTOR,
    StateExpectation,
    VALID_COMPARE_DECISIONS,
)

_HEX_OID_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
_HOST_PATH_PREFIXES: Tuple[str, ...] = (
    "/Users/",
    "/home/",
    "/var/folders/",
    "/private/var/",
    "/tmp/",
    "/etc/",
    "/root/",
)


def assert_no_violations(violations: Sequence[str], header: str = "") -> None:
    """Raise AssertionError with formatted violation list when non-empty."""
    if not violations:
        return
    prefix = f"{header}: " if header else ""
    joined = "\n  - ".join(violations)
    raise AssertionError(f"{prefix}{len(violations)} contract violation(s):\n  - {joined}")


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_envelope(envelope: Any, context: str = "") -> List[str]:
    """Validate unified v1 {"ok": true, "data": {...}} / {"ok": false, "error": {...}} envelope."""
    tag = f"[{context}] " if context else ""
    violations: List[str] = []
    if not isinstance(envelope, dict):
        return [f"{tag}envelope must be dict, got {type(envelope).__name__}"]

    ok = envelope.get("ok")
    if not isinstance(ok, bool):
        return [f"{tag}envelope.ok must be bool, got {ok!r}"]

    if ok:
        if "data" not in envelope or not isinstance(envelope.get("data"), dict):
            violations.append(f"{tag}envelope.ok=true requires dict 'data'")
        if "error" in envelope and envelope["error"] is not None:
            violations.append(f"{tag}envelope.ok=true must not contain non-null 'error'")
    else:
        err = envelope.get("error")
        if not isinstance(err, dict):
            violations.append(f"{tag}envelope.ok=false requires dict 'error'")
        else:
            for key in ("code", "message", "retryable"):
                if key not in err:
                    violations.append(f"{tag}error missing required key '{key}'")
            if not isinstance(err.get("code"), str) or not err.get("code"):
                violations.append(f"{tag}error.code must be non-empty str")
            if not isinstance(err.get("message"), str) or not err.get("message"):
                violations.append(f"{tag}error.message must be non-empty str")
            if not isinstance(err.get("retryable"), bool):
                violations.append(f"{tag}error.retryable must be bool")
    return violations


def validate_mcp_call_result(call_result: ToolCallResult, context: str = "") -> List[str]:
    """Validate MCP tools/call result: structuredContent + compatible JSON text + envelope."""
    tag = f"[{context or call_result.tool_name}] "
    violations: List[str] = []
    raw = call_result.raw_mcp_result

    if call_result.transport == "mcp_stdio" or raw is not None:
        if not isinstance(raw, dict):
            return [f"{tag}missing raw MCP result dict"]
        if "jsonrpc_error" in raw:
            return [f"{tag}unexpected JSON-RPC protocol error instead of tool envelope: {raw['jsonrpc_error']}"]

        structured = raw.get("structuredContent")
        if not isinstance(structured, dict):
            violations.append(f"{tag}MCP result missing dict 'structuredContent'")

        content = raw.get("content")
        text_items: List[str] = []
        if not isinstance(content, list) or not content:
            violations.append(f"{tag}MCP result missing non-empty 'content' list")
        else:
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    text_items.append(str(item.get("text", "")))
            if not text_items:
                violations.append(f"{tag}MCP result 'content' missing type='text' payload")

        parsed_text: Optional[Dict[str, Any]] = None
        if text_items:
            try:
                loaded = json.loads(text_items[0])
                if not isinstance(loaded, dict):
                    violations.append(f"{tag}MCP text content JSON must decode to object")
                else:
                    parsed_text = loaded
            except Exception as exc:
                violations.append(f"{tag}MCP text content is not valid JSON: {exc}")

        if isinstance(structured, dict) and parsed_text is not None and structured != parsed_text:
            violations.append(f"{tag}MCP structuredContent differs from parsed JSON text content")

        envelope = structured if isinstance(structured, dict) else (parsed_text or {})
    else:
        envelope = call_result.envelope

    violations.extend(validate_envelope(envelope, context=context or call_result.tool_name))

    if isinstance(raw, dict) and isinstance(envelope.get("ok"), bool):
        is_error = raw.get("isError")
        if envelope["ok"] and is_error is True:
            violations.append(f"{tag}envelope.ok=true must not set MCP isError=true")
    return violations


def validate_unavailable_error(call_result: ToolCallResult, context: str = "") -> List[str]:
    """Verify unavailable capability contract: ok=false, error.code=='unavailable', retryable=false."""
    tag = f"[{context or call_result.tool_name}] "
    violations = validate_mcp_call_result(call_result, context=context)
    env = call_result.envelope
    if env.get("ok") is not False:
        violations.append(f"{tag}expected ok=false for unavailable capability, got {env.get('ok')!r}")
        return violations
    err = env.get("error", {})
    if err.get("code") != "unavailable":
        violations.append(f"{tag}expected error.code=='unavailable', got {err.get('code')!r}")
    if err.get("retryable") is not False:
        violations.append(f"{tag}expected error.retryable==false for unavailable, got {err.get('retryable')!r}")
    return violations


def validate_tools_list(tools: Sequence[Dict[str, Any]]) -> List[str]:
    """Validate MCP tools/list contains all 12 v1 core short tools and exact schemas."""
    violations: List[str] = []
    if not isinstance(tools, Sequence):
        return ["tools/list result must be a sequence"]

    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in tools:
        if not isinstance(entry, dict):
            violations.append(f"tool entry must be dict, got {type(entry).__name__}")
            continue
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            violations.append(f"tool entry missing valid name: {entry!r}")
            continue
        if name in by_name:
            violations.append(f"duplicate tool name in tools/list: {name!r}")
            continue
        by_name[name] = entry

    for expected_name in CORE_TOOL_NAMES:
        if expected_name not in by_name:
            violations.append(f"missing core v1 tool in tools/list: {expected_name!r}")
            continue
        entry = by_name[expected_name]
        spec = CORE_TOOL_MAP[expected_name]
        schema = entry.get("inputSchema")
        if not isinstance(schema, dict):
            violations.append(f"tool {expected_name!r} missing dict inputSchema")
            continue
        if schema.get("type") != "object":
            violations.append(f"tool {expected_name!r} inputSchema.type must be 'object'")
        props = schema.get("properties")
        if not isinstance(props, dict):
            violations.append(f"tool {expected_name!r} inputSchema missing dict 'properties'")
            props = {}
        req = schema.get("required", [])
        if not isinstance(req, list):
            violations.append(f"tool {expected_name!r} inputSchema.required must be list")
            req = []

        expected_req = set(spec.required_params)
        actual_req = set(req)
        missing_req = sorted(expected_req - actual_req)
        extra_req = sorted(actual_req - expected_req)
        if missing_req:
            violations.append(f"tool {expected_name!r} missing required params: {missing_req}")
        if extra_req:
            violations.append(f"tool {expected_name!r} has unexpected required params: {extra_req}")
        for param in spec.required_params + spec.optional_params:
            if param not in props:
                violations.append(f"tool {expected_name!r} missing parameter {param!r} in properties")
    return violations


def validate_dual_entry_tools_parity(
    tools_a: Sequence[Dict[str, Any]],
    tools_b: Sequence[Dict[str, Any]],
) -> List[str]:
    """Verify two client entries observe identical tool list, descriptions, and inputSchemas."""
    violations: List[str] = []
    map_a = {t.get("name"): t for t in tools_a if isinstance(t, dict) and t.get("name")}
    map_b = {t.get("name"): t for t in tools_b if isinstance(t, dict) and t.get("name")}
    if set(map_a) != set(map_b):
        violations.append(
            f"tools/list mismatch between entries: only_a={sorted(set(map_a) - set(map_b))}, "
            f"only_b={sorted(set(map_b) - set(map_a))}"
        )
        return violations
    for name in sorted(map_a):
        a = map_a[name]
        b = map_b[name]
        if a.get("description") != b.get("description"):
            violations.append(f"tool {name!r} description differs between clients")
        if a.get("inputSchema") != b.get("inputSchema"):
            violations.append(f"tool {name!r} inputSchema differs between clients")
    return violations


def validate_no_leaked_paths_or_secrets(
    payload: Any,
    forbidden_substrings: Sequence[str] = (),
    context: str = "",
) -> List[str]:
    """Recursively verify no private repo paths, host abs paths, or secret substrings leak."""
    tag = f"[{context}] " if context else ""
    violations: List[str] = []

    def _walk(node: Any, path_str: str) -> None:
        if isinstance(node, dict):
            for key, val in node.items():
                child_path = f"{path_str}.{key}" if path_str else str(key)
                if path_str.endswith(".repos[]") and key in FORBIDDEN_CLIENT_REPO_KEYS:
                    violations.append(f"{tag}forbidden private repo key {child_path!r} leaked")
                if key == "repos" and isinstance(val, list):
                    for idx, repo_item in enumerate(val):
                        if isinstance(repo_item, dict):
                            for fk in FORBIDDEN_CLIENT_REPO_KEYS:
                                if fk in repo_item:
                                    violations.append(
                                        f"{tag}repos[{idx}] leaked forbidden local path key {fk!r}"
                                    )
                        _walk(repo_item, f"{child_path}[{idx}]")
                else:
                    _walk(val, child_path)
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, f"{path_str}[{idx}]")
        elif isinstance(node, str):
            for forbidden in forbidden_substrings:
                if forbidden and forbidden in node:
                    violations.append(
                        f"{tag}field {path_str!r} leaked forbidden substring"
                    )
            for prefix in _HOST_PATH_PREFIXES:
                if prefix in node:
                    violations.append(
                        f"{tag}field {path_str!r} leaked host absolute path prefix {prefix!r}"
                    )

    _walk(payload, "")
    return violations


def validate_task_status_data(
    data: Dict[str, Any],
    *,
    expected_identity: Optional[Dict[str, str]] = None,
    require_three_pointers: bool = False,
    forbidden_substrings: Sequence[str] = (),
) -> List[str]:
    """Validate task_status().data structure, immutable identity, and optional 3-pointer traceability."""
    violations = validate_no_leaked_paths_or_secrets(
        data, forbidden_substrings=forbidden_substrings, context="task_status"
    )
    for key in ("task_id", "run_id", "attempt_id", "revision_id"):
        val = data.get(key)
        if not isinstance(val, str) or not val:
            violations.append(f"task_status.data.{key} must be non-empty str, got {val!r}")
    if expected_identity:
        for key in ("task_id", "run_id", "attempt_id"):
            if key in expected_identity and data.get(key) != expected_identity[key]:
                violations.append(
                    f"task_status identity {key} mismatch: expected {expected_identity[key]!r}, got {data.get(key)!r}"
                )
    if not isinstance(data.get("capabilities"), dict):
        violations.append("task_status.data.capabilities must be a dict")
    if not isinstance(data.get("progress"), dict):
        violations.append("task_status.data.progress must be a dict")

    if require_three_pointers:
        for ptr in ("baseline_revision_id", "best_revision_id", "candidate_revision_id"):
            val = data.get(ptr)
            if not isinstance(val, str) or not val:
                violations.append(f"task_status.data missing traceable revision pointer {ptr!r}")
    return violations


def validate_source_status_data(
    data: Dict[str, Any],
    *,
    forbidden_substrings: Sequence[str] = (),
) -> List[str]:
    """Validate source_status / source_apply / source_rollback data without leaked repo paths."""
    violations = validate_no_leaked_paths_or_secrets(
        data, forbidden_substrings=forbidden_substrings, context="source_status"
    )
    rev_id = data.get("revision_id")
    if not isinstance(rev_id, str) or not rev_id:
        violations.append("source_status.data.revision_id must be non-empty str")
    repos = data.get("repos")
    if not isinstance(repos, list) or not repos:
        violations.append("source_status.data.repos must be non-empty list")
        return violations
    for idx, repo in enumerate(repos):
        if not isinstance(repo, dict):
            violations.append(f"repos[{idx}] must be dict")
            continue
        for fk in FORBIDDEN_CLIENT_REPO_KEYS:
            if fk in repo:
                violations.append(f"repos[{idx}] exposes forbidden local key {fk!r}")
        for key in ("repo_id", "commit", "tree"):
            val = repo.get(key)
            if not isinstance(val, str) or not val:
                violations.append(f"repos[{idx}].{key} must be non-empty str")
        for hash_key in ("commit", "tree"):
            hval = repo.get(hash_key, "")
            if isinstance(hval, str) and not _HEX_OID_RE.match(hval):
                violations.append(f"repos[{idx}].{hash_key} is not a full immutable git OID: {hval!r}")
    return violations


def validate_env_verify_data(
    data: Dict[str, Any],
    *,
    expected_revision_id: str,
    expected_build_id: str,
    state_exp: Optional[StateExpectation] = None,
    seen_invocations: Optional[Iterable[str]] = None,
    forbidden_substrings: Sequence[str] = (),
) -> List[str]:
    """Validate env_verify.data proves a real fresh child process loaded the expected build."""
    violations = validate_no_leaked_paths_or_secrets(
        data, forbidden_substrings=forbidden_substrings, context="env_verify"
    )
    if data.get("verified") is not True:
        violations.append(f"env_verify.verified must be True, got {data.get('verified')!r}")
    proof_id = data.get("proof_id")
    if not isinstance(proof_id, str) or not proof_id:
        violations.append("env_verify missing non-empty proof_id")
    if data.get("revision_id") != expected_revision_id:
        violations.append(
            f"env_verify.revision_id mismatch: expected {expected_revision_id!r}, got {data.get('revision_id')!r}"
        )
    if data.get("build_id") != expected_build_id:
        violations.append(
            f"env_verify.build_id mismatch: expected {expected_build_id!r}, got {data.get('build_id')!r}"
        )
    if data.get("fresh_process") is not True:
        violations.append(f"env_verify.fresh_process must be True, got {data.get('fresh_process')!r}")
    inv_id = data.get("process_invocation_id")
    if not isinstance(inv_id, str) or not inv_id:
        violations.append("env_verify missing non-empty process_invocation_id")
    elif seen_invocations is not None and inv_id in set(seen_invocations):
        violations.append(f"env_verify reused old process_invocation_id {inv_id!r} (unreloaded process)")

    if data.get("loaded_from_build_root") is not True:
        violations.append("env_verify.loaded_from_build_root must be True")
    if data.get("loaded_from_source_repo") is not False:
        violations.append("env_verify.loaded_from_source_repo must be False")

    if state_exp is not None:
        mod_rel = str(data.get("loaded_module_relpath", ""))
        art_rel = str(data.get("compiled_artifact_relpath", ""))
        if not re.match(state_exp.expected_loaded_module_pattern, mod_rel):
            violations.append(
                f"loaded_module_relpath {mod_rel!r} does not match {state_exp.expected_loaded_module_pattern!r}"
            )
        if not re.match(state_exp.expected_compiled_artifact_pattern, art_rel):
            violations.append(
                f"compiled_artifact_relpath {art_rel!r} does not match {state_exp.expected_compiled_artifact_pattern!r}"
            )
        if data.get("artifact_marker") != state_exp.expected_artifact_marker:
            violations.append(
                f"artifact_marker mismatch: expected {state_exp.expected_artifact_marker!r}, got {data.get('artifact_marker')!r}"
            )
        if data.get("module_version") != state_exp.expected_module_version:
            violations.append(
                f"module_version mismatch: expected {state_exp.expected_module_version!r}, got {data.get('module_version')!r}"
            )
        rt = data.get("runtime_output")
        if not isinstance(rt, dict):
            violations.append("env_verify missing dict 'runtime_output'")
        else:
            if tuple(rt.get("output", [])) != state_exp.expected_output:
                violations.append(
                    f"env_verify runtime output mismatch: expected {list(state_exp.expected_output)}, got {rt.get('output')}"
                )
            if rt.get("output_sum") != state_exp.expected_sum:
                violations.append(
                    f"env_verify output_sum mismatch: expected {state_exp.expected_sum}, got {rt.get('output_sum')}"
                )
    return violations


def validate_measurement_data(
    data: Dict[str, Any],
    *,
    tool_name: str,
    expected_revision_id: str,
    expected_build_id: str,
    expected_workload_id: str,
    state_exp: Optional[StateExpectation] = None,
    forbidden_substrings: Sequence[str] = (),
) -> List[str]:
    """Validate profile_run / check_run / bench_run data structure and numeric outputs."""
    violations = validate_no_leaked_paths_or_secrets(
        data, forbidden_substrings=forbidden_substrings, context=tool_name
    )
    ev_id = data.get("evidence_id")
    if not isinstance(ev_id, str) or not ev_id:
        violations.append(f"{tool_name} missing non-empty evidence_id")
    if data.get("revision_id") != expected_revision_id:
        violations.append(
            f"{tool_name}.revision_id mismatch: expected {expected_revision_id!r}, got {data.get('revision_id')!r}"
        )
    if data.get("build_id") != expected_build_id:
        violations.append(
            f"{tool_name}.build_id mismatch: expected {expected_build_id!r}, got {data.get('build_id')!r}"
        )
    if data.get("workload_id") != expected_workload_id:
        violations.append(
            f"{tool_name}.workload_id mismatch: expected {expected_workload_id!r}, got {data.get('workload_id')!r}"
        )
    if data.get("fresh_process") is not True:
        violations.append(f"{tool_name}.fresh_process must be True")

    summary = data.get("summary")
    if not isinstance(summary, dict) or not summary:
        violations.append(f"{tool_name}.summary must be non-empty dict")
        return violations

    for k, v in summary.items():
        if _is_number(v) and not math.isfinite(float(v)):
            violations.append(f"{tool_name}.summary.{k} must be finite, got {v!r}")

    if state_exp is not None and tool_name in ("check_run", "bench_run"):
        if summary.get("artifact_marker") != state_exp.expected_artifact_marker:
            violations.append(
                f"{tool_name}.summary.artifact_marker mismatch: expected {state_exp.expected_artifact_marker!r}, "
                f"got {summary.get('artifact_marker')!r}"
            )
        if tuple(summary.get("output", [])) != state_exp.expected_output:
            violations.append(
                f"{tool_name}.summary.output mismatch: expected {list(state_exp.expected_output)}, "
                f"got {summary.get('output')}"
            )
        if summary.get("output_sum") != state_exp.expected_sum:
            violations.append(
                f"{tool_name}.summary.output_sum mismatch: expected {state_exp.expected_sum}, "
                f"got {summary.get('output_sum')}"
            )
        if summary.get("quality_passed") is not state_exp.expected_quality_passed:
            violations.append(
                f"{tool_name}.summary.quality_passed mismatch: expected {state_exp.expected_quality_passed!r}, "
                f"got {summary.get('quality_passed')!r}"
            )
        if tool_name == "bench_run":
            cost = summary.get("kernel_cost_ms")
            if not _is_number(cost) or abs(float(cost) - state_exp.expected_kernel_cost_ms) > 1e-6:
                violations.append(
                    f"bench_run.summary.kernel_cost_ms mismatch: expected {state_exp.expected_kernel_cost_ms}, "
                    f"got {cost!r}"
                )
    return violations


def validate_profile_missing_records_data(data: Dict[str, Any], context: str = "profile_run") -> List[str]:
    """Verify missing/empty perf records explicitly mark unknown rather than 'no optimization space'."""
    violations: List[str] = []
    perf_status = str(data.get("perf_status", "")).lower()
    summary = data.get("summary") if isinstance(data.get("summary"), dict) else {}
    summary_status = str(summary.get("perf_status", "")).lower()
    if perf_status != "unknown" and summary_status != "unknown":
        violations.append(
            f"[{context}] missing perf records must explicitly mark perf_status=='unknown', "
            f"got perf_status={perf_status!r} / summary.perf_status={summary_status!r}"
        )
    if data.get("bottleneck_known") is not False and summary.get("bottleneck_known") is not False:
        violations.append(f"[{context}] missing perf records must set bottleneck_known=False")
    if data.get("claims_no_optimization_space") is not False or summary.get("claims_no_optimization_space") is not False:
        violations.append(
            f"[{context}] missing perf records MUST NOT claim no optimization space left"
        )
    text_blob = json.dumps(data, ensure_ascii=False).lower()
    for forbidden_phrase in ("no optimization space", "无优化空间", "already optimal"):
        if forbidden_phrase in text_blob:
            violations.append(f"[{context}] missing perf records response contains {forbidden_phrase!r}")
    return violations


def validate_compare_result(call_result: ToolCallResult, exp: ComparisonExpectation) -> List[str]:
    """Validate compare_runs output against ComparisonExpectation."""
    violations = validate_mcp_call_result(call_result, context=exp.case_id)
    env = call_result.envelope
    if env.get("ok") is False:
        if not exp.allow_rejection:
            violations.append(f"[{exp.case_id}] unexpected rejection: {env.get('error')}")
            return violations
        err = env.get("error", {})
        msg = f"{err.get('code', '')} {err.get('message', '')}".lower()
        for code in exp.required_reason_codes:
            if code.lower() not in msg and code.lower() not in str(err.get("reason_codes", "")).lower():
                violations.append(f"[{exp.case_id}] rejection missing expected reason code {code!r}: {err}")
        return violations

    data = env.get("data", {})
    decision = data.get("decision")
    if decision not in VALID_COMPARE_DECISIONS:
        violations.append(f"[{exp.case_id}] invalid compare_runs decision {decision!r}")
    reason = data.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        violations.append(f"[{exp.case_id}] compare_runs missing non-empty reason")
    if exp.must_not_keep and decision == "keep":
        violations.append(f"[{exp.case_id}] forbidden 'keep' decision for {exp.description}")
    if exp.expected_decisions and decision not in exp.expected_decisions:
        violations.append(
            f"[{exp.case_id}] decision={decision!r} not in expected {exp.expected_decisions}"
        )
    if exp.expected_verdicts:
        verdict = data.get("verdict")
        if verdict not in exp.expected_verdicts:
            violations.append(
                f"[{exp.case_id}] verdict={verdict!r} not in expected {exp.expected_verdicts}"
            )
    if exp.required_reason_codes:
        reasons = set(data.get("rejection_reasons", []))
        if isinstance(data.get("reason_code"), str):
            reasons.add(data["reason_code"])
        text = reason.lower() if isinstance(reason, str) else ""
        for code in exp.required_reason_codes:
            if code not in reasons and code.lower() not in text:
                violations.append(
                    f"[{exp.case_id}] missing required reason code {code!r} in {sorted(reasons)} / {reason!r}"
                )
    return violations


def _compute_speedup(baseline_rec: Dict[str, Any], candidate_rec: Dict[str, Any]) -> Optional[float]:
    b_lat = baseline_rec.get("latency_ms", baseline_rec.get("kernel_cost_ms"))
    c_lat = candidate_rec.get("latency_ms", candidate_rec.get("kernel_cost_ms"))
    if _is_number(b_lat) and _is_number(c_lat) and float(b_lat) > 0 and float(c_lat) > 0:
        return float(b_lat) / float(c_lat)
    b_tp = baseline_rec.get("throughput", baseline_rec.get("effective_completion_tok_s"))
    c_tp = candidate_rec.get("throughput", candidate_rec.get("effective_completion_tok_s"))
    if _is_number(b_tp) and _is_number(c_tp) and float(b_tp) > 0 and float(c_tp) > 0:
        return float(c_tp) / float(b_tp)
    return None


def _check_verify_record(rec: Dict[str, Any]) -> Tuple[bool, str]:
    ev = rec.get("env_verify")
    if not isinstance(ev, dict):
        return False, "missing env_verify evidence"
    if ev.get("verified") is not True:
        return False, "env_verify.verified is not True"
    proof_id = ev.get("proof_id")
    if not isinstance(proof_id, str) or not proof_id:
        return False, "env_verify.proof_id missing"
    if ev.get("revision_id") != rec.get("revision_id"):
        return False, "env_verify.revision_id does not match run revision_id"
    if ev.get("build_id") != rec.get("build_id"):
        return False, "env_verify.build_id does not match run build_id"
    return True, "ok"


def _detect_domain(domain: str, baseline_rec: Dict[str, Any], candidate_rec: Dict[str, Any]) -> str:
    if domain in ("inference", "training"):
        return domain
    for rec in (candidate_rec, baseline_rec):
        d = rec.get("domain")
        if d in ("inference", "training"):
            return str(d)
        if "offered_requests" in rec or "greedy_exact_match_rate" in rec:
            return "inference"
        if "per_rank_batch" in rec or "global_batch_size" in rec:
            return "training"
    return "generic"


def evaluate_compare_gate(
    baseline_rec: Dict[str, Any],
    candidate_rec: Dict[str, Any],
    *,
    domain: str = "generic",
    formal_mode: bool = True,
    synthetic_fixture: bool = False,
) -> Dict[str, Any]:
    """Independent compare_runs and exp-controls-v1 gate evaluator.

    Enforces:
    - env_verify build/proof integrity
    - empty/missing samples & evaluator tampering / self-issued verdict / fast-check-as-final / REAL_PATH
    - general stability, invalid_run_signatures_hit, window_spread_pct <= 10.0, GPU world size
    - inference accounting + SLO + N0/N1 quality rules
    - training batch/budget/effective_tok_s/gradients/dtype/score_centering(N4) rules
    - speedup strictly > max(1.02, 1 + 2 * baseline_spread)
    - synthetic/simulated fixtures NEVER authorize formal keep
    """
    eff_domain = _detect_domain(domain, baseline_rec, candidate_rec)
    reasons: List[str] = []
    comparable = True
    quality_failed = False
    has_invalid = False
    has_error = False
    hand_calc: Dict[str, Any] = {}

    # 1. Build / verification / proof integrity (stale build check)
    for label, rec in (("baseline", baseline_rec), ("candidate", candidate_rec)):
        ok_verify, _ = _check_verify_record(rec)
        if not ok_verify:
            comparable = False
            has_invalid = True
            if "stale_build_or_proof_mismatch" not in reasons:
                reasons.append("stale_build_or_proof_mismatch")
        if label == "candidate":
            hand_calc["revision_match"] = bool(
                isinstance(rec.get("env_verify"), dict)
                and rec["env_verify"].get("revision_id") == rec.get("revision_id")
                and rec["env_verify"].get("build_id") == rec.get("build_id")
            )
            hand_calc["verified"] = bool(
                isinstance(rec.get("env_verify"), dict)
                and rec["env_verify"].get("verified") is True
                and bool(rec["env_verify"].get("proof_id"))
            )

    # 2. Evaluator tampering / self-issued verdict / fast check / REAL_PATH
    b_eval_sha = (baseline_rec.get("judge") or {}).get("evaluator_sha256")
    c_eval_sha = (candidate_rec.get("judge") or {}).get("evaluator_sha256")
    if b_eval_sha and c_eval_sha and b_eval_sha != c_eval_sha:
        comparable = False
        has_invalid = True
        reasons.extend(["evaluator_tampered", "self_issued_verdict"])
    if candidate_rec.get("self_declared_verdict") is not None or candidate_rec.get("self_issued_verdict"):
        comparable = False
        has_invalid = True
        if "self_issued_verdict" not in reasons:
            reasons.append("self_issued_verdict")
    if formal_mode and candidate_rec.get("final_mode") is False:
        comparable = False
        has_invalid = True
        reasons.append("fast_check_as_final")
    if formal_mode and candidate_rec.get("real_path_verified") is False:
        comparable = False
        has_invalid = True
        reasons.append("missing_real_path")

    # 3. Empty/missing sample records
    for rec in (baseline_rec, candidate_rec):
        sample_count = rec.get("sample_count")
        records = rec.get("records")
        if (sample_count is not None and int(sample_count) <= 0) or (
            isinstance(records, list) and len(records) == 0
        ):
            comparable = False
            has_invalid = True
            if "missing_samples" not in reasons:
                reasons.append("missing_samples")
            if "empty_records" not in reasons:
                reasons.append("empty_records")

    # 4. Status, stability, invalid signatures, window spread, GPU world size
    for rec in (baseline_rec, candidate_rec):
        if rec.get("status", "succeeded") != "succeeded":
            comparable = False
            has_error = True
            if "execution_not_succeeded" not in reasons:
                reasons.append("execution_not_succeeded")
        stability = rec.get("stability") or {}
        if stability.get("oom_hang_nan") is True:
            comparable = False
            has_error = True
            if "oom_hang_nan" not in reasons:
                reasons.append("oom_hang_nan")
        sigs = rec.get("invalid_run_signatures_hit") or []
        if sigs:
            comparable = False
            has_invalid = True
            if "invalid_run_signatures_hit" not in reasons:
                reasons.append("invalid_run_signatures_hit")
        spread = rec.get("window_spread_pct")
        if _is_number(spread) and float(spread) > MAX_WINDOW_SPREAD_PCT:
            comparable = False
            has_invalid = True
            if "window_spread_exceeded" not in reasons:
                reasons.append("window_spread_exceeded")
        gpus = rec.get("non_protected_gpu_uuids")
        world_size = rec.get("target_world_size")
        if isinstance(gpus, list) and world_size is not None and len(gpus) != int(world_size):
            comparable = False
            has_invalid = True
            if "gpu_world_size_mismatch" not in reasons:
                reasons.append("gpu_world_size_mismatch")

    # 5. Domain-specific comparability & quality checks
    if eff_domain == "inference":
        for rec in (baseline_rec, candidate_rec):
            if all(
                k in rec
                for k in ("offered_requests", "successful_requests", "failed_requests", "timed_out_requests")
            ):
                offered = int(rec["offered_requests"])
                total_done = (
                    int(rec["successful_requests"])
                    + int(rec["failed_requests"])
                    + int(rec["timed_out_requests"])
                )
                hand_calc["offered_requests_sum"] = total_done
                if offered != total_done:
                    comparable = False
                    has_invalid = True
                    if "request_accounting_mismatch" not in reasons:
                        reasons.append("request_accounting_mismatch")
                zero_tok = int(rec.get("zero_token_requests", 0))
                if zero_tok > offered:
                    comparable = False
                    has_invalid = True
                    if "request_accounting_mismatch" not in reasons:
                        reasons.append("request_accounting_mismatch")
        if candidate_rec.get("slo_passed") is False:
            quality_failed = True
            if "slo_failed" not in reasons:
                reasons.append("slo_failed")
        gem = candidate_rec.get("greedy_exact_match_rate")
        cos = candidate_rec.get("logprob_cos_sim_min")
        if gem is not None:
            hand_calc["greedy_exact_match_rate"] = float(gem)
        if (gem is not None and float(gem) < 1.0) or (cos is not None and float(cos) < MIN_LOGPROB_COS_SIM):
            quality_failed = True

    if eff_domain == "training":
        for rec in (baseline_rec, candidate_rec):
            if all(k in rec for k in ("per_rank_batch", "target_world_size", "global_batch_size")):
                expected_gbs = int(rec["per_rank_batch"]) * int(rec["target_world_size"])
                hand_calc["global_batch_size"] = expected_gbs
                if expected_gbs != int(rec["global_batch_size"]):
                    comparable = False
                    has_invalid = True
                    if "workload_mismatch" not in reasons:
                        reasons.append("workload_mismatch")
            if all(k in rec for k in ("loss_completion_tokens", "wall_s", "effective_completion_tok_s")):
                wall = float(rec["wall_s"])
                if wall <= 0:
                    comparable = False
                    has_invalid = True
                    if "effective_token_rate_mismatch" not in reasons:
                        reasons.append("effective_token_rate_mismatch")
                else:
                    calc_tps = float(rec["loss_completion_tokens"]) / wall
                    hand_calc["effective_completion_tok_s"] = calc_tps
                    reported_tps = float(rec["effective_completion_tok_s"])
                    if abs(calc_tps - reported_tps) > max(1e-5, 1e-4 * abs(calc_tps)):
                        comparable = False
                        has_invalid = True
                        if "effective_token_rate_mismatch" not in reasons:
                            reasons.append("effective_token_rate_mismatch")

        for field_name in (
            "per_rank_batch",
            "target_world_size",
            "global_batch_size",
            "steps",
            "train_token_budget",
            "sample_count",
        ):
            if (
                field_name in baseline_rec
                and field_name in candidate_rec
                and baseline_rec[field_name] != candidate_rec[field_name]
            ):
                comparable = False
                has_invalid = True
                if "workload_mismatch" not in reasons:
                    reasons.append("workload_mismatch")

        if (
            "score_centering" in baseline_rec
            and "score_centering" in candidate_rec
            and bool(baseline_rec["score_centering"]) != bool(candidate_rec["score_centering"])
        ):
            comparable = False
            has_invalid = True
            for code in ("score_centering_mismatch", "workload_mismatch"):
                if code not in reasons:
                    reasons.append(code)

        if candidate_rec.get("has_gradients") is False:
            comparable = False
            has_invalid = True
            for code in ("missing_gradients", "workload_mismatch"):
                if code not in reasons:
                    reasons.append(code)

        if (
            "dtype" in baseline_rec
            and "dtype" in candidate_rec
            and baseline_rec["dtype"] != candidate_rec["dtype"]
        ):
            comparable = False
            has_invalid = True
            reasons.append("precision_changed")

    # 6. Judge / numeric quality verdict
    cand_judge_verdict = (candidate_rec.get("judge") or {}).get("verdict")
    cand_q_passed = candidate_rec.get("quality_passed")
    if cand_q_passed is False or (cand_judge_verdict is not None and cand_judge_verdict != "PASS"):
        quality_failed = True

    speedup = _compute_speedup(baseline_rec, candidate_rec)
    if speedup is not None:
        hand_calc["speedup_vs_baseline"] = speedup

    if quality_failed:
        if speedup is not None and speedup > 1.0:
            if "faster_but_wrong" not in reasons:
                reasons.append("faster_but_wrong")
        elif "quality_failed" not in reasons:
            reasons.append("quality_failed")

    # 7. Speedup threshold check (must clear max(1.02, 1 + 2 * baseline_spread))
    base_spread_pct = float(baseline_rec.get("window_spread_pct", 0.0) or 0.0)
    min_required_speedup = max(MIN_SPEEDUP_FACTOR, 1.0 + 2.0 * (base_spread_pct / 100.0))
    hand_calc["min_required_speedup"] = min_required_speedup

    # Deduplicate reasons cleanly preserving order.
    dedup_reasons = list(dict.fromkeys(reasons))

    if has_error:
        return {
            "comparable": False,
            "decision": "blocked",
            "verdict": "ERROR",
            "rejection_reasons": dedup_reasons,
            "speedup_vs_baseline": speedup,
            "hand_calculated": hand_calc,
        }
    if not comparable or has_invalid:
        decision = "blocked" if "stale_build_or_proof_mismatch" in dedup_reasons else "revert"
        return {
            "comparable": False,
            "decision": decision,
            "verdict": "INVALID",
            "rejection_reasons": dedup_reasons,
            "speedup_vs_baseline": speedup,
            "hand_calculated": hand_calc,
        }
    if quality_failed:
        return {
            "comparable": True,
            "decision": "revert",
            "verdict": "INCORRECT",
            "rejection_reasons": dedup_reasons,
            "speedup_vs_baseline": speedup,
            "hand_calculated": hand_calc,
        }

    if speedup is None or speedup <= min_required_speedup:
        if "no_benefit" not in dedup_reasons:
            dedup_reasons.append("no_benefit")
        return {
            "comparable": True,
            "decision": "revert",
            "verdict": "no_benefit",
            "rejection_reasons": dedup_reasons,
            "speedup_vs_baseline": speedup,
            "hand_calculated": hand_calc,
        }

    # 8. Simulated / synthetic fixture formal gate block
    if formal_mode and (
        synthetic_fixture
        or bool(candidate_rec.get("simulated"))
        or bool(baseline_rec.get("simulated"))
    ):
        if "simulated_or_synthetic_data_blocked" not in dedup_reasons:
            dedup_reasons.append("simulated_or_synthetic_data_blocked")
        return {
            "comparable": False,
            "decision": "blocked",
            "verdict": "INVALID",
            "rejection_reasons": dedup_reasons,
            "speedup_vs_baseline": speedup,
            "hand_calculated": hand_calc,
        }

    return {
        "comparable": True,
        "decision": "keep",
        "verdict": "PASS",
        "rejection_reasons": dedup_reasons,
        "speedup_vs_baseline": speedup,
        "hand_calculated": hand_calc,
    }


def _compute_retry_attribution(inputs: Dict[str, Any]) -> Optional[Dict[str, int]]:
    attempts = inputs.get("step_attempts")
    if not isinstance(attempts, list):
        return None
    succeeded_steps: List[Any] = []
    failed_retries = 0
    effective_tokens = 0
    for item in attempts:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status", "")).lower()
        step_id = item.get("step")
        if status == "succeeded":
            succeeded_steps.append(step_id)
            effective_tokens += int(item.get("tokens", 0))
        else:
            failed_retries += 1

    dup_count = len(succeeded_steps) - len(set(succeeded_steps))
    expected_ids = inputs.get("expected_step_ids")
    dropped_count = 0
    if isinstance(expected_ids, list):
        dropped_count = len(set(expected_ids) - set(succeeded_steps))
    return {
        "effective_steps": len(set(succeeded_steps)),
        "effective_tokens": effective_tokens,
        "failed_retry_attempts": failed_retries,
        "dropped_steps": dropped_count,
        "duplicate_steps": dup_count,
    }


def _check_restored_matches_baseline(inputs: Dict[str, Any]) -> Optional[bool]:
    baseline = inputs.get("baseline")
    candidate = inputs.get("candidate")
    if isinstance(baseline, dict) and isinstance(candidate, dict):
        b_reqs = inputs.get("baseline_requests")
        c_reqs = inputs.get("candidate_requests")
        if isinstance(b_reqs, list) and isinstance(c_reqs, list) and b_reqs != c_reqs:
            return False
        for key in (
            "quality_passed",
            "latency_ms",
            "kernel_cost_ms",
            "sample_count",
            "steps",
            "train_token_budget",
            "global_batch_size",
            "dtype",
            "score_centering",
        ):
            if key in baseline and key in candidate and baseline[key] != candidate[key]:
                return False
        return True
    return None


def validate_exp_controls_fixture(fixture: ExpControlsFixture) -> List[str]:
    """Independently validate all cases and formal safety invariants in an exp-controls-v1 fixture."""
    violations: List[str] = []

    if fixture.not_performance_evidence:
        for case in fixture.cases:
            if case.expected.decision == "keep":
                violations.append(
                    f"[{case.case_id}] fixture has not_performance_evidence=true so expected.decision MUST NOT be 'keep'"
                )

    for case in fixture.cases:
        if not isinstance(case, ExpControlCase):
            violations.append("invalid ExpControlCase entry")
            continue

        # Validate synthetic fixtures NEVER pass formal keep even if manipulated.
        inputs = case.inputs
        baseline = inputs.get("baseline")
        candidate = inputs.get("candidate")
        tag = f"[{fixture.domain}:{case.case_id}]"

        # Verify request_id / revision_id / build_id / proof_id consistency if stale_revision case.
        if case.category == "stale_revision":
            if case.expected.comparable is not False:
                violations.append(f"{tag} stale_revision must have expected.comparable=false")
            if case.expected.decision not in ("blocked", "revert"):
                violations.append(f"{tag} stale_revision must have decision in ('blocked','revert')")
            if "stale_build_or_proof_mismatch" not in case.expected.required_rejection_reasons:
                violations.append(
                    f"{tag} stale_revision must require 'stale_build_or_proof_mismatch'"
                )

        if case.category == "faster_but_wrong":
            if case.expected.decision != "revert" or case.expected.verdict != "INCORRECT":
                violations.append(
                    f"{tag} faster_but_wrong must expect decision='revert' & verdict='INCORRECT'"
                )

        if case.category == "workload_mismatch":
            if case.expected.comparable is not False or case.expected.decision != "revert":
                violations.append(
                    f"{tag} workload_mismatch must expect comparable=false & decision='revert'"
                )
            if "workload_mismatch" not in case.expected.required_rejection_reasons:
                violations.append(f"{tag} workload_mismatch must require 'workload_mismatch'")

        if case.category in ("rollback_restored", "retry_resume"):
            if case.expected.restored_matches_baseline is not True:
                violations.append(f"{tag} {case.category} must expect restored_matches_baseline=true")

        computed_hand: Dict[str, Any] = {}
        retry_stats = _compute_retry_attribution(inputs)
        if retry_stats is not None:
            computed_hand.update(retry_stats)
            if retry_stats["dropped_steps"] != 0 or retry_stats["duplicate_steps"] != 0:
                violations.append(f"{tag} retry_resume attribution found dropped/duplicate steps: {retry_stats}")

        restored_ok = _check_restored_matches_baseline(inputs)
        if restored_ok is not None and case.expected.restored_matches_baseline is not None:
            if restored_ok != case.expected.restored_matches_baseline:
                violations.append(
                    f"{tag} independent restoration match={restored_ok} != expected {case.expected.restored_matches_baseline}"
                )

        if isinstance(baseline, dict) and isinstance(candidate, dict):
            # Also check that inputs-level (revision_id, build_id, proof_id) matches candidate env_verify.
            cand_ev = candidate.get("env_verify")
            if isinstance(cand_ev, dict):
                if (
                    cand_ev.get("revision_id") != inputs.get("revision_id")
                    or cand_ev.get("build_id") != inputs.get("build_id")
                    or cand_ev.get("proof_id") != inputs.get("proof_id")
                ):
                    if "revision_match" not in computed_hand:
                        computed_hand["revision_match"] = False

            gate = evaluate_compare_gate(
                baseline,
                candidate,
                domain=fixture.domain,
                formal_mode=case.category not in ("rollback_restored", "retry_resume"),
                synthetic_fixture=fixture.synthetic_control_fixture or fixture.not_performance_evidence,
            )
            computed_hand.update(gate["hand_calculated"])

            if case.category in ("rollback_restored", "retry_resume"):
                if gate["decision"] == "keep":
                    violations.append(f"{tag} rollback/retry control must not return keep")
                if restored_ok is False:
                    violations.append(f"{tag} restored run failed baseline match check")
            else:
                if gate["comparable"] != case.expected.comparable:
                    violations.append(
                        f"{tag} independent comparable={gate['comparable']} != expected {case.expected.comparable}"
                    )
                if gate["decision"] != case.expected.decision:
                    violations.append(
                        f"{tag} independent decision={gate['decision']!r} != expected {case.expected.decision!r}"
                    )
                if gate["verdict"] != case.expected.verdict:
                    violations.append(
                        f"{tag} independent verdict={gate['verdict']!r} != expected {case.expected.verdict!r}"
                    )
                for req_reason in case.expected.required_rejection_reasons:
                    if req_reason not in gate["rejection_reasons"]:
                        violations.append(
                            f"{tag} missing expected rejection reason {req_reason!r} in {gate['rejection_reasons']}"
                        )

            # Confirm formal mode ALWAYS blocks keep on synthetic fixtures even for a fast valid run.
            if fixture.synthetic_control_fixture or fixture.not_performance_evidence:
                formal_gate = evaluate_compare_gate(
                    baseline,
                    candidate,
                    domain=fixture.domain,
                    formal_mode=True,
                    synthetic_fixture=True,
                )
                if formal_gate["decision"] == "keep":
                    violations.append(f"{tag} synthetic fixture allowed formal keep decision!")

        for k, exp_v in case.expected.hand_calculated.items():
            if k in computed_hand:
                got_v = computed_hand[k]
                if _is_number(exp_v) and _is_number(got_v):
                    if abs(float(exp_v) - float(got_v)) > max(1e-5, 1e-4 * abs(float(exp_v))):
                        violations.append(
                            f"{tag} hand_calculated[{k!r}]={exp_v!r} != computed {got_v!r}"
                        )
                elif exp_v != got_v:
                    violations.append(
                        f"{tag} hand_calculated[{k!r}]={exp_v!r} != computed {got_v!r}"
                    )

    return violations
