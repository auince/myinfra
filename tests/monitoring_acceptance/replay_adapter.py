"""Input adaptation vs formal v0 response validation for external replay bundles."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple

if __package__:
    from .validators import (
        REQUIRED_SUMMARY_FIELDS,
        ValidationIssue,
        VerdictConflictError,
        canonicalize_final_result_verdict,
        loads_strict_json,
        parse_iso8601_utc,
        validate_anti_leakage,
        validate_events_response,
        validate_formal_acceptance_eligibility,
        validate_metric_comparison,
        validate_opaque_id,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_three_state_invariants,
    )
else:
    import sys
    from pathlib import Path

    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from validators import (
        REQUIRED_SUMMARY_FIELDS,
        ValidationIssue,
        VerdictConflictError,
        canonicalize_final_result_verdict,
        loads_strict_json,
        parse_iso8601_utc,
        validate_anti_leakage,
        validate_events_response,
        validate_formal_acceptance_eligibility,
        validate_metric_comparison,
        validate_opaque_id,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_three_state_invariants,
    )


@dataclass(frozen=True)
class AdaptationFinding:
    """Record of an input normalization or upstream-shape adaptation step."""

    code: str
    path: str
    message: str


@dataclass
class AdaptedReplayBundle:
    """In-memory adapted replay bundle together with raw vs adapted metadata."""

    raw_bundle: Dict[str, Any]
    adapted_bundle: Dict[str, Any]
    adaptation_findings: List[AdaptationFinding]
    run_ids_raw: List[str]
    run_ids_adapted: List[str]
    total_event_count: int
    per_attempt_event_counts: Dict[str, int]
    data_kind: Any
    acceptance_eligible: Any


def load_replay_bundle(path: str) -> Dict[str, Any]:
    """Load a replay bundle JSON file using strict non-finite rejection."""
    with open(path, "r", encoding="utf-8") as fh:
        data = loads_strict_json(fh.read())
    if not isinstance(data, dict):
        raise ValueError("Replay bundle root must be a JSON object")
    return data


def _default_sort_key(item: Dict[str, Any]) -> Tuple[float, str]:
    updated_at = item.get("updated_at")
    run_id = str(item.get("run_id", ""))
    ts_epoch = 0.0
    if isinstance(updated_at, str):
        try:
            ts_epoch = parse_iso8601_utc(updated_at).timestamp()
        except ValueError:
            ts_epoch = 0.0
    return (ts_epoch, run_id)


def _contains_key_recursive(obj: Any, target_keys: Tuple[str, ...]) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in target_keys:
                return True
            if _contains_key_recursive(v, target_keys):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if _contains_key_recursive(item, target_keys):
                return True
    return False


def parse_task_map_spec(spec: str) -> Dict[str, str]:
    """Parse external 'run_a=task_1,run_b=task_1' mapping without hardcoding run IDs."""
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("Task map specification must be a non-empty string of run_id=task_id pairs")
    mapping: Dict[str, str] = {}
    for raw_pair in spec.split(","):
        pair = raw_pair.strip()
        if not pair:
            continue
        if "=" not in pair:
            raise ValueError(f"Malformed task mapping entry {pair!r}; expected run_id=task_id")
        raw_rid, raw_tid = pair.split("=", 1)
        rid = raw_rid.strip()
        tid = raw_tid.strip()
        rid_issues = validate_opaque_id(rid, "$.task_map.run_id")
        if rid_issues:
            raise ValueError(f"Invalid run_id in task map: {rid_issues[0].message}")
        tid_issues = validate_opaque_id(tid, "$.task_map.task_id")
        if tid_issues:
            raise ValueError(f"Invalid task_id in task map: {tid_issues[0].message}")
        if rid in mapping and mapping[rid] != tid:
            raise ValueError(
                f"Conflicting task_id entries for run_id={rid!r}: {mapping[rid]!r} vs {tid!r}"
            )
        mapping[rid] = tid
    if not mapping:
        raise ValueError("Task map specification yielded zero entries")
    return mapping


def load_task_map_file(path: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load external local JSON task mapping file (flat {run_id: task_id} or {run_to_task, task_names})."""
    with open(path, "r", encoding="utf-8") as fh:
        data = loads_strict_json(fh.read())
    if not isinstance(data, dict):
        raise ValueError("Task map file root must be a JSON object")

    raw_names: Dict[str, Any] = {}
    if "run_to_task" in data or "task_map" in data:
        raw_map = data.get("run_to_task") if "run_to_task" in data else data.get("task_map")
        if not isinstance(raw_map, dict):
            raise ValueError("run_to_task/task_map in task map file must be an object")
        if "task_names" in data and data["task_names"] is not None:
            if not isinstance(data["task_names"], dict):
                raise ValueError("task_names in task map file must be an object")
            raw_names = data["task_names"]
    else:
        raw_map = data

    mapping: Dict[str, str] = {}
    for raw_rid, raw_tid in raw_map.items():
        if not isinstance(raw_rid, str) or not isinstance(raw_tid, str):
            raise ValueError(f"Task map entries must be string->string, got {raw_rid!r}: {raw_tid!r}")
        rid = raw_rid.strip()
        tid = raw_tid.strip()
        rid_issues = validate_opaque_id(rid, "$.task_map.run_id")
        if rid_issues:
            raise ValueError(f"Invalid run_id in task map file: {rid_issues[0].message}")
        tid_issues = validate_opaque_id(tid, "$.task_map.task_id")
        if tid_issues:
            raise ValueError(f"Invalid task_id in task map file: {tid_issues[0].message}")
        mapping[rid] = tid

    task_names: Dict[str, str] = {}
    for raw_tid, raw_name in raw_names.items():
        if not isinstance(raw_tid, str) or not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"Invalid task_names entry: {raw_tid!r}: {raw_name!r}")
        task_names[raw_tid.strip()] = raw_name.strip()

    return mapping, task_names


def adapt_replay_bundle(
    raw_bundle: Dict[str, Any],
    *,
    task_map: Optional[Dict[str, str]] = None,
    task_names: Optional[Dict[str, str]] = None,
) -> AdaptedReplayBundle:
    """Normalize an external replay bundle into canonical v0 shapes without altering raw data."""
    adapted = copy.deepcopy(raw_bundle)
    findings: List[AdaptationFinding] = []

    runs_list = adapted.get("runs_list")
    run_ids_raw: List[str] = []
    run_ids_adapted: List[str] = []

    if isinstance(runs_list, dict) and isinstance(runs_list.get("items"), list):
        raw_items = runs_list["items"]
        run_ids_raw = [str(it.get("run_id", "")) for it in raw_items if isinstance(it, dict)]
        sorted_items = sorted(raw_items, key=_default_sort_key, reverse=True)
        run_ids_adapted = [str(it.get("run_id", "")) for it in sorted_items if isinstance(it, dict)]
        if run_ids_raw != run_ids_adapted:
            runs_list["items"] = sorted_items
            findings.append(
                AdaptationFinding(
                    code="RUNS_LIST_REORDERED",
                    path="$.runs_list.items",
                    message=(
                        f"Reordered runs_list.items to canonical (updated_at DESC, run_id DESC): "
                        f"{run_ids_raw} -> {run_ids_adapted}"
                    ),
                )
            )
    else:
        run_ids_adapted = list(run_ids_raw)

    run_details = adapted.get("run_details")
    if isinstance(run_details, dict):
        for rid, detail in run_details.items():
            if not isinstance(detail, dict):
                continue
            final_res = detail.get("final_result")
            if isinstance(final_res, dict):
                # Director ruling #1: reject conflicting raw_verdict vs legacy verdict on ingestion.
                canonicalize_final_result_verdict(final_res)
            summary = detail.get("summary")
            selected = detail.get("selected")
            if isinstance(summary, dict) and isinstance(selected, dict):
                sel_att = selected.get("attempt_id") or detail.get("selected_attempt_id")
                if sel_att == summary.get("attempt_id") or "run_id" not in selected:
                    missing_fields = [
                        field for field in REQUIRED_SUMMARY_FIELDS if field not in selected
                    ]
                    if missing_fields:
                        for field in missing_fields:
                            if field in summary:
                                selected[field] = copy.deepcopy(summary[field])
                        findings.append(
                            AdaptationFinding(
                                code="SELECTED_HYDRATED_FROM_SUMMARY",
                                path=f"$.run_details.{rid}.selected",
                                message=(
                                    f"Hydrated {len(missing_fields)} missing summary fields into "
                                    f"selected from summary ({', '.join(missing_fields[:5])}"
                                    f"{'...' if len(missing_fields) > 5 else ''})"
                                ),
                            )
                        )

    if task_map:
        matched_run_ids: Set[str] = set()
        assigned_task_ids: Set[str] = set()
        if isinstance(runs_list, dict) and isinstance(runs_list.get("items"), list):
            for item in runs_list["items"]:
                if not isinstance(item, dict):
                    continue
                rid = item.get("run_id")
                if isinstance(rid, str) and rid in task_map:
                    tid = task_map[rid]
                    existing_tid = item.get("task_id")
                    if existing_tid is not None and existing_tid != tid:
                        raise ValueError(
                            f"External task_map conflicts with existing task_id for {rid!r}: "
                            f"{existing_tid!r} vs {tid!r}"
                        )
                    item["task_id"] = tid
                    if task_names and tid in task_names and item.get("task_name") is None:
                        item["task_name"] = task_names[tid]
                    matched_run_ids.add(rid)
                    assigned_task_ids.add(tid)

        if isinstance(run_details, dict):
            for rid, detail in run_details.items():
                if not isinstance(detail, dict) or rid not in task_map:
                    continue
                tid = task_map[rid]
                for target_name in ("summary", "selected"):
                    target_obj = detail.get(target_name)
                    if isinstance(target_obj, dict):
                        existing_tid = target_obj.get("task_id")
                        if existing_tid is not None and existing_tid != tid:
                            raise ValueError(
                                f"External task_map conflicts with existing {target_name}.task_id "
                                f"for {rid!r}: {existing_tid!r} vs {tid!r}"
                            )
                        target_obj["task_id"] = tid
                        if task_names and tid in task_names and target_obj.get("task_name") is None:
                            target_obj["task_name"] = task_names[tid]
                matched_run_ids.add(rid)
                assigned_task_ids.add(tid)

        findings.append(
            AdaptationFinding(
                code="EXTERNAL_TASK_MAP_APPLIED",
                path="$",
                message=(
                    f"Applied external in-memory task mapping to {len(matched_run_ids)} runs "
                    f"across {len(assigned_task_ids)} tasks"
                ),
            )
        )
        unmatched = sorted(set(task_map.keys()) - matched_run_ids)
        if unmatched:
            findings.append(
                AdaptationFinding(
                    code="TASK_MAP_UNMATCHED_RUN_IDS",
                    path="$",
                    message=f"Task mapping entries did not match bundle run_ids: {unmatched}",
                )
            )

    if _contains_key_recursive(raw_bundle, ("source_ref", "upstream_meta")):
        findings.append(
            AdaptationFinding(
                code="UPSTREAM_METADATA_OBSERVED",
                path="$",
                message=(
                    "External upstream_meta/source_ref fields present in local memory only; "
                    "kept out of repository commits"
                ),
            )
        )

    attempt_events = adapted.get("attempt_events")
    per_attempt_counts: Dict[str, int] = {}
    total_events = 0
    if isinstance(attempt_events, dict):
        for key, ev_payload in attempt_events.items():
            if isinstance(ev_payload, dict) and isinstance(ev_payload.get("events"), list):
                cnt = len(ev_payload["events"])
            else:
                cnt = 0
            per_attempt_counts[str(key)] = cnt
            total_events += cnt

    return AdaptedReplayBundle(
        raw_bundle=raw_bundle,
        adapted_bundle=adapted,
        adaptation_findings=findings,
        run_ids_raw=run_ids_raw,
        run_ids_adapted=run_ids_adapted,
        total_event_count=total_events,
        per_attempt_event_counts=per_attempt_counts,
        data_kind=adapted.get("data_kind"),
        acceptance_eligible=adapted.get("acceptance_eligible"),
    )


def _validate_bundle_surfaces(bundle: Dict[str, Any]) -> List[ValidationIssue]:
    issues: List[ValidationIssue] = []
    runs_list = bundle.get("runs_list")
    issues.extend(validate_runs_list_response(runs_list, expected_default_sort=True))

    run_details = bundle.get("run_details")
    modality_by_run: Dict[str, Optional[str]] = {}
    type_by_run: Dict[str, Optional[str]] = {}

    if isinstance(run_details, dict):
        for rid, detail in run_details.items():
            detail_issues = validate_run_detail_response(detail, requested_run_id=rid)
            for issue in detail_issues:
                issues.append(
                    ValidationIssue(
                        code=issue.code,
                        path=f"$.run_details.{rid}.{issue.path.lstrip('$.')}",
                        message=issue.message,
                    )
                )
            if isinstance(detail, dict) and isinstance(detail.get("summary"), dict):
                modality_by_run[rid] = detail["summary"].get("modality")
                type_by_run[rid] = detail["summary"].get("type")

    attempt_events = bundle.get("attempt_events")
    if isinstance(attempt_events, dict):
        for key, ev_resp in attempt_events.items():
            parts = str(key).split("/", 1)
            exp_run = parts[0] if len(parts) == 2 else None
            exp_att = parts[1] if len(parts) == 2 else None
            ev_issues = validate_events_response(
                ev_resp,
                expected_run_id=exp_run,
                expected_attempt_id=exp_att,
                after_seq=0,
                modality=modality_by_run.get(exp_run or ""),
                run_type=type_by_run.get(exp_run or ""),
            )
            for issue in ev_issues:
                issues.append(
                    ValidationIssue(
                        code=issue.code,
                        path=f"$.attempt_events[{key}].{issue.path.lstrip('$.')}",
                        message=issue.message,
                    )
                )

    issues.extend(validate_anti_leakage(bundle, path="$"))
    return issues


def _check_contiguous_events(bundle: Dict[str, Any]) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    attempt_events = bundle.get("attempt_events")
    run_details = bundle.get("run_details")
    if not isinstance(attempt_events, dict) or not attempt_events:
        return False, ["attempt_events missing or empty"]

    for key, ev_resp in attempt_events.items():
        if not isinstance(ev_resp, dict) or not isinstance(ev_resp.get("events"), list):
            errors.append(f"{key}: invalid events payload")
            continue
        events = ev_resp["events"]
        seqs = [ev.get("seq") for ev in events if isinstance(ev, dict)]
        expected = list(range(1, len(events) + 1))
        if seqs != expected:
            errors.append(f"{key}: non-contiguous seqs {seqs} != expected {expected}")
        if ev_resp.get("last_seq") != len(events):
            errors.append(
                f"{key}: last_seq={ev_resp.get('last_seq')} != event count {len(events)}"
            )
        parts = str(key).split("/", 1)
        if len(parts) == 2 and isinstance(run_details, dict):
            detail = run_details.get(parts[0])
            if isinstance(detail, dict) and isinstance(detail.get("selected"), dict):
                if detail["selected"].get("attempt_id") == parts[1]:
                    sel_last = detail["selected"].get("last_seq")
                    if sel_last != len(events):
                        errors.append(
                            f"{key}: selected.last_seq={sel_last} != event count {len(events)}"
                        )
    return (len(errors) == 0, errors)


def _check_failure_reason_non_conflation(bundle: Dict[str, Any]) -> Dict[str, Any]:
    checked_runs: List[Dict[str, Any]] = []
    errors: List[str] = []
    items = (bundle.get("runs_list") or {}).get("items", [])
    for item in items:
        if not isinstance(item, dict):
            continue
        if (
            item.get("status") == "succeeded"
            and item.get("optimization_result") == "failed"
            and isinstance(item.get("failure_reason"), str)
            and item["failure_reason"].strip()
        ):
            inv_issues = validate_three_state_invariants(item, path=f"$.items[{item.get('run_id')}]")
            if inv_issues:
                errors.append(
                    f"{item.get('run_id')}: unexpected 3-state errors {[i.code for i in inv_issues]}"
                )
            checked_runs.append(
                {
                    "run_id": item.get("run_id"),
                    "status": item.get("status"),
                    "optimization_result": item.get("optimization_result"),
                    "failure_reason": item.get("failure_reason"),
                }
            )
    return {
        "passed": len(checked_runs) >= 1 and not errors,
        "checked_runs": checked_runs,
        "errors": errors,
    }


def _check_offline_batch_unmeasured_latency(bundle: Dict[str, Any]) -> Dict[str, Any]:
    checked_runs: List[Dict[str, Any]] = []
    errors: List[str] = []
    items = (bundle.get("runs_list") or {}).get("items", [])
    run_details = bundle.get("run_details") or {}
    attempt_events = bundle.get("attempt_events") or {}

    for item in items:
        if not isinstance(item, dict):
            continue
        rid = item.get("run_id")
        att = item.get("attempt_id")
        if item.get("modality") != "text":
            continue
        meta = item.get("upstream_meta") or {}
        detail = run_details.get(rid) or {}
        selected = detail.get("selected") or {}
        holdout = selected.get("holdout") or {}
        identity = selected.get("identity") or {}

        scope = meta.get("timing_scope")
        ev_payload = attempt_events.get(f"{rid}/{att}") or {}
        events = ev_payload.get("events") or []
        metric_events = [e for e in events if isinstance(e, dict) and e.get("kind") == "metric"]
        is_offline_batch = scope == "offline_batch" or any(
            e.get("timing_scope") == "offline_batch" for e in metric_events
        )
        if not is_offline_batch:
            continue

        engine = meta.get("engine") or identity.get("engine")
        if not engine or str(engine).lower().startswith("vllm"):
            errors.append(f"{rid}: expected declared non-vLLM manifest engine, got {engine!r}")

        ttft_events = [
            e for e in metric_events if str(e.get("metric", "")).startswith("ttft")
        ]
        for te in ttft_events:
            if te.get("value") is not None:
                errors.append(
                    f"{rid} seq={te.get('seq')}: fabricated/non-null TTFT {te.get('value')!r} "
                    "in offline_batch run"
                )
            elif not (isinstance(te.get("missing_reason"), str) and te["missing_reason"].strip()):
                errors.append(
                    f"{rid} seq={te.get('seq')}: null TTFT without missing_reason"
                )

        checked_runs.append(
            {
                "run_id": rid,
                "engine": engine,
                "holdout_timed": meta.get("holdout_timed", holdout.get("timed")),
                "ttft_event_count": len(ttft_events),
                "ttft_values": [te.get("value") for te in ttft_events],
            }
        )

    return {
        "passed": len(checked_runs) >= 1 and not errors,
        "checked_runs": checked_runs,
        "errors": errors,
    }


def _check_vision_dual_timing_boundaries(bundle: Dict[str, Any]) -> Dict[str, Any]:
    checked_runs: List[Dict[str, Any]] = []
    errors: List[str] = []
    items = (bundle.get("runs_list") or {}).get("items", [])
    run_details = bundle.get("run_details") or {}
    attempt_events = bundle.get("attempt_events") or {}

    for item in items:
        if not isinstance(item, dict) or item.get("modality") != "vision":
            continue
        rid = item.get("run_id")
        att = item.get("attempt_id")
        ev_payload = attempt_events.get(f"{rid}/{att}") or {}
        events = ev_payload.get("events") or []
        metric_events = [e for e in events if isinstance(e, dict) and e.get("kind") == "metric"]
        scopes = sorted(
            {str(e.get("timing_scope")) for e in metric_events if e.get("timing_scope")}
        )
        detail = run_details.get(rid) or {}
        holdout = (detail.get("selected") or {}).get("holdout") or {}
        holdout_scope = (item.get("upstream_meta") or {}).get("holdout_timing_scope") or holdout.get(
            "timing_scope"
        )
        if len(scopes) >= 2:
            if "gpu_forward" not in scopes or "end_to_end" not in scopes:
                errors.append(f"{rid}: expected both gpu_forward and end_to_end scopes, got {scopes}")
            if holdout_scope and holdout_scope != "end_to_end":
                errors.append(f"{rid}: holdout scope expected end_to_end, got {holdout_scope!r}")
            # Confirm cross-scope comparison is explicitly rejected by contract validators
            fwd_lat = next(
                (
                    e
                    for e in metric_events
                    if e.get("timing_scope") == "gpu_forward" and e.get("metric") == "batch_latency_ms"
                ),
                None,
            )
            e2e_lat = next(
                (
                    e
                    for e in metric_events
                    if e.get("timing_scope") == "end_to_end" and e.get("metric") == "batch_latency_ms"
                ),
                None,
            )
            if fwd_lat and e2e_lat:
                cmp_issues = validate_metric_comparison(fwd_lat, e2e_lat)
                if "CROSS_SCOPE_COMPARISON" not in {i.code for i in cmp_issues}:
                    errors.append(f"{rid}: cross-scope comparison between gpu_forward and end_to_end was not blocked")
            checked_runs.append(
                {
                    "run_id": rid,
                    "event_scopes": scopes,
                    "holdout_timing_scope": holdout_scope,
                }
            )

    return {
        "passed": len(checked_runs) >= 1 and not errors,
        "checked_runs": checked_runs,
        "errors": errors,
    }


def reconcile_replay_bundle(
    raw_bundle: Dict[str, Any],
    *,
    task_map: Optional[Dict[str, str]] = None,
    task_names: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run raw vs adapted replay validation and return cleanly separated findings."""
    raw_issues = _validate_bundle_surfaces(raw_bundle)
    adapted = adapt_replay_bundle(raw_bundle, task_map=task_map, task_names=task_names)
    adapted_issues = _validate_bundle_surfaces(adapted.adapted_bundle)
    contiguous_ok, contiguous_errors = _check_contiguous_events(adapted.adapted_bundle)
    formal_gate_issues = validate_formal_acceptance_eligibility(adapted.adapted_bundle)
    failure_reason_check = _check_failure_reason_non_conflation(adapted.adapted_bundle)
    offline_latency_check = _check_offline_batch_unmeasured_latency(adapted.adapted_bundle)
    vision_dual_scope_check = _check_vision_dual_timing_boundaries(adapted.adapted_bundle)

    formal_gate_blocked = any(
        issue.code
        in {
            "NON_LIVE_DATA_BLOCKED_FROM_FORMAL_ACCEPTANCE",
            "ACCEPTANCE_ELIGIBLE_FALSE_BLOCKED",
            "THREE_STATE_TRIAL_SUBSTITUTED_FOR_FORMAL_PASS",
            "UNLABELED_DATA_BLOCKED",
        }
        for issue in formal_gate_issues
    )

    adapted_passed = (
        not adapted_issues
        and contiguous_ok
        and formal_gate_blocked
        and failure_reason_check["passed"]
        and offline_latency_check["passed"]
        and vision_dual_scope_check["passed"]
    )

    return {
        "adapted": adapted,
        "input_adaptation": {
            "adaptation_required": any(
                f.code != "UPSTREAM_METADATA_OBSERVED" for f in adapted.adaptation_findings
            ),
            "task_map_applied": bool(task_map),
            "task_map_run_count": len(task_map or {}),
            "findings": [
                {"code": f.code, "path": f.path, "message": f.message}
                for f in adapted.adaptation_findings
            ],
            "run_count": len(adapted.run_ids_adapted),
            "run_ids_raw": adapted.run_ids_raw,
            "run_ids_adapted": adapted.run_ids_adapted,
            "total_event_count": adapted.total_event_count,
            "per_attempt_event_counts": adapted.per_attempt_event_counts,
            "data_kind": adapted.data_kind,
            "acceptance_eligible": adapted.acceptance_eligible,
        },
        "raw_formal_validation": {
            "passed": len(raw_issues) == 0,
            "issue_count": len(raw_issues),
            "issue_codes": sorted({i.code for i in raw_issues}),
            "issues": [
                {"code": i.code, "path": i.path, "message": i.message} for i in raw_issues
            ],
        },
        "adapted_formal_validation": {
            "passed": adapted_passed,
            "contract_issue_count": len(adapted_issues),
            "contract_issues": [
                {"code": i.code, "path": i.path, "message": i.message} for i in adapted_issues
            ],
            "contiguous_events_ok": contiguous_ok,
            "contiguous_errors": contiguous_errors,
            "formal_acceptance_blocked": formal_gate_blocked,
            "formal_gate_codes": sorted({i.code for i in formal_gate_issues}),
            "failure_reason_non_conflation": failure_reason_check,
            "offline_batch_unmeasured_latency": offline_latency_check,
            "vision_dual_timing_boundaries": vision_dual_scope_check,
        },
    }
