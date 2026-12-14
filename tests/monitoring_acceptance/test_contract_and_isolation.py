"""Contract, 3-state, unit/scope, conservation, isolation, and replay-adapter tests."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import unittest
from typing import Any, Dict, List

if __package__:
    from .replay import AttemptReplayState, SequencePayloadConflictError, parse_jsonl_with_recovery
    from .replay_adapter import adapt_replay_bundle, reconcile_replay_bundle
    from .validators import (
        check_finite_numbers,
        issue_codes,
        loads_strict_json,
        validate_anti_leakage,
        validate_cursor_expired_410_response,
        validate_envelope,
        validate_event,
        validate_formal_acceptance_eligibility,
        validate_metric_comparison,
        validate_request_conservation,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_summary,
        validate_task_grouped_list_response,
        validate_task_grouped_pages,
        validate_task_rounds_response,
    )
else:
    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from replay import AttemptReplayState, SequencePayloadConflictError, parse_jsonl_with_recovery
    from replay_adapter import adapt_replay_bundle, reconcile_replay_bundle
    from validators import (
        check_finite_numbers,
        issue_codes,
        loads_strict_json,
        validate_anti_leakage,
        validate_cursor_expired_410_response,
        validate_envelope,
        validate_event,
        validate_formal_acceptance_eligibility,
        validate_metric_comparison,
        validate_request_conservation,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_summary,
        validate_task_grouped_list_response,
        validate_task_grouped_pages,
        validate_task_rounds_response,
    )


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class ContractAndIsolationTests(unittest.TestCase):
    """Verify positive contract compliance and complete negative defect detection."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.positive_catalog = loads_strict_json(
            (FIXTURES_DIR / "positive_runs.json").read_text(encoding="utf-8")
        )
        cls.negative_catalog = loads_strict_json(
            (FIXTURES_DIR / "negative_cases.json").read_text(encoding="utf-8")
        )

    def test_all_positive_runs_and_events_conform_to_v0(self) -> None:
        runs = self.positive_catalog["runs"]
        self.assertGreaterEqual(len(runs), 9)

        for run in runs:
            rid = run["run_id"]
            self.assertIn(run["data_kind"], {"simulated", "replay"})
            for att in run["attempts"]:
                aid = att["attempt_id"]
                summary = att["summary"]
                issues = validate_summary(summary, allowed_site_refs={"site-sim@r1"})
                self.assertEqual(issues, [], f"{rid}/{aid} summary issues: {issues}")

                # Every fixture run must be blocked from formal acceptance.
                gate_issues = validate_formal_acceptance_eligibility(
                    {"schema_version": "v0", "data_kind": run["data_kind"], "summary": summary}
                )
                self.assertIn(
                    "NON_LIVE_DATA_BLOCKED_FROM_FORMAL_ACCEPTANCE",
                    issue_codes(gate_issues),
                )

                ev_text = (FIXTURES_DIR / att["events_file"]).read_text(encoding="utf-8")
                parsed = parse_jsonl_with_recovery(ev_text)
                self.assertEqual(parsed.warnings, [], f"{rid}/{aid} unexpected JSONL warnings")
                for ev in parsed.events:
                    ev_issues = validate_event(
                        ev,
                        modality=summary["modality"],
                        run_type=summary["type"],
                        expected_run_id=rid,
                        expected_attempt_id=aid,
                    )
                    self.assertEqual(ev_issues, [], f"{rid}/{aid} event issues: {ev_issues}")

    def test_prestart_requires_no_observation_and_keeps_summary_keys(self) -> None:
        row = dict(self.positive_catalog["runs"][0]["attempts"][0]["summary"])
        row.update(status="queued", freshness="no_telemetry", optimization_result="unevaluated",
                   last_sample_at=None, last_heartbeat_at=None, started_at=None, phase=None,
                   finished_at=None, progress=dict(current=0, total=None, unit="step"))
        self.assertEqual(validate_summary(row), [])
        cancelled = dict(row, status="cancelled", freshness="ended", finished_at=row["updated_at"])
        self.assertEqual(validate_summary(cancelled), [])
        for edits in (dict(status="running"), dict(status="failed"), dict(status="succeeded"),
                      dict(last_sample_at=row["updated_at"]), dict(last_heartbeat_at=row["updated_at"]),
                      dict(progress=dict(current=1, total=None, unit="step"))):
            with self.subTest(edits=edits):
                codes = issue_codes(validate_summary(dict(cancelled, **edits)))
                self.assertIn("INVALID_STRING_FIELD", codes)
                self.assertIn("INVALID_UTC_TIMESTAMP", codes)
        for key in ("phase", "started_at", "updated_at", "progress"):
            with self.subTest(missing=key):
                row_copy = row.copy()
                del row_copy[key]
                self.assertIn("MISSING_REQUIRED_FIELD", issue_codes(validate_summary(row_copy)))

    def test_unreported_progress_requires_both_reasons_and_no_percentage(self) -> None:
        row = dict(self.positive_catalog["runs"][0]["attempts"][0]["summary"])
        missing = dict(current=None, total=None, unit=None,
                       current_missing_reason="未报告", total_missing_reason="未报告")
        self.assertEqual(validate_summary(dict(row, progress=missing)), [])
        for field in ("current", "total", "unit", "current_missing_reason", "total_missing_reason"):
            with self.subTest(missing=field):
                incomplete = missing.copy()
                del incomplete[field]
                self.assertTrue(validate_summary(dict(row, progress=incomplete)))
        for changes in (dict(current_missing_reason=" "), dict(total_missing_reason=0),
                        dict(current=0), dict(total=4), dict(ratio=0)):
            with self.subTest(changes=changes):
                self.assertTrue(validate_summary(dict(row, progress=dict(missing, **changes))))

    def test_zero_work_is_not_a_percentage_or_a_missing_counter(self) -> None:
        row = dict(self.positive_catalog["runs"][0]["attempts"][0]["summary"])
        zero = dict(current=0, total=0, unit="requests")
        self.assertEqual(validate_summary(dict(row, progress=zero)), [])
        for changes in (dict(current=1), dict(total=-1), dict(current=None), dict(current=False),
                        dict(total=True), dict(current_missing_reason="未报告"), dict(unit=None),
                        dict(percentage="0%"), dict(percent=0), dict(ratio=1), dict(progress_pct=0)):
            with self.subTest(changes=changes):
                self.assertTrue(validate_summary(dict(row, progress=dict(zero, **changes))))

    def test_inference_metric_still_requires_measured_phase(self) -> None:
        event = dict(run_id="viz", attempt_id="A1", seq=1, timestamp_utc="2026-12-12T08:04:30Z",
                     source="vision", kind="metric", metric="images_s", value=400, unit="images/s",
                     timing_scope="gpu_forward", sample_count=32)
        for phase in (None, "", "  "):
            with self.subTest(phase=phase):
                issues = validate_event(dict(event, phase=phase), modality="vision", run_type="inference")
                self.assertIn("MISSING_METRIC_PHASE", issue_codes(issues))
        event["phase"] = "forward"
        self.assertEqual(validate_event(event, modality="vision", run_type="inference"), [])

    def test_text_offline_batch_preserves_null_ttft_and_manifest_engine(self) -> None:
        batch_run = next(r for r in self.positive_catalog["runs"] if r["run_id"] == "R_TEXT_BATCH_SIM")
        summary = batch_run["attempts"][0]["summary"]
        self.assertEqual(summary["engine_from_manifest"], "transformers_from_manifest")
        self.assertNotIn("vllm", summary["engine_from_manifest"].lower())

        events = parse_jsonl_with_recovery(
            (FIXTURES_DIR / batch_run["attempts"][0]["events_file"]).read_text(encoding="utf-8")
        ).events
        ttft_ev = next(e for e in events if e.get("metric") == "ttft_ms")
        self.assertIsNone(ttft_ev["value"])
        self.assertEqual(ttft_ev["timing_scope"], "offline_batch")
        self.assertTrue(ttft_ev["missing_reason"])

    def test_online_serving_preserves_measured_zero_timeout_and_conservation(self) -> None:
        srv_run = next(r for r in self.positive_catalog["runs"] if r["run_id"] == "R_TEXT_SERVING_SIM")
        events = parse_jsonl_with_recovery(
            (FIXTURES_DIR / srv_run["attempts"][0]["events_file"]).read_text(encoding="utf-8")
        ).events
        counts: Dict[str, Any] = {}
        for ev in events:
            if ev.get("kind") == "metric" and ev.get("metric") in {
                "offered_requests",
                "successful_requests",
                "failed_requests",
                "timed_out_requests",
            }:
                counts[ev["metric"]] = ev["value"]
                if "zero_token_requests" in ev:
                    counts["zero_token_requests"] = ev["zero_token_requests"]

        self.assertEqual(counts["timed_out_requests"], 0)
        self.assertEqual(validate_request_conservation(counts), [])

    def test_vision_dual_scopes_stay_isolated_and_non_conflated(self) -> None:
        fwd_run = next(r for r in self.positive_catalog["runs"] if r["run_id"] == "R_VISION_FWD_SIM")
        e2e_run = next(r for r in self.positive_catalog["runs"] if r["run_id"] == "R_VISION_E2E_SIM")

        # R_VISION_FWD_SIM: execution succeeded + optimization failed + non-null failure_reason
        fwd_summary = fwd_run["attempts"][0]["summary"]
        self.assertEqual(fwd_summary["status"], "succeeded")
        self.assertEqual(fwd_summary["optimization_result"], "failed")
        self.assertTrue(fwd_summary["failure_reason"])
        self.assertEqual(validate_summary(fwd_summary), [])

        fwd_events = parse_jsonl_with_recovery(
            (FIXTURES_DIR / fwd_run["attempts"][0]["events_file"]).read_text(encoding="utf-8")
        ).events
        e2e_events = parse_jsonl_with_recovery(
            (FIXTURES_DIR / e2e_run["attempts"][0]["events_file"]).read_text(encoding="utf-8")
        ).events
        fwd_lat = next(e for e in fwd_events if e.get("metric") == "batch_latency_ms")
        e2e_lat = next(
            e
            for e in e2e_events
            if e.get("metric") == "batch_latency_ms" and e.get("timing_scope") == "end_to_end"
        )
        cmp_issues = validate_metric_comparison(fwd_lat, e2e_lat)
        self.assertIn("CROSS_SCOPE_COMPARISON", issue_codes(cmp_issues))

    def test_opaque_ids_and_gpu_ids_support_both_short_uuids_and_indices(self) -> None:
        judge_run = next(r for r in self.positive_catalog["runs"] if r["run_id"] == "R_JUDGE_PASS_SIM")
        summary = judge_run["attempts"][0]["summary"]
        self.assertEqual(summary["attempt_id"], "550e8400-e29b-41d4-a716-446655440000")
        self.assertEqual(summary["gpu_ids"], ["GPU-00000000-0000-0000-0000-000000000000"])
        self.assertEqual(summary["status"], "succeeded")
        self.assertEqual(summary["freshness"], "disconnected")
        self.assertEqual(summary["optimization_result"], "passed")
        self.assertEqual(validate_summary(summary), [])

    def test_all_negative_fixtures_are_caught_with_expected_codes(self) -> None:
        cases = self.negative_catalog["cases"]
        self.assertGreaterEqual(len(cases), 40)

        for case in cases:
            cid = case["case_id"]
            validator_kind = case["validator"]
            expected_code = case["expected_code"]

            with self.subTest(case_id=cid):
                if validator_kind == "envelope":
                    issues = validate_envelope(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "summary":
                    issues = validate_summary(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "detail":
                    issues = validate_run_detail_response(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "event":
                    ctx = case.get("context") or {}
                    issues = validate_event(
                        case["payload"],
                        modality=ctx.get("modality"),
                        run_type=ctx.get("run_type"),
                        expected_run_id=ctx.get("expected_run_id"),
                        expected_attempt_id=ctx.get("expected_attempt_id"),
                    )
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "compare":
                    issues = validate_metric_comparison(case["metric_a"], case["metric_b"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "conservation":
                    issues = validate_request_conservation(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "formal_gate":
                    issues = validate_formal_acceptance_eligibility(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "anti_leakage":
                    ctx = case.get("context") or {}
                    allowed = set(ctx["allowed_site_refs"]) if "allowed_site_refs" in ctx else None
                    issues = validate_anti_leakage(case["payload"], allowed_site_refs=allowed)
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "raw_json":
                    with self.assertRaises(ValueError):
                        loads_strict_json(case["raw_json"])
                elif validator_kind == "replay_conflict":
                    buf = AttemptReplayState(run_id="NEG_REPLAY_1", attempt_id="A1")
                    buf.ingest_event(case["events"][0])
                    with self.assertRaises(SequencePayloadConflictError):
                        buf.ingest_event(case["events"][1])
                elif validator_kind == "runs_list":
                    issues = validate_runs_list_response(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "task_grouped_list":
                    issues = validate_task_grouped_list_response(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "task_grouped_pages":
                    ctx = case.get("context") or {}
                    issues = validate_task_grouped_pages(
                        case["pages"],
                        all_ungrouped_runs=case.get("all_ungrouped_runs"),
                        all_run_attempts=ctx.get("all_run_attempts"),
                    )
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "task_rounds":
                    ctx = case.get("context") or {}
                    issues = validate_task_rounds_response(
                        case["payload"],
                        expected_task_id=ctx["expected_task_id"],
                    )
                    self.assertIn(expected_code, issue_codes(issues))
                elif validator_kind == "cursor_expired_410":
                    issues = validate_cursor_expired_410_response(case["payload"])
                    self.assertIn(expected_code, issue_codes(issues))
                else:
                    self.fail(f"Unhandled validator type {validator_kind!r}")

    def test_in_memory_non_finite_floats_rejected(self) -> None:
        for bad in (float("nan"), float("inf"), float("-inf")):
            issues = check_finite_numbers({"schema_version": "v0", "data_kind": "simulated", "v": bad})
            self.assertIn("NON_FINITE_NUMBER", issue_codes(issues))

    def test_synthetic_replay_adapter_separates_adaptation_from_formal_validation(self) -> None:
        """Exercise input adaptation vs formal response validation with purely synthetic data."""
        synthetic_bundle: Dict[str, Any] = {
            "schema_version": "v0",
            "data_kind": "replay",
            "acceptance_eligible": False,
            "runs_list": {
                "schema_version": "v0",
                "data_kind": "replay",
                "items": [
                    # Deliberately unsorted: 02:00Z precedes 03:00Z
                    {
                        "run_id": "SYN_YOLO_PASS",
                        "attempt_id": "syn-att-2",
                        "type": "inference",
                        "model": "YOLO26n",
                        "modality": "vision",
                        "mode": "trial_batch",
                        "status": "succeeded",
                        "phase": "holdout_verified",
                        "gpu_ids": ["GPU-00000000-0000-0000-0000-000000000001"],
                        "started_at": "2026-12-10T01:55:00Z",
                        "updated_at": "2026-12-10T02:00:00Z",
                        "finished_at": "2026-12-10T02:00:00Z",
                        "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                        "freshness": "ended",
                        "last_sample_at": "2026-12-10T02:00:00Z",
                        "optimization_result": "passed",
                        "failure_reason": None,
                        "upstream_meta": {
                            "engine": "ultralytics@sim",
                            "timing_scope": "gpu_forward",
                            "holdout_timing_scope": "end_to_end",
                        },
                    },
                    {
                        "run_id": "SYN_QWEN_PASS",
                        "attempt_id": "syn-att-1",
                        "type": "inference",
                        "model": "Qwen3-4B",
                        "modality": "text",
                        "mode": "trial_batch",
                        "status": "succeeded",
                        "phase": "holdout_verified",
                        "gpu_ids": ["GPU-00000000-0000-0000-0000-000000000001"],
                        "started_at": "2026-12-10T02:50:00Z",
                        "updated_at": "2026-12-10T03:00:00Z",
                        "finished_at": "2026-12-10T03:00:00Z",
                        "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                        "freshness": "ended",
                        "last_sample_at": "2026-12-10T03:00:00Z",
                        "optimization_result": "passed",
                        "failure_reason": None,
                        "upstream_meta": {
                            "engine": "transformers@sim",
                            "timing_scope": "offline_batch",
                            "holdout_timed": False,
                        },
                    },
                    {
                        "run_id": "SYN_YOLO_REJECT",
                        "attempt_id": "syn-att-3",
                        "type": "inference",
                        "model": "YOLO26n",
                        "modality": "vision",
                        "mode": "trial_batch",
                        "status": "succeeded",
                        "phase": "bcb_completed",
                        "gpu_ids": [0],
                        "started_at": "2026-12-10T01:00:00Z",
                        "updated_at": "2026-12-10T01:10:00Z",
                        "finished_at": "2026-12-10T01:10:00Z",
                        "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                        "freshness": "ended",
                        "last_sample_at": "2026-12-10T01:10:00Z",
                        "optimization_result": "failed",
                        "failure_reason": "speedup 0.93 must exceed 1.02",
                    },
                ],
                "next_cursor": null_val() if False else None,
            },
            "run_details": {},
            "attempt_events": {},
        }

        items_by_id = {it["run_id"]: it for it in synthetic_bundle["runs_list"]["items"]}
        for rid, item in items_by_id.items():
            summary_copy = {k: v for k, v in item.items() if k != "upstream_meta"}
            att_id = item["attempt_id"]
            last_seq = 2 if rid != "SYN_YOLO_PASS" else 3
            synthetic_bundle["run_details"][rid] = {
                "schema_version": "v0",
                "data_kind": "replay",
                "selected_attempt_id": att_id,
                "summary": copy.deepcopy(summary_copy),
                "attempts": [
                    {"attempt_id": att_id, "status": "succeeded", "last_seq": last_seq, "resumed_from": None}
                ],
                # Deliberately sparse selected object needing hydration from summary
                "selected": {
                    "attempt_id": att_id,
                    "last_seq": last_seq,
                    "resumed_from": None,
                },
                "final_result": {
                    "optimization_result": item["optimization_result"],
                    "raw_verdict": "PASS" if item["optimization_result"] == "passed" else "REJECT",
                },
            }

        synthetic_bundle["attempt_events"]["SYN_QWEN_PASS/syn-att-1"] = {
            "schema_version": "v0",
            "data_kind": "replay",
            "first_available_seq": 1,
            "last_seq": 2,
            "next_after_seq": 2,
            "has_more": False,
            "sealed": True,
            "events": [
                {
                    "run_id": "SYN_QWEN_PASS",
                    "attempt_id": "syn-att-1",
                    "seq": 1,
                    "timestamp_utc": "2026-12-10T02:55:00Z",
                    "source": "syn_replay",
                    "kind": "metric",
                    "metric": "batch_latency_ms",
                    "value": 510.0,
                    "unit": "ms",
                    "phase": "bcb_c",
                    "timing_scope": "offline_batch",
                },
                {
                    "run_id": "SYN_QWEN_PASS",
                    "attempt_id": "syn-att-1",
                    "seq": 2,
                    "timestamp_utc": "2026-12-10T02:55:00Z",
                    "source": "syn_replay",
                    "kind": "metric",
                    "metric": "ttft_ms",
                    "value": None,
                    "unit": "ms",
                    "phase": "bcb_c",
                    "timing_scope": "offline_batch",
                    "missing_reason": "not_collected_in_offline_batch_trial",
                },
            ],
        }
        synthetic_bundle["attempt_events"]["SYN_YOLO_PASS/syn-att-2"] = {
            "schema_version": "v0",
            "data_kind": "replay",
            "first_available_seq": 1,
            "last_seq": 3,
            "next_after_seq": 3,
            "has_more": False,
            "sealed": True,
            "events": [
                {
                    "run_id": "SYN_YOLO_PASS",
                    "attempt_id": "syn-att-2",
                    "seq": 1,
                    "timestamp_utc": "2026-12-10T01:57:00Z",
                    "source": "syn_replay",
                    "kind": "metric",
                    "metric": "batch_latency_ms",
                    "value": 2.8,
                    "unit": "ms",
                    "phase": "bcb_c",
                    "timing_scope": "gpu_forward",
                },
                {
                    "run_id": "SYN_YOLO_PASS",
                    "attempt_id": "syn-att-2",
                    "seq": 2,
                    "timestamp_utc": "2026-12-10T01:59:00Z",
                    "source": "syn_replay",
                    "kind": "metric",
                    "metric": "batch_latency_ms",
                    "value": 55.6,
                    "unit": "ms",
                    "phase": "holdout_candidate",
                    "timing_scope": "end_to_end",
                },
                {
                    "run_id": "SYN_YOLO_PASS",
                    "attempt_id": "syn-att-2",
                    "seq": 3,
                    "timestamp_utc": "2026-12-10T02:00:00Z",
                    "source": "syn_replay",
                    "kind": "status",
                    "status": "succeeded",
                    "phase": "holdout_verified",
                },
            ],
        }
        synthetic_bundle["attempt_events"]["SYN_YOLO_REJECT/syn-att-3"] = {
            "schema_version": "v0",
            "data_kind": "replay",
            "first_available_seq": 1,
            "last_seq": 2,
            "next_after_seq": 2,
            "has_more": False,
            "sealed": True,
            "events": [
                {
                    "run_id": "SYN_YOLO_REJECT",
                    "attempt_id": "syn-att-3",
                    "seq": 1,
                    "timestamp_utc": "2026-12-10T01:05:00Z",
                    "source": "syn_replay",
                    "kind": "metric",
                    "metric": "batch_latency_ms",
                    "value": 7.4,
                    "unit": "ms",
                    "phase": "bcb_c",
                    "timing_scope": "gpu_forward",
                },
                {
                    "run_id": "SYN_YOLO_REJECT",
                    "attempt_id": "syn-att-3",
                    "seq": 2,
                    "timestamp_utc": "2026-12-10T01:10:00Z",
                    "source": "syn_replay",
                    "kind": "status",
                    "status": "succeeded",
                    "phase": "bcb_rejected",
                },
            ],
        }

        report = reconcile_replay_bundle(synthetic_bundle)
        # Raw formal check MUST flag unsorted list and sparse selected
        raw_val = report["raw_formal_validation"]
        self.assertFalse(raw_val["passed"])
        self.assertIn("INVALID_DEFAULT_SORT_ORDER", raw_val["issue_codes"])
        self.assertIn("MISSING_REQUIRED_FIELD", raw_val["issue_codes"])

        # Adaptation MUST record both reorder & selected hydration
        adapt_info = report["input_adaptation"]
        self.assertTrue(adapt_info["adaptation_required"])
        self.assertEqual(
            adapt_info["run_ids_adapted"],
            ["SYN_QWEN_PASS", "SYN_YOLO_PASS", "SYN_YOLO_REJECT"],
        )
        adapt_codes = {f["code"] for f in adapt_info["findings"]}
        self.assertIn("RUNS_LIST_REORDERED", adapt_codes)
        self.assertIn("SELECTED_HYDRATED_FROM_SUMMARY", adapt_codes)

        # Adapted formal validation MUST pass with formal acceptance blocked
        adapted_val = report["adapted_formal_validation"]
        self.assertTrue(adapted_val["passed"], f"Adapted issues: {adapted_val}")
        self.assertTrue(adapted_val["formal_acceptance_blocked"])
        self.assertTrue(adapted_val["failure_reason_non_conflation"]["passed"])
        self.assertTrue(adapted_val["offline_batch_unmeasured_latency"]["passed"])
        self.assertTrue(adapted_val["vision_dual_timing_boundaries"]["passed"])


def null_val() -> None:
    return None
