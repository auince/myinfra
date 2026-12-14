"""Task-grouping, pagination, external task-map, pluggable-source parity, and v0 ruling tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .mock_server import MockDataStore, MockMonitoringServer, MockStoreRequester
    from .replay import CursorExpiredError, RunMonitorStore
    from .replay_adapter import (
        adapt_replay_bundle,
        load_task_map_file,
        parse_task_map_spec,
        reconcile_replay_bundle,
    )
    from .validators import (
        VerdictConflictError,
        canonicalize_final_result_verdict,
        issue_codes,
        loads_strict_json,
        validate_cursor_expired_410_response,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_task_grouped_list_response,
        validate_task_grouped_pages,
        validate_task_rounds_pages,
        validate_task_rounds_response,
    )
    from .verify_service import (
        CallableRequester,
        HttpJsonClient,
        MonitoringRequester,
        run_acceptance_checks,
    )
else:
    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from mock_server import MockDataStore, MockMonitoringServer, MockStoreRequester
    from replay import CursorExpiredError, RunMonitorStore
    from replay_adapter import (
        adapt_replay_bundle,
        load_task_map_file,
        parse_task_map_spec,
        reconcile_replay_bundle,
    )
    from validators import (
        VerdictConflictError,
        canonicalize_final_result_verdict,
        issue_codes,
        loads_strict_json,
        validate_cursor_expired_410_response,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_task_grouped_list_response,
        validate_task_grouped_pages,
        validate_task_rounds_pages,
        validate_task_rounds_response,
    )
    from verify_service import (
        CallableRequester,
        HttpJsonClient,
        MonitoringRequester,
        run_acceptance_checks,
    )


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

# Independent explicit ground-truth specification for fixtures/positive_runs.json.
# Never derived from MockDataStore or adapt_replay_bundle.
EXPECTED_POSITIVE_UNGROUPED_ORDER: Tuple[str, ...] = (
    "R_TRAIN_CURVE_REPLAY",
    "R_VISION_ROUND3_SIM",
    "standalone:R_PATTERN_SIM",
    "R_STANDALONE_NO_TASK",
    "R_EXPLICIT_FALLBACK_COLLIDER",
    "R_TELEM_FAULT_REPLAY",
    "R_CANCELLED_REPLAY",
    "R_RETRY_FAIL_REPLAY",
    "R_VISION_SAME_MODEL_ALT",
    "R_VISION_E2E_SIM",
    "R_VISION_FWD_SIM",
    "R_JUDGE_PASS_SIM",
    "R_TEXT_SERVING_SIM_B",
    "R_TEXT_SERVING_SIM",
    "R_TEXT_BATCH_SIM",
    "R7",
)

EXPECTED_POSITIVE_GROUPED_ROWS: Tuple[Tuple[str, str, int], ...] = (
    ("standalone:R_TRAIN_CURVE_REPLAY", "R_TRAIN_CURVE_REPLAY", 1),
    ("task-sim-vision-series", "R_VISION_ROUND3_SIM", 3),
    ("standalone:standalone:R_PATTERN_SIM", "standalone:R_PATTERN_SIM", 1),
    ("standalone:R_STANDALONE_NO_TASK~1", "R_STANDALONE_NO_TASK", 1),
    ("standalone:R_STANDALONE_NO_TASK", "R_EXPLICIT_FALLBACK_COLLIDER", 1),
    ("standalone:R_TELEM_FAULT_REPLAY", "R_TELEM_FAULT_REPLAY", 1),
    ("standalone:R_CANCELLED_REPLAY", "R_CANCELLED_REPLAY", 1),
    ("standalone:R_RETRY_FAIL_REPLAY", "R_RETRY_FAIL_REPLAY", 1),
    ("task-sim-vision-alt", "R_VISION_SAME_MODEL_ALT", 1),
    ("standalone:R_JUDGE_PASS_SIM", "R_JUDGE_PASS_SIM", 1),
    ("task-sim-qwen-beta", "R_TEXT_SERVING_SIM_B", 1),
    ("task-sim-qwen-alpha", "R_TEXT_SERVING_SIM", 2),
    ("standalone:R7", "R7", 1),
)

EXPECTED_SUCCEEDED_FILTER_GROUPED_ROWS: Tuple[Tuple[str, str, int], ...] = (
    ("standalone:R_TRAIN_CURVE_REPLAY", "R_TRAIN_CURVE_REPLAY", 1),
    ("standalone:standalone:R_PATTERN_SIM", "standalone:R_PATTERN_SIM", 1),
    ("standalone:R_STANDALONE_NO_TASK~1", "R_STANDALONE_NO_TASK", 1),
    ("standalone:R_STANDALONE_NO_TASK", "R_EXPLICIT_FALLBACK_COLLIDER", 1),
    ("task-sim-vision-alt", "R_VISION_SAME_MODEL_ALT", 1),
    ("task-sim-vision-series", "R_VISION_E2E_SIM", 3),
    ("standalone:R_JUDGE_PASS_SIM", "R_JUDGE_PASS_SIM", 1),
    ("task-sim-qwen-beta", "R_TEXT_SERVING_SIM_B", 1),
    ("task-sim-qwen-alpha", "R_TEXT_SERVING_SIM", 2),
)

EXPECTED_EXPLICIT_TASK_ROUNDS: Dict[str, Tuple[str, ...]] = {
    "task-sim-vision-series": ("R_VISION_ROUND3_SIM", "R_VISION_E2E_SIM", "R_VISION_FWD_SIM"),
    "task-sim-vision-alt": ("R_VISION_SAME_MODEL_ALT",),
    "task-sim-qwen-alpha": ("R_TEXT_SERVING_SIM", "R_TEXT_BATCH_SIM"),
    "task-sim-qwen-beta": ("R_TEXT_SERVING_SIM_B",),
    "standalone:R_STANDALONE_NO_TASK": ("R_EXPLICIT_FALLBACK_COLLIDER",),
}

# Independent explicit ground-truth specification for the synthetic 3-run replay bundle.
EXPECTED_SYNTHETIC_3RUN_SPEC: Dict[str, Any] = {
    "ungrouped_order": ("SYN_T1", "SYN_V2", "SYN_V1"),
    "grouped_rows": (
        ("syn-text", "SYN_T1", 1),
        ("syn-vision", "SYN_V2", 2),
    ),
    "rounds_by_task": {
        "syn-text": ("SYN_T1",),
        "syn-vision": ("SYN_V2", "SYN_V1"),
    },
    "total_events": 7,
    "per_attempt_events": {"SYN_T1/att-t1": 2, "SYN_V2/att-v2": 3, "SYN_V1/att-v1": 2},
    "data_kind": "replay",
    "acceptance_eligible": False,
}


def _build_synthetic_3run_replay_bundle() -> Dict[str, Any]:
    """Build a purely synthetic 3-run replay bundle (no external pilot IDs)."""
    bundle: Dict[str, Any] = {
        "schema_version": "v0",
        "data_kind": "replay",
        "acceptance_eligible": False,
        "runs_list": {
            "schema_version": "v0",
            "data_kind": "replay",
            "items": [
                # Deliberately unsorted in raw input: V2 before T1 before V1
                {
                    "run_id": "SYN_V2",
                    "attempt_id": "att-v2",
                    "type": "inference",
                    "model": "YOLO26n",
                    "modality": "vision",
                    "mode": "trial_batch",
                    "status": "succeeded",
                    "phase": "holdout_verified",
                    "gpu_ids": [0],
                    "started_at": "2026-12-11T10:41:00Z",
                    "updated_at": "2026-12-11T10:42:00Z",
                    "finished_at": "2026-12-11T10:42:00Z",
                    "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                    "freshness": "ended",
                    "last_sample_at": "2026-12-11T10:42:00Z",
                    "optimization_result": "passed",
                    "failure_reason": None,
                    "upstream_meta": {
                        "engine": "ultralytics@sim",
                        "timing_scope": "gpu_forward",
                        "holdout_timing_scope": "end_to_end",
                    },
                },
                {
                    "run_id": "SYN_T1",
                    "attempt_id": "att-t1",
                    "type": "inference",
                    "model": "Qwen3-4B",
                    "modality": "text",
                    "mode": "trial_batch",
                    "status": "succeeded",
                    "phase": "holdout_verified",
                    "gpu_ids": [0],
                    "started_at": "2026-12-11T10:39:00Z",
                    "updated_at": "2026-12-11T10:43:00Z",
                    "finished_at": "2026-12-11T10:43:00Z",
                    "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                    "freshness": "ended",
                    "last_sample_at": "2026-12-11T10:43:00Z",
                    "optimization_result": "passed",
                    "failure_reason": None,
                    "upstream_meta": {
                        "engine": "transformers@sim",
                        "timing_scope": "offline_batch",
                        "holdout_timed": False,
                    },
                },
                {
                    "run_id": "SYN_V1",
                    "attempt_id": "att-v1",
                    "type": "inference",
                    "model": "YOLO26n",
                    "modality": "vision",
                    "mode": "trial_batch",
                    "status": "succeeded",
                    "phase": "bcb_completed",
                    "gpu_ids": [0],
                    "started_at": "2026-12-11T10:37:00Z",
                    "updated_at": "2026-12-11T10:38:00Z",
                    "finished_at": "2026-12-11T10:38:00Z",
                    "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                    "freshness": "ended",
                    "last_sample_at": "2026-12-11T10:38:00Z",
                    "optimization_result": "failed",
                    "failure_reason": "speedup 0.93 must exceed 1.02",
                    "upstream_meta": {
                        "engine": "ultralytics@sim",
                        "timing_scope": "gpu_forward",
                    },
                },
            ],
            "next_cursor": None,
        },
        "run_details": {},
        "attempt_events": {},
    }

    for item in bundle["runs_list"]["items"]:
        rid = item["run_id"]
        aid = item["attempt_id"]
        summary_copy = {k: v for k, v in item.items() if k != "upstream_meta"}
        last_seq = 3 if rid == "SYN_V2" else 2
        bundle["run_details"][rid] = {
            "schema_version": "v0",
            "data_kind": "replay",
            "selected_attempt_id": aid,
            "summary": copy.deepcopy(summary_copy),
            "attempts": [
                {"attempt_id": aid, "status": "succeeded", "last_seq": last_seq, "resumed_from": None}
            ],
            "selected": {"attempt_id": aid, "last_seq": last_seq, "resumed_from": None},
            "final_result": {
                "optimization_result": item["optimization_result"],
                "raw_verdict": "PASS" if item["optimization_result"] == "passed" else "REJECT",
            },
        }

    bundle["attempt_events"]["SYN_T1/att-t1"] = {
        "schema_version": "v0",
        "data_kind": "replay",
        "first_available_seq": 1,
        "last_seq": 2,
        "next_after_seq": 2,
        "has_more": False,
        "sealed": True,
        "events": [
            {
                "run_id": "SYN_T1",
                "attempt_id": "att-t1",
                "seq": 1,
                "timestamp_utc": "2026-12-11T10:40:00Z",
                "source": "syn_replay",
                "kind": "metric",
                "metric": "batch_latency_ms",
                "value": 519.5,
                "unit": "ms",
                "phase": "bcb_c",
                "timing_scope": "offline_batch",
            },
            {
                "run_id": "SYN_T1",
                "attempt_id": "att-t1",
                "seq": 2,
                "timestamp_utc": "2026-12-11T10:40:01Z",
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
    bundle["attempt_events"]["SYN_V2/att-v2"] = {
        "schema_version": "v0",
        "data_kind": "replay",
        "first_available_seq": 1,
        "last_seq": 3,
        "next_after_seq": 3,
        "has_more": False,
        "sealed": True,
        "events": [
            {
                "run_id": "SYN_V2",
                "attempt_id": "att-v2",
                "seq": 1,
                "timestamp_utc": "2026-12-11T10:41:20Z",
                "source": "syn_replay",
                "kind": "metric",
                "metric": "batch_latency_ms",
                "value": 2.8,
                "unit": "ms",
                "phase": "bcb_c",
                "timing_scope": "gpu_forward",
            },
            {
                "run_id": "SYN_V2",
                "attempt_id": "att-v2",
                "seq": 2,
                "timestamp_utc": "2026-12-11T10:41:50Z",
                "source": "syn_replay",
                "kind": "metric",
                "metric": "batch_latency_ms",
                "value": 55.6,
                "unit": "ms",
                "phase": "holdout_candidate",
                "timing_scope": "end_to_end",
            },
            {
                "run_id": "SYN_V2",
                "attempt_id": "att-v2",
                "seq": 3,
                "timestamp_utc": "2026-12-11T10:42:00Z",
                "source": "syn_replay",
                "kind": "status",
                "status": "succeeded",
                "phase": "holdout_verified",
            },
        ],
    }
    bundle["attempt_events"]["SYN_V1/att-v1"] = {
        "schema_version": "v0",
        "data_kind": "replay",
        "first_available_seq": 1,
        "last_seq": 2,
        "next_after_seq": 2,
        "has_more": False,
        "sealed": True,
        "events": [
            {
                "run_id": "SYN_V1",
                "attempt_id": "att-v1",
                "seq": 1,
                "timestamp_utc": "2026-12-11T10:37:30Z",
                "source": "syn_replay",
                "kind": "metric",
                "metric": "batch_latency_ms",
                "value": 7.4,
                "unit": "ms",
                "phase": "bcb_c",
                "timing_scope": "gpu_forward",
            },
            {
                "run_id": "SYN_V1",
                "attempt_id": "att-v1",
                "seq": 2,
                "timestamp_utc": "2026-12-11T10:38:00Z",
                "source": "syn_replay",
                "kind": "status",
                "status": "succeeded",
                "phase": "bcb_rejected",
            },
        ],
    }
    return bundle


def _collect_all_pages(
    requester: MonitoringRequester, base_query: Dict[str, Any], limit: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    pages: List[Dict[str, Any]] = []
    items: List[Dict[str, Any]] = []
    cursor: Optional[str] = None
    for _ in range(50):
        q = dict(base_query)
        q["limit"] = limit
        if cursor:
            q["cursor"] = cursor
        code, body, _ = requester.request("GET", "/api/v1/runs", query=q)
        assert code == 200 and isinstance(body, dict), f"Unexpected {code}: {body}"
        pages.append(body)
        items.extend(body["items"])
        cursor = body.get("next_cursor")
        if cursor is None:
            break
    return pages, items


class TaskGroupingTests(unittest.TestCase):
    """Independent verification for Item 16 task grouping, pagination, source-swapping, and rulings."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.requester = MockStoreRequester(MockDataStore.from_fixtures_dir(FIXTURES_DIR))
        cls.negative_catalog = loads_strict_json(
            (FIXTURES_DIR / "negative_cases.json").read_text(encoding="utf-8")
        )

    def test_grouped_homepage_multi_round_pagination_and_refresh(self) -> None:
        pages_1, items_1 = _collect_all_pages(self.requester, {"group_by": "task"}, limit=1)
        pages_2, items_2 = _collect_all_pages(self.requester, {"group_by": "task"}, limit=2)
        self.assertGreater(len(pages_1), 3)
        self.assertGreater(len(pages_2), 3)

        actual_sig_1 = tuple((it["task_id"], it["run_id"], it["run_count"]) for it in items_1)
        actual_sig_2 = tuple((it["task_id"], it["run_id"], it["run_count"]) for it in items_2)
        self.assertEqual(actual_sig_1, EXPECTED_POSITIVE_GROUPED_ROWS)
        self.assertEqual(actual_sig_2, EXPECTED_POSITIVE_GROUPED_ROWS)

        # Refresh parity
        code_def, body_def, _ = self.requester.request("GET", "/api/v1/runs", query={"group_by": "task"})
        code_ref, body_ref, _ = self.requester.request("GET", "/api/v1/runs", query={"group_by": "task"})
        self.assertEqual(code_def, 200)
        self.assertEqual(code_ref, 200)
        self.assertEqual(body_def["items"], body_ref["items"])

        # Retries on R_VISION_ROUND3_SIM (2 attempts) + 2 single-attempt runs = 4 attempts, run_count MUST be 3
        vision_row = next(it for it in items_1 if it["task_id"] == "task-sim-vision-series")
        self.assertEqual(vision_row["run_count"], 3)
        self.assertEqual(vision_row["run_id"], "R_VISION_ROUND3_SIM")
        self.assertEqual(vision_row["attempt_id"], "A2")

    def test_same_model_different_tasks_never_merged(self) -> None:
        _, items = _collect_all_pages(self.requester, {"group_by": "task"}, limit=5)
        by_tid = {it["task_id"]: it for it in items}

        # Two distinct Qwen3-4B tasks remain separate despite 1-minute gap & matching prefix
        self.assertIn("task-sim-qwen-alpha", by_tid)
        self.assertIn("task-sim-qwen-beta", by_tid)
        self.assertEqual(by_tid["task-sim-qwen-alpha"]["run_count"], 2)
        self.assertEqual(by_tid["task-sim-qwen-beta"]["run_count"], 1)

        # Two distinct explicit YOLO26n tasks remain separate
        self.assertIn("task-sim-vision-series", by_tid)
        self.assertIn("task-sim-vision-alt", by_tid)
        self.assertEqual(by_tid["task-sim-vision-alt"]["run_count"], 1)

        # Four standalone GRPO-7B-Sim runs without task_id stay 4 independent rows
        grpo_rows = [it for it in items if it["model"] == "GRPO-7B-Sim"]
        self.assertEqual(len(grpo_rows), 4)
        self.assertEqual(
            {it["run_id"] for it in grpo_rows},
            {"R7", "R_RETRY_FAIL_REPLAY", "R_TELEM_FAULT_REPLAY", "R_TRAIN_CURVE_REPLAY"},
        )

        # Heuristic grouping by model must be rejected
        bad_code, bad_body, _ = self.requester.request(
            "GET", "/api/v1/runs", query={"group_by": "model"}
        )
        self.assertEqual(bad_code, 400)
        self.assertEqual(bad_body["error"], "invalid_group_by")

    def test_missing_task_id_collision_free_fallback_and_intact_run_id(self) -> None:
        _, items = _collect_all_pages(self.requester, {"group_by": "task"}, limit=50)
        by_run = {it["run_id"]: it for it in items}

        collider = by_run["R_EXPLICIT_FALLBACK_COLLIDER"]
        standalone = by_run["R_STANDALONE_NO_TASK"]
        pattern_run = by_run["standalone:R_PATTERN_SIM"]

        # Explicit task owns "standalone:R_STANDALONE_NO_TASK"; standalone gets collision-free "~1"
        self.assertEqual(collider["task_id"], "standalone:R_STANDALONE_NO_TASK")
        self.assertNotEqual(standalone["task_id"], collider["task_id"])
        self.assertEqual(standalone["task_id"], "standalone:R_STANDALONE_NO_TASK~1")
        self.assertEqual(standalone["run_id"], "R_STANDALONE_NO_TASK")
        self.assertEqual(standalone["run_count"], 1)

        # Original run_id resembling a fallback prefix stays intact
        self.assertEqual(pattern_run["run_id"], "standalone:R_PATTERN_SIM")
        self.assertEqual(pattern_run["task_id"], "standalone:standalone:R_PATTERN_SIM")
        self.assertEqual(pattern_run["run_count"], 1)

    def test_filter_before_group_before_paginate_preserves_total_run_count(self) -> None:
        _, succ_items = _collect_all_pages(
            self.requester, {"group_by": "task", "status": "succeeded"}, limit=1
        )
        actual_succ = tuple((it["task_id"], it["run_id"], it["run_count"]) for it in succ_items)
        self.assertEqual(actual_succ, EXPECTED_SUCCEEDED_FILTER_GROUPED_ROWS)

        # status=failed must NOT match R_VISION_FWD_SIM (status=succeeded, optimization_result=failed)
        _, fail_items = _collect_all_pages(
            self.requester, {"group_by": "task", "status": "failed"}, limit=10
        )
        self.assertEqual([it["run_id"] for it in fail_items], ["R_RETRY_FAIL_REPLAY"])

        # freshness filter before grouping
        _, disc_items = _collect_all_pages(
            self.requester, {"group_by": "task", "freshness": "disconnected"}, limit=10
        )
        self.assertEqual(
            {it["run_id"] for it in disc_items},
            {"R_TELEM_FAULT_REPLAY", "R_JUDGE_PASS_SIM"},
        )

        # text query q filter before grouping
        _, q_items = _collect_all_pages(
            self.requester, {"group_by": "task", "q": "qwen-beta"}, limit=10
        )
        self.assertEqual(
            [(it["task_id"], it["run_id"], it["run_count"]) for it in q_items],
            [("task-sim-qwen-beta", "R_TEXT_SERVING_SIM_B", 1)],
        )

    def test_expand_task_rounds_pagination_and_attempt_history_drilldown(self) -> None:
        for tid, expected_rounds in EXPECTED_EXPLICIT_TASK_ROUNDS.items():
            pages, items = _collect_all_pages(self.requester, {"task_id": tid}, limit=1)
            issues = validate_task_rounds_pages(
                pages,
                expected_task_id=tid,
                expected_run_ids=expected_rounds,
                expected_run_count=len(expected_rounds),
                expected_default_sort=True,
            )
            self.assertEqual(issues, [], f"Task {tid} expansion issues: {issues}")
            self.assertEqual(tuple(it["run_id"] for it in items), expected_rounds)

        # Drill down into vision series Round 3 (R_VISION_ROUND3_SIM) and switch A1 vs A2
        c1, d_a1, _ = self.requester.request(
            "GET", "/api/v1/runs/R_VISION_ROUND3_SIM", query={"attempt_id": "A1"}
        )
        c2, d_a2, _ = self.requester.request(
            "GET", "/api/v1/runs/R_VISION_ROUND3_SIM", query={"attempt_id": "A2"}
        )
        self.assertEqual((c1, c2), (200, 200))
        self.assertEqual(d_a1["selected"]["status"], "failed")
        self.assertEqual(d_a2["selected"]["status"], "running")
        self.assertEqual(d_a2["selected"]["resumed_from"], {"attempt_id": "A1", "global_step": 1})

        # Drill into R7 through its fallback task_id and switch historical A1 vs active A2
        _, r7_items = _collect_all_pages(self.requester, {"task_id": "standalone:R7"}, limit=1)
        self.assertEqual([it["run_id"] for it in r7_items], ["R7"])
        _, r7_a1, _ = self.requester.request("GET", "/api/v1/runs/R7", query={"attempt_id": "A1"})
        _, r7_a2, _ = self.requester.request("GET", "/api/v1/runs/R7", query={"attempt_id": "A2"})
        self.assertEqual(r7_a1["selected"]["status"], "failed")
        self.assertEqual(r7_a2["selected"]["status"], "running")

        # Unknown task_id returns empty 200
        uc, ub, _ = self.requester.request("GET", "/api/v1/runs", query={"task_id": "NO_SUCH_TASK"})
        self.assertEqual(uc, 200)
        self.assertEqual(ub["items"], [])
        self.assertIsNone(ub["next_cursor"])

    def test_legacy_ungrouped_runs_list_unchanged(self) -> None:
        pages, items = _collect_all_pages(self.requester, {}, limit=2)
        for p in pages:
            self.assertEqual(validate_runs_list_response(p, expected_default_sort=True), [])
        self.assertEqual(tuple(it["run_id"] for it in items), EXPECTED_POSITIVE_UNGROUPED_ORDER)
        # No grouped run_count should leak into legacy ungrouped rows
        self.assertTrue(all("run_count" not in it for it in items))

    def test_external_task_map_adapter_in_memory_only_and_conflict_rejection(self) -> None:
        raw_bundle = _build_synthetic_3run_replay_bundle()
        raw_snapshot = copy.deepcopy(raw_bundle)

        parsed_map = parse_task_map_spec("SYN_V1=syn-vision, SYN_V2=syn-vision, SYN_T1=syn-text")
        self.assertEqual(
            parsed_map,
            {"SYN_V1": "syn-vision", "SYN_V2": "syn-vision", "SYN_T1": "syn-text"},
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            map_path = Path(tmpdir) / "task_map.json"
            map_path.write_text(
                json.dumps(
                    {
                        "run_to_task": parsed_map,
                        "task_names": {"syn-vision": "Synthetic Vision", "syn-text": "Synthetic Text"},
                    }
                ),
                encoding="utf-8",
            )
            file_map, file_names = load_task_map_file(str(map_path))

        rec = reconcile_replay_bundle(raw_bundle, task_map=file_map, task_names=file_names)
        # Raw input must NEVER be mutated
        self.assertEqual(raw_bundle, raw_snapshot)

        ia = rec["input_adaptation"]
        self.assertTrue(ia["task_map_applied"])
        self.assertEqual(ia["data_kind"], EXPECTED_SYNTHETIC_3RUN_SPEC["data_kind"])
        self.assertEqual(ia["acceptance_eligible"], EXPECTED_SYNTHETIC_3RUN_SPEC["acceptance_eligible"])
        self.assertEqual(ia["total_event_count"], EXPECTED_SYNTHETIC_3RUN_SPEC["total_events"])
        self.assertEqual(ia["per_attempt_event_counts"], EXPECTED_SYNTHETIC_3RUN_SPEC["per_attempt_events"])
        self.assertTrue(rec["adapted_formal_validation"]["passed"])

        store = MockDataStore.from_adapted_replay_bundle(rec["adapted"].adapted_bundle)
        req = MockStoreRequester(store)

        _, ungrouped = _collect_all_pages(req, {}, limit=10)
        self.assertEqual(tuple(it["run_id"] for it in ungrouped), EXPECTED_SYNTHETIC_3RUN_SPEC["ungrouped_order"])

        _, grouped = _collect_all_pages(req, {"group_by": "task"}, limit=1)
        self.assertEqual(
            tuple((it["task_id"], it["run_id"], it["run_count"]) for it in grouped),
            EXPECTED_SYNTHETIC_3RUN_SPEC["grouped_rows"],
        )

        for tid, expected_rounds in EXPECTED_SYNTHETIC_3RUN_SPEC["rounds_by_task"].items():
            _, expanded = _collect_all_pages(req, {"task_id": tid}, limit=1)
            self.assertEqual(tuple(it["run_id"] for it in expanded), expected_rounds)

        # Conflicting CLI spec or conflicting pre-existing task_id must raise ValueError
        with self.assertRaises(ValueError):
            parse_task_map_spec("SYN_V1=task-a,SYN_V1=task-b")
        with self.assertRaises(ValueError):
            adapt_replay_bundle(rec["adapted"].adapted_bundle, task_map={"SYN_V1": "other-task"})

    def test_director_ruling_raw_verdict_vs_verdict_conflict_raises_and_validates(self) -> None:
        # Compatible pairs accepted without overwriting raw_verdict
        self.assertEqual(
            canonicalize_final_result_verdict({"raw_verdict": "PASS", "verdict": "passed"}),
            ("PASS", "passed"),
        )
        self.assertEqual(
            canonicalize_final_result_verdict({"verdict": "no_benefit"}),
            ("no_benefit", "failed"),
        )
        self.assertEqual(
            canonicalize_final_result_verdict({"raw_verdict": "REJECT"}),
            ("REJECT", "failed"),
        )

        # Conflicting raw_verdict vs verdict must raise VerdictConflictError
        with self.assertRaises(VerdictConflictError):
            canonicalize_final_result_verdict({"raw_verdict": "PASS", "verdict": "REJECT"})
        with self.assertRaises(VerdictConflictError):
            canonicalize_final_result_verdict({"raw_verdict": "REJECT", "verdict": "INCORRECT"})

        bad_bundle = _build_synthetic_3run_replay_bundle()
        bad_bundle["run_details"]["SYN_V2"]["final_result"] = {
            "optimization_result": "passed",
            "raw_verdict": "PASS",
            "verdict": "REJECT",
        }
        with self.assertRaises(VerdictConflictError):
            adapt_replay_bundle(bad_bundle)
        with self.assertRaises(VerdictConflictError):
            MockDataStore.from_adapted_replay_bundle(bad_bundle)

        detail_issues = validate_run_detail_response(bad_bundle["run_details"]["SYN_V2"])
        self.assertIn("FINAL_RESULT_VERDICT_CONFLICT", issue_codes(detail_issues))

    def test_director_ruling_410_top_level_fields_required_and_replay_recovery(self) -> None:
        missing_last = validate_cursor_expired_410_response(
            {"schema_version": "v0", "data_kind": "replay", "first_available_seq": 6}
        )
        self.assertIn("MISSING_410_LAST_SEQ", issue_codes(missing_last))

        missing_first = validate_cursor_expired_410_response(
            {"schema_version": "v0", "data_kind": "replay", "last_seq": 12}
        )
        self.assertIn("MISSING_410_FIRST_AVAILABLE_SEQ", issue_codes(missing_first))

        store = RunMonitorStore()

        def incomplete_410_fetcher(_rid: str, _aid: str, _after: int, _limit: int) -> Dict[str, Any]:
            raise CursorExpiredError("expired without last_seq", first_available_seq=6, last_seq=None)

        with self.assertRaises(CursorExpiredError):
            store.poll_attempt_events("R_TELEM_FAULT_REPLAY", "A1", incomplete_410_fetcher)

        # Complete 410 recovers from first_available_seq and records gap + last_known_server_seq
        def complete_410_fetcher(_rid: str, _aid: str, after: int, _limit: int) -> Dict[str, Any]:
            if after < 5:
                raise CursorExpiredError("expired", first_available_seq=6, last_seq=6)
            return {
                "schema_version": "v0",
                "data_kind": "replay",
                "events": [
                    {
                        "run_id": "R_TELEM_FAULT_REPLAY",
                        "attempt_id": "A1",
                        "seq": 6,
                        "timestamp_utc": "2026-12-10T08:02:00Z",
                        "source": "sim",
                        "kind": "status",
                        "status": "running",
                        "phase": "train",
                    }
                ],
                "first_available_seq": 6,
                "last_seq": 6,
                "next_after_seq": 6,
                "has_more": False,
                "sealed": False,
            }

        recovered = store.poll_attempt_events(
            "R_TELEM_FAULT_REPLAY",
            "A1",
            complete_410_fetcher,
            stop_when_caught_up=True,
        )
        self.assertEqual(recovered.detected_gaps(), [(1, 5)])
        self.assertEqual(recovered.last_known_server_seq, 6)

    def test_pluggable_requester_source_swap_parity(self) -> None:
        # (a) Fixture store: in-memory MockStoreRequester vs loopback HTTP HttpJsonClient
        fixture_store = MockDataStore.from_fixtures_dir(FIXTURES_DIR)
        mem_fixture_report = run_acceptance_checks(
            MockStoreRequester(fixture_store),
            source_label="in-memory://fixtures",
            mode_label="IN_MEMORY_FIXTURES",
            allow_missing_410_sample=False,
        )
        with MockMonitoringServer(fixture_store, host="127.0.0.1", port=0) as srv:
            http_fixture_report = run_acceptance_checks(
                HttpJsonClient(srv.base_url),
                source_label=srv.base_url,
                mode_label="HTTP_LOOPBACK_FIXTURES",
                allow_missing_410_sample=False,
            )

        self.assertTrue(mem_fixture_report["passed"], mem_fixture_report)
        self.assertTrue(http_fixture_report["passed"], http_fixture_report)
        self.assertEqual(mem_fixture_report["summary"], {"pass": 10, "fail": 0, "skip": 0})
        self.assertEqual(http_fixture_report["summary"], mem_fixture_report["summary"])
        self.assertEqual(
            [(c["name"], c["status"]) for c in mem_fixture_report["checks"]],
            [(c["name"], c["status"]) for c in http_fixture_report["checks"]],
        )
        self.assertEqual(
            mem_fixture_report["task_grouping_summary"],
            http_fixture_report["task_grouping_summary"],
        )
        # Verify against independent ground truth
        tg = mem_fixture_report["task_grouping_summary"]
        self.assertEqual(tg["ungrouped_run_count"], len(EXPECTED_POSITIVE_UNGROUPED_ORDER))
        self.assertEqual(tg["grouped_task_count"], len(EXPECTED_POSITIVE_GROUPED_ROWS))
        self.assertEqual(
            tuple((r["task_id"], r["latest_run_id"], r["run_count"]) for r in tg["tasks"]),
            EXPECTED_POSITIVE_GROUPED_ROWS,
        )

        # (b) Adapted 3-run synthetic replay store: in-memory vs loopback HTTP
        adapted = adapt_replay_bundle(
            _build_synthetic_3run_replay_bundle(),
            task_map={"SYN_V1": "syn-vision", "SYN_V2": "syn-vision", "SYN_T1": "syn-text"},
        )
        replay_store = MockDataStore.from_adapted_replay_bundle(adapted.adapted_bundle)
        mem_replay_report = run_acceptance_checks(
            MockStoreRequester(replay_store),
            source_label="in-memory://synthetic-replay",
            mode_label="IN_MEMORY_REPLAY",
            allow_missing_410_sample=True,
        )
        with MockMonitoringServer(replay_store, host="127.0.0.1", port=0) as srv:
            http_replay_report = run_acceptance_checks(
                HttpJsonClient(srv.base_url),
                source_label=srv.base_url,
                mode_label="HTTP_LOOPBACK_REPLAY",
                allow_missing_410_sample=True,
            )

        self.assertTrue(mem_replay_report["passed"], mem_replay_report)
        self.assertTrue(http_replay_report["passed"], http_replay_report)
        self.assertEqual(mem_replay_report["summary"], {"pass": 9, "fail": 0, "skip": 1})
        self.assertEqual(http_replay_report["summary"], mem_replay_report["summary"])
        self.assertEqual(
            mem_replay_report["task_grouping_summary"],
            http_replay_report["task_grouping_summary"],
        )
        rtg = mem_replay_report["task_grouping_summary"]
        self.assertEqual(
            tuple((r["task_id"], r["latest_run_id"], r["run_count"]) for r in rtg["tasks"]),
            EXPECTED_SYNTHETIC_3RUN_SPEC["grouped_rows"],
        )

    def test_faulty_requester_duplicate_task_across_pages_fails_runner(self) -> None:
        base = self.requester

        def faulty_dup_page(
            method: str, path: str, query: Optional[Dict[str, Any]]
        ) -> Tuple[int, Any, str]:
            status, body, raw = base.request(method, path, query=query)
            if (
                method == "GET"
                and path == "/api/v1/runs"
                and query
                and query.get("group_by") == "task"
                and query.get("limit") == 1
                and query.get("cursor") == "offset:1"
                and isinstance(body, dict)
                and body.get("items")
            ):
                # Inject duplicate task_id from page 0 into page 1 (per-page folding bug)
                mutated = copy.deepcopy(body)
                mutated["items"][0]["task_id"] = "standalone:R_TRAIN_CURVE_REPLAY"
                return status, mutated, raw
            return status, body, raw

        report = run_acceptance_checks(
            CallableRequester(faulty_dup_page),
            source_label="faulty://duplicate-task-across-pages",
            mode_label="FAULTY_DUPLICATE_TASK",
            allow_missing_410_sample=False,
        )
        self.assertFalse(report["passed"])
        chk = next(c for c in report["checks"] if c["name"] == "task_grouped_homepage_and_pagination")
        self.assertEqual(chk["status"], "FAIL")
        self.assertIn("DUPLICATE_TASK_ID_ACROSS_PAGES", chk["details"])

    def test_faulty_requester_cross_task_leakage_fails_runner(self) -> None:
        base = self.requester

        def faulty_cross_task(
            method: str, path: str, query: Optional[Dict[str, Any]]
        ) -> Tuple[int, Any, str]:
            status, body, raw = base.request(method, path, query=query)
            if (
                method == "GET"
                and path == "/api/v1/runs"
                and query
                and query.get("task_id") == "task-sim-qwen-beta"
                and isinstance(body, dict)
                and body.get("items")
            ):
                # Leak a run from task-sim-qwen-alpha into task-sim-qwen-beta expansion
                _, alpha_body, _ = base.request(
                    "GET", "/api/v1/runs", query={"task_id": "task-sim-qwen-alpha"}
                )
                mutated = copy.deepcopy(body)
                leaked = copy.deepcopy(alpha_body["items"][0])
                mutated["items"] = [leaked]
                return status, mutated, raw
            return status, body, raw

        report = run_acceptance_checks(
            CallableRequester(faulty_cross_task),
            source_label="faulty://cross-task-leakage",
            mode_label="FAULTY_CROSS_TASK_LEAKAGE",
            allow_missing_410_sample=False,
        )
        self.assertFalse(report["passed"])
        chk = next(c for c in report["checks"] if c["name"] == "task_rounds_expansion_and_drilldown")
        self.assertEqual(chk["status"], "FAIL")
        self.assertIn("CROSS_TASK_RUN_CONTAMINATION", chk["details"])

    def test_faulty_requester_same_model_merge_fails_runner(self) -> None:
        base = self.requester

        def faulty_model_merge(
            method: str, path: str, query: Optional[Dict[str, Any]]
        ) -> Tuple[int, Any, str]:
            status, body, raw = base.request(method, path, query=query)
            if (
                method == "GET"
                and path == "/api/v1/runs"
                and query
                and query.get("group_by") == "task"
                and isinstance(body, dict)
                and isinstance(body.get("items"), list)
            ):
                # Drop task-sim-qwen-beta and inflate task-sim-qwen-alpha run_count (heuristic model merge)
                mutated = copy.deepcopy(body)
                new_items = []
                for it in mutated["items"]:
                    if it.get("task_id") == "task-sim-qwen-beta":
                        continue
                    if it.get("task_id") == "task-sim-qwen-alpha":
                        it["run_count"] = 3
                    new_items.append(it)
                mutated["items"] = new_items
                return status, mutated, raw
            return status, body, raw

        report = run_acceptance_checks(
            CallableRequester(faulty_model_merge),
            source_label="faulty://same-model-merge",
            mode_label="FAULTY_SAME_MODEL_MERGE",
            allow_missing_410_sample=False,
        )
        self.assertFalse(report["passed"])
        chk = next(c for c in report["checks"] if c["name"] == "task_grouped_homepage_and_pagination")
        self.assertEqual(chk["status"], "FAIL")
        self.assertIn("DIFFERENT_TASKS_MERGED_BY_MODEL", chk["details"])

    def test_faulty_requester_incomplete_410_fails_runner(self) -> None:
        base = self.requester

        def faulty_incomplete_410(
            method: str, path: str, query: Optional[Dict[str, Any]]
        ) -> Tuple[int, Any, str]:
            status, body, raw = base.request(method, path, query=query)
            if status == 410 and isinstance(body, dict):
                mutated = copy.deepcopy(body)
                mutated.pop("last_seq", None)
                return status, mutated, raw
            return status, body, raw

        report = run_acceptance_checks(
            CallableRequester(faulty_incomplete_410),
            source_label="faulty://incomplete-410",
            mode_label="FAULTY_INCOMPLETE_410",
            allow_missing_410_sample=False,
        )
        self.assertFalse(report["passed"])
        chk = next(c for c in report["checks"] if c["name"] == "expired_cursor_410_recovery")
        self.assertEqual(chk["status"], "FAIL")
        self.assertIn("MISSING_410_LAST_SEQ", chk["details"])

    def test_negative_task_grouping_defects_all_detected(self) -> None:
        tg_cases = [c for c in self.negative_catalog["cases"] if c["category"] == "task_grouping"]
        self.assertGreaterEqual(len(tg_cases), 9)
        for case in tg_cases:
            with self.subTest(case_id=case["case_id"]):
                kind = case["validator"]
                ctx = case.get("context") or {}
                if kind == "runs_list":
                    issues = validate_runs_list_response(case["payload"])
                elif kind == "task_grouped_list":
                    issues = validate_task_grouped_list_response(case["payload"])
                elif kind == "task_grouped_pages":
                    issues = validate_task_grouped_pages(
                        case["pages"],
                        all_ungrouped_runs=case.get("all_ungrouped_runs"),
                        all_run_attempts=ctx.get("all_run_attempts"),
                    )
                elif kind == "task_rounds":
                    issues = validate_task_rounds_response(
                        case["payload"],
                        expected_task_id=ctx["expected_task_id"],
                    )
                else:
                    self.fail(f"Unexpected task_grouping negative validator {kind!r}")
                self.assertIn(case["expected_code"], issue_codes(issues))


if __name__ == "__main__":
    unittest.main()
