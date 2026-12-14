"""Fault injection, freshness state machine, backfill, dedup, gap, and R7 curve tests."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest
from typing import Any, Dict, List

if __package__:
    from .replay import (
        AttemptReplayState,
        CursorExpiredError,
        RunMonitorStore,
        SequencePayloadConflictError,
        TelemetryClockState,
        apply_telemetry_event,
        build_training_series,
        compute_freshness,
        parse_jsonl_with_recovery,
    )
    from .validators import loads_strict_json
else:
    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from replay import (
        AttemptReplayState,
        CursorExpiredError,
        RunMonitorStore,
        SequencePayloadConflictError,
        TelemetryClockState,
        apply_telemetry_event,
        build_training_series,
        compute_freshness,
        parse_jsonl_with_recovery,
    )
    from validators import loads_strict_json


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


class FaultReplayTests(unittest.TestCase):
    """Verify deterministic replay, R7 resume/breaks, freshness, and cursor recovery."""

    def test_canonical_r7_resume_train_eval_split_and_missing_break(self) -> None:
        catalog = loads_strict_json(
            (FIXTURES_DIR / "positive_runs.json").read_text(encoding="utf-8")
        )
        r7 = next(r for r in catalog["runs"] if r["run_id"] == "R7")
        a1 = r7["attempts"][0]
        a2 = r7["attempts"][1]

        self.assertEqual(a1["summary"]["status"], "failed")
        self.assertTrue(a1["summary"]["retryable"])
        self.assertTrue(a1["summary"]["failure_reason"])

        self.assertEqual(a2["resumed_from"], {"attempt_id": "A1", "global_step": 40})
        self.assertIsNone(a2["summary"]["progress"]["total"])
        self.assertEqual(a2["summary"]["progress"]["current"], 43)

        a1_events = parse_jsonl_with_recovery(
            (FIXTURES_DIR / a1["events_file"]).read_text(encoding="utf-8")
        ).events
        a2_events = parse_jsonl_with_recovery(
            (FIXTURES_DIR / a2["events_file"]).read_text(encoding="utf-8")
        ).events

        # Build series strictly isolated per attempt
        curves_a1 = build_training_series(a1_events)
        curves_a2 = build_training_series(a2_events)

        self.assertEqual(len(curves_a2["resume_boundaries"]), 1)
        self.assertEqual(
            curves_a2["resume_boundaries"][0]["from_attempt_id"],
            "A1",
        )
        self.assertEqual(curves_a2["resume_boundaries"][0]["global_step"], 40)

        train_loss_a2 = curves_a2["series"][("A2", "train", "loss")]
        eval_loss_a2 = curves_a2["series"][("A2", "eval", "loss")]

        self.assertEqual(train_loss_a2[0]["global_step"], 42)
        self.assertEqual(train_loss_a2[0]["y"], 0.62)
        self.assertFalse(train_loss_a2[0]["break"])

        self.assertEqual(eval_loss_a2[0]["global_step"], 42)
        self.assertEqual(eval_loss_a2[0]["y"], 0.71)

        # seq 4 (step 43) must emit an explicit break, never zero-fill
        self.assertTrue(train_loss_a2[1]["break"])
        self.assertEqual(train_loss_a2[1]["global_step"], 43)
        self.assertEqual(train_loss_a2[1]["reason"], "未采集")

        # Attempts A1 and A2 never bleed into each other
        self.assertNotIn(("A1", "train", "loss"), curves_a2["series"])
        self.assertNotIn(("A2", "train", "loss"), curves_a1["series"])

    def test_tc_r01_failure_subtypes_and_truncated_trailing_jsonl_recovery(self) -> None:
        catalog = loads_strict_json(
            (FIXTURES_DIR / "positive_runs.json").read_text(encoding="utf-8")
        )
        retry_run = next(r for r in catalog["runs"] if r["run_id"] == "R_RETRY_FAIL_REPLAY")
        self.assertTrue(retry_run["attempts"][0]["summary"]["retryable"])
        self.assertFalse(retry_run["attempts"][1]["summary"]["retryable"])
        self.assertTrue(retry_run["attempts"][1]["summary"]["oom_hang_nan"])

        cancel_run = next(r for r in catalog["runs"] if r["run_id"] == "R_CANCELLED_REPLAY")
        self.assertEqual(cancel_run["attempts"][0]["summary"]["status"], "cancelled")

        raw_crash = (FIXTURES_DIR / "truncated_trailing_line.jsonl").read_text(encoding="utf-8")
        parsed = parse_jsonl_with_recovery(raw_crash)
        self.assertEqual([e["seq"] for e in parsed.events], [1, 2, 3])
        self.assertEqual(len(parsed.warnings), 1)
        self.assertEqual(parsed.warnings[0]["code"], "TRUNCATED_TRAILING_LINE")

    def test_tc_r02_stale_attempt_detail_cannot_overwrite_newer_attempt(self) -> None:
        store = RunMonitorStore()
        detail_a2 = {
            "schema_version": "v0",
            "data_kind": "simulated",
            "selected_attempt_id": "A2",
            "summary": {"run_id": "R7", "attempt_id": "A2", "status": "running"},
            "attempts": [
                {"attempt_id": "A1", "status": "failed", "last_seq": 3, "resumed_from": None},
                {"attempt_id": "A2", "status": "running", "last_seq": 4, "resumed_from": {"attempt_id": "A1", "global_step": 40}},
            ],
            "selected": {"run_id": "R7", "attempt_id": "A2", "last_seq": 4},
            "final_result": None,
        }
        detail_a1_delayed = {
            "schema_version": "v0",
            "data_kind": "simulated",
            "selected_attempt_id": "A1",
            "summary": {"run_id": "R7", "attempt_id": "A1", "status": "failed"},
            "attempts": detail_a2["attempts"],
            "selected": {"run_id": "R7", "attempt_id": "A1", "last_seq": 3},
            "final_result": None,
        }

        self.assertTrue(store.apply_detail_response(detail_a2))
        self.assertFalse(store.apply_detail_response(detail_a1_delayed, for_active_view=True))
        self.assertEqual(store.active_attempt_by_run["R7"], "A2")
        self.assertEqual(store.stale_responses_ignored, 1)

    def test_tc_r04_freshness_thresholds_and_heartbeat_isolation(self) -> None:
        self.assertEqual(
            compute_freshness("running", "2026-12-10T00:00:30Z", "2026-12-10T00:00:00Z", heartbeat_period_s=10.0),
            "fresh",
        )
        self.assertEqual(
            compute_freshness("running", "2026-12-10T00:00:31Z", "2026-12-10T00:00:00Z", heartbeat_period_s=10.0),
            "stale",
        )
        self.assertEqual(
            compute_freshness("running", "2026-12-10T00:01:01Z", "2026-12-10T00:00:00Z", heartbeat_period_s=10.0),
            "disconnected",
        )
        self.assertEqual(
            compute_freshness("running", "2026-12-10T00:00:05Z", "2026-12-10T00:00:00Z", heartbeat_period_s=None),
            "unknown",
        )
        self.assertEqual(
            compute_freshness("succeeded", "2026-12-10T00:10:00Z", "2026-12-10T00:00:00Z", heartbeat_period_s=10.0),
            "ended",
        )
        self.assertEqual(
            compute_freshness("running", "2026-12-10T00:00:05Z", None, has_any_telemetry=False),
            "no_telemetry",
        )

        # Heartbeat advances liveness WITHOUT touching last_sample_at or flipping status to failed.
        clock = TelemetryClockState(status="running", heartbeat_period_s=10.0)
        apply_telemetry_event(
            clock,
            {
                "run_id": "R_CLK",
                "attempt_id": "A1",
                "seq": 1,
                "timestamp_utc": "2026-12-10T00:00:00Z",
                "source": "sim",
                "kind": "metric",
                "global_step": 1,
                "phase": "train",
                "metric": "loss",
                "value": 0.9,
                "unit": "1",
            },
        )
        self.assertEqual(clock.last_sample_at, "2026-12-10T00:00:00Z")

        apply_telemetry_event(
            clock,
            {
                "run_id": "R_CLK",
                "attempt_id": "A1",
                "seq": 2,
                "timestamp_utc": "2026-12-10T00:00:20Z",
                "source": "sim",
                "kind": "heartbeat",
            },
        )
        self.assertEqual(clock.last_liveness_at, "2026-12-10T00:00:20Z")
        self.assertEqual(clock.last_sample_at, "2026-12-10T00:00:00Z")
        self.assertEqual(clock.freshness, "fresh")
        self.assertEqual(clock.status, "running")

        # Browser disconnect is tracked separately from server run state.
        clock.browser_offline = True
        self.assertEqual(clock.status, "running")
        self.assertEqual(clock.freshness, "fresh")

    def test_tc_r05_r06_r07_backfill_dedup_conflict_ooo_and_gap(self) -> None:
        raw_ooo = (FIXTURES_DIR / "out_of_order_and_dedup.jsonl").read_text(encoding="utf-8")
        events = parse_jsonl_with_recovery(raw_ooo).events
        buf = AttemptReplayState(run_id="R_OOO_REPLAY", attempt_id="A1", base_seq=9)
        for ev in events:
            buf.ingest_event(ev, modality="text", run_type="training")

        self.assertEqual(buf.duplicate_count, 1)
        self.assertEqual(buf.out_of_order_count, 1)
        self.assertGreaterEqual(len(buf.clock_skew_warnings), 1)
        self.assertEqual([e["seq"] for e in buf.ordered_events()], [10, 11, 12, 15])
        self.assertEqual(buf.detected_gaps(), [(13, 14)])
        self.assertEqual(buf.contiguous_seq, 12)

        # 3x identical dedup + conflicting payload error
        idemp = AttemptReplayState(run_id="R_DEDUP", attempt_id="A1")
        ev15 = dict(events[3])
        ev15["run_id"] = "R_DEDUP"
        ev15["seq"] = 1
        self.assertTrue(idemp.ingest_event(ev15))
        self.assertFalse(idemp.ingest_event(copy_with(ev15)))
        self.assertFalse(idemp.ingest_event(copy_with(ev15)))
        self.assertEqual(idemp.duplicate_count, 2)

        bad_ev = copy_with(ev15)
        bad_ev["value"] = 0.01
        with self.assertRaises(SequencePayloadConflictError):
            idemp.ingest_event(bad_ev)

        # Curve across sequence gap must emit explicit break
        curves = build_training_series(buf.ordered_events(), gaps=buf.detected_gaps())
        loss_pts = curves["series"][("A1", "train", "loss")]
        self.assertEqual([p.get("y") for p in loss_pts if not p.get("break")], [0.9, 0.88, 0.85, 0.78])
        self.assertTrue(any(p.get("break") and "sequence_gap:13..14" in p.get("reason", "") for p in loss_pts))

    def test_tc_r08_single_field_missing_and_cross_day_utc_decoupling(self) -> None:
        events = parse_jsonl_with_recovery(
            (FIXTURES_DIR / "train_curve_replay_events.jsonl").read_text(encoding="utf-8")
        ).events
        curves = build_training_series(events)
        loss_train = curves["series"][("A1", "train", "loss")]
        loss_eval = curves["series"][("A1", "eval", "loss")]
        lr_train = curves["series"][("A1", "train", "learning_rate")]

        # loss continues without breaks across step 10 -> 20 and across midnight UTC
        self.assertEqual([p["x"] for p in loss_train], [10, 20])
        self.assertEqual(loss_train[0]["timestamp_utc"], "2026-12-10T23:59:50Z")
        self.assertEqual(loss_train[1]["timestamp_utc"], "2026-12-11T00:00:30Z")

        # eval stays separate (only step 20)
        self.assertEqual(len(loss_eval), 1)
        self.assertEqual(loss_eval[0]["x"], 20)

        # learning_rate breaks ONLY at step 20 without affecting loss
        self.assertFalse(lr_train[0]["break"])
        self.assertTrue(lr_train[1]["break"])
        self.assertEqual(lr_train[1]["global_step"], 20)

    def test_410_cursor_expiry_and_sealed_tail_termination(self) -> None:
        events_all = parse_jsonl_with_recovery(
            (FIXTURES_DIR / "telemetry_fault_events.jsonl").read_text(encoding="utf-8")
        ).events
        store = RunMonitorStore()
        calls: List[int] = []

        def fetcher(rid: str, aid: str, after_seq: int, limit: int) -> Dict[str, Any]:
            calls.append(after_seq)
            if after_seq < 5:
                raise CursorExpiredError("expired", first_available_seq=6, last_seq=12)
            matching = [e for e in events_all if e["seq"] > after_seq][:limit]
            # Simulate sealed=False on first non-expired page, sealed=True on final tail page.
            end_reached = matching and matching[-1]["seq"] == 12
            return {
                "schema_version": "v0",
                "data_kind": "replay",
                "events": matching,
                "first_available_seq": 6,
                "last_seq": 12,
                "next_after_seq": matching[-1]["seq"] if matching else after_seq,
                "has_more": not end_reached,
                "sealed": bool(end_reached),
            }

        detail_calls = 0

        def detail_fetcher(rid: str, aid: str) -> Dict[str, Any]:
            nonlocal detail_calls
            detail_calls += 1
            return {
                "schema_version": "v0",
                "data_kind": "replay",
                "selected_attempt_id": aid,
                "summary": {"run_id": rid, "attempt_id": aid},
                "attempts": [{"attempt_id": aid, "status": "running", "last_seq": 12}],
                "selected": {"run_id": rid, "attempt_id": aid, "last_seq": 12},
                "final_result": None,
                "first_available_seq": 6,
            }

        state = store.poll_attempt_events(
            "R_TELEM_FAULT_REPLAY",
            "A1",
            fetcher,
            detail_fetcher=detail_fetcher,
            limit=3,
        )
        self.assertEqual(detail_calls, 1)
        self.assertEqual(calls[0], 0)
        self.assertIn(5, calls)
        self.assertEqual(state.detected_gaps(), [(1, 5)])
        self.assertEqual([e["seq"] for e in state.ordered_events()], [6, 7, 8, 9, 10, 11, 12])
        self.assertTrue(state.sealed)


def copy_with(d: Dict[str, Any]) -> Dict[str, Any]:
    return dict(d)
