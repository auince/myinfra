"""Deterministic JSONL replay engine, freshness state machine, and cursor backfill client."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

if __package__:
    from .validators import (
        TERMINAL_STATUSES,
        loads_strict_json,
        parse_iso8601_utc,
        validate_event,
    )
else:
    import sys
    from pathlib import Path

    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from validators import (
        TERMINAL_STATUSES,
        loads_strict_json,
        parse_iso8601_utc,
        validate_event,
    )


class SequencePayloadConflictError(ValueError):
    """Raised when the same (run_id, attempt_id, seq) arrives with conflicting payload."""


class CursorExpiredError(RuntimeError):
    """Raised on HTTP 410 when client after_seq precedes the retained window."""

    def __init__(
        self,
        message: str,
        *,
        first_available_seq: Optional[int] = None,
        last_seq: Optional[int] = None,
    ) -> None:
        super().__init__(message)
        self.first_available_seq = first_available_seq
        self.last_seq = last_seq


@dataclass
class JsonlParseResult:
    """Result of fault-tolerant JSONL parsing with truncated-line recovery."""

    events: List[Dict[str, Any]]
    warnings: List[Dict[str, Any]]


def parse_jsonl_with_recovery(raw_text: str) -> JsonlParseResult:
    """Parse JSONL lines strictly; survive a crash-truncated trailing line with a warning."""
    events: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    raw_lines = raw_text.splitlines()
    non_empty_indices = [idx for idx, line in enumerate(raw_lines) if line.strip()]
    last_non_empty_idx = non_empty_indices[-1] if non_empty_indices else -1

    for idx, line in enumerate(raw_lines):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = loads_strict_json(stripped)
        except json.JSONDecodeError as exc:
            code = "TRUNCATED_TRAILING_LINE" if idx == last_non_empty_idx else "MALFORMED_LINE"
            warnings.append(
                {
                    "code": code,
                    "line": idx + 1,
                    "message": str(exc),
                    "raw_preview": stripped[:120],
                }
            )
            continue
        except ValueError as exc:
            warnings.append(
                {
                    "code": "NON_FINITE_NUMBER",
                    "line": idx + 1,
                    "message": str(exc),
                    "raw_preview": stripped[:120],
                }
            )
            continue

        if not isinstance(obj, dict):
            warnings.append(
                {
                    "code": "MALFORMED_LINE",
                    "line": idx + 1,
                    "message": "JSONL line must decode to a JSON object",
                }
            )
            continue
        events.append(obj)

    return JsonlParseResult(events=events, warnings=warnings)


def compute_freshness(
    status: str,
    now_utc: str,
    last_liveness_utc: Optional[str],
    *,
    heartbeat_period_s: Optional[float] = 10.0,
    has_any_telemetry: bool = True,
) -> str:
    """Compute v0 freshness independently of run execution status."""
    if status in TERMINAL_STATUSES:
        return "ended"
    if not has_any_telemetry or last_liveness_utc is None:
        return "no_telemetry"
    if heartbeat_period_s is None or heartbeat_period_s <= 0:
        return "unknown"
    now_dt = parse_iso8601_utc(now_utc)
    last_dt = parse_iso8601_utc(last_liveness_utc)
    delta_s = (now_dt - last_dt).total_seconds()
    if delta_s <= 3.0 * heartbeat_period_s:
        return "fresh"
    if delta_s <= 6.0 * heartbeat_period_s:
        return "stale"
    return "disconnected"


@dataclass
class TelemetryClockState:
    """Independent liveness vs sample-time vs browser-connectivity state."""

    status: str = "running"
    last_liveness_at: Optional[str] = None
    last_sample_at: Optional[str] = None
    heartbeat_period_s: Optional[float] = 10.0
    has_any_telemetry: bool = False
    browser_offline: bool = False
    freshness: str = "no_telemetry"


def apply_telemetry_event(
    state: TelemetryClockState,
    event: Dict[str, Any],
    *,
    now_utc: Optional[str] = None,
) -> TelemetryClockState:
    """Apply an event to TelemetryClockState; heartbeat never updates last_sample_at."""
    ts = event["timestamp_utc"]
    kind = event["kind"]

    if kind == "status" and isinstance(event.get("status"), str):
        state.status = event["status"]

    if kind in {"status", "heartbeat", "progress", "metric", "resume"}:
        state.has_any_telemetry = True
        if state.last_liveness_at is None or parse_iso8601_utc(ts) >= parse_iso8601_utc(
            state.last_liveness_at
        ):
            state.last_liveness_at = ts

    # Crucial contract invariant: heartbeat MUST NOT update last_sample_at.
    if kind in {"metric", "progress"}:
        if state.last_sample_at is None or parse_iso8601_utc(ts) >= parse_iso8601_utc(
            state.last_sample_at
        ):
            state.last_sample_at = ts

    ref_now = now_utc or ts
    state.freshness = compute_freshness(
        state.status,
        ref_now,
        state.last_liveness_at,
        heartbeat_period_s=state.heartbeat_period_s,
        has_any_telemetry=state.has_any_telemetry,
    )
    return state


def _canonical_event_json(event: Dict[str, Any]) -> str:
    return json.dumps(event, sort_keys=True, allow_nan=False, ensure_ascii=False)


@dataclass
class AttemptReplayState:
    """Per-(run_id, attempt_id) ordered buffer with dedup, conflict detection, and gap tracking."""

    run_id: str
    attempt_id: str
    base_seq: int = 0
    _events_by_seq: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    _canonical_by_seq: Dict[int, str] = field(default_factory=dict)
    duplicate_count: int = 0
    out_of_order_count: int = 0
    clock_skew_warnings: List[Dict[str, Any]] = field(default_factory=list)
    expired_gaps: List[Tuple[int, int]] = field(default_factory=list)
    last_known_server_seq: Optional[int] = None
    sealed: bool = False
    _highest_arrival_seq: int = 0
    _last_arrival_ts_by_seq: Optional[Tuple[int, datetime]] = None

    def ingest_event(
        self,
        event: Dict[str, Any],
        *,
        modality: Optional[str] = None,
        run_type: Optional[str] = None,
    ) -> bool:
        """Ingest one event; returns True if new, False if idempotent duplicate."""
        issues = validate_event(
            event,
            modality=modality,
            run_type=run_type,
            expected_run_id=self.run_id,
            expected_attempt_id=self.attempt_id,
        )
        if issues:
            codes = ", ".join(issue.code for issue in issues)
            raise ValueError(f"Invalid event rejected before replay ({codes}): {issues[0].message}")

        seq = event["seq"]
        canonical = _canonical_event_json(event)

        if seq in self._canonical_by_seq:
            if self._canonical_by_seq[seq] == canonical:
                self.duplicate_count += 1
                return False
            raise SequencePayloadConflictError(
                f"Conflicting payload for ({self.run_id}, {self.attempt_id}, seq={seq})"
            )

        if seq < self._highest_arrival_seq:
            self.out_of_order_count += 1
        elif seq > self._highest_arrival_seq:
            self._highest_arrival_seq = seq

        ev_dt = parse_iso8601_utc(event["timestamp_utc"])
        # Detect slight timestamp rollback relative to lower sequence numbers.
        for prev_seq, prev_ev in self._events_by_seq.items():
            prev_dt = parse_iso8601_utc(prev_ev["timestamp_utc"])
            if seq > prev_seq and ev_dt < prev_dt:
                self.clock_skew_warnings.append(
                    {
                        "seq": seq,
                        "prev_seq": prev_seq,
                        "timestamp_utc": event["timestamp_utc"],
                        "prev_timestamp_utc": prev_ev["timestamp_utc"],
                    }
                )
                break
            if seq < prev_seq and ev_dt > prev_dt:
                self.clock_skew_warnings.append(
                    {
                        "seq": prev_seq,
                        "prev_seq": seq,
                        "timestamp_utc": prev_ev["timestamp_utc"],
                        "prev_timestamp_utc": event["timestamp_utc"],
                    }
                )
                break

        self._events_by_seq[seq] = dict(event)
        self._canonical_by_seq[seq] = canonical
        return True

    def record_expired_gap(self, start_seq: int, end_seq: int) -> None:
        if start_seq <= end_seq:
            gap = (start_seq, end_seq)
            if gap not in self.expired_gaps:
                self.expired_gaps.append(gap)

    def reset_after_expired_cursor(self, first_available_seq: int) -> Tuple[int, int]:
        """Handle 410 cursor expiry by recording the lost range and advancing base_seq."""
        prev_contiguous = self.contiguous_seq
        new_base = max(0, first_available_seq - 1)
        gap_start = prev_contiguous + 1
        gap_end = new_base
        if gap_start <= gap_end:
            self.record_expired_gap(gap_start, gap_end)
        if new_base > self.base_seq:
            self.base_seq = new_base
        return (gap_start, gap_end)

    @property
    def contiguous_seq(self) -> int:
        cur = self.base_seq
        while (cur + 1) in self._events_by_seq:
            cur += 1
        return cur

    def ordered_events(self) -> List[Dict[str, Any]]:
        return [self._events_by_seq[s] for s in sorted(self._events_by_seq.keys())]

    def detected_gaps(self) -> List[Tuple[int, int]]:
        gaps: List[Tuple[int, int]] = list(self.expired_gaps)
        seqs = sorted(self._events_by_seq.keys())
        if seqs:
            expected_start = self.base_seq + 1
            if seqs[0] > expected_start:
                gaps.append((expected_start, seqs[0] - 1))
            for idx in range(len(seqs) - 1):
                if seqs[idx + 1] > seqs[idx] + 1:
                    gaps.append((seqs[idx] + 1, seqs[idx + 1] - 1))
        # Deduplicate while preserving order
        seen = set()
        unique: List[Tuple[int, int]] = []
        for g in sorted(gaps):
            if g not in seen:
                seen.add(g)
                unique.append(g)
        return unique


class RunMonitorStore:
    """Multi-run / multi-attempt client state with stale-attempt guard and backfill."""

    def __init__(self) -> None:
        self.active_attempt_by_run: Dict[str, str] = {}
        self.attempt_order_by_run: Dict[str, List[str]] = {}
        self.detail_by_run_attempt: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self.replay_by_run_attempt: Dict[Tuple[str, str], AttemptReplayState] = {}
        self.stale_responses_ignored: int = 0

    def get_or_create_attempt_state(self, run_id: str, attempt_id: str) -> AttemptReplayState:
        key = (run_id, attempt_id)
        if key not in self.replay_by_run_attempt:
            self.replay_by_run_attempt[key] = AttemptReplayState(
                run_id=run_id, attempt_id=attempt_id
            )
        return self.replay_by_run_attempt[key]

    def apply_detail_response(
        self,
        detail_payload: Dict[str, Any],
        *,
        for_active_view: bool = False,
    ) -> bool:
        """Apply a GET /runs/{run_id} detail payload while rejecting stale-attempt overwrites."""
        summary = detail_payload["summary"]
        selected = detail_payload["selected"]
        run_id = summary["run_id"]
        current_attempt_id = summary["attempt_id"]
        selected_attempt_id = detail_payload["selected_attempt_id"]
        attempts = [att["attempt_id"] for att in detail_payload.get("attempts", [])]
        if attempts:
            self.attempt_order_by_run[run_id] = attempts

        existing_active = self.active_attempt_by_run.get(run_id)
        if existing_active is not None and attempts:
            if (
                current_attempt_id in attempts
                and existing_active in attempts
                and attempts.index(current_attempt_id) < attempts.index(existing_active)
            ):
                # Delayed response from an older attempt must NOT overwrite newer attempt.
                self.stale_responses_ignored += 1
                return False

        if for_active_view and existing_active is not None and attempts:
            if (
                selected_attempt_id in attempts
                and existing_active in attempts
                and attempts.index(selected_attempt_id) < attempts.index(existing_active)
            ):
                self.stale_responses_ignored += 1
                return False

        self.active_attempt_by_run[run_id] = current_attempt_id
        self.detail_by_run_attempt[(run_id, selected_attempt_id)] = dict(detail_payload)
        return True

    def poll_attempt_events(
        self,
        run_id: str,
        attempt_id: str,
        events_fetcher: Callable[[str, str, int, int], Dict[str, Any]],
        *,
        detail_fetcher: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        limit: int = 200,
        max_pages: int = 100,
        stop_when_caught_up: bool = False,
        modality: Optional[str] = None,
        run_type: Optional[str] = None,
    ) -> AttemptReplayState:
        """Backfill events from contiguous_seq, handling 410 expiry and sealed termination."""
        state = self.get_or_create_attempt_state(run_id, attempt_id)
        pages = 0

        while pages < max_pages:
            pages += 1
            after_seq = state.contiguous_seq
            try:
                resp = events_fetcher(run_id, attempt_id, after_seq, limit)
            except CursorExpiredError as exc:
                first_avail = exc.first_available_seq
                last_srv_seq = exc.last_seq
                if (
                    not isinstance(first_avail, int)
                    or isinstance(first_avail, bool)
                    or first_avail < 1
                ):
                    raise CursorExpiredError(
                        "HTTP 410 missing valid top-level first_available_seq",
                        first_available_seq=first_avail,
                        last_seq=last_srv_seq,
                    ) from exc
                if (
                    not isinstance(last_srv_seq, int)
                    or isinstance(last_srv_seq, bool)
                    or last_srv_seq < 0
                    or last_srv_seq < first_avail - 1
                ):
                    raise CursorExpiredError(
                        "HTTP 410 missing valid top-level last_seq",
                        first_available_seq=first_avail,
                        last_seq=last_srv_seq,
                    ) from exc
                if detail_fetcher is not None:
                    detail = detail_fetcher(run_id, attempt_id)
                    self.apply_detail_response(detail)
                state.last_known_server_seq = last_srv_seq
                state.reset_after_expired_cursor(first_avail)
                continue

            for ev in resp.get("events", []):
                state.ingest_event(ev, modality=modality, run_type=run_type)

            sealed = bool(resp.get("sealed", False))
            has_more = bool(resp.get("has_more", False))
            state.sealed = sealed

            if sealed and not has_more:
                break
            if stop_when_caught_up and not has_more:
                break
            if not resp.get("events") and not has_more:
                break

        return state


def build_training_series(
    events: Sequence[Dict[str, Any]],
    *,
    gaps: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    """Build step-indexed training curves decoupled by attempt/phase/metric with explicit breaks."""
    series: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    resume_boundaries: List[Dict[str, Any]] = []
    gap_markers: List[Dict[str, Any]] = []

    sorted_events = sorted(events, key=lambda e: (str(e.get("attempt_id", "")), int(e.get("seq", 0))))
    gap_ranges = list(gaps or [])

    # Track last seq seen per series key so sequence gaps produce explicit break markers.
    last_seq_by_key: Dict[Tuple[str, str, str], int] = {}

    def _crosses_gap(prev_seq: int, cur_seq: int) -> Optional[Tuple[int, int]]:
        for g_start, g_end in gap_ranges:
            if prev_seq < g_start and cur_seq > g_end:
                return (g_start, g_end)
        if cur_seq > prev_seq + 1:
            # Check if any sequence gap exists between prev_seq and cur_seq when no other event intervened
            for g_start, g_end in gap_ranges:
                if prev_seq <= g_start <= cur_seq:
                    return (g_start, g_end)
        return None

    for ev in sorted_events:
        kind = ev.get("kind")
        attempt_id = str(ev.get("attempt_id", ""))
        seq = ev.get("seq")
        ts = ev.get("timestamp_utc")

        if kind == "resume":
            resumed_from = ev.get("resumed_from") or {}
            boundary = {
                "attempt_id": attempt_id,
                "seq": seq,
                "timestamp_utc": ts,
                "from_attempt_id": resumed_from.get("attempt_id"),
                "global_step": resumed_from.get("global_step", ev.get("global_step")),
            }
            resume_boundaries.append(boundary)
            # Mark break on any existing series if the same attempt continues
            continue

        if kind == "gap":
            gap_markers.append(
                {
                    "attempt_id": attempt_id,
                    "seq": seq,
                    "timestamp_utc": ts,
                    "reason": ev.get("reason") or ev.get("missing_reason") or "telemetry_gap",
                    "global_step": ev.get("global_step"),
                }
            )
            # Break all active series belonging to this attempt
            for key, points in series.items():
                if key[0] == attempt_id and points and not points[-1].get("break"):
                    points.append(
                        {
                            "break": True,
                            "reason": ev.get("reason") or "telemetry_gap",
                            "global_step": ev.get("global_step"),
                            "seq": seq,
                        }
                    )
            continue

        if kind != "metric":
            continue

        metric = str(ev["metric"])
        phase = str(ev["phase"])
        key = (attempt_id, phase, metric)
        points = series.setdefault(key, [])

        prev_seq = last_seq_by_key.get(key)
        if prev_seq is not None and isinstance(seq, int):
            crossed = _crosses_gap(prev_seq, seq)
            if crossed is not None and (not points or not points[-1].get("break")):
                points.append(
                    {
                        "break": True,
                        "reason": f"sequence_gap:{crossed[0]}..{crossed[1]}",
                        "seq": seq,
                    }
                )
        if isinstance(seq, int):
            last_seq_by_key[key] = seq

        value = ev.get("value")
        step = ev.get("global_step")
        if value is None:
            points.append(
                {
                    "break": True,
                    "global_step": step,
                    "timestamp_utc": ts,
                    "seq": seq,
                    "reason": ev.get("missing_reason") or "missing",
                }
            )
        else:
            points.append(
                {
                    "break": False,
                    "x": step,
                    "global_step": step,
                    "y": value,
                    "unit": ev.get("unit"),
                    "timestamp_utc": ts,
                    "seq": seq,
                }
            )

    return {
        "series": series,
        "resume_boundaries": resume_boundaries,
        "gap_markers": gap_markers,
    }
