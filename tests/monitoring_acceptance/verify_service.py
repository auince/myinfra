"""Standalone CLI acceptance verifier for local monitoring services and external replay bundles."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Callable, Dict, List, Optional, Protocol, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener

if __package__:
    from .mock_server import MockDataStore, MockMonitoringServer, MockStoreRequester
    from .replay import CursorExpiredError, RunMonitorStore
    from .replay_adapter import (
        load_replay_bundle,
        load_task_map_file,
        parse_task_map_spec,
        reconcile_replay_bundle,
    )
    from .validators import (
        ValidationIssue,
        loads_strict_json,
        validate_anti_leakage,
        validate_cursor_expired_410_response,
        validate_events_response,
        validate_formal_acceptance_eligibility,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_task_grouped_list_response,
        validate_task_grouped_pages,
        validate_task_rounds_pages,
    )
else:
    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from mock_server import MockDataStore, MockMonitoringServer, MockStoreRequester
    from replay import CursorExpiredError, RunMonitorStore
    from replay_adapter import (
        load_replay_bundle,
        load_task_map_file,
        parse_task_map_spec,
        reconcile_replay_bundle,
    )
    from validators import (
        ValidationIssue,
        loads_strict_json,
        validate_anti_leakage,
        validate_cursor_expired_410_response,
        validate_events_response,
        validate_formal_acceptance_eligibility,
        validate_run_detail_response,
        validate_runs_list_response,
        validate_task_grouped_list_response,
        validate_task_grouped_pages,
        validate_task_rounds_pages,
    )


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    details: str


class MonitoringRequester(Protocol):
    """Minimal pluggable requester interface shared across simulated, replay, and HTTP sources."""

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Any, str]:
        """Execute a read-only API request and return (status_code, parsed_json, raw_text)."""
        ...


class CallableRequester:
    """Adapter wrapping a (method, path, query) -> (status, parsed_json, raw_text) callable."""

    def __init__(
        self,
        handler: Callable[[str, str, Optional[Dict[str, Any]]], Tuple[int, Any, str]],
    ) -> None:
        self._handler = handler

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Any, str]:
        return self._handler(method, path, query)


class HttpJsonClient:
    """Loopback-only HTTP client that bypasses environment proxies and rejects non-finite JSON."""

    def __init__(self, base_url: str, *, timeout: float = 5.0) -> None:
        parsed = urlparse(base_url)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError(f"Unsupported scheme in base_url: {base_url!r}")
        if parsed.hostname not in _LOOPBACK_HOSTS:
            raise ValueError(
                f"Refusing non-loopback host {parsed.hostname!r}; only loopback hosts are allowed"
            )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        # Bypass any ambient HTTP_PROXY/HTTPS_PROXY when hitting loopback.
        self._opener = build_opener(ProxyHandler({}))

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Any, str]:
        url = f"{self.base_url}{path}"
        if query:
            qs = urlencode({k: v for k, v in query.items() if v is not None})
            if qs:
                url = f"{url}?{qs}"
        req = Request(url=url, method=method)
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                parsed_body = loads_strict_json(raw) if raw.strip() else None
                return int(resp.status), parsed_body, raw
        except HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            parsed_body = None
            if raw.strip():
                try:
                    parsed_body = loads_strict_json(raw)
                except ValueError:
                    parsed_body = None
            return int(exc.code), parsed_body, raw
        except URLError as exc:
            raise RuntimeError(f"HTTP connection failed for {method} {url}: {exc}") from exc


def _format_issues(issues: List[ValidationIssue], limit: int = 5) -> str:
    head = [f"{i.code}@{i.path}: {i.message}" for i in issues[:limit]]
    if len(issues) > limit:
        head.append(f"... (+{len(issues) - limit} more)")
    return "; ".join(head)


def _paginate_runs_endpoint(
    requester: MonitoringRequester,
    *,
    base_query: Optional[Dict[str, Any]] = None,
    limit: int = 2,
    record_payload: Optional[Callable[[Any], None]] = None,
    max_pages: int = 100,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    """Shared cursor-pagination helper for ungrouped, grouped, and task-rounds /api/v1/runs calls."""
    pages: List[Dict[str, Any]] = []
    items: List[Dict[str, Any]] = []
    errors: List[str] = []
    cursor: Optional[str] = None
    seen_cursors: Set[str] = set()

    for _ in range(max_pages):
        q_params: Dict[str, Any] = dict(base_query or {})
        q_params["limit"] = limit
        if cursor:
            q_params["cursor"] = cursor
        p_code, p_body, _ = requester.request("GET", "/api/v1/runs", query=q_params)
        if record_payload is not None:
            record_payload(p_body)
        if p_code != 200 or not isinstance(p_body, dict):
            errors.append(f"GET /api/v1/runs query={q_params} returned HTTP {p_code}")
            break
        pages.append(p_body)
        raw_items = p_body.get("items")
        if isinstance(raw_items, list):
            for it in raw_items:
                if isinstance(it, dict):
                    items.append(it)
        nxt = p_body.get("next_cursor")
        if nxt is None:
            break
        if not isinstance(nxt, str) or not nxt:
            errors.append(f"invalid next_cursor={nxt!r} for query={q_params}")
            break
        if nxt in seen_cursors:
            errors.append(f"cursor loop detected at {nxt!r} for query={q_params}")
            break
        seen_cursors.add(nxt)
        cursor = nxt
    else:
        errors.append(f"pagination exceeded max_pages={max_pages} for query={base_query}")

    return pages, items, errors


def run_acceptance_checks(
    requester: MonitoringRequester,
    *,
    source_label: str,
    mode_label: str,
    allow_missing_410_sample: bool = False,
) -> Dict[str, Any]:
    """Execute the shared 10-part read-only v0 contract, replay, and task-grouping checks."""
    checks: List[CheckResult] = []
    observed_payloads: List[Any] = []
    observed_data_kinds: Set[str] = set()

    def _record_payload(payload: Any) -> None:
        if payload is not None:
            observed_payloads.append(payload)
            if isinstance(payload, dict) and isinstance(payload.get("data_kind"), str):
                observed_data_kinds.add(payload["data_kind"])

    # 1. Legacy ungrouped GET /api/v1/runs contract + default ordering
    code, runs_payload, _ = requester.request("GET", "/api/v1/runs")
    _record_payload(runs_payload)
    if code != 200 or not isinstance(runs_payload, dict):
        checks.append(
            CheckResult(
                "runs_list_contract_and_sort",
                "FAIL",
                f"Expected HTTP 200 JSON from GET /api/v1/runs, got {code}",
            )
        )
        return {
            "mode_label": mode_label,
            "base_url": source_label,
            "source_label": source_label,
            "passed": False,
            "checks": [{"name": c.name, "status": c.status, "details": c.details} for c in checks],
            "summary": {"pass": 0, "fail": 1, "skip": 0},
            "observed_data_kinds": sorted(observed_data_kinds),
            "task_grouping_summary": {},
        }

    list_issues = validate_runs_list_response(runs_payload, expected_default_sort=True)
    if list_issues:
        checks.append(
            CheckResult(
                "runs_list_contract_and_sort",
                "FAIL",
                _format_issues(list_issues),
            )
        )
    else:
        checks.append(
            CheckResult(
                "runs_list_contract_and_sort",
                "PASS",
                f"{len(runs_payload['items'])} runs validated in default (updated_at DESC, run_id DESC) order",
            )
        )

    default_items: List[Dict[str, Any]] = list(runs_payload.get("items", []))

    # 2. Ungrouped pagination & filters (collect complete ungrouped inventory across all pages)
    ungrouped_pages, all_ungrouped_items, pagination_errors = _paginate_runs_endpoint(
        requester,
        limit=2,
        record_payload=_record_payload,
    )
    for page in ungrouped_pages:
        p_issues = validate_runs_list_response(page, expected_default_sort=True)
        if p_issues:
            pagination_errors.append(_format_issues(p_issues))
            break

    paginated_ids = [str(it.get("run_id")) for it in all_ungrouped_items]
    if len(paginated_ids) != len(set(paginated_ids)):
        pagination_errors.append(f"duplicate run_id across pages: {paginated_ids}")
    expected_default_ids = [str(it["run_id"]) for it in default_items]
    if len(paginated_ids) <= 50 and paginated_ids != expected_default_ids:
        pagination_errors.append(
            f"paginated run_ids {paginated_ids} != single-page default list {expected_default_ids}"
        )

    for bad_q in ({"limit": -1}, {"limit": "abc"}, {"cursor": "invalid_cursor_token"}):
        b_code, _, _ = requester.request("GET", "/api/v1/runs", query=bad_q)
        if b_code != 400:
            pagination_errors.append(f"expected 400 for query={bad_q}, got {b_code}")

    if all_ungrouped_items:
        sample_type = all_ungrouped_items[0].get("type")
        f_code, f_body, _ = requester.request("GET", "/api/v1/runs", query={"type": sample_type})
        _record_payload(f_body)
        if f_code != 200 or not isinstance(f_body, dict):
            pagination_errors.append(f"filter type={sample_type!r} returned {f_code}")
        elif any(it.get("type") != sample_type for it in f_body.get("items", [])):
            pagination_errors.append(f"filter type={sample_type!r} leaked mismatched type")

    if pagination_errors:
        checks.append(
            CheckResult("runs_pagination_and_filters", "FAIL", "; ".join(pagination_errors))
        )
    else:
        checks.append(
            CheckResult(
                "runs_pagination_and_filters",
                "PASS",
                f"Paginated {len(paginated_ids)} ungrouped runs with limit=2, filters & 400 checks passed",
            )
        )

    # 3. Detail & attempt selection across all runs
    detail_errors: List[str] = []
    details_by_run: Dict[str, Dict[str, Any]] = {}
    attempts_by_run: Dict[str, List[str]] = {}
    attempts_to_fetch: List[Tuple[str, str, Optional[str], Optional[str], int, bool]] = []
    enriched_ungrouped_items: List[Dict[str, Any]] = []

    for item in all_ungrouped_items:
        item_copy = dict(item)
        rid = str(item_copy["run_id"])
        r_code, r_detail, _ = requester.request("GET", f"/api/v1/runs/{quote(rid, safe='')}")
        _record_payload(r_detail)
        if r_code != 200 or not isinstance(r_detail, dict):
            detail_errors.append(f"{rid}: detail HTTP {r_code}")
            enriched_ungrouped_items.append(item_copy)
            continue
        d_issues = validate_run_detail_response(r_detail, requested_run_id=rid)
        if d_issues:
            detail_errors.append(f"{rid}: {_format_issues(d_issues)}")
            enriched_ungrouped_items.append(item_copy)
            continue
        details_by_run[rid] = r_detail
        run_modality = r_detail["summary"].get("modality")
        run_type = r_detail["summary"].get("type")
        if "task_id" not in item_copy and isinstance(r_detail["summary"].get("task_id"), str):
            item_copy["task_id"] = r_detail["summary"]["task_id"]
        enriched_ungrouped_items.append(item_copy)

        att_ids_for_run: List[str] = []
        for att in r_detail.get("attempts", []):
            aid = str(att["attempt_id"])
            att_ids_for_run.append(aid)
            a_code, a_detail, _ = requester.request(
                "GET", f"/api/v1/runs/{quote(rid, safe='')}", query={"attempt_id": aid}
            )
            _record_payload(a_detail)
            if a_code != 200 or not isinstance(a_detail, dict):
                detail_errors.append(f"{rid}/{aid}: attempt detail HTTP {a_code}")
                continue
            ad_issues = validate_run_detail_response(
                a_detail, requested_run_id=rid, requested_attempt_id=aid
            )
            if ad_issues:
                detail_errors.append(f"{rid}/{aid}: {_format_issues(ad_issues)}")
            attempts_to_fetch.append(
                (rid, aid, run_modality, run_type, int(a_detail["selected"]["last_seq"]), False)
            )
        attempts_by_run[rid] = att_ids_for_run

    if "R7" in details_by_run:
        r7 = details_by_run["R7"]
        if r7["selected_attempt_id"] != "A2" or r7["selected"].get("resumed_from") != {
            "attempt_id": "A1",
            "global_step": 40,
        }:
            detail_errors.append("R7 detail did not match canonical A2 resume from A1 step 40")
        if r7["selected"].get("progress", {}).get("total") is not None:
            detail_errors.append("R7 A2 progress.total must be null")

    if detail_errors:
        checks.append(CheckResult("run_detail_and_attempts", "FAIL", "; ".join(detail_errors)))
    else:
        checks.append(
            CheckResult(
                "run_detail_and_attempts",
                "PASS",
                f"Validated {len(details_by_run)} run details and {len(attempts_to_fetch)} attempt views",
            )
        )

    # 4. Events pagination & backfill reconciliation (including strict 410 payload validation)
    events_errors: List[str] = []
    expired_window_candidates: List[Tuple[str, str, int, Optional[str], Optional[str]]] = []
    backfilled_count = 0

    for rid, aid, run_modality, run_type, _last_seq, _ in attempts_to_fetch:
        full_events: List[Dict[str, Any]] = []
        after_seq = 0
        first_avail_seen: Optional[int] = None
        sealed_seen = False

        for _ in range(100):
            ev_code, ev_body, _ = requester.request(
                "GET",
                f"/api/v1/runs/{quote(rid, safe='')}/attempts/{quote(aid, safe='')}/events",
                query={"after_seq": after_seq, "limit": 2},
            )
            _record_payload(ev_body)
            if ev_code == 410:
                if (
                    isinstance(ev_body, dict)
                    and isinstance(ev_body.get("first_available_seq"), int)
                    and not isinstance(ev_body.get("first_available_seq"), bool)
                ):
                    expired_window_candidates.append(
                        (rid, aid, int(ev_body["first_available_seq"]), run_modality, run_type)
                    )
                issues_410 = validate_cursor_expired_410_response(ev_body, after_seq=after_seq)
                if issues_410:
                    events_errors.append(f"{rid}/{aid} 410: {_format_issues(issues_410)}")
                    break
                first_avail = int(ev_body["first_available_seq"])
                after_seq = max(0, first_avail - 1)
                continue
            if ev_code != 200 or not isinstance(ev_body, dict):
                events_errors.append(f"{rid}/{aid}: events HTTP {ev_code}")
                break
            ev_issues = validate_events_response(
                ev_body,
                expected_run_id=rid,
                expected_attempt_id=aid,
                after_seq=after_seq,
                modality=run_modality,
                run_type=run_type,
            )
            if ev_issues:
                events_errors.append(f"{rid}/{aid}: {_format_issues(ev_issues)}")
                break
            if first_avail_seen is None:
                first_avail_seen = ev_body.get("first_available_seq")
                if isinstance(first_avail_seen, int) and first_avail_seen > 1:
                    expired_window_candidates.append(
                        (rid, aid, first_avail_seen, run_modality, run_type)
                    )
            full_events.extend(ev_body["events"])
            sealed_seen = bool(ev_body["sealed"])
            if not ev_body["has_more"]:
                break
            after_seq = int(ev_body["next_after_seq"])

        if len(full_events) >= 2:
            midpoint_idx = len(full_events) // 2
            store = RunMonitorStore()
            base_first = first_avail_seen if isinstance(first_avail_seen, int) else 1
            att_state = store.get_or_create_attempt_state(rid, aid)
            att_state.base_seq = max(0, base_first - 1)
            for ev in full_events[:midpoint_idx]:
                att_state.ingest_event(ev, modality=run_modality, run_type=run_type)

            def _fetch(
                f_rid: str, f_aid: str, f_after: int, f_limit: int
            ) -> Dict[str, Any]:
                c_code, c_body, _ = requester.request(
                    "GET",
                    f"/api/v1/runs/{quote(f_rid, safe='')}/attempts/{quote(f_aid, safe='')}/events",
                    query={"after_seq": f_after, "limit": min(f_limit, 2)},
                )
                if c_code == 410:
                    c_issues = validate_cursor_expired_410_response(c_body, after_seq=f_after)
                    if c_issues:
                        raise RuntimeError(f"Invalid 410 payload: {_format_issues(c_issues)}")
                    raise CursorExpiredError(
                        "410 expired",
                        first_available_seq=c_body.get("first_available_seq"),
                        last_seq=c_body.get("last_seq"),
                    )
                if c_code != 200 or not isinstance(c_body, dict):
                    raise RuntimeError(f"Unexpected events status {c_code}")
                return c_body

            store.poll_attempt_events(
                rid,
                aid,
                _fetch,
                limit=2,
                stop_when_caught_up=not sealed_seen,
                modality=run_modality,
                run_type=run_type,
            )
            if att_state.ordered_events() != full_events:
                events_errors.append(
                    f"{rid}/{aid}: midpoint backfill diverged from full paginated replay"
                )
            else:
                backfilled_count += 1

    if events_errors:
        checks.append(CheckResult("events_pagination_and_backfill", "FAIL", "; ".join(events_errors)))
    else:
        checks.append(
            CheckResult(
                "events_pagination_and_backfill",
                "PASS",
                f"Paginated & backfill-reconciled {backfilled_count} attempt streams",
            )
        )

    # 5. 410 expired cursor recovery (requires top-level first_available_seq & last_seq)
    if not expired_window_candidates:
        if allow_missing_410_sample:
            checks.append(
                CheckResult(
                    "expired_cursor_410_recovery",
                    "SKIP",
                    "No attempt with first_available_seq > 1 in target dataset",
                )
            )
        else:
            checks.append(
                CheckResult(
                    "expired_cursor_410_recovery",
                    "FAIL",
                    "Expected at least one attempt with first_available_seq > 1 for 410 check",
                )
            )
    else:
        e_rid, e_aid, e_first, e_mod, e_type = expired_window_candidates[0]
        exp_code, exp_body, _ = requester.request(
            "GET",
            f"/api/v1/runs/{quote(e_rid, safe='')}/attempts/{quote(e_aid, safe='')}/events",
            query={"after_seq": 0, "limit": 10},
        )
        _record_payload(exp_body)
        if exp_code != 410:
            checks.append(
                CheckResult(
                    "expired_cursor_410_recovery",
                    "FAIL",
                    f"Expected HTTP 410 for {e_rid}/{e_aid} after_seq=0, got {exp_code}",
                )
            )
        else:
            issues_410 = validate_cursor_expired_410_response(exp_body, after_seq=0)
            if issues_410:
                checks.append(
                    CheckResult(
                        "expired_cursor_410_recovery",
                        "FAIL",
                        f"410 body failed contract: {_format_issues(issues_410)}",
                    )
                )
            else:
                store = RunMonitorStore()

                def _fetch_410(
                    f_rid: str, f_aid: str, f_after: int, f_limit: int
                ) -> Dict[str, Any]:
                    c_code, c_body, _ = requester.request(
                        "GET",
                        f"/api/v1/runs/{quote(f_rid, safe='')}/attempts/{quote(f_aid, safe='')}/events",
                        query={"after_seq": f_after, "limit": f_limit},
                    )
                    if c_code == 410:
                        c_issues = validate_cursor_expired_410_response(c_body, after_seq=f_after)
                        if c_issues:
                            raise CursorExpiredError(
                                f"410 missing/invalid range fields: {_format_issues(c_issues)}",
                                first_available_seq=c_body.get("first_available_seq")
                                if isinstance(c_body, dict)
                                else None,
                                last_seq=c_body.get("last_seq") if isinstance(c_body, dict) else None,
                            )
                        raise CursorExpiredError(
                            "410 cursor expired",
                            first_available_seq=c_body.get("first_available_seq"),
                            last_seq=c_body.get("last_seq"),
                        )
                    if c_code != 200 or not isinstance(c_body, dict):
                        raise RuntimeError(f"Unexpected status {c_code}")
                    return c_body

                def _detail_fetch(d_rid: str, d_aid: str) -> Dict[str, Any]:
                    d_code, d_body, _ = requester.request(
                        "GET",
                        f"/api/v1/runs/{quote(d_rid, safe='')}",
                        query={"attempt_id": d_aid},
                    )
                    if d_code != 200 or not isinstance(d_body, dict):
                        raise RuntimeError(f"Detail reload failed with {d_code}")
                    return d_body

                rec_state = store.poll_attempt_events(
                    e_rid,
                    e_aid,
                    _fetch_410,
                    detail_fetcher=_detail_fetch,
                    limit=5,
                    stop_when_caught_up=True,
                    modality=e_mod,
                    run_type=e_type,
                )
                expected_gap = (1, e_first - 1)
                if (
                    expected_gap not in rec_state.detected_gaps()
                    or not rec_state.ordered_events()
                    or rec_state.last_known_server_seq != exp_body["last_seq"]
                ):
                    checks.append(
                        CheckResult(
                            "expired_cursor_410_recovery",
                            "FAIL",
                            (
                                f"410 recovery mismatch: gaps={rec_state.detected_gaps()}, "
                                f"last_known_server_seq={rec_state.last_known_server_seq}"
                            ),
                        )
                    )
                else:
                    checks.append(
                        CheckResult(
                            "expired_cursor_410_recovery",
                            "PASS",
                            (
                                f"{e_rid}/{e_aid} returned 410 (first_available_seq={e_first}, "
                                f"last_seq={exp_body['last_seq']}), reloaded detail, marked gap "
                                f"{expected_gap}, and recovered {len(rec_state.ordered_events())} events"
                            ),
                        )
                    )

    # 6. Error handling (400 / 404 / cross-run / traversal)
    err_failures: List[str] = []
    c404, _, _ = requester.request("GET", "/api/v1/runs/NON_EXISTENT_RUN_QA_CHECK")
    if c404 != 404:
        err_failures.append(f"unknown run_id expected 404, got {c404}")
    if all_ungrouped_items:
        sample_rid = str(all_ungrouped_items[0]["run_id"])
        sample_aid = str(all_ungrouped_items[0]["attempt_id"])
        c_att, _, _ = requester.request(
            "GET",
            f"/api/v1/runs/{quote(sample_rid, safe='')}/attempts/WRONG_ATTEMPT_ID/events",
        )
        if c_att != 404:
            err_failures.append(f"cross-run attempt mismatch expected 404, got {c_att}")
        c_neg, _, _ = requester.request(
            "GET",
            f"/api/v1/runs/{quote(sample_rid, safe='')}/attempts/{quote(sample_aid, safe='')}/events",
            query={"after_seq": -1},
        )
        if c_neg != 400:
            err_failures.append(f"after_seq=-1 expected 400, got {c_neg}")
        c_lim, _, _ = requester.request(
            "GET",
            f"/api/v1/runs/{quote(sample_rid, safe='')}/attempts/{quote(sample_aid, safe='')}/events",
            query={"limit": 0},
        )
        if c_lim != 400:
            err_failures.append(f"limit=0 expected 400, got {c_lim}")

    for trav_path in ("/api/v1/runs/../../etc/passwd", "/api/v1/runs/%2e%2e%2fetc%2fpasswd"):
        t_code, _, t_raw = requester.request("GET", trav_path)
        if t_code not in {400, 404}:
            err_failures.append(f"traversal {trav_path!r} expected 400/404, got {t_code}")
        if "Traceback" in t_raw or "root:x:" in t_raw:
            err_failures.append(f"traversal {trav_path!r} leaked stacktrace/filesystem info")

    if err_failures:
        checks.append(
            CheckResult("error_handling_400_404_and_traversal", "FAIL", "; ".join(err_failures))
        )
    else:
        checks.append(
            CheckResult(
                "error_handling_400_404_and_traversal",
                "PASS",
                "Verified 404 unknown run / cross-run attempt, 400 invalid params, and path traversal blocking",
            )
        )

    # 7. Read-only enforcement
    ro_failures: List[str] = []
    for method in ("POST", "PUT", "PATCH", "DELETE"):
        w_code, _, _ = requester.request(method, "/api/v1/runs")
        if w_code not in {403, 405}:
            ro_failures.append(f"{method} /api/v1/runs returned {w_code} (expected 403/405)")
    act_code, _, _ = requester.request("GET", "/api/v1/runs", query={"action": "cancel"})
    if act_code not in {400, 403, 405}:
        ro_failures.append(f"GET /api/v1/runs?action=cancel returned {act_code}")

    if ro_failures:
        checks.append(CheckResult("readonly_enforcement", "FAIL", "; ".join(ro_failures)))
    else:
        checks.append(
            CheckResult(
                "readonly_enforcement",
                "PASS",
                "POST/PUT/PATCH/DELETE returned 405/403 and mutation query params rejected",
            )
        )

    # 8. Task-grouped homepage & cross-page pagination (GET /api/v1/runs?group_by=task)
    grouped_errors: List[str] = []
    ungrouped_has_explicit_task_ids = any(
        isinstance(it.get("task_id"), str) and it["task_id"].strip()
        for it in enriched_ungrouped_items
    )

    g_def_code, g_def_body, _ = requester.request(
        "GET", "/api/v1/runs", query={"group_by": "task"}
    )
    _record_payload(g_def_body)
    if g_def_code != 200 or not isinstance(g_def_body, dict):
        grouped_errors.append(f"GET /api/v1/runs?group_by=task returned HTTP {g_def_code}")
        grouped_items_lim1: List[Dict[str, Any]] = []
    else:
        g_def_issues = validate_task_grouped_list_response(g_def_body, expected_default_sort=True)
        if g_def_issues:
            grouped_errors.append(_format_issues(g_def_issues))

        g_pages_1, grouped_items_lim1, g_pag_errs_1 = _paginate_runs_endpoint(
            requester,
            base_query={"group_by": "task"},
            limit=1,
            record_payload=_record_payload,
        )
        grouped_errors.extend(g_pag_errs_1)
        g_issues_1 = validate_task_grouped_pages(
            g_pages_1,
            all_ungrouped_runs=enriched_ungrouped_items,
            all_run_attempts=attempts_by_run,
            ungrouped_has_explicit_task_ids=ungrouped_has_explicit_task_ids,
            expected_default_sort=True,
        )
        if g_issues_1:
            grouped_errors.append(_format_issues(g_issues_1))

        g_pages_2, grouped_items_lim2, g_pag_errs_2 = _paginate_runs_endpoint(
            requester,
            base_query={"group_by": "task"},
            limit=2,
            record_payload=_record_payload,
        )
        grouped_errors.extend(g_pag_errs_2)
        g_issues_2 = validate_task_grouped_pages(
            g_pages_2,
            all_ungrouped_runs=enriched_ungrouped_items,
            all_run_attempts=attempts_by_run,
            ungrouped_has_explicit_task_ids=ungrouped_has_explicit_task_ids,
            expected_default_sort=True,
        )
        if g_issues_2:
            grouped_errors.append(_format_issues(g_issues_2))

        sig_1 = [(it.get("task_id"), it.get("run_id"), it.get("run_count")) for it in grouped_items_lim1]
        sig_2 = [(it.get("task_id"), it.get("run_id"), it.get("run_count")) for it in grouped_items_lim2]
        if sig_1 != sig_2:
            grouped_errors.append(f"limit=1 grouped sequence {sig_1} != limit=2 {sig_2}")

        if len(grouped_items_lim1) <= 50:
            sig_def = [
                (it.get("task_id"), it.get("run_id"), it.get("run_count"))
                for it in g_def_body.get("items", [])
                if isinstance(it, dict)
            ]
            if sig_1 != sig_def:
                grouped_errors.append(f"paginated grouped sequence {sig_1} != default page {sig_def}")

        # Refresh parity
        g_ref_code, g_ref_body, _ = requester.request(
            "GET", "/api/v1/runs", query={"group_by": "task"}
        )
        _record_payload(g_ref_body)
        if g_ref_code != 200 or not isinstance(g_ref_body, dict):
            grouped_errors.append(f"refresh GET /api/v1/runs?group_by=task returned HTTP {g_ref_code}")
        elif g_ref_body.get("items") != g_def_body.get("items"):
            grouped_errors.append("grouped homepage items changed across read-only refresh")

        # When no run has explicit task_id, no two runs may ever be collapsed together
        if not ungrouped_has_explicit_task_ids and enriched_ungrouped_items:
            if len(grouped_items_lim1) != len(enriched_ungrouped_items):
                grouped_errors.append(
                    f"standalone runs without explicit task_id were collapsed: "
                    f"{len(grouped_items_lim1)} grouped vs {len(enriched_ungrouped_items)} ungrouped"
                )
            bad_rc = [it for it in grouped_items_lim1 if it.get("run_count") != 1]
            if bad_rc:
                grouped_errors.append(
                    f"standalone runs must each have run_count=1, got {[it.get('run_count') for it in bad_rc]}"
                )

        # Filtered group_by=task (filter before group before paginate; run_count stays total task count)
        if any(it.get("status") == "succeeded" for it in enriched_ungrouped_items):
            gf_pages, gf_items, gf_errs = _paginate_runs_endpoint(
                requester,
                base_query={"group_by": "task", "status": "succeeded"},
                limit=1,
                record_payload=_record_payload,
            )
            grouped_errors.extend(gf_errs)
            gf_issues = validate_task_grouped_pages(
                gf_pages,
                all_ungrouped_runs=enriched_ungrouped_items,
                all_run_attempts=attempts_by_run,
                filter_predicate=lambda r: r.get("status") == "succeeded",
                ungrouped_has_explicit_task_ids=ungrouped_has_explicit_task_ids,
                expected_default_sort=True,
            )
            if gf_issues:
                grouped_errors.append(f"filtered group_by=task: {_format_issues(gf_issues)}")
            unfiltered_rc_by_tid = {
                str(it.get("task_id")): it.get("run_count") for it in grouped_items_lim1
            }
            for f_it in gf_items:
                f_tid = str(f_it.get("task_id"))
                if f_it.get("status") != "succeeded":
                    grouped_errors.append(
                        f"filtered group_by=task&status=succeeded leaked status={f_it.get('status')!r}"
                    )
                if f_tid in unfiltered_rc_by_tid and f_it.get("run_count") != unfiltered_rc_by_tid[f_tid]:
                    grouped_errors.append(
                        f"filtered group_by=task altered run_count for {f_tid!r}: "
                        f"{f_it.get('run_count')} != {unfiltered_rc_by_tid[f_tid]}"
                    )

        # Heuristic grouping by model must be rejected
        bad_grp_code, _, _ = requester.request("GET", "/api/v1/runs", query={"group_by": "model"})
        if bad_grp_code not in {400, 422}:
            grouped_errors.append(f"group_by=model expected 400/422 rejection, got {bad_grp_code}")

    if grouped_errors:
        checks.append(
            CheckResult("task_grouped_homepage_and_pagination", "FAIL", "; ".join(grouped_errors))
        )
    else:
        checks.append(
            CheckResult(
                "task_grouped_homepage_and_pagination",
                "PASS",
                (
                    f"Grouped {len(enriched_ungrouped_items)} runs into {len(grouped_items_lim1)} "
                    "task rows across limit=1/2, refresh, and filtered pagination"
                ),
            )
        )

    # 9. Task rounds expansion (GET /api/v1/runs?task_id=...) & detail/attempt drilldown
    rounds_errors: List[str] = []
    known_task_by_run: Dict[str, str] = {
        str(it["run_id"]): str(it["task_id"])
        for it in enriched_ungrouped_items
        if isinstance(it.get("task_id"), str) and it["task_id"].strip()
    }
    run_owners: Dict[str, List[str]] = {}
    task_summary_rows: List[Dict[str, Any]] = []
    total_grouped_run_count = 0

    for grp_item in grouped_items_lim1:
        tid = str(grp_item.get("task_id", ""))
        rep_rid = str(grp_item.get("run_id", ""))
        expected_rc = grp_item.get("run_count")
        if isinstance(expected_rc, int):
            total_grouped_run_count += expected_rc

        t_pages, t_items, t_errs = _paginate_runs_endpoint(
            requester,
            base_query={"task_id": tid},
            limit=1,
            record_payload=_record_payload,
        )
        rounds_errors.extend(t_errs)
        t_issues = validate_task_rounds_pages(
            t_pages,
            expected_task_id=tid,
            known_task_by_run_id=known_task_by_run or None,
            expected_run_count=expected_rc if isinstance(expected_rc, int) else None,
            expected_default_sort=True,
        )
        if t_issues:
            rounds_errors.append(f"task {tid!r}: {_format_issues(t_issues)}")

        if t_items and str(t_items[0].get("run_id")) != rep_rid:
            rounds_errors.append(
                f"task {tid!r} latest expanded run {t_items[0].get('run_id')!r} != "
                f"homepage representative {rep_rid!r}"
            )

        expanded_briefs: List[Dict[str, Any]] = []
        for exp_it in t_items:
            exp_rid = str(exp_it.get("run_id"))
            run_owners.setdefault(exp_rid, []).append(tid)
            expanded_briefs.append(
                {
                    "run_id": exp_rid,
                    "status": exp_it.get("status"),
                    "optimization_result": exp_it.get("optimization_result"),
                }
            )
            # Drill down via existing detail + attempts + events endpoints
            dr_code, dr_body, _ = requester.request(
                "GET", f"/api/v1/runs/{quote(exp_rid, safe='')}"
            )
            _record_payload(dr_body)
            if dr_code != 200 or not isinstance(dr_body, dict):
                rounds_errors.append(f"task {tid!r} drilldown {exp_rid!r}: detail HTTP {dr_code}")
                continue
            dr_issues = validate_run_detail_response(dr_body, requested_run_id=exp_rid)
            if dr_issues:
                rounds_errors.append(f"task {tid!r} drilldown {exp_rid!r}: {_format_issues(dr_issues)}")
                continue
            att_list = dr_body.get("attempts") or []
            if len(att_list) > 1:
                for att in att_list:
                    att_id = str(att["attempt_id"])
                    sa_code, sa_body, _ = requester.request(
                        "GET",
                        f"/api/v1/runs/{quote(exp_rid, safe='')}",
                        query={"attempt_id": att_id},
                    )
                    _record_payload(sa_body)
                    if sa_code != 200 or not isinstance(sa_body, dict):
                        rounds_errors.append(
                            f"task {tid!r} {exp_rid!r}/{att_id} switch HTTP {sa_code}"
                        )
                        continue
                    sa_issues = validate_run_detail_response(
                        sa_body, requested_run_id=exp_rid, requested_attempt_id=att_id
                    )
                    if sa_issues:
                        rounds_errors.append(
                            f"task {tid!r} {exp_rid!r}/{att_id}: {_format_issues(sa_issues)}"
                        )
                    ev_code, ev_body, _ = requester.request(
                        "GET",
                        f"/api/v1/runs/{quote(exp_rid, safe='')}/attempts/{quote(att_id, safe='')}/events",
                        query={"after_seq": 0, "limit": 2},
                    )
                    _record_payload(ev_body)
                    if ev_code not in {200, 410}:
                        rounds_errors.append(
                            f"task {tid!r} {exp_rid!r}/{att_id} events HTTP {ev_code}"
                        )

        task_summary_rows.append(
            {
                "task_id": tid,
                "run_count": expected_rc,
                "latest_run_id": rep_rid,
                "expanded_runs": expanded_briefs,
            }
        )

    # Disjoint complete partition check across all expanded tasks
    multi_owner_runs = {r: owners for r, owners in run_owners.items() if len(owners) > 1}
    if multi_owner_runs:
        rounds_errors.append(f"runs assigned to multiple tasks: {multi_owner_runs}")
    expected_run_set = {str(it["run_id"]) for it in enriched_ungrouped_items}
    if grouped_items_lim1 and set(run_owners.keys()) != expected_run_set:
        rounds_errors.append(
            f"expanded task partition {sorted(run_owners.keys())} != "
            f"ungrouped runs {sorted(expected_run_set)}"
        )
    if grouped_items_lim1 and total_grouped_run_count != len(enriched_ungrouped_items):
        rounds_errors.append(
            f"sum(run_count)={total_grouped_run_count} != ungrouped run count "
            f"{len(enriched_ungrouped_items)}"
        )

    unk_code, unk_body, _ = requester.request(
        "GET", "/api/v1/runs", query={"task_id": "NON_EXISTENT_TASK_QA_CHECK"}
    )
    _record_payload(unk_body)
    if unk_code != 200 or not isinstance(unk_body, dict) or unk_body.get("items") != [] or unk_body.get("next_cursor") is not None:
        rounds_errors.append(
            f"unknown task_id expected HTTP 200 with empty items, got {unk_code}: {unk_body!r}"
        )

    if rounds_errors:
        checks.append(
            CheckResult("task_rounds_expansion_and_drilldown", "FAIL", "; ".join(rounds_errors))
        )
    else:
        checks.append(
            CheckResult(
                "task_rounds_expansion_and_drilldown",
                "PASS",
                (
                    f"Expanded {len(task_summary_rows)} tasks across {len(run_owners)} runs "
                    "with attempt/event drilldown & partition checks"
                ),
            )
        )

    # 10. Anti-leakage + data_kind formal-acceptance gate across ALL observed responses
    leak_issues: List[ValidationIssue] = []
    for p in observed_payloads:
        leak_issues.extend(validate_anti_leakage(p))

    non_live_kinds = [dk for dk in sorted(observed_data_kinds) if dk != "live"]
    gate_failures: List[str] = []
    for p in observed_payloads:
        if isinstance(p, dict) and p.get("data_kind") in {"simulated", "replay"}:
            gate_issues = validate_formal_acceptance_eligibility(p)
            if not gate_issues:
                gate_failures.append("Non-live payload unexpectedly passed formal acceptance gate")

    if leak_issues or gate_failures:
        detail_msg = _format_issues(leak_issues)
        if gate_failures:
            detail_msg = (detail_msg + "; " if detail_msg else "") + "; ".join(gate_failures)
        checks.append(CheckResult("anti_leakage_and_data_kind_gate", "FAIL", detail_msg))
    else:
        gate_label = (
            f"BLOCKED_FROM_FORMAL_ACCEPTANCE (data_kind={non_live_kinds})"
            if non_live_kinds
            else f"ELIGIBLE_CANDIDATE (data_kind={sorted(observed_data_kinds)})"
        )
        checks.append(
            CheckResult(
                "anti_leakage_and_data_kind_gate",
                "PASS",
                f"Zero leakage across {len(observed_payloads)} responses; gate={gate_label}",
            )
        )

    pass_cnt = sum(1 for c in checks if c.status == "PASS")
    fail_cnt = sum(1 for c in checks if c.status == "FAIL")
    skip_cnt = sum(1 for c in checks if c.status == "SKIP")
    return {
        "mode_label": mode_label,
        "base_url": source_label,
        "source_label": source_label,
        "passed": fail_cnt == 0,
        "checks": [{"name": c.name, "status": c.status, "details": c.details} for c in checks],
        "summary": {"pass": pass_cnt, "fail": fail_cnt, "skip": skip_cnt},
        "observed_data_kinds": sorted(observed_data_kinds),
        "task_grouping_summary": {
            "ungrouped_run_count": len(enriched_ungrouped_items),
            "grouped_task_count": len(task_summary_rows),
            "tasks": task_summary_rows,
        },
    }


def run_http_acceptance(
    base_url: str,
    *,
    mode_label: str,
    timeout: float = 5.0,
    allow_missing_410_sample: bool = False,
) -> Dict[str, Any]:
    """Execute the shared acceptance suite over HTTP against a loopback monitoring service."""
    client = HttpJsonClient(base_url, timeout=timeout)
    return run_acceptance_checks(
        client,
        source_label=base_url,
        mode_label=mode_label,
        allow_missing_410_sample=allow_missing_410_sample,
    )


def run_replay_file_reconciliation(
    replay_path: str,
    *,
    task_map: Optional[Dict[str, str]] = None,
    task_names: Optional[Dict[str, str]] = None,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Reconcile an external replay bundle (input adaptation vs formal validation + HTTP sweep)."""
    raw_bundle = load_replay_bundle(replay_path)
    rec = reconcile_replay_bundle(raw_bundle, task_map=task_map, task_names=task_names)
    adapted = rec["adapted"]

    store = MockDataStore.from_adapted_replay_bundle(adapted.adapted_bundle)
    with MockMonitoringServer(store, host="127.0.0.1", port=0) as srv:
        http_report = run_http_acceptance(
            srv.base_url,
            mode_label="REPLAY FILE RECONCILIATION (local loopback mock — NOT formal live acceptance)",
            timeout=timeout,
            allow_missing_410_sample=True,
        )

    overall_passed = bool(rec["adapted_formal_validation"]["passed"]) and bool(
        http_report["passed"]
    )
    return {
        "mode_label": "EXTERNAL REPLAY RECONCILIATION (local external input — NOT formal live acceptance)",
        "passed": overall_passed,
        "input_adaptation": rec["input_adaptation"],
        "raw_formal_validation": rec["raw_formal_validation"],
        "adapted_formal_validation": rec["adapted_formal_validation"],
        "http_acceptance": http_report,
    }


def _print_http_report(report: Dict[str, Any]) -> None:
    print(f"=== {report['mode_label']} ===")
    print(f"Base URL: {report['base_url']}")
    print(f"Observed data_kind: {', '.join(report['observed_data_kinds']) or 'none'}")
    for c in report["checks"]:
        print(f"  [{c['status']}] {c['name']}: {c['details']}")
    tg = report.get("task_grouping_summary") or {}
    if tg:
        print(
            f"Task Grouping: ungrouped_runs={tg.get('ungrouped_run_count')}, "
            f"grouped_tasks={tg.get('grouped_task_count')}"
        )
        for row in tg.get("tasks", []):
            rounds_desc = ", ".join(
                f"{r['run_id']}(status={r['status']},opt={r['optimization_result']})"
                for r in row.get("expanded_runs", [])
            )
            print(
                f"  - task_id={row['task_id']} run_count={row['run_count']} "
                f"latest={row['latest_run_id']} rounds=[{rounds_desc}]"
            )
    s = report["summary"]
    print(f"Summary: PASS={s['pass']} FAIL={s['fail']} SKIP={s['skip']}")


def _print_replay_report(report: Dict[str, Any]) -> None:
    print(f"=== {report['mode_label']} ===")
    ia = report["input_adaptation"]
    print("\n--- 1. Input Adaptation Findings ---")
    print(
        f"  run_count={ia['run_count']}, total_event_count={ia['total_event_count']}, "
        f"data_kind={ia['data_kind']}, acceptance_eligible={ia['acceptance_eligible']}, "
        f"task_map_applied={ia.get('task_map_applied', False)}"
    )
    print(f"  raw_run_order={ia['run_ids_raw']}")
    print(f"  adapted_run_order={ia['run_ids_adapted']}")
    print(f"  per_attempt_event_counts={ia['per_attempt_event_counts']}")
    for f in ia["findings"]:
        print(f"  [ADAPT:{f['code']}] {f['path']}: {f['message']}")

    rv = report["raw_formal_validation"]
    print("\n--- 2. Raw Unadapted Formal Validation ---")
    print(f"  passed={rv['passed']}, issue_count={rv['issue_count']}, codes={rv['issue_codes']}")
    for iss in rv["issues"][:10]:
        print(f"  [RAW_ISSUE:{iss['code']}] {iss['path']}: {iss['message']}")

    av = report["adapted_formal_validation"]
    print("\n--- 3. Adapted Formal v0 Validation ---")
    print(f"  passed={av['passed']}, contract_issue_count={av['contract_issue_count']}")
    print(f"  contiguous_events_ok={av['contiguous_events_ok']}")
    print(
        f"  formal_acceptance_blocked={av['formal_acceptance_blocked']} "
        f"(codes={av['formal_gate_codes']})"
    )
    print(f"  failure_reason_non_conflation={av['failure_reason_non_conflation']}")
    print(f"  offline_batch_unmeasured_latency={av['offline_batch_unmeasured_latency']}")
    print(f"  vision_dual_timing_boundaries={av['vision_dual_timing_boundaries']}")
    for iss in av["contract_issues"]:
        print(f"  [ADAPTED_ISSUE:{iss['code']}] {iss['path']}: {iss['message']}")

    print("\n--- 4. Loopback HTTP Verification of Adapted Bundle ---")
    _print_http_report(report["http_acceptance"])


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify myInfra v0 monitoring API contract, replay, task grouping, and isolation."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--self-test",
        action="store_true",
        help="Start loopback mock server with labeled fixtures and run full acceptance checks.",
    )
    group.add_argument(
        "--base-url",
        help="Target loopback monitoring service URL, e.g. http://127.0.0.1:8000",
    )
    group.add_argument(
        "--replay-file",
        help="Path to an external local replay bundle JSON to adapt and validate.",
    )
    parser.add_argument(
        "--task-map",
        default=None,
        help=(
            "Optional external run_id=task_id mapping pairs (comma-separated) applied in memory "
            "with --replay-file."
        ),
    )
    parser.add_argument(
        "--task-map-file",
        default=None,
        help="Optional local JSON file mapping run_id -> task_id applied in memory with --replay-file.",
    )
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")

    args = parser.parse_args(argv)

    if (args.task_map or args.task_map_file) and not args.replay_file:
        parser.error("--task-map and --task-map-file are only supported together with --replay-file")

    if args.self_test:
        with MockMonitoringServer(host="127.0.0.1", port=0) as srv:
            report = run_http_acceptance(
                srv.base_url,
                mode_label="SELF-TEST (simulated/replay mock — NOT formal live acceptance)",
                timeout=args.timeout,
                allow_missing_410_sample=False,
            )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_http_report(report)
        return 0 if report["passed"] else 1

    if args.base_url:
        report = run_http_acceptance(
            args.base_url,
            mode_label="EXTERNAL LOCAL SERVICE (loopback verification)",
            timeout=args.timeout,
            allow_missing_410_sample=True,
        )
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2))
        else:
            _print_http_report(report)
        return 0 if report["passed"] else 1

    task_map: Dict[str, str] = {}
    task_names: Dict[str, str] = {}
    if args.task_map_file:
        file_map, file_names = load_task_map_file(args.task_map_file)
        task_map.update(file_map)
        task_names.update(file_names)
    if args.task_map:
        cli_map = parse_task_map_spec(args.task_map)
        for rid, tid in cli_map.items():
            if rid in task_map and task_map[rid] != tid:
                parser.error(
                    f"Conflicting task mapping for run_id={rid!r}: "
                    f"--task-map-file={task_map[rid]!r} vs --task-map={tid!r}"
                )
            task_map[rid] = tid

    report = run_replay_file_reconciliation(
        args.replay_file,
        task_map=task_map or None,
        task_names=task_names or None,
        timeout=args.timeout,
    )
    if args.json:
        serializable = {k: v for k, v in report.items()}
        print(json.dumps(serializable, ensure_ascii=False, indent=2, default=str))
    else:
        _print_replay_report(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
