"""Standalone CLI acceptance verifier for local monitoring services and external replay bundles."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener

if __package__:
    from .mock_server import MockDataStore, MockMonitoringServer
    from .replay import CursorExpiredError, RunMonitorStore
    from .replay_adapter import load_replay_bundle, reconcile_replay_bundle
    from .validators import (
        ValidationIssue,
        loads_strict_json,
        validate_anti_leakage,
        validate_events_response,
        validate_formal_acceptance_eligibility,
        validate_run_detail_response,
        validate_runs_list_response,
    )
else:
    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from mock_server import MockDataStore, MockMonitoringServer
    from replay import CursorExpiredError, RunMonitorStore
    from replay_adapter import load_replay_bundle, reconcile_replay_bundle
    from validators import (
        ValidationIssue,
        loads_strict_json,
        validate_anti_leakage,
        validate_events_response,
        validate_formal_acceptance_eligibility,
        validate_run_detail_response,
        validate_runs_list_response,
    )


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # PASS | FAIL | SKIP
    details: str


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


def run_http_acceptance(
    base_url: str,
    *,
    mode_label: str,
    timeout: float = 5.0,
    allow_missing_410_sample: bool = False,
) -> Dict[str, Any]:
    """Execute the 8-part read-only v0 HTTP contract and replay acceptance checks."""
    client = HttpJsonClient(base_url, timeout=timeout)
    checks: List[CheckResult] = []
    observed_payloads: List[Any] = []
    observed_data_kinds: Set[str] = set()

    def _record_payload(payload: Any) -> None:
        if payload is not None:
            observed_payloads.append(payload)
            if isinstance(payload, dict) and isinstance(payload.get("data_kind"), str):
                observed_data_kinds.add(payload["data_kind"])

    # 1. GET /api/v1/runs contract + default ordering
    code, runs_payload, _ = client.request("GET", "/api/v1/runs")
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
            "base_url": base_url,
            "passed": False,
            "checks": [{"name": c.name, "status": c.status, "details": c.details} for c in checks],
            "summary": {"pass": 0, "fail": 1, "skip": 0},
            "observed_data_kinds": sorted(observed_data_kinds),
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

    all_items: List[Dict[str, Any]] = list(runs_payload.get("items", []))

    # 2. Pagination & filters
    paginated_ids: List[str] = []
    cursor: Optional[str] = ""
    pagination_errors: List[str] = []
    seen_cursors: Set[str] = set()
    for _ in range(100):
        q_params: Dict[str, Any] = {"limit": 2}
        if cursor:
            q_params["cursor"] = cursor
        p_code, p_body, _ = client.request("GET", "/api/v1/runs", query=q_params)
        _record_payload(p_body)
        if p_code != 200 or not isinstance(p_body, dict):
            pagination_errors.append(f"pagination HTTP {p_code}")
            break
        p_issues = validate_runs_list_response(p_body, expected_default_sort=True)
        if p_issues:
            pagination_errors.append(_format_issues(p_issues))
            break
        for it in p_body["items"]:
            paginated_ids.append(str(it["run_id"]))
        nxt = p_body.get("next_cursor")
        if nxt is None:
            break
        if nxt in seen_cursors:
            pagination_errors.append(f"cursor loop detected at {nxt!r}")
            break
        seen_cursors.add(nxt)
        cursor = nxt

    expected_ids = [str(it["run_id"]) for it in all_items]
    if len(paginated_ids) != len(set(paginated_ids)):
        pagination_errors.append(f"duplicate run_id across pages: {paginated_ids}")
    if len(expected_ids) <= 50 and paginated_ids != expected_ids:
        pagination_errors.append(
            f"paginated run_ids {paginated_ids} != single-page default list {expected_ids}"
        )

    # Filter & invalid param checks on /runs
    for bad_q in ({"limit": -1}, {"limit": "abc"}, {"cursor": "invalid_cursor_token"}):
        b_code, _, _ = client.request("GET", "/api/v1/runs", query=bad_q)
        if b_code != 400:
            pagination_errors.append(f"expected 400 for query={bad_q}, got {b_code}")

    if all_items:
        sample_type = all_items[0].get("type")
        f_code, f_body, _ = client.request("GET", "/api/v1/runs", query={"type": sample_type})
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
                f"Paginated {len(paginated_ids)} runs with limit=2, filters & 400 checks passed",
            )
        )

    # 3. Detail & attempt selection across all runs
    detail_errors: List[str] = []
    details_by_run: Dict[str, Dict[str, Any]] = {}
    attempts_to_fetch: List[Tuple[str, str, Optional[str], Optional[str], int, bool]] = []

    for item in all_items:
        rid = str(item["run_id"])
        r_code, r_detail, _ = client.request("GET", f"/api/v1/runs/{quote(rid, safe='')}")
        _record_payload(r_detail)
        if r_code != 200 or not isinstance(r_detail, dict):
            detail_errors.append(f"{rid}: detail HTTP {r_code}")
            continue
        d_issues = validate_run_detail_response(r_detail, requested_run_id=rid)
        if d_issues:
            detail_errors.append(f"{rid}: {_format_issues(d_issues)}")
            continue
        details_by_run[rid] = r_detail
        run_modality = r_detail["summary"].get("modality")
        run_type = r_detail["summary"].get("type")

        for att in r_detail.get("attempts", []):
            aid = str(att["attempt_id"])
            a_code, a_detail, _ = client.request(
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

    # 4. Events pagination & backfill reconciliation
    events_errors: List[str] = []
    expired_window_candidates: List[Tuple[str, str, int, Optional[str], Optional[str]]] = []
    backfilled_count = 0

    for rid, aid, run_modality, run_type, _last_seq, _ in attempts_to_fetch:
        full_events: List[Dict[str, Any]] = []
        after_seq = 0
        first_avail_seen: Optional[int] = None
        sealed_seen = False

        for _ in range(100):
            ev_code, ev_body, _ = client.request(
                "GET",
                f"/api/v1/runs/{quote(rid, safe='')}/attempts/{quote(aid, safe='')}/events",
                query={"after_seq": after_seq, "limit": 2},
            )
            _record_payload(ev_body)
            if ev_code == 410 and isinstance(ev_body, dict) and isinstance(
                ev_body.get("first_available_seq"), int
            ):
                first_avail = ev_body["first_available_seq"]
                expired_window_candidates.append((rid, aid, first_avail, run_modality, run_type))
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

        # Midpoint backfill check via RunMonitorStore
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
                c_code, c_body, _ = client.request(
                    "GET",
                    f"/api/v1/runs/{quote(f_rid, safe='')}/attempts/{quote(f_aid, safe='')}/events",
                    query={"after_seq": f_after, "limit": min(f_limit, 2)},
                )
                if c_code == 410 and isinstance(c_body, dict):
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

    # 5. 410 expired cursor recovery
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
        exp_code, exp_body, _ = client.request(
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
            store = RunMonitorStore()

            def _fetch_410(
                f_rid: str, f_aid: str, f_after: int, f_limit: int
            ) -> Dict[str, Any]:
                c_code, c_body, _ = client.request(
                    "GET",
                    f"/api/v1/runs/{quote(f_rid, safe='')}/attempts/{quote(f_aid, safe='')}/events",
                    query={"after_seq": f_after, "limit": f_limit},
                )
                if c_code == 410 and isinstance(c_body, dict):
                    raise CursorExpiredError(
                        "410 cursor expired",
                        first_available_seq=c_body.get("first_available_seq"),
                        last_seq=c_body.get("last_seq"),
                    )
                if c_code != 200 or not isinstance(c_body, dict):
                    raise RuntimeError(f"Unexpected status {c_code}")
                return c_body

            def _detail_fetch(d_rid: str, d_aid: str) -> Dict[str, Any]:
                d_code, d_body, _ = client.request(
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
            if expected_gap not in rec_state.detected_gaps() or not rec_state.ordered_events():
                checks.append(
                    CheckResult(
                        "expired_cursor_410_recovery",
                        "FAIL",
                        f"410 recovery missing expected gap {expected_gap}: {rec_state.detected_gaps()}",
                    )
                )
            else:
                checks.append(
                    CheckResult(
                        "expired_cursor_410_recovery",
                        "PASS",
                        f"{e_rid}/{e_aid} returned 410, reloaded detail, marked gap {expected_gap}, and recovered {len(rec_state.ordered_events())} events",
                    )
                )

    # 6. Error handling (400 / 404 / cross-run / traversal)
    err_failures: List[str] = []
    c404, _, _ = client.request("GET", "/api/v1/runs/NON_EXISTENT_RUN_QA_CHECK")
    if c404 != 404:
        err_failures.append(f"unknown run_id expected 404, got {c404}")
    if all_items:
        sample_rid = str(all_items[0]["run_id"])
        c_att, _, _ = client.request(
            "GET",
            f"/api/v1/runs/{quote(sample_rid, safe='')}/attempts/WRONG_ATTEMPT_ID/events",
        )
        if c_att != 404:
            err_failures.append(f"cross-run attempt mismatch expected 404, got {c_att}")
        c_neg, _, _ = client.request(
            "GET",
            f"/api/v1/runs/{quote(sample_rid, safe='')}/attempts/{quote(str(all_items[0]['attempt_id']), safe='')}/events",
            query={"after_seq": -1},
        )
        if c_neg != 400:
            err_failures.append(f"after_seq=-1 expected 400, got {c_neg}")
        c_lim, _, _ = client.request(
            "GET",
            f"/api/v1/runs/{quote(sample_rid, safe='')}/attempts/{quote(str(all_items[0]['attempt_id']), safe='')}/events",
            query={"limit": 0},
        )
        if c_lim != 400:
            err_failures.append(f"limit=0 expected 400, got {c_lim}")

    for trav_path in ("/api/v1/runs/../../etc/passwd", "/api/v1/runs/%2e%2e%2fetc%2fpasswd"):
        t_code, _, t_raw = client.request("GET", trav_path)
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
        w_code, _, _ = client.request(method, "/api/v1/runs")
        if w_code not in {403, 405}:
            ro_failures.append(f"{method} /api/v1/runs returned {w_code} (expected 403/405)")
    act_code, _, _ = client.request("GET", "/api/v1/runs", query={"action": "cancel"})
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

    # 8. Anti-leakage + data_kind formal-acceptance gate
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
        "base_url": base_url,
        "passed": fail_cnt == 0,
        "checks": [{"name": c.name, "status": c.status, "details": c.details} for c in checks],
        "summary": {"pass": pass_cnt, "fail": fail_cnt, "skip": skip_cnt},
        "observed_data_kinds": sorted(observed_data_kinds),
    }


def run_replay_file_reconciliation(
    replay_path: str,
    *,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Reconcile an external replay bundle (input adaptation vs formal validation + HTTP sweep)."""
    raw_bundle = load_replay_bundle(replay_path)
    rec = reconcile_replay_bundle(raw_bundle)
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
    s = report["summary"]
    print(f"Summary: PASS={s['pass']} FAIL={s['fail']} SKIP={s['skip']}")


def _print_replay_report(report: Dict[str, Any]) -> None:
    print(f"=== {report['mode_label']} ===")
    ia = report["input_adaptation"]
    print("\n--- 1. Input Adaptation Findings ---")
    print(
        f"  run_count={ia['run_count']}, total_event_count={ia['total_event_count']}, "
        f"data_kind={ia['data_kind']}, acceptance_eligible={ia['acceptance_eligible']}"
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
        description="Verify myInfra v0 monitoring API contract, replay, and isolation."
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
    parser.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout in seconds.")
    parser.add_argument("--json", action="store_true", help="Emit JSON report.")

    args = parser.parse_args(argv)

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

    report = run_replay_file_reconciliation(args.replay_file, timeout=args.timeout)
    if args.json:
        serializable = {k: v for k, v in report.items()}
        print(json.dumps(serializable, ensure_ascii=False, indent=2, default=str))
    else:
        _print_replay_report(report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
