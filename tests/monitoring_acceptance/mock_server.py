"""Loopback-only stdlib HTTP server serving labeled fixtures or adapted replay bundles."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qs, unquote, urlencode, urlparse

if __package__:
    from .replay import parse_jsonl_with_recovery
    from .validators import (
        SCHEMA_VERSION,
        canonicalize_final_result_verdict,
        dumps_strict_json,
        loads_strict_json,
        parse_iso8601_utc,
    )
else:
    import sys

    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from replay import parse_jsonl_with_recovery
    from validators import (
        SCHEMA_VERSION,
        canonicalize_final_result_verdict,
        dumps_strict_json,
        loads_strict_json,
        parse_iso8601_utc,
    )


DEFAULT_FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
_WRITE_ACTION_KEYS = frozenset({"action", "cancel", "restart", "mutate", "write", "delete"})


@dataclass
class _StoredAttempt:
    attempt_id: str
    summary: Dict[str, Any]
    resumed_from: Optional[Dict[str, Any]]
    first_available_seq: int
    last_seq: int
    sealed: bool
    final_result: Optional[Dict[str, Any]]
    events: List[Dict[str, Any]]
    extra_selected_fields: Dict[str, Any]


@dataclass
class _StoredRun:
    run_id: str
    data_kind: str
    current_attempt_id: str
    attempts_order: List[str]
    attempts_by_id: Dict[str, _StoredAttempt]
    upstream_meta: Optional[Dict[str, Any]] = None
    explicit_task_id: Optional[str] = None
    task_name: Optional[str] = None


def _sort_key_for_summary(summary: Dict[str, Any]) -> Tuple[float, str]:
    updated = summary.get("updated_at")
    ts_epoch = 0.0
    if isinstance(updated, str):
        try:
            ts_epoch = parse_iso8601_utc(updated).timestamp()
        except ValueError:
            ts_epoch = 0.0
    return (ts_epoch, str(summary.get("run_id", "")))


class MockDataStore:
    """In-memory read-only data store for the loopback monitoring mock server."""

    def __init__(self, runs: Dict[str, _StoredRun], *, default_list_data_kind: str = "simulated") -> None:
        self._runs = runs
        self._default_list_data_kind = default_list_data_kind
        self._effective_task_id_by_run: Dict[str, str] = {}
        self._task_name_by_task_id: Dict[str, str] = {}
        self._total_run_count_by_task_id: Dict[str, int] = {}

        explicit_ids: Set[str] = {
            run.explicit_task_id.strip()
            for run in runs.values()
            if isinstance(run.explicit_task_id, str) and run.explicit_task_id.strip()
        }
        used_fallbacks: Set[str] = set()
        for rid in sorted(runs.keys()):
            run = runs[rid]
            if isinstance(run.explicit_task_id, str) and run.explicit_task_id.strip():
                tid = run.explicit_task_id.strip()
            else:
                # Collision-free fallback task_id when source omits explicit task_id.
                tid = f"standalone:{rid}"
                suffix = 1
                while tid in explicit_ids or tid in used_fallbacks:
                    tid = f"standalone:{rid}~{suffix}"
                    suffix += 1
                used_fallbacks.add(tid)
            self._effective_task_id_by_run[rid] = tid
            self._total_run_count_by_task_id[tid] = self._total_run_count_by_task_id.get(tid, 0) + 1
            if isinstance(run.task_name, str) and run.task_name.strip():
                self._task_name_by_task_id.setdefault(tid, run.task_name.strip())

    @classmethod
    def from_fixtures_dir(cls, fixtures_dir: Optional[Path] = None) -> "MockDataStore":
        root = Path(fixtures_dir) if fixtures_dir is not None else DEFAULT_FIXTURES_DIR
        catalog_path = root / "positive_runs.json"
        catalog = loads_strict_json(catalog_path.read_text(encoding="utf-8"))
        runs: Dict[str, _StoredRun] = {}

        for run_entry in catalog["runs"]:
            rid = run_entry["run_id"]
            data_kind = run_entry["data_kind"]
            current_att = run_entry["current_attempt_id"]
            entry_tid = run_entry.get("task_id")
            entry_tname = run_entry.get("task_name")
            order: List[str] = []
            attempts_by_id: Dict[str, _StoredAttempt] = {}
            for att in run_entry["attempts"]:
                aid = att["attempt_id"]
                order.append(aid)
                ev_path = root / att["events_file"]
                parsed = parse_jsonl_with_recovery(ev_path.read_text(encoding="utf-8"))
                att_summary = copy.deepcopy(att["summary"])
                if entry_tid is not None and att_summary.get("task_id") is None:
                    att_summary["task_id"] = entry_tid
                if entry_tname is not None and att_summary.get("task_name") is None:
                    att_summary["task_name"] = entry_tname
                final_res = copy.deepcopy(att.get("final_result"))
                if isinstance(final_res, dict):
                    canonicalize_final_result_verdict(final_res)
                attempts_by_id[aid] = _StoredAttempt(
                    attempt_id=aid,
                    summary=att_summary,
                    resumed_from=copy.deepcopy(att.get("resumed_from")),
                    first_available_seq=int(att.get("first_available_seq", 1)),
                    last_seq=int(att["last_seq"]),
                    sealed=bool(att["sealed"]),
                    final_result=final_res,
                    events=parsed.events,
                    extra_selected_fields={},
                )
            cur_summary = attempts_by_id[current_att].summary
            explicit_tid = entry_tid if entry_tid is not None else cur_summary.get("task_id")
            task_name = entry_tname if entry_tname is not None else cur_summary.get("task_name")
            runs[rid] = _StoredRun(
                run_id=rid,
                data_kind=data_kind,
                current_attempt_id=current_att,
                attempts_order=order,
                attempts_by_id=attempts_by_id,
                explicit_task_id=explicit_tid if isinstance(explicit_tid, str) else None,
                task_name=task_name if isinstance(task_name, str) else None,
            )

        return cls(runs, default_list_data_kind=catalog.get("data_kind", "simulated"))

    @classmethod
    def from_adapted_replay_bundle(cls, adapted_bundle: Dict[str, Any]) -> "MockDataStore":
        runs_list = adapted_bundle.get("runs_list") or {}
        run_details = adapted_bundle.get("run_details") or {}
        attempt_events = adapted_bundle.get("attempt_events") or {}
        default_dk = str(adapted_bundle.get("data_kind") or "replay")

        upstream_by_run: Dict[str, Optional[Dict[str, Any]]] = {}
        list_item_by_run: Dict[str, Dict[str, Any]] = {}
        for item in runs_list.get("items", []):
            if isinstance(item, dict) and isinstance(item.get("run_id"), str):
                upstream_by_run[item["run_id"]] = copy.deepcopy(item.get("upstream_meta"))
                list_item_by_run[item["run_id"]] = item

        runs: Dict[str, _StoredRun] = {}
        for rid, detail in run_details.items():
            if not isinstance(detail, dict):
                continue
            summary = copy.deepcopy(detail["summary"])
            list_item = list_item_by_run.get(rid) or {}
            list_tid = list_item.get("task_id")
            sum_tid = summary.get("task_id")
            if list_tid is not None and sum_tid is not None and list_tid != sum_tid:
                raise ValueError(
                    f"Conflicting task_id for run {rid!r}: runs_list={list_tid!r} vs summary={sum_tid!r}"
                )
            explicit_tid = sum_tid if sum_tid is not None else list_tid
            if explicit_tid is not None and summary.get("task_id") is None:
                summary["task_id"] = explicit_tid

            list_tname = list_item.get("task_name")
            sum_tname = summary.get("task_name")
            task_name = sum_tname if sum_tname is not None else list_tname
            if task_name is not None and summary.get("task_name") is None:
                summary["task_name"] = task_name

            final_res_raw = detail.get("final_result")
            if isinstance(final_res_raw, dict):
                canonicalize_final_result_verdict(final_res_raw)

            sel_id = str(detail.get("selected_attempt_id") or summary["attempt_id"])
            current_att = str(summary["attempt_id"])
            dk = str(detail.get("data_kind") or default_dk)
            selected = copy.deepcopy(detail.get("selected") or {})
            extra_selected: Dict[str, Any] = {}
            for k, v in selected.items():
                if k not in summary and k not in {"last_seq", "resumed_from"}:
                    extra_selected[k] = v

            order: List[str] = []
            attempts_by_id: Dict[str, _StoredAttempt] = {}
            for att_meta in detail.get("attempts", []):
                aid = str(att_meta["attempt_id"])
                order.append(aid)
                ev_key = f"{rid}/{aid}"
                ev_payload = attempt_events.get(ev_key) or {}
                events = copy.deepcopy(ev_payload.get("events", []))
                att_summary = copy.deepcopy(summary)
                att_summary["attempt_id"] = aid
                if "status" in att_meta:
                    att_summary["status"] = att_meta["status"]
                attempts_by_id[aid] = _StoredAttempt(
                    attempt_id=aid,
                    summary=att_summary,
                    resumed_from=copy.deepcopy(att_meta.get("resumed_from")),
                    first_available_seq=int(ev_payload.get("first_available_seq", 1)),
                    last_seq=int(att_meta.get("last_seq", ev_payload.get("last_seq", len(events)))),
                    sealed=bool(ev_payload.get("sealed", True)),
                    final_result=copy.deepcopy(final_res_raw)
                    if aid == sel_id
                    else None,
                    events=events,
                    extra_selected_fields=copy.deepcopy(extra_selected) if aid == sel_id else {},
                )

            runs[rid] = _StoredRun(
                run_id=rid,
                data_kind=dk,
                current_attempt_id=current_att,
                attempts_order=order or [current_att],
                attempts_by_id=attempts_by_id,
                upstream_meta=upstream_by_run.get(rid),
                explicit_task_id=explicit_tid if isinstance(explicit_tid, str) else None,
                task_name=task_name if isinstance(task_name, str) else None,
            )

        return cls(runs, default_list_data_kind=default_dk)

    def query_runs(self, params: Dict[str, List[str]]) -> Tuple[int, Dict[str, Any]]:
        sort_param = params.get("sort", ["-updated_at"])[0]
        if sort_param not in {"-updated_at", "updated_at"}:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": self._default_list_data_kind,
                "error": "invalid_sort",
                "message": "sort must be -updated_at or updated_at",
            }

        group_by = params.get("group_by", [""])[0].strip()
        if group_by not in {"", "task"}:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": self._default_list_data_kind,
                "error": "invalid_group_by",
                "message": "group_by must be empty or 'task'",
            }

        limit_raw = params.get("limit", ["50"])[0]
        try:
            limit = int(limit_raw)
        except ValueError:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": self._default_list_data_kind,
                "error": "invalid_limit",
                "message": "limit must be an integer",
            }
        if limit < 1 or limit > 1000:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": self._default_list_data_kind,
                "error": "invalid_limit",
                "message": "limit must be between 1 and 1000",
            }

        cursor_raw = params.get("cursor", [""])[0]
        offset = 0
        if cursor_raw:
            if not cursor_raw.startswith("offset:"):
                return 400, {
                    "schema_version": SCHEMA_VERSION,
                    "data_kind": self._default_list_data_kind,
                    "error": "invalid_cursor",
                    "message": "Malformed cursor token",
                }
            try:
                offset = int(cursor_raw.split(":", 1)[1])
            except ValueError:
                return 400, {
                    "schema_version": SCHEMA_VERSION,
                    "data_kind": self._default_list_data_kind,
                    "error": "invalid_cursor",
                    "message": "Malformed cursor offset",
                }
            if offset < 0:
                return 400, {
                    "schema_version": SCHEMA_VERSION,
                    "data_kind": self._default_list_data_kind,
                    "error": "invalid_cursor",
                    "message": "Negative cursor offset",
                }

        q_filter = params.get("q", [""])[0].strip().lower()
        type_filter = params.get("type", [""])[0].strip()
        status_filter = params.get("status", [""])[0].strip()
        freshness_filter = params.get("freshness", [""])[0].strip()
        task_id_filter = params.get("task_id", [""])[0].strip()

        filtered_entries: List[Tuple[Dict[str, Any], str]] = []
        data_kinds_in_view = set()
        for run in self._runs.values():
            eff_tid = self._effective_task_id_by_run[run.run_id]
            if task_id_filter and eff_tid != task_id_filter:
                continue
            cur_att = run.attempts_by_id[run.current_attempt_id]
            s = copy.deepcopy(cur_att.summary)
            if run.upstream_meta is not None:
                s["upstream_meta"] = copy.deepcopy(run.upstream_meta)

            if type_filter and s.get("type") != type_filter:
                continue
            if status_filter and s.get("status") != status_filter:
                continue
            if freshness_filter and s.get("freshness") != freshness_filter:
                continue
            if q_filter:
                haystack = " ".join(
                    [
                        str(s.get("run_id", "")),
                        str(s.get("model", "")),
                        str(s.get("phase", "")),
                        str(run.explicit_task_id or ""),
                        str(run.task_name or ""),
                    ]
                ).lower()
                if q_filter not in haystack:
                    continue
            filtered_entries.append((s, eff_tid))
            data_kinds_in_view.add(run.data_kind)

        if group_by == "task":
            grouped_by_tid: Dict[str, List[Dict[str, Any]]] = {}
            for s, eff_tid in filtered_entries:
                grouped_by_tid.setdefault(eff_tid, []).append(s)

            summaries = []
            for tid, group_items in grouped_by_tid.items():
                rep = copy.deepcopy(max(group_items, key=_sort_key_for_summary))
                rep["task_id"] = tid
                rep["run_count"] = self._total_run_count_by_task_id[tid]
                if tid in self._task_name_by_task_id:
                    rep["task_name"] = self._task_name_by_task_id[tid]
                summaries.append(rep)
        else:
            summaries = []
            for s, eff_tid in filtered_entries:
                if task_id_filter:
                    s["task_id"] = eff_tid
                    if eff_tid in self._task_name_by_task_id:
                        s["task_name"] = self._task_name_by_task_id[eff_tid]
                summaries.append(s)

        reverse_sort = sort_param == "-updated_at"
        summaries.sort(key=_sort_key_for_summary, reverse=reverse_sort)

        page = summaries[offset : offset + limit]
        next_cursor: Optional[str] = None
        if offset + limit < len(summaries):
            next_cursor = f"offset:{offset + limit}"

        resp_data_kind = (
            next(iter(data_kinds_in_view))
            if len(data_kinds_in_view) == 1
            else self._default_list_data_kind
        )
        return 200, {
            "schema_version": SCHEMA_VERSION,
            "data_kind": resp_data_kind,
            "items": page,
            "next_cursor": next_cursor,
        }

    def get_run_detail(
        self, run_id: str, attempt_id: Optional[str] = None
    ) -> Tuple[int, Dict[str, Any]]:
        run = self._runs.get(run_id)
        if run is None:
            return 404, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": self._default_list_data_kind,
                "error": "run_not_found",
                "message": "Requested run_id does not exist",
            }

        selected_id = attempt_id if attempt_id else run.current_attempt_id
        selected_att = run.attempts_by_id.get(selected_id)
        if selected_att is None:
            return 404, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": run.data_kind,
                "error": "attempt_not_found",
                "message": "Requested attempt_id does not belong to this run_id",
            }

        current_att = run.attempts_by_id[run.current_attempt_id]
        attempts_list = []
        for aid in run.attempts_order:
            att = run.attempts_by_id[aid]
            attempts_list.append(
                {
                    "attempt_id": att.attempt_id,
                    "status": att.summary["status"],
                    "last_seq": att.last_seq,
                    "resumed_from": copy.deepcopy(att.resumed_from),
                }
            )

        selected_payload = copy.deepcopy(selected_att.summary)
        selected_payload["last_seq"] = selected_att.last_seq
        selected_payload["resumed_from"] = copy.deepcopy(selected_att.resumed_from)
        for k, v in selected_att.extra_selected_fields.items():
            selected_payload[k] = copy.deepcopy(v)

        return 200, {
            "schema_version": SCHEMA_VERSION,
            "data_kind": run.data_kind,
            "summary": copy.deepcopy(current_att.summary),
            "attempts": attempts_list,
            "selected_attempt_id": selected_id,
            "selected": selected_payload,
            "final_result": copy.deepcopy(selected_att.final_result),
        }

    def get_attempt_events(
        self, run_id: str, attempt_id: str, params: Dict[str, List[str]]
    ) -> Tuple[int, Dict[str, Any]]:
        run = self._runs.get(run_id)
        if run is None:
            return 404, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": self._default_list_data_kind,
                "error": "run_not_found",
                "message": "Requested run_id does not exist",
            }
        att = run.attempts_by_id.get(attempt_id)
        if att is None:
            return 404, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": run.data_kind,
                "error": "attempt_not_found",
                "message": "Requested attempt_id does not belong to this run_id",
            }

        after_seq_raw = params.get("after_seq", ["0"])[0]
        try:
            after_seq = int(after_seq_raw)
        except ValueError:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": run.data_kind,
                "error": "invalid_after_seq",
                "message": "after_seq must be a non-negative integer",
            }
        if after_seq < 0:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": run.data_kind,
                "error": "invalid_after_seq",
                "message": "after_seq must be >= 0",
            }

        limit_raw = params.get("limit", ["200"])[0]
        try:
            limit = int(limit_raw)
        except ValueError:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": run.data_kind,
                "error": "invalid_limit",
                "message": "limit must be a positive integer",
            }
        if limit < 1 or limit > 1000:
            return 400, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": run.data_kind,
                "error": "invalid_limit",
                "message": "limit must be between 1 and 1000",
            }

        if after_seq < att.first_available_seq - 1:
            return 410, {
                "schema_version": SCHEMA_VERSION,
                "data_kind": run.data_kind,
                "error": "cursor_expired",
                "message": (
                    f"Cursor after_seq={after_seq} precedes retained window starting at "
                    f"first_available_seq={att.first_available_seq}"
                ),
                "first_available_seq": att.first_available_seq,
                "last_seq": att.last_seq,
            }

        matching = [copy.deepcopy(ev) for ev in att.events if int(ev["seq"]) > after_seq]
        matching.sort(key=lambda ev: int(ev["seq"]))
        page = matching[:limit]
        has_more = len(matching) > limit
        next_after_seq = int(page[-1]["seq"]) if page else after_seq

        return 200, {
            "schema_version": SCHEMA_VERSION,
            "data_kind": run.data_kind,
            "events": page,
            "first_available_seq": att.first_available_seq,
            "last_seq": att.last_seq,
            "next_after_seq": next_after_seq,
            "has_more": has_more,
            "sealed": att.sealed,
        }


def _has_path_traversal(raw_path: str) -> bool:
    lower = raw_path.lower()
    if ".." in raw_path or "%2e" in lower or "\\" in raw_path or "\x00" in raw_path:
        return True
    decoded = unquote(raw_path)
    if ".." in decoded or "\\" in decoded or "\x00" in decoded:
        return True
    return False


def dispatch_store_request(
    store: MockDataStore, method: str, raw_target: str
) -> Tuple[int, Dict[str, Any], Dict[str, str]]:
    """Route a read-only monitoring request against MockDataStore without HTTP transport."""
    method_upper = method.upper()
    if method_upper not in {"GET", "HEAD"}:
        return (
            405,
            {
                "schema_version": SCHEMA_VERSION,
                "data_kind": store._default_list_data_kind,
                "error": "method_not_allowed",
                "message": "Monitoring API is strictly read-only",
            },
            {"Allow": "GET, HEAD"},
        )

    parsed = urlparse(raw_target)
    if _has_path_traversal(parsed.path):
        return (
            400,
            {
                "schema_version": SCHEMA_VERSION,
                "data_kind": store._default_list_data_kind,
                "error": "invalid_path",
                "message": "Invalid path characters rejected",
            },
            {},
        )

    params = parse_qs(parsed.query, keep_blank_values=True)
    for key in params.keys():
        if key.lower() in _WRITE_ACTION_KEYS:
            return (
                400,
                {
                    "schema_version": SCHEMA_VERSION,
                    "data_kind": store._default_list_data_kind,
                    "error": "readonly_violation",
                    "message": "Mutation/control parameters are forbidden",
                },
                {},
            )

    segments = [unquote(seg) for seg in parsed.path.split("/") if seg]
    if segments == ["api", "v1", "runs"]:
        code, payload = store.query_runs(params)
        return code, payload, {}

    if len(segments) == 4 and segments[:3] == ["api", "v1", "runs"]:
        run_id = segments[3]
        att_param = params.get("attempt_id", [""])[0] or None
        code, payload = store.get_run_detail(run_id, att_param)
        return code, payload, {}

    if (
        len(segments) == 7
        and segments[:3] == ["api", "v1", "runs"]
        and segments[4] == "attempts"
        and segments[6] == "events"
    ):
        run_id = segments[3]
        attempt_id = segments[5]
        code, payload = store.get_attempt_events(run_id, attempt_id, params)
        return code, payload, {}

    return (
        404,
        {
            "schema_version": SCHEMA_VERSION,
            "data_kind": store._default_list_data_kind,
            "error": "not_found",
            "message": "Endpoint not found",
        },
        {},
    )


class MockStoreRequester:
    """In-memory pluggable requester backed by MockDataStore (same interface as HttpJsonClient)."""

    def __init__(self, store: Optional[MockDataStore] = None) -> None:
        self.store = store if store is not None else MockDataStore.from_fixtures_dir()

    def request(
        self,
        method: str,
        path: str,
        *,
        query: Optional[Dict[str, Any]] = None,
    ) -> Tuple[int, Any, str]:
        target = path
        if query:
            qs = urlencode({k: v for k, v in query.items() if v is not None})
            if qs:
                target = f"{path}?{qs}"
        status, payload, _headers = dispatch_store_request(self.store, method, target)
        raw = dumps_strict_json(payload)
        parsed_body = loads_strict_json(raw) if raw.strip() else None
        return status, parsed_body, raw


class MockMonitoringServer:
    """Thread-backed loopback HTTP server on 127.0.0.1 for offline monitoring acceptance."""

    def __init__(
        self,
        store: Optional[MockDataStore] = None,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        if host != "127.0.0.1":
            raise ValueError("MockMonitoringServer must bind strictly to 127.0.0.1")
        self.store = store if store is not None else MockDataStore.from_fixtures_dir()
        self.host = host
        self.requested_port = port
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def base_url(self) -> str:
        if self._httpd is None:
            raise RuntimeError("Server not started")
        addr, port = self._httpd.server_address[:2]
        return f"http://{addr}:{port}"

    def start(self) -> "MockMonitoringServer":
        store = self.store

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                # Silence noisy stderr access logs during unit/CLI test runs.
                return

            def _send_json(
                self,
                status_code: int,
                payload: Dict[str, Any],
                *,
                extra_headers: Optional[Dict[str, str]] = None,
            ) -> None:
                body = dumps_strict_json(payload).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                if extra_headers:
                    for hk, hv in extra_headers.items():
                        self.send_header(hk, hv)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(body)

            def _handle_request(self) -> None:
                code, payload, extra_headers = dispatch_store_request(
                    store, self.command, self.path
                )
                self._send_json(code, payload, extra_headers=extra_headers or None)

            def do_POST(self) -> None:
                self._handle_request()

            def do_PUT(self) -> None:
                self._handle_request()

            def do_PATCH(self) -> None:
                self._handle_request()

            def do_DELETE(self) -> None:
                self._handle_request()

            def do_HEAD(self) -> None:
                self._handle_request()

            def do_GET(self) -> None:
                self._handle_request()

        self._httpd = ThreadingHTTPServer((self.host, self.requested_port), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self) -> "MockMonitoringServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()
