"""Read models, filters, grouping and cursors independent of HTTP."""

import base64
import binascii
import hashlib
import hmac
import re

from . import schema, store


LIST_CURSOR_SECONDS = 900
CURSOR_FORMAT = re.compile(r"[A-Za-z0-9_-]+\.[a-f0-9]{64}")


def public_summary(body, state, sealed, as_of, result=None):
    body = dict(body)
    body.update(schema.result_summary(result))
    if sealed or body["status"] in schema.TERMINAL:
        freshness = "ended"
    elif state.get("archived_freshness") is not None:
        freshness = state["archived_freshness"]
    elif state.get("heartbeat_seconds") is None:
        freshness = "unknown"
    elif state.get("receipt_at") is None:
        freshness = "no_telemetry"
    else:
        age = schema.seconds_between(as_of, state["receipt_at"])
        period = state["heartbeat_seconds"]
        freshness = "disconnected" if age > 6 * period else "stale" if age > 3 * period else "fresh"
    body["freshness"] = freshness
    body["heartbeat_interval_seconds"] = state.get("heartbeat_seconds")
    return body


def cursor_payload(token, key):
    schema.require(CURSOR_FORMAT.fullmatch(token), "invalid_cursor")
    try:
        payload, signature = token.split(".")
        raw = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
    except (ValueError, binascii.Error):
        raise schema.MonitorError("invalid_cursor") from None
    expected = hmac.new(key, raw, hashlib.sha256).hexdigest()
    schema.require(hmac.compare_digest(signature, expected), "invalid_cursor")
    return schema.loads(raw)


def listing_window(key, cursor, dimensions, now, as_of, **versions):
    scope = hashlib.sha256(schema.dumps(dimensions).encode()).hexdigest()
    if cursor:
        payload = cursor_payload(cursor, key)
        schema.require(payload["scope"] == scope, "cursor_filters_changed")
        if schema.seconds_between(now, payload["created"]) > LIST_CURSOR_SECONDS:
            raise schema.MonitorError("cursor_expired", 410)
        return payload
    return dict(versions, as_of=as_of, created=now, scope=scope)


def listing_page(key, payload, items, limit):
    position = payload.get("position", 0)
    end = position + limit
    next_cursor = None
    if end < len(items):
        payload["position"] = end
        raw = schema.dumps(payload).encode()
        encoded = base64.urlsafe_b64encode(raw).decode().rstrip("=")
        next_cursor = encoded + "." + hmac.new(key, raw, hashlib.sha256).hexdigest()
    return {"items": items[position:end], "next_cursor": next_cursor}


def list_runs(db, key, filters, sort, limit, cursor, now, as_of, task_id=None, group_by=None):
    payload = listing_window(key, cursor, [filters, sort, task_id, group_by], now, as_of,
                             revision=store.latest_revision(db))
    items = select_runs(store.run_snapshot(db, payload["revision"]), filters, sort, payload["as_of"],
                        task_id, group_by)
    return listing_page(key, payload, items, limit)


def visible_runs(snapshots, as_of):
    for data in snapshots:
        body = public_summary(data["summary"], data["state"], data["sealed"], as_of, data.get("result_summary"))
        body.setdefault("task_id", f"~run.{body['run_id']}")
        body.setdefault("source_task_id", None)
        yield body


def text_matches(search, *values):
    return any(search in (value or "").casefold() for value in values)


def matches_run(body, filters):
    search = filters.get("q")
    return (not search or text_matches(search, body.get("run_id"), body.get("model"))) and all(
        body.get(field) == value for field, value in filters.items() if field != "q"
    )


def run_order(body):
    return schema.time_key(body["updated_at"]), body["run_id"]


def select_runs(snapshots, filters, sort, as_of, task_id=None, group_by=None):
    items, counts = [], {}
    for body in visible_runs(snapshots, as_of):
        group = body["task_id"]
        counts[group] = counts.get(group, 0) + 1
        if (task_id is None or task_id == group) and matches_run(body, filters):
            items.append(body)

    items.sort(key=run_order, reverse=True)
    if group_by == "task":
        representatives = {}
        for body in items:
            group = body["task_id"]
            representatives.setdefault(group, body)
        items = [dict(body, run_count=counts[body["task_id"]]) for body in representatives.values()]
    if sort == "updated_at":
        items.reverse()
    return items


def list_tasks(db, meta, filters, sort, limit, cursor, now, as_of, task_id=None, has_tree=None):
    data_kind = meta["data_kind"]
    key = meta["cursor_key"]
    payload = listing_window(key, cursor, ["tasks", data_kind, filters, sort, task_id, has_tree], now, as_of,
                             revision=store.latest_revision(db), tree_revision=store.latest_tree_revision(db))
    snapshots = store.run_snapshot(db, payload["revision"])
    times = store.tree_times(db, payload["tree_revision"])
    items = select_tasks(visible_runs(snapshots, payload["as_of"]), times, data_kind, filters, sort, task_id, has_tree)
    return listing_page(key, payload, items, limit)


def select_tasks(runs, tree_times, data_kind, filters, sort, task_id, has_tree):
    groups = {}
    for run in runs:
        groups.setdefault(run["task_id"], []).append(run)

    items = []
    search = filters.get("q")
    for group in groups.keys() | tree_times.keys():
        if task_id is not None and task_id != group:
            continue
        has_snapshot = group in tree_times
        if has_tree is not None and has_tree != has_snapshot:
            continue
        candidates = sorted(groups.get(group, ()), key=run_order, reverse=True)
        name = next((row["task_name"] for row in candidates if row.get("task_name") is not None), None)
        run_filters = filters
        if search and text_matches(search, group, name):
            run_filters = {field: value for field, value in filters.items() if field != "q"}
        latest = next((row for row in candidates if matches_run(row, run_filters)), None)
        if latest is None and run_filters:
            continue
        summary = None
        if latest is not None:
            summary = {field: value for field, value in latest.items() if field != "source_task_id"}
        updated = max((tree_times.get(group), latest["updated_at"] if latest else None), key=schema.time_key)
        items.append({
            "task_id": group, "task_name": name, "data_kind": data_kind, "has_tree": has_snapshot,
            "run_count": len(candidates), "latest_run": summary, "updated_at": updated,
        })

    items.sort(key=lambda item: (schema.time_key(item["updated_at"]), item["task_id"]),
               reverse=sort == "-updated_at")
    items.sort(key=lambda item: item["updated_at"] is None)
    return items


def detail(db, run_id, selected_id, as_of):
    active = store.current(db, run_id)
    if active is None:
        raise schema.MonitorError("run_not_found", 404)
    selected_id = selected_id or active["attempt_id"]
    task = store.task_fields(db, run_id)
    attempts = [dict(attempt_detail(row, as_of), **task) for row in store.attempts_for_run(db, run_id)]
    selected = next((body for body in attempts if body["attempt_id"] == selected_id), None)
    if selected is None:
        raise schema.MonitorError("attempt_not_found", 404)
    active_result = schema.loads(active["final_result"] or "null")
    chosen = active if selected_id == active["attempt_id"] else store.attempt(db, run_id, selected_id)
    final = schema.loads(chosen["final_result"] or "null")
    if final is not None:
        final.pop("timing_scope", None)
    return {
        "summary": dict(public_summary(schema.loads(active["summary"]), schema.loads(active["state"]),
                                       active["sealed"], as_of, active_result), **task),
        "attempts": attempts,
        "selected_attempt_id": selected_id,
        "selected": selected,
        "final_result": final,
    }


def attempt_detail(row, as_of):
    stored = schema.loads(row["summary"])
    state = schema.loads(row["state"])
    selected = dict(state.get("selected_summary", stored), optimization_result=stored["optimization_result"])
    if "selected_freshness" in state:
        state["archived_freshness"] = state["selected_freshness"]
    if "selected_heartbeat_seconds" in state:
        state["heartbeat_seconds"] = state["selected_heartbeat_seconds"]
    body = public_summary(selected, state, row["sealed"], as_of)
    body.update(last_seq=row["last_seq"], resumed_from=schema.loads(row["resumed_from"]),
                sealed=bool(row["sealed"]))
    return body


def event_page(db, run_id, attempt_id, after_seq, limit):
    row = store.attempt(db, run_id, attempt_id)
    last = row["last_seq"]
    first = store.first_event_seq(db, run_id, attempt_id)
    if after_seq > last:
        raise schema.MonitorError("invalid_after_seq")
    if (first is not None and after_seq < first - 1) or (first is None and after_seq < last):
        raise schema.MonitorError("cursor_expired", 410, first_available_seq=first or last + 1, last_seq=last)
    events = []
    next_after = after_seq
    for record in store.events_after(db, run_id, attempt_id, after_seq, limit):
        if record["seq"] != next_after + 1:
            raise schema.MonitorError("cursor_expired", 410, first_available_seq=record["seq"], last_seq=last)
        event = schema.loads(record["body"])
        next_after = record["seq"]
        event["seq"] = next_after
        events.append(event)
    return {"events": events, "first_available_seq": first, "last_seq": last,
            "next_after_seq": next_after, "has_more": next_after < last, "sealed": bool(row["sealed"])}
