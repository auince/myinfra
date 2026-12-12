"""Offline import of complete sanitized JSONL records and v0 replay packages."""

import hashlib

from . import schema, store


MAX_RECORD = 1024 * 1024
MAX_REPLAY = 64 * 1024 * 1024


def identity(value):
    return schema.identifier(value.get("run_id")), schema.identifier(value.get("attempt_id"))


def result_matches(value, run_id, attempt_id):
    return value.get("run_id", run_id) == run_id and value.get("attempt_id", attempt_id) == attempt_id


def later(value, old):
    return schema.time_key(value) >= schema.time_key(old)


def save_attempt(db, run_id, attempt_id, body, state, resumed_from, sealed):
    db.execute(
        """UPDATE attempts SET summary=?,state=?,resumed_from=?,sealed=?
           WHERE run_id=? AND attempt_id=?""",
        (schema.dumps(body), schema.dumps(state), schema.dumps(resumed_from), int(sealed), run_id, attempt_id),
    )


def task_origin(value, default):
    declared = schema.optional(value, schema.identifier)
    return declared if declared is not None else default


def import_attempt(db, raw, data_kind, origin):
    run_id, attempt_id = identity(raw)
    ordinal = schema.integer(raw.get("ordinal"), 1)
    body = schema.summary(raw, run_id, attempt_id)
    schema.require(body["updated_at"] is not None and body["type"] is not None)
    store.bind_task(db, run_id, raw, task_origin(raw.get("task_source"), origin))
    resumed_from = schema.optional(raw.get("resumed_from"), schema.resume)
    period = 10 if data_kind == "simulated" else schema.optional(
        raw.get("heartbeat_interval_seconds"), lambda value: schema.integer(value, 1, 86400)
    )
    state = {"heartbeat_seconds": period}
    for field in ("status", "phase", "progress"):
        if raw.get(field) is not None:
            state[field + "_at"] = body["updated_at"]
    metadata = {"summary": body, "state": state, "ordinal": ordinal, "resumed_from": resumed_from}
    stored = db.execute(
        "SELECT metadata FROM attempts WHERE run_id=? AND attempt_id=?", (run_id, attempt_id)
    ).fetchone()
    if stored is not None:
        schema.require(stored["metadata"] == schema.dumps(metadata), "attempt_conflict")
        return
    store.create_attempt(db, run_id, attempt_id, ordinal, metadata, body, state, resumed_from)
    store.validate_resume(db, run_id, store.attempt(db, run_id, attempt_id), resumed_from)


def update_from_event(db, row, event, received_at):
    body = schema.loads(row["summary"])
    state = schema.loads(row["state"])
    resumed_from = schema.loads(row["resumed_from"])
    timestamp = event["timestamp_utc"]
    if later(timestamp, body["updated_at"]):
        body["updated_at"] = timestamp
    kind = event["kind"]
    if kind == "status":
        status = event["status"]
        previous = body["status"]
        if later(timestamp, state.get("status_at")) and (previous not in schema.TERMINAL or status in schema.TERMINAL):
            body.pop("raw_status", None)
            body.pop("retryable", None)
            body.update(schema.status_fields(event))
            state["status_at"] = timestamp
            if status == "running" and body["started_at"] is None:
                body["started_at"] = timestamp
            if status in schema.TERMINAL:
                body["finished_at"] = timestamp
    elif kind == "progress" and later(timestamp, state.get("progress_at")):
        body["progress"] = event["progress"]
        state["progress_at"] = timestamp
    elif kind == "resume":
        resume = event["resumed_from"]
        store.validate_resume(db, row["run_id"], row, resume)
        schema.require(resumed_from in (None, resume), "resume_conflict")
        resumed_from = resume
    if event.get("phase") is not None and kind in {"status", "progress", "resume"} and later(
        timestamp, state.get("phase_at")
    ):
        body["phase"] = event["phase"]
        state["phase_at"] = timestamp
    if kind == "heartbeat" and later(timestamp, body["last_heartbeat_at"]):
        body["last_heartbeat_at"] = timestamp
    sampled = kind == "metric" and event["value"] is not None
    if sampled and later(timestamp, body["last_sample_at"]):
        body["last_sample_at"] = timestamp
    if (kind == "heartbeat" or sampled) and later(received_at, state.get("receipt_at")):
        state["receipt_at"] = received_at
    save_attempt(db, row["run_id"], row["attempt_id"], body, state, resumed_from, row["sealed"])


def apply_record(db, raw, data_kind, origin, source_fallback, received_at):
    raw = schema.object_value(raw)
    kind = schema.choice(raw.get("record"), {"attempt", "event", "seal", "result"})
    run_id, attempt_id = identity(raw)
    if kind == "attempt":
        import_attempt(db, raw, data_kind, origin)
        return run_id, False
    row = store.attempt(db, run_id, attempt_id)
    if kind == "result":
        schema.require(raw.get("authoritative") is True)
        declared = schema.object_value(raw.get("final_result"))
        schema.require(result_matches(declared, run_id, attempt_id), "result_identity_mismatch")
        store.set_result(db, row, schema.verdict(declared))
    elif kind == "seal":
        schema.require(schema.loads(row["summary"])["status"] in schema.TERMINAL, "attempt_still_open")
        db.execute("UPDATE attempts SET sealed=1 WHERE run_id=? AND attempt_id=?", (run_id, attempt_id))
    else:
        event = schema.event(raw, run_id, attempt_id)
        source_key = "id:" + schema.identifier(raw["source_event_id"]) if "source_event_id" in raw else source_fallback
        if store.append_event(db, row, event, source_key):
            update_from_event(db, row, event, event["timestamp_utc"] if data_kind == "simulated" else received_at)
            return run_id, True
    return run_id, False


def import_jsonl(db_path, path, data_kind, stream, source=None):
    schema.choice(data_kind, schema.DATA_KINDS - {"replay"})
    stream = schema.identifier(stream)
    origin = task_origin(source, stream)
    received_at = schema.utc_now()
    with open(path, "rb") as handle, store.database(db_path, data_kind) as (db, _):
        checkpoint = db.execute("SELECT * FROM stream_positions WHERE stream=?", (stream,)).fetchone()
        offset = checkpoint["offset"] if checkpoint else 0
        digest = hashlib.sha256()
        remaining = offset
        while remaining:
            chunk = handle.read(min(remaining, MAX_RECORD))
            schema.require(bool(chunk), "stream_prefix_changed")
            digest.update(chunk)
            remaining -= len(chunk)
        if checkpoint:
            schema.require(digest.hexdigest() == checkpoint["prefix_digest"], "stream_prefix_changed")
        runs, added = set(), 0
        while True:
            line = handle.readline(MAX_RECORD + 1)
            schema.require(len(line) <= MAX_RECORD, "record_too_large")
            if not line.endswith(b"\n"):
                break
            if line.strip():
                run_id, inserted = apply_record(
                    db, schema.loads(line), data_kind, origin, f"file:{stream}:{offset}", received_at
                )
                runs.add(run_id)
                added += inserted
            offset += len(line)
            digest.update(line)
        db.execute(
            """INSERT INTO stream_positions VALUES (?, ?, ?)
               ON CONFLICT(stream) DO UPDATE SET offset=excluded.offset,prefix_digest=excluded.prefix_digest""",
            (stream, offset, digest.hexdigest()),
        )
        store.publish_runs(db, runs)
    return {"added_events": added, "pending_partial_record": bool(line)}


def replay_response(raw):
    raw = schema.object_value(raw)
    schema.require(raw.get("schema_version") == "v0" and raw.get("data_kind") == "replay")
    schema.require(raw.get("acceptance_eligible", False) is False)
    return raw


def replay_pages(raw, run_id, attempt_id):
    pages = raw if isinstance(raw, list) else [raw]
    schema.require(bool(pages))
    expected = None
    for page in pages:
        page = replay_response(page)
        last = schema.integer(page.get("last_seq"))
        next_after = schema.integer(page.get("next_after_seq"))
        first = schema.optional(page.get("first_available_seq"), lambda item: schema.integer(item, 1))
        sealed = schema.flag(page.get("sealed"))
        schema.require(next_after <= last and (first is None or first <= last))
        schema.require(schema.flag(page.get("has_more")) == (next_after < last))
        events = schema.array(page.get("events"))
        if events:
            start = schema.integer(schema.object_value(events[0]).get("seq"), 1)
            schema.require(first is not None and first <= start and (expected is None or start == expected))
            schema.require(start + len(events) - 1 == next_after)
            for seq, raw_event in enumerate(events, start):
                schema.require(identity(schema.object_value(raw_event)) == (run_id, attempt_id))
                schema.require(schema.integer(raw_event.get("seq"), 1) == seq)
                yield seq, schema.event(raw_event, run_id, attempt_id), None
        else:
            schema.require(expected is None or next_after == expected - 1)
        expected = next_after + 1
        yield None, None, (next_after, sealed and last == next_after)


def replay_attempt(db, run_id, attempt_id, ordinal, raw, selected, final, pages):
    rows = list(replay_pages(pages, run_id, attempt_id)) if pages is not None else []
    # Historical attempts can legitimately have no timestamp of their own.
    timestamp_default = max((event["timestamp_utc"] for _, event, _ in rows if event is not None),
                            key=schema.time_key, default=None)
    body = schema.summary(raw, run_id, attempt_id, timestamp_default, strip_device_ids=True)
    resumed = schema.optional(raw.get("resumed_from"), schema.resume)
    state = {
        "archived_freshness": schema.optional(raw.get("freshness"), lambda item: schema.choice(item, schema.FRESHNESS)),
        "heartbeat_seconds": schema.optional(
            raw.get("heartbeat_interval_seconds"), lambda item: schema.integer(item, 1, 86400)
        ),
    }
    if selected is not None:
        selected_body = schema.summary({**raw, **selected}, run_id, attempt_id, timestamp_default, strip_device_ids=True)
        if selected_body != body:
            state["selected_summary"] = selected_body
        if "freshness" in selected:
            state["selected_freshness"] = schema.optional(
                selected["freshness"], lambda item: schema.choice(item, schema.FRESHNESS)
            )
        if "heartbeat_interval_seconds" in selected:
            state["selected_heartbeat_seconds"] = schema.optional(
                selected["heartbeat_interval_seconds"], lambda item: schema.integer(item, 1, 86400)
            )
        if "resumed_from" in selected:
            resumed = schema.optional(selected["resumed_from"], schema.resume)
    prior = db.execute(
        "SELECT * FROM attempts WHERE run_id=? AND attempt_id=?", (run_id, attempt_id)
    ).fetchone()
    if prior is None:
        store.create_attempt(db, run_id, attempt_id, ordinal, {}, body, state, resumed)
    else:
        schema.require(prior["ordinal"] == ordinal, "attempt_order_conflict")
    added = 0
    seal_at = None
    for seq, event, page_end in rows:
        if page_end is not None:
            end, sealed = page_end
            if sealed:
                seal_at = end
            schema.require(end <= store.attempt(db, run_id, attempt_id)["last_seq"], "event_sequence_gap")
        else:
            schema.require(seal_at is None or seq <= seal_at, "attempt_sealed")
            row = store.attempt(db, run_id, attempt_id)
            added += store.append_event(db, row, event, f"replay:{seq}", seq)
    row = store.attempt(db, run_id, attempt_id)
    if raw.get("last_seq") is not None:
        declared_last = schema.integer(raw["last_seq"])
        schema.require(declared_last >= max((seq or end[0] for seq, _, end in rows), default=0))
    old = schema.loads(row["summary"])
    new_time = schema.time_key(body["updated_at"])
    old_time = schema.time_key(old["updated_at"])
    new_snapshot = prior is None or new_time > old_time or bool(added and new_time == old_time)
    if new_snapshot or seal_at == row["last_seq"]:
        if new_snapshot:
            previous_resume = schema.loads(row["resumed_from"])
            schema.require(previous_resume in (None, resumed), "resume_conflict")
            body["optimization_result"] = old["optimization_result"]
        else:
            body, state, resumed = old, schema.loads(row["state"]), schema.loads(row["resumed_from"])
        save_attempt(db, run_id, attempt_id, body, state, resumed, row["sealed"] or seal_at == row["last_seq"])
    if final is not None and (new_snapshot or new_time == old_time or row["final_result"] is None):
        store.set_result(db, store.attempt(db, run_id, attempt_id), final, replace=bool(new_snapshot))
    return added


def replay_result(declared, item, run_id, selected_id, current_id):
    result = schema.verdict(declared, legacy=True)
    if result is None:
        return None
    schema.require(result_matches(declared, run_id, selected_id), "result_identity_mismatch")
    meta = item.get("upstream_meta")
    if selected_id != current_id or not isinstance(meta, dict) or not result_matches(meta, run_id, selected_id):
        return result
    speedup, scope = meta.get("speedup"), meta.get("timing_scope")
    if (schema.valid_speedup(speedup) and speedup == result.get("speedup")
            and "raw_verdict" in result and meta.get("raw_verdict") == result["raw_verdict"]
            and isinstance(scope, str) and scope in schema.SCOPES
            and declared.get("timing_scope", scope) in (None, scope)):
        # Only keep the corroborated scalar alongside the authoritative result.
        result["timing_scope"] = scope
    return result


def import_bundle(db_path, path, source=None):
    with open(path, "rb") as handle:
        content = handle.read(MAX_REPLAY + 1)
    schema.require(len(content) <= MAX_REPLAY, "replay_too_large")
    package = replay_response(schema.loads(content))
    origin = task_origin(package.get("task_source"), task_origin(source, "replay-default"))
    if source is not None:
        schema.require(origin == source, "task_source_conflict")
    listing = replay_response(package.get("runs_list"))
    details = schema.object_value(package.get("run_details"))
    pages = schema.object_value(package.get("attempt_events"))
    run_ids, page_keys, added = set(), set(), 0
    with store.database(db_path, "replay") as (db, _):
        for item in schema.array(listing.get("items")):
            run_id, current_id = identity(schema.object_value(item))
            schema.require(run_id not in run_ids)
            run_ids.add(run_id)
            detail = replay_response(details.get(run_id))
            current = schema.object_value(detail.get("summary"))
            schema.require(identity(current) == (run_id, current_id))
            for field in ("task_id", "task_name", "task_source"):
                if item.get(field) is not None and current.get(field) is not None:
                    schema.require(item[field] == current[field], "task_conflict")
            mapping = {field: current.get(field) if current.get(field) is not None else item.get(field)
                       for field in ("task_id", "task_name", "task_source")}
            store.bind_task(db, run_id, mapping, task_origin(mapping["task_source"], origin))
            selected = schema.object_value(detail.get("selected"))
            selected_id = schema.identifier(detail.get("selected_attempt_id"))
            schema.require(selected.get("attempt_id") == selected_id and selected.get("run_id", run_id) == run_id)
            verdict = replay_result(detail.get("final_result"), item, run_id, selected_id, current_id)
            attempts = {}
            for row in schema.array(detail.get("attempts")):
                row = schema.object_value(row)
                attempt_id = schema.identifier(row.get("attempt_id"))
                schema.require(attempt_id not in attempts and row.get("run_id", run_id) == run_id)
                attempts[attempt_id] = row
            schema.require(current_id in attempts and selected_id in attempts)
            ordered = [attempt_id for attempt_id in attempts if attempt_id != current_id] + [current_id]
            for ordinal, attempt_id in enumerate(ordered, 1):
                raw = dict(attempts[attempt_id])
                if attempt_id == current_id:
                    raw = {**item, **raw, **current}
                if attempt_id == current_id:
                    schema.require(raw.get("updated_at") is not None and raw.get("type") is not None)
                key = f"{run_id}/{attempt_id}"
                if key in pages:
                    schema.require(pages[key] is not None)
                    page_keys.add(key)
                selection = selected if attempt_id == selected_id else None
                final = schema.replay_optimization_reason(verdict, {**raw, **selection}) if selection else None
                added += replay_attempt(
                    db, run_id, attempt_id, ordinal, raw, selection, final, pages.get(key),
                )
                stored = store.attempt(db, run_id, attempt_id)
                store.validate_resume(db, run_id, stored, schema.loads(stored["resumed_from"]), strict=False)
        schema.require(run_ids == set(details) and page_keys == set(pages))
        store.publish_runs(db, run_ids)
    return {"added_events": added}
