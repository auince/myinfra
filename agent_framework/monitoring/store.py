"""SQLite persistence and consistent read snapshots for one data kind."""

import hashlib
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from . import schema


DDL = """
CREATE TABLE IF NOT EXISTS monitor_meta (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    data_kind TEXT NOT NULL,
    cursor_key BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    run_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    metadata TEXT NOT NULL,
    summary TEXT NOT NULL,
    state TEXT NOT NULL,
    last_seq INTEGER NOT NULL DEFAULT 0,
    sealed INTEGER NOT NULL DEFAULT 0,
    resumed_from TEXT,
    final_result TEXT,
    PRIMARY KEY (run_id, attempt_id),
    UNIQUE (run_id, ordinal)
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    attempt_id TEXT NOT NULL,
    seq INTEGER NOT NULL CHECK (seq > 0),
    source TEXT NOT NULL,
    source_key TEXT NOT NULL,
    body TEXT NOT NULL,
    PRIMARY KEY (run_id, attempt_id, seq),
    UNIQUE (run_id, attempt_id, source, source_key),
    FOREIGN KEY (run_id, attempt_id) REFERENCES attempts(run_id, attempt_id)
);
CREATE TABLE IF NOT EXISTS stream_positions (
    stream TEXT PRIMARY KEY,
    offset INTEGER NOT NULL,
    prefix_digest TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS primary_task_source (
    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
    origin TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS run_tasks (
    run_id TEXT PRIMARY KEY,
    origin TEXT NOT NULL,
    source_task_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    task_name TEXT
);
CREATE INDEX IF NOT EXISTS by_monitor_task ON run_tasks(task_id);
CREATE TABLE IF NOT EXISTS monitor_trees (
    task_id TEXT PRIMARY KEY,
    origin TEXT NOT NULL,
    source_task_id TEXT NOT NULL,
    tree_id TEXT NOT NULL,
    snapshot_cursor INTEGER NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitor_tree_details (
    task_id TEXT PRIMARY KEY REFERENCES monitor_trees(task_id),
    tree_id TEXT NOT NULL,
    snapshot_cursor INTEGER NOT NULL,
    detail_source TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitor_tree_plans (
    task_id TEXT PRIMARY KEY REFERENCES monitor_trees(task_id),
    tree_id TEXT NOT NULL,
    snapshot_cursor INTEGER NOT NULL,
    detail_source TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS monitor_tree_withdrawals (
    task_id TEXT NOT NULL REFERENCES monitor_trees(task_id),
    tree_id TEXT NOT NULL,
    snapshot_cursor INTEGER NOT NULL,
    channel TEXT NOT NULL CHECK(channel IN ('plan', 'score')),
    detail_source TEXT NOT NULL,
    node_id TEXT NOT NULL,
    PRIMARY KEY (task_id, tree_id, snapshot_cursor, channel, detail_source, node_id)
);
CREATE TABLE IF NOT EXISTS monitor_tree_detail_revisions (
    task_id TEXT PRIMARY KEY REFERENCES monitor_trees(task_id),
    revision INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS task_tree_versions (
    revision INTEGER NOT NULL,
    task_id TEXT NOT NULL,
    updated_at TEXT,
    PRIMARY KEY (task_id, revision)
);
CREATE TABLE IF NOT EXISTS run_versions (
    revision INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS by_run_revision ON run_versions(run_id, revision DESC);
"""


@contextmanager
def database(path, write_kind=None):
    if write_kind is None:
        connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    else:
        connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        if write_kind is not None:
            schema.choice(write_kind, schema.DATA_KINDS)
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("BEGIN IMMEDIATE")
            names = {row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"
            )}
            schema.require(not names or "monitor_meta" in names, "foreign_database")
            for statement in DDL.split(";"):
                if statement.strip():
                    connection.execute(statement)
            if "task_tree_versions" not in names and "monitor_trees" in names:
                # Revision zero is the view read-only clients saw before the upgrade.
                connection.executemany(
                    "INSERT INTO task_tree_versions VALUES (0,?,?)", legacy_tree_times(connection)
                )
            connection.execute(
                "INSERT OR IGNORE INTO monitor_meta VALUES (1, ?, ?)",
                (write_kind, secrets.token_bytes(32)),
            )
        else:
            connection.execute("PRAGMA query_only=ON")
            connection.execute("BEGIN")
        meta = connection.execute("SELECT * FROM monitor_meta WHERE singleton=1").fetchone()
        schema.require(meta is not None, "uninitialized_database")
        schema.require(write_kind is None or write_kind == meta["data_kind"], "data_kind_mismatch")
        yield connection, meta
        connection.commit()
    finally:
        connection.close()


def current(db, run_id):
    return db.execute(
        "SELECT * FROM attempts WHERE run_id=? ORDER BY ordinal DESC LIMIT 1", (run_id,)
    ).fetchone()


def bind_task(db, run_id, raw, origin):
    raw_task_id = schema.optional(raw.get("task_id"), schema.identifier)
    name = schema.optional(raw.get("task_name"), schema.label)
    if raw_task_id is None:
        schema.require(name is None, "task_name_without_id")
        return
    task_id = qualified_task_id(db, raw_task_id, origin)
    prior = db.execute("SELECT * FROM run_tasks WHERE run_id=?", (run_id,)).fetchone()
    if prior is None:
        db.execute("INSERT INTO run_tasks VALUES (?,?,?,?,?)", (run_id, origin, raw_task_id, task_id, name))
    else:
        schema.require((prior["origin"], prior["source_task_id"]) == (origin, raw_task_id), "task_conflict")
        if name is not None and prior["task_name"] != name:
            schema.require(prior["task_name"] is None, "task_name_conflict")
            db.execute("UPDATE run_tasks SET task_name=? WHERE run_id=?", (name, run_id))


def task_fields(db, run_id):
    row = db.execute("SELECT * FROM run_tasks WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        return {"task_id": f"~run.{run_id}", "source_task_id": None}
    fields = {"task_id": row["task_id"], "source_task_id": row["source_task_id"]}
    if row["task_name"] is not None:
        fields["task_name"] = row["task_name"]
    return fields


def qualified_task_id(db, raw_task_id, origin):
    db.execute("INSERT OR IGNORE INTO primary_task_source VALUES (1, ?)", (origin,))
    primary = db.execute("SELECT origin FROM primary_task_source WHERE singleton=1").fetchone()[0]
    if origin == primary:
        return raw_task_id
    namespace = hashlib.sha256(origin.encode("utf-8")).hexdigest()
    return f"~source.{namespace}.{raw_task_id}"


def has_table(db, name):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def tree_row(db, task_id):
    if has_table(db, "monitor_trees"):
        return db.execute("SELECT * FROM monitor_trees WHERE task_id=?", (task_id,)).fetchone()
    return None


def monitor_task(db, task_id):
    row = db.execute(
        "SELECT origin,source_task_id FROM run_tasks WHERE task_id=? LIMIT 1", (task_id,)
    ).fetchone()
    if row is None:
        row = tree_row(db, task_id)
    if row is not None:
        return row
    if task_id.startswith("~run."):
        run_id = task_id[len("~run."):]
        if current(db, run_id) is not None and task_fields(db, run_id)["task_id"] == task_id:
            return None
    raise schema.MonitorError("task_not_found", 404)


def save_tree_snapshot(db, task_id, origin, source_task_id, body, *, signature):
    existing = db.execute("SELECT * FROM monitor_trees WHERE task_id=?", (task_id,)).fetchone()
    payload = schema.dumps(body)
    if existing is not None:
        schema.require((existing["origin"], existing["source_task_id"]) == (origin, source_task_id),
                       "tree_task_mismatch")
        schema.require(existing["tree_id"] == body["tree_id"], "tree_identity_conflict")
        if body["snapshot_cursor"] < existing["snapshot_cursor"]:
            return False
        if body["snapshot_cursor"] == existing["snapshot_cursor"]:
            schema.require(signature(schema.loads(existing["payload"])) == signature(body), "tree_snapshot_conflict")
            return False
    db.execute(
        """INSERT INTO monitor_trees VALUES (?,?,?,?,?,?)
           ON CONFLICT(task_id) DO UPDATE SET snapshot_cursor=excluded.snapshot_cursor,payload=excluded.payload""",
        (task_id, origin, source_task_id, body["tree_id"], body["snapshot_cursor"], payload),
    )
    updated_at = tree_time(body)
    if existing is None or tree_time(schema.loads(existing["payload"])) != updated_at:
        db.execute(
            "INSERT INTO task_tree_versions VALUES (?,?,?)",
            (latest_tree_revision(db) + 1, task_id, updated_at),
        )
    return True


def detail_tables(channel):
    tables = ("monitor_tree_details", "monitor_tree_plans")
    return tables[::-1] if channel == "plan" else tables


def tree_detail_row(db, task_id, tree_id, detail_source, channel):
    table, other_table = detail_tables(channel)
    other = db.execute(f"SELECT detail_source FROM {other_table} WHERE task_id=?", (task_id,)).fetchone()
    schema.require(other is None or other["detail_source"] != detail_source, "tree_detail_source_mismatch")
    prior = db.execute(f"SELECT * FROM {table} WHERE task_id=?", (task_id,)).fetchone()
    if prior is not None:
        schema.require(prior["tree_id"] == tree_id, "tree_detail_identity_mismatch")
        schema.require(prior["detail_source"] == detail_source, "tree_detail_source_mismatch")
    # An explicit withdrawal can establish source ownership before any packet arrives.
    reservations = db.execute(
        "SELECT DISTINCT channel,detail_source FROM monitor_tree_withdrawals WHERE task_id=?", (task_id,)
    )
    for row in reservations:
        schema.require((row["channel"] == channel) == (row["detail_source"] == detail_source),
                       "tree_detail_source_mismatch")
    return prior


def withdrawn_nodes(db, task_id, tree_id, cursor, channel, detail_source):
    return {row["node_id"] for row in db.execute(
        """SELECT node_id FROM monitor_tree_withdrawals
           WHERE task_id=? AND tree_id=? AND snapshot_cursor=? AND channel=? AND detail_source=?""",
        (task_id, tree_id, cursor, channel, detail_source),
    )}


def save_tree_details(db, task_id, tree_id, cursor, detail_source, details, *, plans=False):
    channel = "plan" if plans else "score"
    table, _ = detail_tables(channel)
    prior = tree_detail_row(db, task_id, tree_id, detail_source, channel)
    removed = withdrawn_nodes(db, task_id, tree_id, cursor, channel, detail_source)
    schema.require(removed.isdisjoint(details), "tree_detail_withdrawn")
    if prior is not None and prior["snapshot_cursor"] == cursor:
        current = schema.loads(prior["payload"])
        if current == details:
            return False
        # After a withdrawal, accept a first delivery for unaffected nodes.
        # Keep any remaining records and never update a key already on file.
        schema.require(removed and all(key not in current or current[key] == value
                                       for key, value in details.items()), "tree_detail_conflict")
        if details.keys() <= current.keys():
            return False
        details = dict(current, **details)
    db.execute(
        f"""INSERT INTO {table} VALUES (?,?,?,?,?)
            ON CONFLICT(task_id) DO UPDATE SET snapshot_cursor=excluded.snapshot_cursor,payload=excluded.payload""",
        (task_id, tree_id, cursor, detail_source, schema.dumps(details)),
    )
    bump_tree_detail_revision(db, task_id)
    return True


def tree_detail_revision(db, task_id):
    if not has_table(db, "monitor_tree_detail_revisions"):
        return 0
    row = db.execute("SELECT revision FROM monitor_tree_detail_revisions WHERE task_id=?", (task_id,)).fetchone()
    return row[0] if row is not None else 0


def bump_tree_detail_revision(db, task_id):
    db.execute(
        """INSERT INTO monitor_tree_detail_revisions VALUES (?,1)
           ON CONFLICT(task_id) DO UPDATE SET revision=revision+1""",
        (task_id,),
    )


def withdraw_tree_details(db, task_id, tree_id, cursor, detail_source, node_ids, *, channel):
    table, _ = detail_tables(channel)
    prior = tree_detail_row(db, task_id, tree_id, detail_source, channel)
    blocked = withdrawn_nodes(db, task_id, tree_id, cursor, channel, detail_source)
    new_blocks = [node_id for node_id in node_ids if node_id not in blocked]
    if not new_blocks:
        return 0, 0
    db.executemany(
        "INSERT INTO monitor_tree_withdrawals VALUES (?,?,?,?,?,?)",
        ((task_id, tree_id, cursor, channel, detail_source, node_id) for node_id in new_blocks),
    )
    withdrawn = 0
    if prior is not None and prior["snapshot_cursor"] == cursor:
        current = schema.loads(prior["payload"])
        withdrawn = sum(current.pop(node_id, None) is not None for node_id in new_blocks)
        db.execute(f"UPDATE {table} SET payload=? WHERE task_id=?", (schema.dumps(current), task_id))
    bump_tree_detail_revision(db, task_id)
    return withdrawn, len(new_blocks)


def tree_details(db, task_id, tree_id, cursor, *, plans=False):
    table = "monitor_tree_plans" if plans else "monitor_tree_details"
    if not has_table(db, table):
        return {}
    row = db.execute(
        f"SELECT payload FROM {table} WHERE task_id=? AND tree_id=? AND snapshot_cursor=?",
        (task_id, tree_id, cursor),
    ).fetchone()
    return schema.loads(row["payload"]) if row is not None else {}


def tree_time(body):
    times = []
    for node in body["nodes"]:
        for field in ("updated_at", "created_at"):
            value = node.get(field)
            if value is not None:
                try:
                    times.append(datetime.fromtimestamp(value, tz=timezone.utc))
                except (OverflowError, OSError, ValueError):
                    continue
                break
    return max(times).isoformat().replace("+00:00", "Z") if times else None


def legacy_tree_times(db):
    if has_table(db, "monitor_trees"):
        for row in db.execute("SELECT task_id,payload FROM monitor_trees"):
            yield row["task_id"], tree_time(schema.loads(row["payload"]))


def latest_tree_revision(db):
    if has_table(db, "task_tree_versions"):
        return db.execute("SELECT COALESCE(MAX(revision),0) FROM task_tree_versions").fetchone()[0]
    return 0


def tree_times(db, revision):
    if not has_table(db, "task_tree_versions"):
        return dict(legacy_tree_times(db))
    return dict(db.execute(
        """SELECT t.task_id,t.updated_at FROM task_tree_versions t JOIN (
               SELECT task_id,MAX(revision) AS revision FROM task_tree_versions
               WHERE revision<=? GROUP BY task_id
           ) snapshot ON t.task_id=snapshot.task_id AND t.revision=snapshot.revision""",
        (revision,),
    ))


def tree_snapshot(db, task_id):
    row = tree_row(db, task_id)
    return schema.loads(row["payload"]) if row is not None else None


def task_attempt_links(db, task_id):
    return {(row["run_id"], row["attempt_id"]) for row in db.execute(
        """SELECT a.run_id,a.attempt_id FROM run_tasks t JOIN attempts a ON a.run_id=t.run_id
           WHERE t.task_id=?""",
        (task_id,),
    )}


def attempt(db, run_id, attempt_id):
    row = db.execute(
        "SELECT * FROM attempts WHERE run_id=? AND attempt_id=?", (run_id, attempt_id)
    ).fetchone()
    if row is None:
        raise schema.MonitorError("attempt_not_found", 404)
    return row


def create_attempt(db, run_id, attempt_id, ordinal, metadata, summary, state, resumed_from):
    try:
        db.execute(
            """INSERT INTO attempts
               (run_id,attempt_id,ordinal,metadata,summary,state,resumed_from)
               VALUES (?,?,?,?,?,?,?)""",
            (run_id, attempt_id, ordinal, schema.dumps(metadata), schema.dumps(summary),
             schema.dumps(state), schema.dumps(resumed_from)),
        )
    except sqlite3.IntegrityError:
        raise schema.MonitorError("attempt_order_conflict") from None


def validate_resume(db, run_id, row, resumed_from, strict=True):
    if resumed_from is None:
        return
    previous = db.execute(
        "SELECT ordinal FROM attempts WHERE run_id=? AND attempt_id=?",
        (run_id, resumed_from["attempt_id"]),
    ).fetchone()
    if previous is None:
        schema.require(not strict and resumed_from["attempt_id"] != row["attempt_id"], "invalid_resume")
    else:
        schema.require(previous["ordinal"] < row["ordinal"], "invalid_resume")


def set_result(db, row, result, replace=False):
    if row["final_result"] is not None and result is not None:
        previous = schema.loads(row["final_result"])
        previous_scope = previous.pop("timing_scope", None)
        incoming = dict(result)
        incoming_scope = incoming.pop("timing_scope", None)
        if schema.dumps(previous) == schema.dumps(incoming):
            schema.require(previous_scope is None or incoming_scope in (None, previous_scope),
                           "timing_scope_conflict")
            if previous_scope is not None:
                result = dict(result, timing_scope=previous_scope)
            replace = True
    encoded = schema.dumps(result)
    if row["final_result"] == encoded or (row["final_result"] is None and result is None):
        return
    schema.require(row["final_result"] is None or replace, "result_conflict")
    body = schema.loads(row["summary"])
    body["optimization_result"] = "unevaluated" if result is None else result["optimization_result"]
    db.execute(
        "UPDATE attempts SET summary=?,final_result=? WHERE run_id=? AND attempt_id=?",
        (schema.dumps(body), encoded, row["run_id"], row["attempt_id"]),
    )


def append_event(db, row, event, source_key, expected_seq=None):
    encoded = schema.dumps(event)
    run_id, attempt_id = row["run_id"], row["attempt_id"]
    prior = db.execute(
        "SELECT seq,body FROM events WHERE run_id=? AND attempt_id=? AND source=? AND source_key=?",
        (run_id, attempt_id, event["source"], source_key),
    ).fetchone()
    if expected_seq is not None:
        at_seq = db.execute(
            "SELECT * FROM events WHERE run_id=? AND attempt_id=? AND seq=?",
            (run_id, attempt_id, expected_seq),
        ).fetchone()
        if at_seq is not None:
            schema.require(at_seq["body"] == encoded and at_seq["source_key"] == source_key,
                           "event_conflict")
    if prior is not None:
        schema.require(prior["body"] == encoded and expected_seq in (None, prior["seq"]),
                       "event_conflict")
        return False
    schema.require(not row["sealed"], "attempt_sealed")
    seq = row["last_seq"] + 1
    schema.require(expected_seq in (None, seq), "event_sequence_gap")
    db.execute(
        "INSERT INTO events VALUES (?,?,?,?,?,?)",
        (run_id, attempt_id, seq, event["source"], source_key, encoded),
    )
    db.execute("UPDATE attempts SET last_seq=? WHERE run_id=? AND attempt_id=?", (seq, run_id, attempt_id))
    return True


def publish_runs(db, run_ids):
    for run_id in sorted(run_ids):
        row = current(db, run_id)
        state = schema.loads(row["state"])
        payload = schema.dumps({
            "summary": dict(schema.loads(row["summary"]), **task_fields(db, run_id)),
            "state": {name: state[name] for name in ("archived_freshness", "heartbeat_seconds", "receipt_at")
                      if name in state},
            "result_summary": schema.result_summary(schema.loads(row["final_result"] or "null")),
            "sealed": bool(row["sealed"]),
        })
        prior = db.execute(
            "SELECT payload FROM run_versions WHERE run_id=? ORDER BY revision DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        if prior is None or prior["payload"] != payload:
            db.execute("INSERT INTO run_versions (run_id,payload) VALUES (?,?)", (run_id, payload))


def latest_revision(db):
    return db.execute("SELECT COALESCE(MAX(revision),0) FROM run_versions").fetchone()[0]


def run_snapshot(db, revision):
    for row in db.execute(
        """SELECT v.run_id,v.payload,NOT EXISTS (
               SELECT 1 FROM run_versions newer WHERE newer.run_id=v.run_id AND newer.revision>v.revision
           ) AS latest_for_run FROM run_versions v JOIN (
               SELECT MAX(revision) AS revision FROM run_versions
               WHERE revision<=? GROUP BY run_id
           ) snapshot ON v.revision=snapshot.revision""",
        (revision,),
    ):
        data = schema.loads(row["payload"])
        if "result_summary" not in data and row["latest_for_run"]:
            # Legacy snapshots lack a versioned result. Only their latest row can
            # use the retained verdict for that exact run/attempt without time travel.
            current_result = db.execute(
                "SELECT final_result FROM attempts WHERE run_id=? AND attempt_id=?",
                (row["run_id"], data["summary"]["attempt_id"]),
            ).fetchone()
            if current_result is not None:
                data["result_summary"] = schema.result_summary(schema.loads(current_result["final_result"] or "null"))
        yield data


def attempts_for_run(db, run_id):
    return db.execute("SELECT * FROM attempts WHERE run_id=? ORDER BY ordinal", (run_id,))


def first_event_seq(db, run_id, attempt_id):
    return db.execute(
        "SELECT MIN(seq) FROM events WHERE run_id=? AND attempt_id=?", (run_id, attempt_id)
    ).fetchone()[0]


def events_after(db, run_id, attempt_id, after_seq, limit):
    return db.execute(
        """SELECT seq,body FROM events WHERE run_id=? AND attempt_id=? AND seq>?
           ORDER BY seq LIMIT ?""", (run_id, attempt_id, after_seq, limit),
    )
