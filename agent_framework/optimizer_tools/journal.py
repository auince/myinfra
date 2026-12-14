"""One exclusive attempt, shared by independent stdio processes."""

from contextlib import closing, contextmanager
import fcntl
import json
from pathlib import Path
import sqlite3
import time

from agent_framework.schemas.contracts import canonical_digest
from agent_framework.site import exclusive
from agent_framework.store import timestamp

from .config import IDENTITY, private_directory


def _profile_digest(key, evidence_id, baseline, receipt):
    return canonical_digest({"key": key, "evidence_id": evidence_id, "baseline": baseline, "receipt": receipt})


@contextmanager
def shared(path):
    with path.open("rb") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True


class AdmissionCancelled(Exception):
    pass


class Journal:
    def __init__(self, config):
        self.directory = private_directory(Path(config["state_dir"]) / "tools")
        self.path = self.directory / "journal.sqlite3"
        self.lock = self.directory / "dispatch.lock"
        self.identity = {k: config[k] for k in IDENTITY}
        self.experience_scope = canonical_digest({"experience": config.get("experience")})
        self.caller = config.get("caller", "local")
        for path in (self.lock, self.path):
            if path.is_symlink() or (path.exists() and
                                     (not path.is_file() or path.stat().st_nlink != 1)):
                raise ValueError

    @contextmanager
    def session(self, *, read_only=False, stop=None):
        # A0's non-blocking flock also serializes other MCP server processes.
        # Never wait for a SQLite transaction while another process runs code.
        deadline = time.monotonic() + 30
        acquire = shared if read_only else exclusive
        while True:
            with acquire(self.lock) as held:
                if held:
                    with closing(sqlite3.connect(self.path)) as db:
                        db.row_factory = sqlite3.Row
                        yield db
                    return
            if stop is not None and stop.is_set():
                raise AdmissionCancelled
            if time.monotonic() >= deadline:
                raise TimeoutError
            time.sleep(0.02)

    def bind(self, db, config, *, continuous_tree=None):
        # Authorization is rechecked on replay. It may be narrower on reconnect.
        owner = {k: config[k] for k in (*IDENTITY, "repos", "runtime", "workload_ids")}
        if continuous_tree is not None:
            # Reject a legacy launcher or a missing grant on a loop directory,
            # even when the old launcher has broader access to local backends.
            owner["continuous_tree"] = continuous_tree
        binding = canonical_digest(owner)
        db.executescript("""
            CREATE TABLE IF NOT EXISTS owner (
                id INTEGER PRIMARY KEY CHECK(id=1), binding TEXT, identity TEXT);
            CREATE TABLE IF NOT EXISTS requests (
                key TEXT PRIMARY KEY, intent TEXT, tool TEXT, scope TEXT, result TEXT);
            CREATE TABLE IF NOT EXISTS events (
                seq INTEGER PRIMARY KEY, at TEXT, caller TEXT, tool TEXT,
                request_digest TEXT, phase TEXT, code TEXT);
            CREATE TABLE IF NOT EXISTS build (
                id INTEGER PRIMARY KEY CHECK(id=1), revision TEXT, snapshot TEXT, artifact TEXT, proof TEXT, generation TEXT);
            CREATE TABLE IF NOT EXISTS evidence (
                id TEXT PRIMARY KEY, tool TEXT, workload TEXT, revision TEXT,
                artifact TEXT, proof TEXT, mode TEXT, timing TEXT, generation TEXT, request_key TEXT, active INTEGER);
            CREATE TABLE IF NOT EXISTS profile_links (
                request_key TEXT PRIMARY KEY, evidence_id TEXT, baseline TEXT, receipt_digest TEXT);
            CREATE TABLE IF NOT EXISTS changed (target_generation TEXT PRIMARY KEY, snapshot TEXT);
            CREATE TABLE IF NOT EXISTS reference (
                workload TEXT PRIMARY KEY, original TEXT, best TEXT);
        """)
        with db:
            db.execute("INSERT OR IGNORE INTO owner VALUES (1, ?, ?)",
                       (binding, json.dumps(self.identity)))
            if db.execute("SELECT binding FROM owner").fetchone()[0] != binding:
                raise ValueError

    def event(self, db, name, phase, key=None, result=None):
        code = result["error"]["code"] if result and not result["ok"] else None
        db.execute("INSERT INTO events VALUES (NULL, ?, ?, ?, ?, ?, ?)",
                   (timestamp(), self.caller, name, key, phase, code))

    def bind_tree(self, db, tree_id):
        # An attempt cannot be repointed to a different tree on reconnect.
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS tree_owner (id INTEGER PRIMARY KEY CHECK(id=1), tree TEXT)")
            db.execute("INSERT OR IGNORE INTO tree_owner VALUES (1, ?)", (tree_id,))
            return db.execute("SELECT tree FROM tree_owner WHERE id=1").fetchone()[0] == tree_id

    def tree_event(self, name, phase, key, result=None):
        # The scheduler owns durable intents, receipts and event cursors.
        # Local metadata only. Never hold dispatch.lock across a scheduler call.
        with closing(sqlite3.connect(self.path)) as db, db:
            self.event(db, name, phase, key, result)

    def rejected(self, name, result):
        # Admission can fail while a different process holds dispatch.lock.
        # Append an audit row without waiting on the backend.
        with closing(sqlite3.connect(self.path, timeout=0.2)) as db, db:
            self.event(db, name, "rejected", result=result)

    def claim(self, db, name, key, intent, scope):
        # Commit BEFORE dispatch. A killed worker leaves a visible unresolved
        # claim. Never infer that an unacknowledged side effect didn't happen.
        with db:
            db.execute("INSERT INTO requests VALUES (?, ?, ?, ?, NULL)", (key, intent, name, scope))
            self.event(db, name, "started", key)

    def resolve_evidence(self, evidence_id):
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT r.result FROM requests r JOIN evidence e ON r.key=e.request_key "
                             "WHERE e.id=?", (evidence_id,)).fetchone()
            return {**self.identity, **json.loads(row[0])["data"]} if row else None

    def finish(self, db, name, args, key, result):
        with db:
            if result["ok"]:
                data = result["data"]
                if name == "env_build":
                    db.execute("INSERT INTO build VALUES (1, ?, ?, ?, NULL, ?)",
                               (data["revision_id"], canonical_digest(data["snapshot"]), data["build_id"], key))
                elif name == "env_verify":
                    db.execute("UPDATE build SET proof=?, generation=?", (data["proof_id"], key))
                elif name == "compare_runs" and data["decision"] == "keep":
                    db.execute("UPDATE reference SET best=? WHERE original=?",
                               (args["candidate_id"], args["baseline_id"]))
                elif "evidence_id" in data:
                    db.execute("INSERT INTO evidence VALUES (?, ?, ?, ?, ?, ?, ?, ?, (SELECT generation FROM build), ?, 1)",
                               (data["evidence_id"], name, args["workload_id"], args["revision_id"],
                                args["build_id"], data["proof_id"], args.get("mode"), data.get("timing_id"), key))
                    if name == "bench_run":
                        db.execute("INSERT OR IGNORE INTO reference VALUES (?, ?, NULL)",
                                   (args["workload_id"], data["evidence_id"]))
                if name in ("profile_run", "kernel_util_analyze"):
                    # The kernel receipt does not expose its input. Keep the private
                    # link so both kinds of replay can check the original profile.
                    if name == "profile_run":
                        reference = db.execute("SELECT original FROM reference WHERE workload=?",
                                               (args["workload_id"],)).fetchone()
                        eid, baseline = data["evidence_id"], reference[0] if reference else None
                    else:
                        eid, baseline = args["evidence_id"], None
                    db.execute("INSERT INTO profile_links VALUES (?, ?, ?, ?)",
                               (key, eid, baseline, _profile_digest(key, eid, baseline, result)))
            if key:
                db.execute("UPDATE requests SET result=? WHERE key=?", (json.dumps(result), key))
            self.event(db, name, "finished", key, result)

    @staticmethod
    def linked_profile(db, key, receipt):
        row = db.execute("SELECT * FROM profile_links WHERE request_key=?", (key,)).fetchone()
        if row and row["receipt_digest"] == _profile_digest(key, row["evidence_id"], row["baseline"], receipt):
            return row["evidence_id"]
        return None

    @staticmethod
    def progress(db):
        count, pending = db.execute("SELECT count(*), count(*) - count(result) FROM requests").fetchone()
        last = db.execute("SELECT tool, phase, code FROM events WHERE request_digest IS NOT NULL "
                          "ORDER BY seq DESC LIMIT 1").fetchone()
        references = {r["workload"]: {"baseline_id": r["original"], "best_id": r["best"]}
                      for r in db.execute("SELECT * FROM reference")}
        return {"requests": count, "unresolved": pending, "last_write": dict(last) if last else None,
                "references": references}


def read_events(state_dir, after=0, limit=100):
    """Pull from a separate monitor. No external callback runs on the write path."""
    path = Path(state_dir) / "tools" / "journal.sqlite3"
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
        db.row_factory = sqlite3.Row
        identity = json.loads(db.execute("SELECT identity FROM owner").fetchone()[0])
        rows = db.execute("SELECT * FROM events WHERE seq > ? ORDER BY seq LIMIT ?",
                          (after, max(1, min(limit, 1000))))
        return [{**identity, **row} for row in rows]
