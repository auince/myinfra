from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from uuid import UUID


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def attempt_id(value):
    if str(UUID(value, version=4)) != value:
        raise ValueError("A0 attempt ID must be a canonical UUIDv4")
    return value


class Store:
    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS a0_jobs (
                id TEXT PRIMARY KEY, driver TEXT NOT NULL,
                started_at TEXT NOT NULL, cancel INTEGER NOT NULL DEFAULT 0,
                result TEXT)""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path / "jobs.sqlite3", timeout=5)
        try:
            with db:
                yield db
        finally:
            db.close()

    def claim(self, job_id, driver):
        with self.connect() as db:
            return db.execute("INSERT OR IGNORE INTO a0_jobs (id, driver, started_at) "
                              "VALUES (?, ?, ?)", (job_id, driver, timestamp())).rowcount == 1

    def status(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT driver, started_at, cancel, result FROM a0_jobs "
                             "WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return None
        driver, started, cancel, result = row
        if result:
            return json.loads(result)
        return {"job_id": job_id, "driver": driver, "started_at": started,
                "status": "running", "cancel_requested": bool(cancel)}

    def cancel(self, job_id):
        with self.connect() as db:
            return db.execute("UPDATE a0_jobs SET cancel = 1 WHERE id = ? AND result IS NULL",
                              (job_id,)).rowcount == 1

    def finish(self, result):
        with self.connect() as db:
            cancelled = {**result, "status": "cancelled", "error_code": None,
                         "detail": "Cancellation requested"}
            db.execute("UPDATE a0_jobs SET result = CASE WHEN cancel = 1 THEN ? ELSE ? END "
                       "WHERE id = ? AND result IS NULL",
                       (json.dumps(cancelled, allow_nan=False),
                        json.dumps(result, allow_nan=False), result["job_id"]))
