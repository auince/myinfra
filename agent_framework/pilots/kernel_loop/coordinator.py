"""Private coordinator journal for one pilot run.

The host supplies measured results and independently replayed verdicts. Decisions
allocate proposal slots only. A child, including a merge, never inherits a score,
proof, revision or adoption. Transactions never span calls to a model or device.
"""

import json
import math
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .roles import validate_directive

_COSTS = ("calls", "tokens", "gpu_ms")
_MEASURED = ("PASS", "REJECT")
_PERFORMANCE = ("baseline_tps", "candidate_tps", "speedup", "threshold")
_SCHEMA = (
    (
        "CREATE TABLE IF NOT EXISTS settings (slot INTEGER PRIMARY KEY CHECK(slot=1),"
        " run_id TEXT NOT NULL, limits TEXT NOT NULL, version INTEGER NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS decisions (seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,"
        " action TEXT NOT NULL, data TEXT NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS nodes (seq INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL,"
        " decision_id TEXT REFERENCES decisions(id), history INTEGER NOT NULL, data TEXT NOT NULL)"
    ),
    "CREATE INDEX IF NOT EXISTS by_decision ON nodes(decision_id)",
    (
        "CREATE TABLE IF NOT EXISTS outcomes (seq INTEGER PRIMARY KEY,"
        " node_id TEXT UNIQUE NOT NULL REFERENCES nodes(id), proof TEXT UNIQUE, data TEXT NOT NULL)"
    ),
    (
        "CREATE TABLE IF NOT EXISTS charges (id TEXT PRIMARY KEY, calls INTEGER NOT NULL,"
        " tokens INTEGER NOT NULL, gpu_ms INTEGER NOT NULL)"
    ),
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def _id(value):
    _require(
        isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}", value),
        "invalid identifier",
    )


def _text(value):
    _require(
        isinstance(value, str)
        and value.strip()
        and len(value) <= 8192
        and not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff]", value),
        "invalid description",
    )


def _definition(node_id, optimizer, parents, principle, files, summary):
    _id(node_id)
    _require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", node_id), "invalid node ID")
    _text(optimizer)
    _text(principle)
    _text(summary)
    _require(
        type(parents) is list and (not parents if node_id == "root" else len(parents) in (1, 2)),
        "wrong number of parents",
    )
    for parent in parents:
        _id(parent)
    _require(len(set(parents)) == len(parents), "duplicate parents")
    _require(node_id not in parents, "self parent")
    _require(type(files) is list and len(files) <= 256, "invalid files")
    for name in files:
        _require(
            isinstance(name, str)
            and len(name) <= 512
            and re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_+./-]*", name)
            and not {"", ".", ".."}.intersection(name.split("/")),
            "invalid source path",
        )
    _require(len(set(files)) == len(files), "duplicate files")
    return {
        "optimizer": optimizer,
        "parents": parents,
        "principle": principle,
        "files": files,
        "summary": summary,
    }


def _outcome(node_id, status, metrics, reasons, review):
    _require(
        status in ("BASELINE", "BUILD_REJECT", "INVALID", *_MEASURED)
        and (node_id == "root") == (status == "BASELINE"),
        "invalid status",
    )
    _require(type(metrics) is dict and len(metrics) <= 128, "invalid metrics")
    for key, value in metrics.items():
        _id(key)
        _require(type(value) in (float, int) and 0 <= value < math.inf, "invalid metric")
    _require(
        type(reasons) is list
        and len(reasons) <= 128
        and bool(reasons) == (status not in ("BASELINE", "PASS")),
        "inconsistent reasons",
    )
    for reason in reasons:
        _text(reason)
    if status == "BASELINE":
        _require(metrics.get("tps", 0) > 0 and review is None, "invalid baseline")
    if status in _MEASURED:
        _require(all(metrics.get(k, 0) > 0 for k in _PERFORMANCE), "incomplete performance")
        _require(review is not None, "missing independent replay")
    if status == "BUILD_REJECT":
        _require(not metrics and review is None, "unmeasured build")
    if review is not None:
        _require(
            type(review) is dict
            and set(review) == {"status", "replayed", "verdict_sha256"}
            and review["status"] == status
            and review["replayed"] is True
            and isinstance(review["verdict_sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", review["verdict_sha256"]),
            "invalid replay",
        )
    return {"status": status, "metrics": metrics, "reasons": reasons, "review": review}


def _cost_fields(values):
    _require(
        type(values) is dict
        and set(values) <= set(_COSTS)
        and all(type(v) is int and 0 <= v < 2**63 for v in values.values()),
        "invalid cost",
    )


class Ledger:
    """A host-owned file. Reopening preserves limits, charges, decisions and node lineage."""

    def __init__(self, path: Path, run_id: str, *, limits=None):
        _id(run_id)
        if limits is not None:
            _cost_fields(limits)
        path = Path(path)
        _require(not path.is_symlink() and (not path.exists() or path.is_file()), "invalid ledger")
        os.close(os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600))
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.execute("PRAGMA foreign_keys=ON")
        try:
            with self._transaction():
                for sql in _SCHEMA:
                    self._db.execute(sql)
                self._db.execute(
                    "INSERT OR IGNORE INTO settings VALUES(1,?,?,1)", (run_id, _json(limits or {}))
                )
                stored_id, encoded, version = self._db.execute(
                    "SELECT run_id,limits,version FROM settings WHERE slot=1"
                ).fetchone()
                _require(
                    stored_id == run_id
                    and version == 1
                    and (limits is None or _json(limits) == encoded),
                    "ledger configuration conflict",
                )
                self._run_id = run_id
                self._limits = json.loads(encoded)
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._db.close()

    @contextmanager
    def _transaction(self, write=True):
        with self._db:
            self._db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield

    def _stopped(self):
        return (
            self._db.execute("SELECT 1 FROM decisions WHERE action='stop' LIMIT 1").fetchone()
            is not None
        )

    def _eligible(self, parents):
        for node_id in parents:
            row = self._db.execute(
                "SELECT data FROM outcomes WHERE node_id=?", (node_id,)
            ).fetchone()
            _require(
                row and json.loads(row[0])["status"] in ("BASELINE", *_MEASURED),
                "parent lacks a usable result",
            )

    def decide(self, decision_id, decision):
        """Record one validated instruction. Replay of the same ID consumes no new slots."""
        _id(decision_id)
        decision = validate_directive(decision)
        _require(decision["count"] <= 200, "invalid proposal count")
        data = _json(decision)
        with self._transaction():
            old = self._db.execute(
                "SELECT data FROM decisions WHERE id=?", (decision_id,)
            ).fetchone()
            if old:
                _require(old[0] == data, "decision conflict")
                return
            _require(not self._stopped(), "run stopped")
            self._eligible(decision["parents"])
            self._db.execute(
                "INSERT INTO decisions(id,action,data) VALUES(?,?,?)",
                (decision_id, decision["action"], data),
            )

    def _slot(self, parents, decision_id):
        rows = self._db.execute(
            "SELECT id,data,(SELECT count(*) FROM nodes WHERE decision_id=d.id)"
            " FROM decisions d WHERE (? IS NULL OR id=?) ORDER BY seq DESC",
            (decision_id, decision_id),
        )
        for key, payload, used in rows:
            decision = json.loads(payload)
            if decision["parents"] == parents and used < decision["count"]:
                return key
        raise ValueError("no matching approval")

    def _insert(self, node_id, definition, decision_id, history):
        data = _json(definition)
        if decision_id is not None:
            _id(decision_id)
        old = self._db.execute(
            "SELECT decision_id,history,data FROM nodes WHERE id=?", (node_id,)
        ).fetchone()
        if old:
            _require(
                old[1:] == (history, data) and (decision_id is None or old[0] == decision_id),
                "node conflict",
            )
            return
        _require(not self._stopped(), "run stopped")
        if node_id == "root":
            _require(not history and decision_id is None, "invalid root")
        else:
            self._eligible(definition["parents"])
            if history:
                _require(
                    self._db.execute("SELECT 1 FROM decisions LIMIT 1").fetchone() is None,
                    "history already closed",
                )
            else:
                decision_id = self._slot(definition["parents"], decision_id)
        self._db.execute(
            "INSERT INTO nodes(id,decision_id,history,data) VALUES(?,?,?,?)",
            (node_id, decision_id, history, data),
        )

    def add(self, node_id, *, optimizer, parents, principle, files, summary, decision_id=None):
        """Declare work before execution. An approved merge starts as UNTESTED."""
        definition = _definition(node_id, optimizer, parents, principle, files, summary)
        with self._transaction():
            self._insert(node_id, definition, decision_id, False)

    def _seal(self, node_id, outcome):
        data = _json(outcome)
        old = self._db.execute("SELECT data FROM outcomes WHERE node_id=?", (node_id,)).fetchone()
        if old:
            _require(old[0] == data, "result conflict")
            return
        proof = outcome["review"]["verdict_sha256"] if outcome["review"] else None
        try:
            self._db.execute(
                "INSERT INTO outcomes(node_id,proof,data) VALUES(?,?,?)", (node_id, proof, data)
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("unknown node or reused proof") from exc

    def finish(self, node_id, *, status, metrics, reasons=None, review=None):
        """Settle outstanding work even after a stop, without allowing new proposals."""
        _id(node_id)
        outcome = _outcome(node_id, status, metrics, [] if reasons is None else reasons, review)
        with self._transaction():
            self._seal(node_id, outcome)

    def import_trial(
        self,
        node_id,
        *,
        optimizer,
        parents,
        principle,
        files,
        summary,
        status,
        metrics,
        reasons,
        review,
    ):
        """Atomic bootstrap from trusted host history. Never exposed as an agent action."""
        definition = _definition(node_id, optimizer, parents, principle, files, summary)
        outcome = _outcome(node_id, status, metrics, reasons, review)
        with self._transaction():
            self._insert(node_id, definition, None, True)
            self._seal(node_id, outcome)

    def _costs(self):
        count, *amounts = self._db.execute(
            "SELECT count(*),sum(calls),sum(tokens),sum(gpu_ms) FROM charges"
        ).fetchone()
        return count, {key: value or 0 for key, value in zip(_COSTS, amounts)}

    def charge(self, request_id, *, calls=0, tokens=0, gpu_ms=0):
        """Debit a known cost once. A repeated ID must describe the same debit."""
        _id(request_id)
        debit = {"calls": calls, "tokens": tokens, "gpu_ms": gpu_ms}
        _cost_fields(debit)
        with self._transaction():
            row = self._db.execute(
                "SELECT calls,tokens,gpu_ms FROM charges WHERE id=?", (request_id,)
            ).fetchone()
            if row:
                _require(row == tuple(debit.values()), "charge conflict")
                return
            _, used = self._costs()
            _require(
                all(used[k] + v <= self._limits.get(k, 2**63 - 1) for k, v in debit.items()),
                "budget exceeded",
            )
            self._db.execute(
                "INSERT INTO charges VALUES(?,?,?,?)", (request_id, calls, tokens, gpu_ms)
            )

    def snapshot(self):
        """One consistent view of recorded costs and completion-order streaks.

        Costs sum explicit debits only. Zero charge_count means no cost records.
        No-gain counts consecutive non-PASS results. Since-best also counts
        passes that did not improve on a previously observed PASS speedup.
        """
        with self._transaction(write=False):
            decisions = [
                dict(decision_id=key, **json.loads(data))
                for key, data in self._db.execute("SELECT id,data FROM decisions ORDER BY seq")
            ]
            nodes = []
            finished = []
            for key, decision, history, definition, seq, outcome in self._db.execute(
                "SELECT n.id,n.decision_id,n.history,n.data,o.seq,o.data FROM nodes n"
                " LEFT JOIN outcomes o ON o.node_id=n.id ORDER BY n.seq"
            ):
                result = {"status": "UNTESTED", "metrics": {}, "reasons": [], "review": None}
                if outcome:
                    result = json.loads(outcome)
                    if key != "root":
                        finished.append((seq, result))
                nodes.append(
                    dict(
                        node_id=key,
                        decision_id=decision,
                        history=bool(history),
                        outcome_seq=seq,
                        **json.loads(definition),
                        **result,
                    )
                )
            charge_count, costs = self._costs()
            state = "stopped" if self._stopped() else "running"
        no_gain = since_best = best = 0
        for _, result in sorted(finished):
            no_gain += 1
            since_best += 1
            if result["status"] == "PASS":
                no_gain = 0
                if result["metrics"]["speedup"] > best:
                    best = result["metrics"]["speedup"]
                    since_best = 0
        return {
            "run_id": self._run_id,
            "state": state,
            "nodes": nodes,
            "decisions": decisions,
            "charge_count": charge_count,
            "costs": costs,
            "limits": dict(self._limits),
            "remaining": {k: v - costs[k] for k, v in self._limits.items()},
            "no_gain_streak": no_gain,
            "since_best": since_best,
            "formal": False,
            "deployed": False,
        }
