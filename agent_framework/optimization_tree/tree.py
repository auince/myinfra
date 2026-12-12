"""Durable single-task queue and scoped tool facade."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time

from .contract import (
    Budget, SCOPES, TreeError, VERSION, digest, encode, identifier, number, require, scalar, text, validate,
)
from .ledger import Ledger, SCHEMA


@dataclass(frozen=True)
class BoundTree:
    _tree: "Tree"
    actor_id: str
    scopes: frozenset

    @property
    def task_id(self):
        return self._tree.task_id

    @property
    def tree_id(self):
        return self._tree.tree_id

    def call(self, tool_name, arguments):
        validate(tool_name, arguments, self.scopes)
        if tool_name == "tree_status":
            return self._tree._status(arguments)
        fingerprint = digest([tool_name, arguments])
        with self._tree._transaction() as ledger:
            return ledger.dispatch(self.actor_id, tool_name, arguments, fingerprint)


class Tree:
    """Use a host-owned file on local disk, outside every writable worker sandbox."""

    def __init__(self, db_path, *, task_id, tree_id, root_revision_id, baseline_score,
                 goal, rules, workload, acceptance, policy_version, budget, resources,
                 run_seconds, analysis_seconds, repos=(), configs=None):
        self._path = Path(db_path).absolute()
        self._signal = threading.Condition()
        self._generation = 0
        self.task_id = task_id
        self.tree_id = tree_id
        self.budget = budget
        require(isinstance(budget, Budget))
        for key in (task_id, tree_id, root_revision_id, policy_version):
            identifier(key)
        for value in (baseline_score, run_seconds, analysis_seconds):
            number(value, positive=True)
        for value in (goal, rules, workload, acceptance):
            text(value, 32768)
        require(isinstance(resources, (tuple, list)) and resources)
        for group in resources:
            require(isinstance(group, (tuple, list)) and group)
            for device in group:
                identifier(device)
            require(len(set(group)) == len(group))
        require(isinstance(repos, (tuple, list)))
        for repo_id in repos:
            identifier(repo_id)
        configs = {} if configs is None else configs
        require(type(configs) is dict)
        for name, values in configs.items():
            identifier(name)
            require(isinstance(values, (tuple, list)) and values)
            for value in values:
                scalar(value)
        self._plan = json.loads(encode(dict(
            version=VERSION, task_id=task_id, tree_id=tree_id, root_revision_id=root_revision_id,
            baseline_score=baseline_score, goal=goal, rules=rules, workload=workload,
            acceptance=acceptance, policy_version=policy_version, repos=repos, configs=configs,
            resources=resources, run_seconds=run_seconds, analysis_seconds=analysis_seconds,
            budget=asdict(budget),
        )))
        self._key = digest(self._plan)
        with self._transaction(initialize=True):
            pass

    def bind(self, *, actor_id, scopes):
        identifier(actor_id)
        require(isinstance(scopes, (set, frozenset, list, tuple)) and set(scopes) <= set(SCOPES.values()))
        return BoundTree(self, actor_id, frozenset(scopes))

    @contextmanager
    def _transaction(self, *, initialize=False):
        try:
            with closing(sqlite3.connect(self._path, timeout=5)) as db, db:
                db.execute("BEGIN IMMEDIATE")
                if initialize:
                    for statement in SCHEMA:
                        db.execute(statement)
                ledger = Ledger(db, self._plan, self._key, initialize=initialize)
                ledger.advance()
                yield ledger
                ledger.advance()
                if ledger.changed:
                    db.execute("UPDATE state SET data=?", (encode(ledger.data),))
        except sqlite3.OperationalError as error:
            if error.sqlite_errorcode in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
                raise TreeError("busy") from error
            raise
        if ledger.changed:
            self._notify()

    def _notify(self):
        with self._signal:
            self._generation += 1
            self._signal.notify_all()

    def _wait(self, generation, timeout):
        # Immediate wakeup in this host. The timeout also observes commits by other processes.
        with self._signal:
            self._signal.wait_for(lambda: self._generation != generation, timeout=min(timeout, 0.5))

    def _status(self, args):
        end = time.monotonic() + args.get("wait_ms", 0) / 1000
        while True:
            generation = self._generation
            with self._transaction() as ledger:
                result = ledger.status(args)
            remaining = end - time.monotonic()
            if result["events"] or remaining <= 0 or result["state"] != "running":
                return result
            self._wait(generation, remaining)

    def unresolved(self):
        with self._transaction() as ledger:
            return [dict(id=key, kind=h["kind"], payload=ledger.payload(key))
                    for key, h in ledger.holds.items() if h["unknown"]]

    def reconcile(self, attempt_or_analysis_id, outcome):
        identifier(attempt_or_analysis_id)
        with self._transaction() as ledger:
            ledger.reconcile(attempt_or_analysis_id, outcome)

    def _cancelled(self, key):
        with self._transaction() as ledger:
            hold = ledger.holds.get(key)
            return not hold or hold["unknown"]

    def _unknown(self, key, *, revoke=False):
        with self._transaction() as ledger:
            if revoke and key in ledger.holds:
                ledger.holds[key]["revoked"] = True
                ledger.changed = True
            ledger.unknown(key)
