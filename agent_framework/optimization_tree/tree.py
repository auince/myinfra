"""Durable single-task queue and scoped tool facade."""

from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time

from .contract import (
    Budget, Continuous, SCOPES, TreeError, VERSION, digest, encode, identifier, number, require, scalar, text, validate,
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

    @property
    def continuous(self):
        return self._tree.continuous is not None

    @property
    def api_authorized(self):
        return self.continuous and self.actor_id == self._tree.continuous.api_actor_id

    def call(self, tool_name, arguments):
        if self.continuous and tool_name not in ("tree_status", "tree_control"):
            require(self.api_authorized and {"propose", "analyze"} <= self.scopes, "unavailable")
        validate(tool_name, arguments, self.scopes, continuous=self.continuous)
        if tool_name == "tree_status":
            return self._tree._status(arguments)
        fingerprint = digest([tool_name, arguments])
        with self._tree._transaction() as ledger:
            return ledger.dispatch(self.actor_id, tool_name, arguments, fingerprint)


class Tree:
    """Use a host-owned file on local disk, outside every writable worker sandbox."""

    def __init__(self, db_path, *, task_id, tree_id, root_revision_id, baseline_score=None,
                 goal, rules, workload, acceptance, policy_version, budget, resources,
                 run_seconds, analysis_seconds, repos=(), configs=None, continuous=None,
                 target_score=None, root_run_id=None, root_attempt_id=None):
        self._path = Path(db_path).absolute()
        self._signal = threading.Condition()
        self._generation = 0
        self.task_id = task_id
        self.tree_id = tree_id
        self.budget = budget
        require(isinstance(budget, Budget))
        for key in (task_id, tree_id, root_revision_id, policy_version):
            identifier(key)
        if continuous is None:
            number(baseline_score, positive=True)
            require(root_run_id is None and root_attempt_id is None)
        else:
            require(baseline_score is None)
            for key in (root_run_id, root_attempt_id):
                if key is not None:
                    identifier(key)
        for value in (run_seconds, analysis_seconds):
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
        # Preserve the plan fingerprint of databases created before continuous mode.
        require(continuous is None or isinstance(continuous, Continuous))
        if target_score is not None:
            require(continuous is not None)
            number(target_score, positive=True)
        self.continuous = continuous
        if continuous is not None:
            self._plan.update(continuous=asdict(continuous), target_score=target_score,
                              root_run_id=root_run_id, root_attempt_id=root_attempt_id)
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

    def authorize_source(self, *, task_id, tree_id, actor_id, continue_id, revision_id, repo_id,
                         parent_node_id=None):
        """Host-only, read-only proof of the exact lease and parent. Never grants filesystem access."""
        for value in (task_id, tree_id, actor_id, continue_id, revision_id, repo_id):
            identifier(value)
        if parent_node_id is not None:
            identifier(parent_node_id)
        require(self.continuous and actor_id == self.continuous.api_actor_id
                and task_id == self.task_id and tree_id == self.tree_id and repo_id in self._plan["repos"],
                "unavailable")
        with self._transaction() as ledger:
            require(ledger.data["state"] == "running", "stopped")
            hold = ledger.holds.get(continue_id)
            require(hold and hold["kind"] in ("planning", "analysis") and hold["actor"] == actor_id
                    and not hold["unknown"] and not hold["revoked"], "stale_lease")
            context = ledger.payload(continue_id)["context"]
            if hold["kind"] == "planning":
                allowed = [(n["node_id"], n["revision_id"]) for n in context["parents"]]
            else:
                allowed = [(context["parent_node_id"], context["parent_revision_id"])]
            matches = [key for key, revision in allowed if revision == revision_id
                       and (parent_node_id is None or key == parent_node_id)]
            require(len(matches) == 1, "stale_revision")
            parent = ledger.nodes[matches[0]]
            require(parent["execution_state"] == "succeeded" and parent["revision_id"] == revision_id,
                    "stale_revision")
            return dict(task_id=task_id, tree_id=tree_id, actor_id=actor_id, continue_id=continue_id,
                        kind=hold["kind"], expires_at=hold["expires_at"], call_index=hold.get("call_index", 1),
                        parent_node_id=matches[0], parent_revision_id=revision_id, repo_id=repo_id)

    def node_origin(self, node_id):
        identifier(node_id)
        require(self.continuous, "unavailable")
        with self._transaction() as ledger:
            require(node_id in ledger.nodes, "not_found")
            return ledger.loop.data["origins"].get(node_id)

    def unresolved(self):
        with self._transaction() as ledger:
            records = []
            for key, hold in ledger.holds.items():
                if hold["unknown"]:
                    record = dict(id=key, kind=hold["kind"], payload=ledger.payload(key))
                    if self.continuous and hold["kind"] != "run":
                        record["call_index"] = hold.get("call_index", 1)
                    records.append(record)
            return records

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
