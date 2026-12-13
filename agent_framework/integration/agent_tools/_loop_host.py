"""Private continuous-v1 control plane. No provider, task loader or model decisions."""

from copy import deepcopy
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import Event, Lock
import time
from tempfile import NamedTemporaryFile
from uuid import uuid4

from ._shared import ALLOWED, SCOPES, checked, digest, require


def redact(status):
    result = deepcopy(status)
    for node in result["nodes"]:
        if node.get("hypothesis") is not None:
            node["hypothesis"] = "Withheld"
        if node.get("analysis") is not None:
            node["analysis"] = dict(findings="Withheld", next_steps="Withheld",
                                    decision=node["analysis"]["decision"], evidence_ids=[])
        for field in ("failure_reason", "change_summary"):
            if field in node:
                node[field] = "Withheld"
    return result


def export(directory, frame):
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or directory.stat().st_mode & 0o077:
        raise PermissionError
    with NamedTemporaryFile("w", dir=directory, delete=False) as stream:
        try:
            json.dump(frame, stream, allow_nan=False)
            stream.flush()
            os.replace(stream.name, directory / "tree.json")
        finally:
            Path(stream.name).unlink(missing_ok=True)


class ParentReader:
    """Narrow source_read to one reviewed file, one live claim and one parent."""

    def __init__(self, session, repo_id, path):
        self.session = session
        self.repo_id = repo_id
        self.path = path
        self.parents = {}
        self.reads = []
        self.lock = Lock()

    def _authorize(self, ids):
        host = self.session
        host.check_access()
        require(ids["repo_id"] == self.repo_id, "repo")
        claim = host.tree.authorize_source(**host.identity, actor_id=host.actor, **ids)
        require(claim["parent_revision_id"] == ids["revision_id"]
                and claim["actor_id"] == host.actor and claim["expires_at"] > time.time()
                and all(claim[k] == v for k, v in {**host.identity, **ids}.items()
                        if k != "revision_id"), "expired or changed")
        parent = (claim["parent_node_id"], ids["revision_id"])
        with self.lock:
            require(self.parents.setdefault(ids["continue_id"], parent) == parent, "parent changed")
        return claim

    def call(self, name, args):
        try:
            require(name == "source_read" and args["path"] == self.path
                    and set(args) <= {"continue_id", "revision_id", "repo_id", "path",
                                     "start_line", "max_lines"}, "out of scope")
            ids = {k: args[k] for k in ("continue_id", "revision_id", "repo_id")}
            claim = self._authorize(ids)
            source, reviewed = self.session.executor.source_at(claim["parent_node_id"])
            require(reviewed["revision_id"] == ids["revision_id"], "wrong parent")
            resolved = source.resolve_revision(ids["revision_id"])
            repo, = (r for r in resolved["repos"] if r["repo_id"] == self.repo_id)
            require(resolved["revision_id"] == ids["revision_id"]
                    and all(repo[k] == reviewed[k] for k in ("repo_id", "commit", "tree")),
                    "unverified revision")
            raw = (Path(repo["path"]) / self.path).read_bytes()
            require(sha256(raw).hexdigest() == reviewed["module_sha256"], "unapproved bytes")
            data = checked(source, name, **{k: v for k, v in args.items() if k != "continue_id"})
            start = args.get("start_line", 1) - 1
            lines = raw.decode().splitlines(keepends=True)
            require(data["content"] == "".join(lines[start:start + args.get("max_lines", 200)])
                    and data["start_line"] == start + 1
                    and all(data[k] == args[k] for k in ("repo_id", "revision_id", "path")),
                    "read mismatch")
            require(claim == self._authorize(ids), "claim changed")
            data.update(ids)
            with self.lock:
                self.reads.append(dict(**ids, parent_node_id=claim["parent_node_id"],
                                       call_index=claim["call_index"], path=self.path,
                                       file_sha256=reviewed["module_sha256"],
                                       content_sha256=sha256(data["content"].encode()).hexdigest(),
                                       request_sha256=digest([name, args])))
            self.session.check_access()
            return {"ok": True, "data": data}
        except Exception:
            return {"ok": False, "error": {"code": "unavailable", "retryable": False,
                                          "message": "Parent read unavailable."}}


class Session:
    """Construct inside the trusted host only. The controller gets a restricted MCP stream."""

    def __init__(self, work, actor, task, executor, limits, *, permission, source=None):
        from agent_framework.optimization_tree import Continuous, ROOT_NODE_ID, Runtime, Tree
        from agent_framework.optimizer_tools.config import trusted_json
        from agent_framework.optimizer_tools.service import Service
        from agent_framework.optimizer_tools.tree import TreeGrant

        self.work = work
        self.actor = actor
        self.executor = executor
        self.permission = permission
        self.task = deepcopy(task)
        self.task_digest = digest(task)
        self.revoked = Event()
        self.lost_access = Event()
        scope = task["tree"]
        require(scope["continuous"] is True and actor and len(scope["acceptance"]) == 1
                and scope.get("repos", []) == ([source[0]] if source else [])
                and task["budget"]["model_calls"] >= limits["budget"].model_calls,
                "invalid task")
        self.identity = dict(task_id=task["task_id"], tree_id=scope["tree_id"])
        root = executor.root_binding
        require(executor.identity == self.identity and root["node_id"] == ROOT_NODE_ID
                and all(root[k] == v for k, v in self.identity.items())
                and all(root[k] == task[k] for k in ("run_id", "attempt_id")), "root identity")
        self.params = dict(**self.identity, root_revision_id=root["revision_id"],
                           root_run_id=root["run_id"], root_attempt_id=root["attempt_id"],
                           goal=task["goal"], workload=task["workload_id"],
                           acceptance=scope["acceptance"][0], configs=scope.get("configs"),
                           repos=tuple(scope.get("repos", ())), **limits,
                           continuous=Continuous(api_actor_id=actor))
        self.db = work / "tree.db"
        self.tree = Tree(self.db, **self.params)
        self.reader = self.tree.bind(actor_id="observer", scopes={"read"})
        self.control = self.tree.bind(actor_id="operator", scopes={"control"})
        self.bound = self.tree.bind(actor_id=actor, scopes=set(SCOPES))
        self.check_access()
        self.source = ParentReader(self, *source) if source else None
        trusted = {k: task[k] for k in ("task_id", "run_id", "attempt_id")}
        trusted["state_dir"] = str(work / "service")
        config = work / "trusted.json"
        expected = dict(**trusted, allow_tools=["task_status", *ALLOWED])
        if source:
            expected["repos"] = executor.repos
            expected["allow_tools"].append("source_read")
        if not config.exists():
            with config.open("x") as stream:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(expected, stream)
        require(trusted_json(config) == expected, "permissions changed")
        self.grant = TreeGrant(**trusted, tree_id=self.identity["tree_id"], bound=self.bound,
                               api_actor_id=actor, source_reader=self.source)
        self.service = Service(config, tree_grant=self.grant)
        require(self.service.problem is None and self.service.tree.continuous is True
                and all(self.service.reason(k) is None for k in expected["allow_tools"])
                and self.service.reason("tree_control") is not None, "unavailable service")
        executor.attach(self.tree)
        self.gate = Lock()
        self.channel_closed = Event()
        self.pausing = False
        self.inflight = set()
        self.runtime = Runtime(self.tree, execute=self._execute, lease=self._lease, analyze=None)
        self.public = work / "public"
        self.last_cursor = -1
        self.export_error = False
        self.frames = {}
        self.started = False
        self.capture()

    def check_access(self):
        try:
            allowed = self.permission() is True
        except Exception:
            allowed = False
        if not allowed:
            self.lost_access.set()
        require(not self.revoked.is_set() and not self.lost_access.is_set()
                and self.bound.api_authorized is True
                and self.bound.continuous is True and self.bound.actor_id == self.actor
                and set(self.bound.scopes) == SCOPES and digest(self.task) == self.task_digest
                and all(getattr(self.bound, k) == v for k, v in self.identity.items()), "unbound")

    @contextmanager
    def _lease(self, job):
        with self.gate:
            accept = not self.pausing
            if accept:
                self.inflight.add(job["attempt_id"])
        if not accept:
            yield False
            return
        try:
            self._verify_dispatch(job)
            with self.executor.lease(job) as acquired:
                yield acquired
        finally:
            with self.gate:
                self.inflight.remove(job["attempt_id"])

    def _verify_dispatch(self, job):
        from agent_framework.optimization_tree import ROOT_NODE_ID

        self.check_access()
        require(all(job[k] == v for k, v in self.identity.items()), "wrong tree")
        origin = self.tree.node_origin(job["node_id"])
        require(origin == job["origin"], "unregistered job")
        if job["node_id"] == ROOT_NODE_ID:
            require(origin is None and job["proposal"] is None and job["parent_node_id"] is None
                    and job["parent_revision_id"] is None and job["evidence_id"]
                    and all(job[k] == v for k, v in self.executor.root_binding.items()), "root")
        else:
            require(origin["actor_id"] == self.actor and origin["claim_request_id"]
                    and origin["submit_request_id"] and origin["continue_id"]
                    and origin["call_index"] == 1 + len(origin["continuation_request_ids"])
                    and job["parent_revision_id"] and job["parent_node_id"], "unknown origin")

    def _confirmed(self, job, receipt, *, recovered_id=None):
        self._verify_dispatch(job)
        require(receipt and receipt["evidence_ids"], "missing execution receipt")
        key = job.get("evidence_id", receipt["evidence_ids"][0])
        require(key in receipt["evidence_ids"] and (recovered_id is None or key == recovered_id),
                "missing original evidence")
        saved = self.executor.lookup(attempt_id=job["attempt_id"], evidence_id=key)
        self.check_access()
        require(saved and digest(saved) == digest(receipt), "receipt changed")
        return deepcopy(saved)

    def _recover(self, job):
        self._verify_dispatch(job)
        row = self.executor.lookup_attempt(attempt_id=job["attempt_id"])
        require(row and row["state"] == "sealed" and row["evidence_id"], "pending attempt")
        return self._confirmed(job, row["result"], recovered_id=row["evidence_id"])

    def _execute(self, job, cancelled):
        self._verify_dispatch(job)
        require(not cancelled() and time.time() < job["expires_at"], "stale job")
        try:
            receipt = self.executor.execute(deepcopy(job), lambda: self.revoked.is_set() or cancelled())
        except Exception:
            receipt = None
        # Never execute a second time. A missing confirmation remains unknown.
        saved = self._recover(job) if receipt is None else self._confirmed(job, receipt)
        require(not cancelled() and time.time() < job["expires_at"], "expired")
        return saved

    def reconcile_runs(self):
        """Only sealed attempts, never a model refund or a replacement job."""
        self.check_access()
        for hold in self.tree.unresolved():
            if hold["kind"] != "run":
                continue
            job = hold["payload"]
            require(job["attempt_id"] == hold["id"], "attempt mismatch")
            self.tree.reconcile(hold["id"], self._recover(job))
        self.capture()

    def capture(self):
        # Each frame is exactly one unfiltered transaction, never reconstructed from pages.
        status = self.reader.call("tree_status", {})
        require(status["loop"]["version"] == "continuous-v1"
                and all(status[k] == v for k, v in self.identity.items()), "scope")
        cursor = status["snapshot_cursor"]
        if cursor > self.last_cursor:
            frame = redact(status)
            self.frames[cursor] = frame
            # Keep bounded memory even on long trees. The monitor has no DB handle.
            if len(self.frames) > 64:
                del self.frames[min(self.frames)]
            try:
                export(self.public, frame)
                self.last_cursor = cursor
                self.export_error = False
            except OSError:
                self.export_error = True
        return status

    def start(self, *, resuming=False):
        self.check_access()
        frame = self.capture()
        require(not self.started and not self.tree.unresolved() and frame["state"] == "running"
                and frame["loop"]["phase"] != "reconcile"
                and (resuming or frame["loop"]["phase"] != "planning_claimed")
                and not any(n["execution_state"] in ("running", "unknown")
                            or n["analysis_state"] == "unknown"
                            or (not resuming and n["analysis_state"] == "claimed")
                            for n in frame["nodes"]),
                "already running or pending reconciliation")
        self.runtime.start()
        self.started = True

    def stop(self):
        try:
            self.control.call("tree_control", {"action": "stop", "request_id": uuid4().hex})
        finally:
            self.close()

    def disconnect(self, stopping):
        # A transport failure does not imply operator stop. Revoke this
        # channel and halt dispatch; ambiguous work remains in the ledger.
        if self.revoked.is_set():
            return
        if stopping.is_set() or self.lost_access.is_set():
            self.stop()
            return
        self.channel_closed.set()
        self.grant.revoke()
        # A core with an atomic pause fences take_run itself. For the older
        # pinned runtime only the external lease can be gated.
        pause = getattr(self.runtime, "pause_dispatch", None)
        drain = getattr(self.runtime, "wait_drained", None)
        atomic = self.started and callable(pause) and callable(drain)
        if atomic:
            pause()
        else:
            with self.gate:
                self.pausing = True
        while not stopping.is_set() and not self.lost_access.is_set():
            if atomic:
                if drain(timeout=0.1):
                    break
            else:
                with self.gate:
                    if not self.inflight:
                        break
            # Do not set Runtime's cancellation flag while an executor is
            # releasing resources or registering its result. Keep stop live.
            try:
                self.check_access()
            except Exception:
                self.lost_access.set()
            if not atomic:
                stopping.wait(0.1)
        if stopping.is_set() or self.lost_access.is_set():
            self.stop()
        else:
            # Runtime.stop joins the threads, including the transaction after
            # lease release. Only the subsequent tree read can confirm sealing.
            self.close()

    def close(self):
        self.revoked.set()
        self.grant.revoke()
        self.runtime.stop()
        self.capture()
