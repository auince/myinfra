"""Synchronous, transport-independent dispatch for a single trusted attempt."""

from asyncio import CancelledError
from contextvars import ContextVar
from copy import deepcopy
from difflib import unified_diff
from importlib import import_module
import json
import sqlite3
from threading import Event

from agent_framework.schemas.contracts import canonical_digest

from .config import load
from .evaluation import Adapters, compare, live_profile, measure
from .host import REASONS, RuntimeAccess
from .journal import AdmissionCancelled, Journal
from .knowledge import PREFIX, Experience
from .receipts import failure, project, success
from .registry import TOOLS, TREE_NAMES, valid_id
from .tree import LOOP_READS, TreeAccess, TreeGrant


_stop = ContextVar("optimizer_stop", default=None)


def cancelled():
    token = _stop.get()
    return token is not None and token.is_set()


class Service:
    def __init__(self, path, *, adapters=None, runtime_grant=None, tree_grant=None):
        self.problem = "Untrusted or invalid local configuration."
        self.adapters = adapters or Adapters()
        self.runtime = RuntimeAccess(runtime_grant)
        self.tools = dict(TOOLS)
        self.tree = None
        self.backends = {}
        self.missing = {}
        try:
            self.config = load(path)
            self.journal = Journal(self.config)
            self.problem = "Attempt directory unavailable or bound to another configuration."
            with self.journal.session() as db:
                continuous = isinstance(tree_grant, TreeGrant) and tree_grant.continuous
                tree = TreeAccess.bind(tree_grant, self.config)
                if continuous:
                    if not tree or not tree.continuous:
                        return
                    self.journal.bind(db, self.config, continuous_tree=tree.grant.tree_id)
                    # A loop never installs the ordinary execution backends,
                    # even if a legacy configuration or runtime grant is reused.
                    self.config["allow_tools"] = [k for k in self.config["allow_tools"]
                                                  if k in TREE_NAMES or k in LOOP_READS or k == "task_status"]
                    self.tools.update(LOOP_READS)
                else:
                    if tree and tree.continuous:
                        return
                    self.journal.bind(db, self.config)
                    self._compose()
                if tree and (tree.continuous or self.journal.bind_tree(db, tree.grant.tree_id)):
                    self.tree = tree
                    self.tools.update(tree.tools)
                self.problem = None
        except Exception:
            # No config diagnostics, import paths or backend exceptions on the wire.
            return

    def _compose(self):
        enabled = {TOOLS[k].backend for k in self.config["allow_tools"] if k in TOOLS}
        context = {**self.journal.identity, "state_dir": self.config["state_dir"],
                   "cancelled": cancelled}
        if "source" in enabled and self.config["repos"]:
            self._install("source", "agent_framework.source_revisions",
                          {**context, "repos": deepcopy(self.config["repos"])})
        else:
            self.missing["source"] = "Source access or trusted repositories not configured."
        if "runtime" in enabled:
            resolve = (getattr(self.backends.get("source"), "resolve_revision", None)
                       if "source_status" in self.config["allow_tools"] else None)
            try:
                module = import_module("agent_framework.source_runtime")
                backend = self.runtime.bind(module, context, resolve)
                if backend:
                    self.backends["runtime"] = backend
            except ModuleNotFoundError:
                self.runtime.state = "not_installed"
            except Exception:
                self.runtime.state = "unsupported"
        options = self.config.get("experience")
        if "experience" in enabled and isinstance(options, dict):
            self.experience = Experience(self)
            self._install("experience", "agent_framework.experience",
                          {**context, "experience": deepcopy(options),
                           "allow_tools": list(self.config["allow_tools"]),
                           "resolve_evidence": self.experience.resolve_evidence})
        else:
            self.missing["experience"] = "Experience backend not configured."
        for name in ("skills", "kernel", "measurement", "judge"):
            backend = getattr(self.adapters, name)
            if name in enabled and callable(getattr(backend, "call", None)):
                self.backends[name] = backend
            else:
                self.missing[name] = f"Trusted {name} backend not installed."

    def _install(self, kind, module, context):
        try:
            backend = import_module(module).create_backend(context)
            if not callable(backend.call):
                raise ValueError
            self.backends[kind] = backend
        except ModuleNotFoundError:
            self.missing[kind] = f"Required {kind} module or dependency not installed."
        except Exception:
            self.missing[kind] = f"Trusted {kind} backend could not initialize."

    def reason(self, name):
        if self.problem:
            return self.problem
        if name != "task_status" and name not in self.config["allow_tools"]:
            return "Operation disabled by task policy."
        if name in TREE_NAMES:
            if not self.tree or not self.tree.permitted(name):
                return "Missing tree binding or operation grant."
            return None
        if self.tree and self.tree.continuous and name in LOOP_READS:
            if not self.config["repos"] or not self.tree.permitted(name):
                return "Missing API binding or lease-scoped source reader."
            return None
        kind = TOOLS[name].backend
        if kind == "runtime":
            snapshot = {}
            if self.runtime.state == "authorized":
                try:
                    snapshot = self._snapshot()
                except Exception:
                    pass
            return self.runtime.capability(snapshot)["reason"]
        if name == "skills_read" and not self.reason("recipe_match"):
            return None
        if name in ("source_search", "source_diff") and self.reason("source_read"):
            return "Source read access required."
        if kind == "experience":
            options = self.config.get("experience") or {}
            if isinstance(options, dict) and (options.get("blind") or options.get("cold_start")
                                              or options.get("history") is False
                                              or options.get("learning") is False
                                              or options.get("purpose", "development") != "development"):
                return "Historical experience disabled."
        if name == "recipe_feedback" and (self.reason("recipe_match") or self.reason("skills_read")):
            return "Experience lookup access required."
        if kind in self.missing:
            return self.missing[kind]
        if TOOLS[name].writes and kind != "experience" and self.reason("source_status"):
            return "Current source status required."
        if kind == "measurement" and (not self.config["workload_ids"] or
                                      not callable(getattr(self.adapters.inspector, "authorize", None)) or
                                      not callable(getattr(self.adapters.inspector, "inspect", None))):
            return "Trusted isolation and independent process verification required."
        return None

    def call(self, name: str, arguments: dict, stop: Event | None = None) -> dict:
        if self.problem:
            return failure("unavailable", self.problem)
        token = _stop.set(stop)
        try:
            if name in TREE_NAMES:
                return self._tree_call(name, arguments)
            # Match and read update a session grant. They must not race each other.
            read_only = name in TOOLS and not TOOLS[name].writes and name not in ("recipe_match", "skills_read")
            with self.journal.session(read_only=read_only, stop=stop) as db:
                return self._call(db, name, arguments)
        except (AdmissionCancelled, TimeoutError) as exc:
            result = failure("cancelled" if isinstance(exc, AdmissionCancelled) else "busy")
            try:
                self.journal.rejected(name if name in TOOLS else "unknown", result)
            except sqlite3.Error:
                return failure("backend_error")
            return result
        except Exception:
            return failure("backend_error")
        finally:
            _stop.reset(token)

    def _tree_call(self, name, args):
        if self.reason(name):
            result = failure("unavailable")
            self.journal.tree_event(name, "rejected", None, result)
            return result
        key = None
        if isinstance(args, dict) and valid_id(args.get("request_id")):
            key = canonical_digest({"actor": self.tree.actor, "request_id": args["request_id"]})
        self.journal.tree_event(name, "started", key)
        result = self.tree.call(name, args, cancelled)
        self.journal.tree_event(name, "finished", key, result)
        return result

    def _call(self, db, name, args):
        def record(result, phase="rejected", key=None):
            with db:
                self.journal.event(db, name if name in TOOLS else "unknown", phase, key, result)
            return result

        if name not in TOOLS:
            return record(failure("unavailable", "Unknown tool."))
        spec = self.tools[name]
        if not spec.valid(args):
            return record(failure("invalid_arguments"))
        reason = self.reason(name)
        if reason:
            return record(failure("unavailable", reason))
        if ("repo_id" in args and args["repo_id"] not in self.config["repos"]
                or "workload_id" in args and args["workload_id"] not in self.config["workload_ids"]):
            return record(failure("unavailable", "Identifier not granted to this attempt."))

        key = None
        if "request_id" in args:
            key = canonical_digest({"request_id": args["request_id"]})
            row = db.execute("SELECT * FROM requests WHERE key=?", (key,)).fetchone()
            if name == "request_status":
                if (not row or row["tool"] not in self.config["allow_tools"]
                        or row["scope"] not in (None, self.journal.experience_scope)):
                    return record(failure("not_found"))
                if not row["result"]:
                    return record(failure("interrupted"))
                receipt = json.loads(row["result"])
                if error := self._recovery_error(db, row["tool"], key, receipt):
                    return record(failure(error), key=key)
                if receipt.get("data", {}).get("adoption_allowed") is True:
                    # An audit record cannot authorize use. Recheck the original intent.
                    return record(failure("unavailable"), key=key)
                return record(success(tool=row["tool"], receipt=receipt), "recovered", key)
            if name == "check_run":
                args = {"mode": "normal", **args}
            scope = self.journal.experience_scope if spec.backend == "experience" else None
            intent = canonical_digest({"tool": name, "arguments": args, "scope": scope})
            if row:
                if row["intent"] != intent:
                    return record(failure("conflict"), key=key)
                if not row["result"]:
                    return record(failure("interrupted"), key=key)
                receipt = json.loads(row["result"])
                if error := self._recovery_error(db, name, key, receipt):
                    return record(failure(error), key=key)
                if name == "recipe_feedback" and receipt.get("data", {}).get("adoption_allowed") is True:
                    # The library revalidates grants and evidence on an idempotent replay.
                    try:
                        current = self.experience.call(db, name, args)
                    except Exception:
                        return record(failure("invalid_evidence"), key=key)
                    if current != receipt:
                        return record(failure("invalid_evidence"), key=key)
                return record(receipt, "replayed", key)
            if db.execute("SELECT 1 FROM requests WHERE result IS NULL").fetchone():
                return record(failure("interrupted"), key=key)
            self.journal.claim(db, name, key, intent, scope)
        try:
            result = failure("cancelled") if cancelled() else self._dispatch(db, name, args)
        except CancelledError:
            result = failure("cancelled")
        except Exception:
            result = failure("backend_error")
        self.journal.finish(db, name, args, key, result)
        return result

    def _invoke(self, name, args):
        backend = self.backends[TOOLS[name].backend]
        return project(name, args, backend.call(name, args.copy()), self.config["repos"])

    def _snapshot(self):
        result = self._invoke("source_status", {})
        if not result["ok"]:
            raise ValueError
        snapshot = result["data"]
        snapshot["repos"].sort(key=lambda r: r["repo_id"])
        return snapshot

    def _current_build(self, db, snapshot):
        build = db.execute("SELECT * FROM build").fetchone()
        if (not build or build["snapshot"] != canonical_digest(snapshot)
                or not self.runtime.capability(snapshot)["available"]):
            return None
        try:
            # Verify the private registry, current policy lock, sources and installed files.
            # Replaying a receipt must never re-run a missing build.
            manifest = self.backends["runtime"].inspect(build["revision"], build["artifact"])
            if not isinstance(manifest, dict) or self.runtime.revoked:
                return None
        except Exception:
            return None
        return build

    def _recovery_error(self, db, name, key, receipt):
        if name not in ("env_build", "env_verify", "profile_run", "kernel_util_analyze") or not receipt["ok"]:
            return None
        if self.reason(name):
            return "unavailable"
        snapshot = self._snapshot()
        build = self._current_build(db, snapshot)
        if not build:
            return "unavailable"
        if name in ("profile_run", "kernel_util_analyze"):
            evidence_id = self.journal.linked_profile(db, key, receipt)
            if not evidence_id:
                return "invalid_evidence"
            return self._profile_error(db, snapshot, build, evidence_id)
        data = receipt["data"]
        if (data["revision_id"] != build["revision"] or data["build_id"] != build["artifact"]
                or (name == "env_verify" and data["proof_id"] != build["proof"])):
            return "unavailable"
        return None

    def _profile_error(self, db, snapshot, build, evidence_id):
        if self.reason("profile_run"):
            return "unavailable"
        if not live_profile(db, self.adapters.inspector, self.journal.identity, snapshot, build, evidence_id):
            return "invalid_evidence"
        return None

    def _status(self, db):
        capabilities = {}
        snapshot = {}
        if not self.reason("source_status"):
            try:
                snapshot = self._snapshot()
            except Exception:
                pass
        runtime = self.runtime.capability(snapshot)
        for name, spec in self.tools.items():
            if spec.backend == "runtime":
                capabilities[name] = (runtime if name in self.config["allow_tools"] else
                                      dict(state="disabled", available=False, reason=REASONS["disabled"]))
            else:
                reason = self.reason(name)
                if name == "source_status" and not reason and not snapshot:
                    reason = "Snapshot unavailable."
                capabilities[name] = {"available": reason is None, "reason": reason}
        progress = self.journal.progress(db)
        build = self._current_build(db, snapshot)
        if build:
            progress.update(build_id=build["artifact"], verified=bool(build["proof"]))
        return success(**self.journal.identity, revision_id=snapshot.get("revision_id"),
                       repos=snapshot.get("repos", []), capabilities=capabilities, progress=progress)

    def _inspect_file(self, name, args):
        window = {k: v for k, v in args.items() if k not in ("query", "base_revision_id")}
        window.setdefault("max_lines", 200)
        result = self._invoke("source_read", window)
        if not result["ok"]:
            return result
        lines = result["data"]["content"].splitlines()
        start = window.get("start_line", 1)
        if name == "source_search":
            matches = [{"line": n, "text": line} for n, line in enumerate(lines, start)
                       if args["query"] in line]
            return success(matches=matches, start_line=start)
        if cancelled():
            return failure("cancelled")
        window["revision_id"] = args["base_revision_id"]
        before = self._invoke("source_read", window)
        if not before["ok"]:
            return before
        diff = unified_diff(before["data"]["content"].splitlines(), lines, fromfile=args["base_revision_id"],
                            tofile=args["revision_id"], lineterm="")
        return success(content="\n".join(diff), start_line=start)

    def _dispatch(self, db, name, args):
        if name == "task_status":
            return self._status(db)
        if self.tree and self.tree.continuous and name in LOOP_READS:
            return self.tree.read(name, args, self.config["repos"])
        spec = TOOLS[name]
        if name in ("source_search", "source_diff"):
            return self._inspect_file(name, args)
        if name == "skills_read":
            if args["skill_id"].startswith(PREFIX):
                if self.reason("recipe_match"):
                    return failure("unavailable")
                return self.experience.call(db, name, args)
            if "skills" in self.missing:
                return failure("unavailable", self.missing["skills"])
        if spec.backend == "experience":
            return self.experience.call(db, name, args)
        if not spec.writes:
            return self._invoke(name, args)

        snapshot = self._snapshot()
        if args.get("expected_revision_id", args.get("revision_id", snapshot["revision_id"])) != snapshot["revision_id"]:
            return failure("stale_revision")
        if cancelled():
            return failure("cancelled")
        if spec.backend == "runtime" and not self.runtime.capability(snapshot)["available"]:
            return failure("unavailable")
        if name in ("source_apply", "source_rollback", "env_build"):
            with db:
                # Bind the edit to the actual verified target, before retiring it.
                if name != "env_build":
                    db.execute("DELETE FROM changed")
                if name == "source_apply":
                    db.execute("INSERT INTO changed SELECT generation, NULL FROM build "
                               "WHERE proof IS NOT NULL AND snapshot=?", (canonical_digest(snapshot),))
                db.execute("DELETE FROM build")
        if spec.backend == "source":
            result = self._invoke(name, args)
            if result["ok"]:
                result["data"]["repos"].sort(key=lambda r: r["repo_id"])
                if result["data"] != self._snapshot() or result["data"]["revision_id"] == snapshot["revision_id"]:
                    return failure("backend_error")
                if name == "source_apply":
                    with db:
                        db.execute("UPDATE changed SET snapshot=?", (canonical_digest(result["data"]),))
            return result
        build = self._current_build(db, snapshot)
        if name != "env_build" and (not build or args.get("build_id", build["artifact"]) != build["artifact"]
                                    or (name != "env_verify" and not build["proof"])):
            return failure("unverified_build")
        if name == "env_verify":
            with db:
                db.execute("UPDATE build SET proof=NULL")
        if spec.backend == "measurement":
            result = measure(db, self.adapters, self.journal.identity, snapshot, build, name,
                             args, self.config["repos"], cancelled)
        elif spec.backend == "judge":
            result = compare(db, self.adapters.judge, args, build)
        else:
            if spec.backend == "kernel":
                if error := self._profile_error(db, snapshot, build, args["evidence_id"]):
                    return failure(error)
            result = self._invoke(name, args)
        if result["ok"]:
            if not self.runtime.capability(snapshot)["available"]:
                return failure("unavailable")
            if self._snapshot() != snapshot:
                return failure("stale_revision")
            result["data"]["snapshot"] = snapshot
        return result
