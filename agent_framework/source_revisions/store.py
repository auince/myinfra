"""Single-writer publication of cross-repository source snapshots."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import time

from . import checkout, git
from .policy import COMMIT, IDENTIFIER, REPOSITORY, REVISION, patch_bytes, require, safe_name


NODE_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:@-]{0,159}")


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def save(path, state):
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with tmp.open("xb") as output:
        output.write(encode({**state, "manifest_sha256": digest(state)}))
        output.flush()
        os.fsync(output.fileno())
    os.replace(tmp, path)
    directory = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def configured(ok):
    require(ok, "unavailable", "Invalid or inconsistent source configuration")


def snapshot(state, repos, operation, request_id=None, target=None, repo_id=None):
    record = {
        "repos": repos, "operation": operation, "request_id": request_id,
        "repo_id": repo_id, "target_revision_id": target,
        "parent_revision_id": (state["history"][-1]["revision_id"] if state["history"]
                               else state.get("origin", {}).get("revision_id")),
        "intent_sha256": state["requests"][request_id]["intent"] if request_id else None,
    }
    return {**record, "revision_id": digest([state["binding"], state["nonce"], record])}


class Store:
    def __init__(self, context: dict, *, origin=None):
        configured(isinstance(context, dict))
        self.identity = {key: context.get(key) for key in ("task_id", "run_id", "attempt_id")}
        configured(all(isinstance(v, str) and v.strip() for v in self.identity.values()))
        state = context.get("state_dir")
        configured(isinstance(state, str) and Path(state).is_absolute())
        root = Path(state).resolve()
        self.origin = origin
        if "tree_id" in context or "node_id" in context or origin is not None:
            for key in ("tree_id", "node_id"):
                value = context.get(key)
                configured(isinstance(value, str) and NODE_ID.fullmatch(value))
                self.identity[key] = value
            configured(root.name == self.identity["node_id"] and not Path(state).is_symlink()
                       and ".." not in Path(state).parts)
        self.root = root / "revisions"
        self.db = self.root / "store"
        self.manifest = self.db / "manifest.json"
        self.stage = self.db / "stage"
        self.repos = {}
        self.roots = {}
        repos = context.get("repos")
        configured(isinstance(repos, dict) and repos)
        for name, spec in repos.items():
            configured(isinstance(name, str) and REPOSITORY.fullmatch(name) and isinstance(spec, dict))
            path, commit = spec.get("path"), spec.get("commit")
            configured(isinstance(path, str) and Path(path).is_absolute()
                       and isinstance(commit, str) and COMMIT.fullmatch(commit))
            path = Path(path).resolve()
            configured(not path.is_relative_to(root) and not root.is_relative_to(path))
            roots = spec.get("source_roots", [])
            configured(isinstance(roots, list) and all(safe_name(item) for item in roots))
            self.repos[name] = {"path": str(path), "commit": commit}
            self.roots[name] = tuple(roots)
        configured(len({name.lower() for name in repos}) == len(repos))
        binding = [1, self.identity, self.repos, self.roots]
        if origin is not None:
            binding.append(origin)
        self.binding = digest(binding)

    def repo(self, name):
        require(isinstance(name, str) and name in self.repos, "unknown_repo", "Unknown repository")
        repo = self.db / "git" / name
        configured(repo.resolve() == repo and (repo / "objects").is_dir()
                   and not (repo / "objects").is_symlink())
        return repo

    def tree(self, info):
        return self.db / "trees" / info["repo_id"] / info["commit"] / "src"

    def _initialize(self, parent=None):
        # The bootstrap directory is never a valid source of checkouts.
        tmp = self.root / "bootstrap"
        checkout.discard_stage(tmp)
        tmp.mkdir()
        (tmp / "git").mkdir()
        infos = []
        for index, (name, spec) in enumerate(sorted(self.repos.items())):
            repo = tmp / "git" / name
            if self.origin is None:
                info = git.import_repo(repo, name, Path(spec["path"]), spec["commit"])
                checkout.verify_local_modules(repo, info, Path(spec["path"]))
            else:
                info = self.origin["repos"][index]
                configured(name == info["repo_id"])
                git.import_snapshot(repo, parent.repo(name), info)
            dest = tmp / "trees" / name / info["commit"] / "src"
            dest.parent.mkdir(parents=True)
            checkout.materialize(repo, info, dest)
            checkout.verify(repo, info, dest)
            git.retain(repo, info["commit"])
            infos.append(info)
        state = {"schema": 1, "identity": self.identity, "binding": self.binding,
                 "nonce": secrets.token_hex(16), "history": [], "requests": {}, "pending": None}
        if self.origin is not None:
            state["origin"] = self.origin
        state["history"].append(snapshot(state, infos, "baseline"))
        save(tmp / "manifest.json", state)
        tmp.rename(self.db)

    def _validate(self, state):
        configured(isinstance(state, dict))
        checksum = state.pop("manifest_sha256")
        configured(checksum == digest(state) and state["schema"] == 1
                   and state["identity"] == self.identity
                   and state["binding"] == self.binding and state["history"])
        configured(state.get("origin") == self.origin)
        previous = None
        if self.origin is not None:
            previous = self.origin["revision_id"]
            configured(state["history"][0]["repos"] == self.origin["repos"])
        for record in state["history"] + ([state["pending"]] if state["pending"] else []):
            values = dict(record)
            revision = values.pop("revision_id")
            configured(revision == digest([self.binding, state["nonce"], values])
                       and record["parent_revision_id"] == previous)
            configured([info["repo_id"] for info in record["repos"]] == sorted(self.repos))
            for info in record["repos"]:
                configured(COMMIT.fullmatch(info["commit"]) and COMMIT.fullmatch(info["tree"]))
            previous = revision

    @contextmanager
    def locked(self, *, parent=None):
        configured(self.root.parent.resolve() == self.root.parent)
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        configured(self.root.resolve() == self.root and not self.db.is_symlink())
        with (self.root / "lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.db.exists():
                configured(self.origin is None or parent is not None)
                self._initialize(parent)
            configured(self.manifest.resolve() == self.manifest
                       and not self.stage.is_symlink()
                       and (self.db / "git").resolve() == self.db / "git")
            state = json.loads(self.manifest.read_bytes())
            if parent is not None:
                require(isinstance(state, dict) and state.get("binding") == self.binding,
                        "conflict", "Node is already bound to a different source")
            self._validate(state)
            if state["pending"]:
                self._publish(state)
            checkout.discard_stage(self.stage)
            yield state

    @staticmethod
    def find(state, revision_id):
        require(isinstance(revision_id, str) and REVISION.fullmatch(revision_id))
        for record in reversed(state["history"]):
            if record["revision_id"] == revision_id:
                return record
        require(False, "unknown_revision", "Unknown revision in this attempt")

    def verify(self, record):
        for info in record["repos"]:
            checkout.verify(self.repo(info["repo_id"]), info, self.tree(info))

    def _publish(self, state):
        # A durable pending record is a decision to finish. Each move can be
        # repeated independently. Only the last manifest write exposes the ID.
        pending = state["pending"]
        for info in pending["repos"]:
            name = info["repo_id"]
            repo = self.repo(name)
            staged = self.stage / name
            dest = self.tree(info)
            if staged.exists():
                configured(not dest.parent.exists() and dest.parent.resolve() == dest.parent)
                staged.rename(dest.parent)
            checkout.verify(repo, info, dest)
            git.retain(repo, info["commit"])
        state["history"].append(pending)
        state["pending"] = None
        save(self.manifest, state)

    def change(self, state, operation, request_id, expected_revision_id, *,
               repo_id=None, target_revision_id=None, patch=None):
        require(isinstance(request_id, str) and IDENTIFIER.fullmatch(request_id))
        require(isinstance(expected_revision_id, str) and REVISION.fullmatch(expected_revision_id))
        if operation == "source_apply":
            self.repo(repo_id)
            raw = patch_bytes(patch)
            value = hashlib.sha256(raw).hexdigest()
        else:
            require(isinstance(target_revision_id, str) and REVISION.fullmatch(target_revision_id))
            value = target_revision_id
        intent = digest([operation, expected_revision_id, repo_id, value])
        requests = state["requests"]
        if request_id in requests:
            require(requests[request_id]["intent"] == intent,
                    "request_conflict", "Request ID already used for a different intent")
            for record in state["history"]:
                if record["request_id"] == request_id:
                    return record
        else:
            # Reserve the ID before any object writes. The stable date makes
            # commit-tree reproducible if we die before recording pending.
            requests[request_id] = {"intent": intent, "timestamp": int(time.time())}
            save(self.manifest, state)

        parent = state["history"][-1]
        require(parent["revision_id"] == expected_revision_id,
                "revision_conflict", "Expected revision is no longer current")
        if operation == "source_rollback":
            target = self.find(state, target_revision_id)
            require(target is not parent, "invalid_target", "Target is already current")
            targets = {info["repo_id"]: info["tree"] for info in target["repos"]}
        self.verify(parent)
        self.stage.mkdir()
        message = encode({"identity": self.identity, "operation": operation,
                          "request_id": request_id, "parent_revision_id": expected_revision_id,
                          "target_revision_id": target_revision_id, "intent_sha256": intent}) + b"\n"
        infos = []
        for old in parent["repos"]:
            name = old["repo_id"]
            repo = self.repo(name)
            if operation == "source_apply":
                if name != repo_id:
                    infos.append(old)
                    continue
                tree = git.apply(repo, old, self.stage / ".index", raw, self.roots[name])
            else:
                tree = targets[name]
            info = {**old, "tree": tree}
            # Write actual files in a fresh private directory before committing.
            # No active reader or previous build points here.
            (self.stage / name).mkdir()
            checkout.materialize(repo, info, self.stage / name / "src")
            info["commit"] = git.commit_tree(repo, tree, old["commit"], message,
                                             requests[request_id]["timestamp"])
            checkout.verify(repo, info, self.stage / name / "src")
            infos.append(info)
        result = snapshot(state, infos, operation, request_id, target_revision_id, repo_id)
        state["pending"] = result
        save(self.manifest, state)
        self._publish(state)
        return result
