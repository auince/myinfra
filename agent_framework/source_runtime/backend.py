"""Attempt-local publication, idempotent MCP calls and private execution capabilities."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shutil
from tempfile import NamedTemporaryFile, mkdtemp

from agent_framework.schemas import canonical_digest, validate_sha256
from .build import build, preflight
from .policy import TrustedLocal, identifier, require
from .process import launch


def _error(code):
    return {"ok": False, "error": {"code": code, "message": {
        "invalid_arguments": "Invalid runtime arguments.",
        "conflict": "Request ID already used for another intent.",
        "unavailable": "No verified local environment available.",
    }[code], "retryable": False}}


class _Registry:
    """The private state directory must be outside every untrusted mount."""

    def __init__(self, state, scope):
        self.scope = scope
        self.root = state.resolve() / "runtime"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        require(not self.root.is_symlink(), "unsafe registry")

    @contextmanager
    def locked(self):
        with (self.root / "lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            key = self.root / "key"
            path = self.root / "index"
            if not key.exists() and not path.exists():
                with key.open("xb") as file:
                    os.fchmod(file.fileno(), 0o600)
                    file.write(secrets.token_bytes(32))
                self.save({"scope": self.scope, "builds": {}, "proofs": {}, "requests": {}})
            record = json.loads(path.read_bytes())
            data = record["data"]
            require(data["scope"] == self.scope and hmac.compare_digest(
                record["mac"], self._mac(data)), "invalid runtime registry")
            yield data

    def _mac(self, data):
        key = (self.root / "key").read_bytes()
        require(len(key) == 32, "invalid registry key")
        return hmac.digest(key, canonical_digest(data).encode(), "sha256").hex()

    def save(self, data):
        with NamedTemporaryFile("w", dir=self.root, delete=False) as tmp:
            json.dump({"data": data, "mac": self._mac(data)}, tmp, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, self.root / "index")


class Job:
    """An opaque live handle. Neither a build_id nor a serialized receipt is a Job."""

    def __init__(self, backend):
        self._backend = backend

    def run(self):
        return self._backend._run(self)

    def evidence(self):
        return self._backend._evidence(self)


class Backend:
    def __init__(self, context):
        self.scope = {key: context[key] for key in ("task_id", "run_id", "attempt_id")}
        require(all(isinstance(x, str) and x.strip() for x in self.scope.values()), "identity")
        state = context["state_dir"]
        require(isinstance(state, str) and Path(state).is_absolute(), "state root")
        self.registry = _Registry(Path(state), self.scope)
        self.resolve = context.get("resolve_revision")
        self.policy = deepcopy(context.get("runtime", {}).get("policy"))
        self._live = {}

    def _check(self, manifest, revision):
        root = Path(manifest["root"])
        require(root.parent == self.registry.root, "moved build")
        preflight(manifest, root, self.scope, revision, self.resolve, self.policy)

    def _published(self, index, revision, build_id, proof_id=None):
        manifest = index["builds"][build_id]
        require(build_id == canonical_digest(manifest), "bad build id")
        if proof_id is not None:
            proof = index["proofs"][validate_sha256(proof_id)]
            require(canonical_digest(proof) == proof_id and proof["build_id"] == build_id
                    and proof["revision_id"] == revision, "unverified build")
        self._check(manifest, revision)
        return manifest

    def _probe(self, manifest, build_id):
        revision = manifest["revision_id"]
        self._check(manifest, revision)
        identity = {**self.scope, "revision_id": revision, "build_id": build_id, "slot": "selftest"}
        with launch(manifest, self.policy, identity) as channel:
            proof = {**channel.identity, "observation": channel.observe()}
        self._check(manifest, revision)
        return proof

    def call(self, tool_name: str, arguments: dict) -> dict:
        if tool_name not in ("env_build", "env_verify"):
            return _error("unavailable")
        keys = {"request_id", "revision_id"}
        if tool_name == "env_verify":
            keys.add("build_id")
        if (type(arguments) is not dict or arguments.keys() != keys
                or not all(identifier(x) for x in arguments.values())):
            return _error("invalid_arguments")
        if type(self.policy) is not TrustedLocal or not callable(self.resolve):
            return _error("unavailable")
        try:
            with self.registry.locked() as index:
                return self._dispatch(index, tool_name, arguments)
        except Exception:
            # Resolver, filesystem and build errors must never disclose host details over MCP.
            return _error("unavailable")

    def _dispatch(self, index, tool, args):
        request, revision = args["request_id"], args["revision_id"]
        intent = canonical_digest({"tool": tool, "arguments": args})
        previous = index["requests"].get(request)
        if previous:
            if previous["intent"] != intent:
                return _error("conflict")
            if previous.get("failed"):
                return _error("unavailable")
            data = previous["data"]
            self._published(index, revision, data["build_id"], data.get("proof_id"))
            return {"ok": True, "data": data}
        try:
            data = self._perform(index, tool, revision, args)
        except Exception:
            index["requests"][request] = {"intent": intent, "failed": True}
            self.registry.save(index)
            raise
        index["requests"][request] = {"intent": intent, "data": data}
        self.registry.save(index)
        return {"ok": True, "data": data}

    def _perform(self, index, tool, revision, args):
        if tool == "env_build":
            root = Path(mkdtemp(prefix="build-", dir=self.registry.root))
            try:
                manifest = build(root, self.scope, revision, self.resolve, self.policy)
                build_id = canonical_digest(manifest)
                self._probe(manifest, build_id)
                data = {"build_id": build_id, "revision_id": revision}
                index["builds"][build_id] = manifest
            except BaseException:
                shutil.rmtree(root, ignore_errors=True)
                raise
        else:
            build_id = args["build_id"]
            manifest = self._published(index, revision, build_id)
            proof = self._probe(manifest, build_id)
            proof_id = canonical_digest(proof)
            index["proofs"][proof_id] = proof
            data = {"build_id": build_id, "revision_id": revision,
                    "verified": True, "proof_id": proof_id}
        return data

    def inspect(self, revision_id, build_id):
        """Trusted coordinator only. Contains paths, not a tool result."""
        with self.registry.locked() as index:
            return self._published(index, revision_id, build_id)

    @contextmanager
    def process(self, revision_id, build_id, proof_id, slot, binding_sha256, *, target=None):
        """Run only an operator-configured local exercise. Does not authorize measurement."""
        validate_sha256(proof_id)
        validate_sha256(binding_sha256)
        require(re.fullmatch(r"(inference|trainer|rollout):[A-Za-z0-9_.-]+", slot), "bad slot")
        role = slot.split(":")[0]
        entry = self.policy.entrypoints[role]
        require(entry and (role != "inference" or target), "missing entry or target")
        with self.registry.locked() as index:
            manifest = self._published(index, revision_id, build_id, proof_id)
        identity = {**self.scope, "revision_id": revision_id, "build_id": build_id,
                    "proof_id": proof_id, "slot": slot, "binding_sha256": binding_sha256,
                    "target": target}
        with launch(manifest, self.policy, identity, entry) as channel:
            channel.observe()
            job = Job(self)
            self._live[job] = channel
            try:
                yield job
            finally:
                self._live.pop(job, None)

    def _channel(self, job):
        require(job in self._live, "foreign or retired process")
        channel = self._live[job]
        ident = channel.identity
        with self.registry.locked() as index:
            self._published(index, ident["revision_id"], ident["build_id"], ident["proof_id"])
        return channel

    def _run(self, job):
        try:
            channel = self._channel(job)
            result = channel.execute()
            self._channel(job)
            return result
        except BaseException:
            self._live.pop(job, None)
            raise

    def _evidence(self, job):
        require(job in self._live and self._live[job].execution, "no live execution")
        try:
            return deepcopy(self._channel(job).evidence())
        except BaseException:
            self._live.pop(job, None)
            raise


def create_backend(context: dict):
    return Backend(context)
