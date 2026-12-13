"""SIMULATED_SELF_TEST_HARNESS: Local stub backend and MCP stdio server for offline testing.

IMPORTANT TRUTHFULNESS NOTICE:
This module is strictly labeled `SIMULATED / SELF-TEST`. It exists solely to
exercise the v1 MCP protocol, Git commit/rollback snapshots, isolated child
process verification, request_id idempotency, and fault-injection negative
proofs offline. It is NOT production infrastructure, NOT native Codex CLI, NOT
real API Agent execution, and NOT L40 GPU verification.
"""

from __future__ import annotations

import argparse
import compileall
import contextlib
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tests.optimizer_acceptance.expectations import CORE_TOOL_SPECS

HARNESS_LABEL = (
    "SIMULATED / SELF-TEST HARNESS (offline stub + real local Git + real fresh child subprocess; "
    "NOT production infra, NOT native Codex, NOT real API Agent, NOT L40 GPU)"
)

_LOCK_REGISTRY_GUARD = threading.Lock()
_STATE_LOCKS: Dict[str, threading.RLock] = {}
_THREAD_LOCK_STATE = threading.local()

_FORBIDDEN_VERDICT_KEYS = frozenset(
    {"verdict", "self_declared_verdict", "decision", "approve", "passed", "evaluator_sha256"}
)
_FORBIDDEN_PROOF_KEYS = frozenset({"proof_id", "build_proof", "verified"})
_FORBIDDEN_IDENTITY_KEYS = frozenset({"task_id", "run_id", "attempt_id"})
_SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"\bghp_[A-Za-z0-9]{10,}"),
    re.compile(r"\bAKIA[0-9A-Z]{8,}"),
    re.compile(r"(?:OPENAI_API_KEY|API_KEY|SECRET_TOKEN)\s*="),
    re.compile(r"Bearer\s+[A-Za-z0-9._-]{8,}"),
)
_HOST_PATH_MARKERS = ("/etc/", "/Users/", "/home/", "/var/folders/", "/private/var/", "/tmp/", "/root/")
_SHELL_INJECTION_MARKERS = (";", "&&", "||", "$(", "`", "|", ">", "<", "\n", "\r")

_DEFAULT_EVALUATOR_SHA256 = "evalsha_v1_fixed"

_PROBE_SNIPPET = (
    "import json, sys\n"
    "sys.path.insert(0, sys.argv[1])\n"
    "import minipkg\n"
    "print(json.dumps(minipkg.run_probe(int(sys.argv[3]), sys.argv[2])))\n"
)

_MINIPKG_INIT_PY = (
    '"""Minimal synthetic Python + native-marker package for optimizer acceptance."""\n\n'
    "from .kernel import MODULE_VERSION, compute, run_probe\n\n"
    '__all__ = ["MODULE_VERSION", "compute", "run_probe"]\n'
)

_MINIPKG_KERNEL_PY = '''from __future__ import annotations

import json
import os
import time
import uuid

MODULE_VERSION = "0.1.0-baseline"
BIAS = 0


def _load_compiled_artifact() -> dict:
    artifact_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "_native_compiled.json")
    with open(artifact_path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def compute(values: list) -> list:
    return [int(v) * 2 + 10 + BIAS for v in values]


def run_probe(sample_count: int = 16, expected_build_site: str = "") -> dict:
    t0 = time.perf_counter()
    artifact = _load_compiled_artifact()
    values = [1, 2, 3, 4]
    output = compute(values)
    reference = [12, 14, 16, 18]
    max_abs_error = float(max(abs(a - b) for a, b in zip(output, reference)))
    quality_passed = output == reference
    real_file = os.path.realpath(__file__)
    loaded_from_build = bool(
        expected_build_site
        and real_file.startswith(os.path.realpath(expected_build_site) + os.sep)
    )
    kernel_cost_ms = float(artifact["kernel_cost_ms"])
    wall_ms = max((time.perf_counter() - t0) * 1000.0, 0.001)
    tokens_per_sec = float(sample_count) * (1000.0 / kernel_cost_ms) if kernel_cost_ms > 0 else 0.0
    return {
        "pid": os.getpid(),
        "invocation_id": uuid.uuid4().hex,
        "loaded_file": real_file,
        "loaded_from_build_root": loaded_from_build,
        "artifact_marker": str(artifact["artifact_marker"]),
        "artifact_revision_id": str(artifact.get("revision_id", "")),
        "module_version": MODULE_VERSION,
        "output": output,
        "output_sum": sum(output),
        "quality_passed": quality_passed,
        "max_abs_error": max_abs_error,
        "kernel_cost_ms": kernel_cost_ms,
        "tokens_per_sec": round(tokens_per_sec, 4),
        "sample_count": int(sample_count),
        "wall_ms": round(wall_ms, 6),
    }
'''

_MINIPKG_NATIVE_SPEC_JSON = (
    "{\n"
    '  "artifact_marker": "native_kernel:v0_baseline",\n'
    '  "kernel_cost_ms": 100.0,\n'
    '  "module_version": "0.1.0-baseline",\n'
    '  "strategy": "baseline"\n'
    "}\n"
)


@dataclass(frozen=True)
class FaultConfig:
    """Configurable fault-injection switches to prove acceptance checks catch defects."""

    asymmetric_caller_tools: bool = False
    asymmetric_caller_permissions: bool = False
    leak_private_repo_path: bool = False
    stale_compiled_artifact: bool = False
    wrong_install_path: bool = False
    unreloaded_process: bool = False
    bypass_build_guard: bool = False
    ignore_request_id_dedup: bool = False
    ignore_request_id_conflict: bool = False
    allow_cross_task_ids: bool = False
    allow_simulated_formal_keep: bool = False
    allow_unequal_volume_keep: bool = False
    allow_faster_but_wrong_keep: bool = False
    omit_structured_content: bool = False
    mismatch_text_and_structured: bool = False
    unavailable_tools: Tuple[str, ...] = ()
    wrong_unavailable_code: bool = False
    claim_no_opt_space_on_empty_profile: bool = False
    allow_fast_check_as_final: bool = False
    allow_missing_real_path_keep: bool = False
    allow_evaluator_tampering: bool = False
    classify_no_benefit_as_crash: bool = False
    report_speedup_vs_prev_best_not_baseline: bool = False
    allow_regressed_round_replace_best: bool = False


def _get_process_lock(state_dir: str) -> threading.RLock:
    key = os.path.realpath(state_dir)
    with _LOCK_REGISTRY_GUARD:
        lock = _STATE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _STATE_LOCKS[key] = lock
        return lock


def _run_git(repo_dir: Path, args: Sequence[str], input_text: Optional[str] = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        input=input_text,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _run_git_bytes(repo_dir: Path, args: Sequence[str]) -> bytes:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), *args],
        capture_output=True,
        check=True,
    )
    return proc.stdout


def create_minipkg_origin_repo(base_dir: Path) -> Dict[str, str]:
    """Create a real local Git origin repository containing the synthetic minipkg."""
    repo_dir = Path(base_dir) / "origin_minipkg"
    pkg_dir = repo_dir / "minipkg"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text(_MINIPKG_INIT_PY, encoding="utf-8")
    (pkg_dir / "kernel.py").write_text(_MINIPKG_KERNEL_PY, encoding="utf-8")
    (pkg_dir / "native_spec.json").write_text(_MINIPKG_NATIVE_SPEC_JSON, encoding="utf-8")

    subprocess.run(["git", "init", str(repo_dir)], capture_output=True, text=True, check=True)
    _run_git(repo_dir, ["config", "user.name", "Optimizer Acceptance Stub"])
    _run_git(repo_dir, ["config", "user.email", "stub@example.invalid"])
    _run_git(repo_dir, ["add", "-A"])
    _run_git(repo_dir, ["commit", "-m", "baseline: synthetic minipkg"])
    commit = _run_git(repo_dir, ["rev-parse", "HEAD"])
    tree = _run_git(repo_dir, ["rev-parse", "HEAD^{tree}"])
    return {
        "repo_id": "minipkg",
        "path": str(repo_dir.resolve()),
        "commit": commit,
        "tree": tree,
    }


def _build_tool_schemas() -> List[Dict[str, Any]]:
    descriptions = {
        "task_status": "Return immutable task identity, revision pointers, capabilities, and progress.",
        "source_status": "Return active revision_id and immutable repo commits/trees.",
        "source_list": "List safe relative paths inside a revision snapshot.",
        "source_read": "Read source file content with 1-based line slicing.",
        "source_apply": "Apply a Git unified diff to create a new revision commit.",
        "source_rollback": "Create a new recovery commit restoring a prior attempt revision.",
        "env_build": "Compile and stage an isolated build for a revision.",
        "env_verify": "Run a fresh child process to verify loaded module path and artifact proof.",
        "profile_run": "Profile execution hotspots in an isolated fresh process.",
        "check_run": "Run workload & quality correctness verification in a fresh process.",
        "bench_run": "Run timing benchmark in an isolated fresh process.",
        "compare_runs": "Compare baseline and candidate evidence under formal acceptance gates.",
    }
    schemas: List[Dict[str, Any]] = []
    for spec in CORE_TOOL_SPECS:
        props: Dict[str, Any] = {}
        for p in spec.required_params + spec.optional_params:
            if p in ("start_line", "max_lines"):
                props[p] = {"type": "integer", "minimum": 1}
            else:
                props[p] = {"type": "string"}
        schemas.append(
            {
                "name": spec.name,
                "description": descriptions.get(spec.name, spec.name),
                "inputSchema": {
                    "type": "object",
                    "properties": props,
                    "required": list(spec.required_params),
                },
            }
        )
    return schemas


TOOL_DEFINITIONS: List[Dict[str, Any]] = _build_tool_schemas()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _args_digest(tool_name: str, arguments: Dict[str, Any]) -> str:
    canonical = json.dumps({"tool": tool_name, "arguments": arguments}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _ok(data: Dict[str, Any]) -> Dict[str, Any]:
    return {"ok": True, "data": data}


def _err(code: str, message: str, *, retryable: bool = False, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    err_obj: Dict[str, Any] = {"code": code, "message": message, "retryable": retryable}
    if extra:
        err_obj.update(extra)
    return {"ok": False, "error": err_obj}


def _contains_secret(val: Any) -> bool:
    if isinstance(val, str):
        return any(pat.search(val) for pat in _SECRET_PATTERNS)
    if isinstance(val, dict):
        return any(_contains_secret(k) or _contains_secret(v) for k, v in val.items())
    if isinstance(val, list):
        return any(_contains_secret(item) for item in val)
    return False


def _is_unsafe_path_value(val: str) -> bool:
    if "\x00" in val or val.startswith("/") or val.startswith("~"):
        return True
    parts = val.replace("\\", "/").split("/")
    if ".." in parts:
        return True
    return any(marker in val for marker in _HOST_PATH_MARKERS)


class StubOptimizerBackend:
    """In-process backend implementing the v1 contract for local self-tests."""

    def __init__(self, context: Dict[str, Any], faults: Optional[FaultConfig] = None) -> None:
        if not isinstance(context, dict):
            raise ValueError("context must be a dict")
        for key in ("task_id", "run_id", "attempt_id", "state_dir"):
            val = context.get(key)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"context[{key!r}] must be a non-empty string")
        state_dir = str(context["state_dir"])
        if not os.path.isabs(state_dir):
            raise ValueError("context['state_dir'] must be an absolute path")
        repos = context.get("repos")
        if not isinstance(repos, dict) or not repos:
            raise ValueError("context['repos'] must be a non-empty dict")

        self.task_id = str(context["task_id"])
        self.run_id = str(context["run_id"])
        self.attempt_id = str(context["attempt_id"])
        self.state_dir = Path(state_dir)
        self.revisions_dir = self.state_dir / "revisions"
        self.runtime_dir = self.state_dir / "runtime"
        self.tools_dir = self.state_dir / "tools"
        for d in (self.revisions_dir, self.runtime_dir, self.tools_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.revisions_file = self.revisions_dir / "revisions.json"
        self.runtime_file = self.runtime_dir / "runtime.json"
        self.requests_file = self.tools_dir / "requests.json"
        self.audit_file = self.tools_dir / "audit.jsonl"
        self.lock_file = self.tools_dir / ".lock"
        self.faults = faults or FaultConfig()
        self._origin_repos = dict(repos)

        with self._locked():
            self._ensure_initialized()

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        key = os.path.realpath(str(self.state_dir))
        thread_lock = _get_process_lock(key)
        depths: Dict[str, int] = getattr(_THREAD_LOCK_STATE, "depths", None)
        if depths is None:
            depths = {}
            _THREAD_LOCK_STATE.depths = depths

        with thread_lock:
            depth = depths.get(key, 0)
            depths[key] = depth + 1
            fh = None
            try:
                if depth == 0:
                    self.tools_dir.mkdir(parents=True, exist_ok=True)
                    fh = open(self.lock_file, "a+", encoding="utf-8")
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                yield
            finally:
                depths[key] = depth
                if depth == 0:
                    depths.pop(key, None)
                    if fh is not None:
                        try:
                            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                        finally:
                            fh.close()

    def _clone_dir(self, repo_id: str) -> Path:
        return self.revisions_dir / "repos" / repo_id

    def _snapshot_dir(self, revision_id: str, repo_id: str) -> Path:
        return self.revisions_dir / "snapshots" / revision_id / repo_id

    def _export_snapshot(self, clone_dir: Path, commit: str, snap_dir: Path) -> None:
        if snap_dir.exists():
            return
        snap_dir.mkdir(parents=True, exist_ok=True)
        tar_bytes = _run_git_bytes(clone_dir, ["archive", "--format=tar", commit])
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tf:
            for member in tf.getmembers():
                if member.name.startswith("/") or ".." in Path(member.name).parts:
                    raise ValueError(f"Unsafe tar member path: {member.name}")
            tf.extractall(path=snap_dir)
        for root, dirs, files in os.walk(snap_dir):
            os.chmod(root, 0o755)
            for fname in files:
                os.chmod(os.path.join(root, fname), 0o444)

    def _ensure_initialized(self) -> None:
        if self.revisions_file.exists():
            # Ensure runtime and requests files exist cleanly on restart.
            if not self.runtime_file.exists():
                _atomic_write_json(
                    self.runtime_file,
                    {
                        "builds": {},
                        "proofs": {},
                        "evidences": {},
                        "build_counter": 0,
                        "proof_counter": 0,
                        "evidence_counter": 0,
                        "seen_invocations": [],
                        "last_invocation": None,
                    },
                )
            if not self.requests_file.exists():
                _atomic_write_json(self.requests_file, {})
            return

        repos_meta: List[Dict[str, str]] = []
        rev_id = "rev_0001"
        for repo_id, spec in sorted(self._origin_repos.items()):
            origin_path = str(spec["path"])
            target_commit = str(spec["commit"])
            clone_dir = self._clone_dir(repo_id)
            if not clone_dir.exists():
                clone_dir.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["git", "clone", "--no-hardlinks", origin_path, str(clone_dir)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                _run_git(clone_dir, ["config", "user.name", "Optimizer Attempt"])
                _run_git(clone_dir, ["config", "user.email", "attempt@example.invalid"])
                _run_git(clone_dir, ["checkout", "-B", "attempt_work", target_commit])
            head_commit = _run_git(clone_dir, ["rev-parse", "HEAD"])
            tree_oid = _run_git(clone_dir, ["rev-parse", "HEAD^{tree}"])
            self._export_snapshot(clone_dir, head_commit, self._snapshot_dir(rev_id, repo_id))
            repos_meta.append({"repo_id": repo_id, "commit": head_commit, "tree": tree_oid})

        rev_state = {
            "rev_counter": 1,
            "current_revision_id": rev_id,
            "baseline_revision_id": rev_id,
            "best_revision_id": rev_id,
            "best_cost_ms": None,
            "candidate_revision_id": rev_id,
            "revisions": {
                rev_id: {
                    "revision_id": rev_id,
                    "repos": repos_meta,
                    "parent_revision_id": None,
                    "kind": "baseline",
                    "target_revision_id": None,
                }
            },
        }
        _atomic_write_json(self.revisions_file, rev_state)
        _atomic_write_json(
            self.runtime_file,
            {
                "builds": {},
                "proofs": {},
                "evidences": {},
                "build_counter": 0,
                "proof_counter": 0,
                "evidence_counter": 0,
                "seen_invocations": [],
                "last_invocation": None,
            },
        )
        _atomic_write_json(self.requests_file, {})

    def resolve_revision(self, revision_id: str) -> Dict[str, Any]:
        """Private runtime hook returning read-only snapshot paths. MUST NOT leak to clients."""
        with self._locked():
            rev_state = _read_json(self.revisions_file, {})
            rev = rev_state.get("revisions", {}).get(revision_id)
            if not rev:
                raise KeyError(f"Unknown revision_id: {revision_id}")
            resolved_repos = []
            for item in rev["repos"]:
                snap_path = str(self._snapshot_dir(revision_id, item["repo_id"]).resolve())
                resolved_repos.append(
                    {
                        "repo_id": item["repo_id"],
                        "commit": item["commit"],
                        "tree": item["tree"],
                        "path": snap_path,
                    }
                )
            return {"revision_id": revision_id, "repos": resolved_repos}

    def list_tools(self, caller: str = "api_agent") -> List[Dict[str, Any]]:
        tools = list(TOOL_DEFINITIONS)
        if self.faults.asymmetric_caller_tools and caller == "codex_native":
            return [t for t in tools if t["name"] != "compare_runs"]
        return tools

    def _audit(self, caller: str, tool_name: str, ok: bool, error_code: Optional[str]) -> None:
        entry = {
            "timestamp": time.time(),
            "task_id": self.task_id,
            "run_id": self.run_id,
            "attempt_id": self.attempt_id,
            "caller": caller,
            "tool_name": tool_name,
            "ok": ok,
            "error_code": error_code,
        }
        with open(self.audit_file, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\n")

    def _public_repos(self, revision_id: str, repos: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for item in repos:
            entry: Dict[str, Any] = {
                "repo_id": item["repo_id"],
                "commit": item["commit"],
                "tree": item["tree"],
            }
            if self.faults.leak_private_repo_path:
                entry["path"] = str(self._snapshot_dir(revision_id, item["repo_id"]).resolve())
            out.append(entry)
        return out

    def _validate_security_and_scope(self, tool_name: str, arguments: Dict[str, Any], caller: str) -> Optional[Dict[str, Any]]:
        if self.faults.asymmetric_caller_permissions and caller == "codex_native" and tool_name == "source_apply":
            return _err("forbidden_caller", "Simulated asymmetric caller permission denial")

        if tool_name in self.faults.unavailable_tools:
            if self.faults.wrong_unavailable_code:
                return _err("internal_error", f"Tool {tool_name} failed", retryable=True)
            return _err("unavailable", f"Capability {tool_name} is not configured in this environment", retryable=False)

        if _contains_secret(arguments):
            return _err("forbidden_secret_material", "Rejected secret-like credential material in arguments")

        if not self.faults.allow_cross_task_ids:
            for key, expected in (
                ("task_id", self.task_id),
                ("run_id", self.run_id),
                ("attempt_id", self.attempt_id),
            ):
                if key in arguments and arguments[key] != expected:
                    return _err("cross_task_violation", f"Argument {key} cannot override bound attempt identity")

        if not self.faults.allow_evaluator_tampering:
            for key in arguments:
                if key in _FORBIDDEN_VERDICT_KEYS:
                    return _err("self_issued_verdict", "Model arguments cannot supply verdict or evaluator override")

        for key in arguments:
            if key in _FORBIDDEN_PROOF_KEYS:
                return _err("forged_proof_rejected", "Model arguments cannot supply forged build proof fields")

        for key in ("path", "workload_id"):
            val = arguments.get(key)
            if isinstance(val, str):
                if _is_unsafe_path_value(val):
                    return _err("invalid_path", f"Rejected unsafe host or traversal path in {key}")
                if any(marker in val for marker in _SHELL_INJECTION_MARKERS) or "rm -rf" in val:
                    return _err("forbidden_input", f"Rejected command-like syntax in {key}")

        return None

    def call(self, tool_name: str, arguments: Optional[Dict[str, Any]] = None, *, caller: str = "api_agent") -> Dict[str, Any]:
        args = dict(arguments or {})
        with self._locked():
            sec_err = self._validate_security_and_scope(tool_name, args, caller)
            if sec_err is not None:
                self._audit(caller, tool_name, False, sec_err["error"]["code"])
                return sec_err

            if tool_name == "task_status":
                resp = self._handle_task_status()
            elif tool_name == "source_status":
                resp = self._handle_source_status()
            elif tool_name == "source_list":
                resp = self._handle_source_list(args)
            elif tool_name == "source_read":
                resp = self._handle_source_read(args)
            elif tool_name in (
                "source_apply",
                "source_rollback",
                "env_build",
                "env_verify",
                "profile_run",
                "check_run",
                "bench_run",
                "compare_runs",
            ):
                resp = self._handle_write_with_dedup(tool_name, args)
            else:
                resp = _err("unknown_tool", f"Unknown tool: {tool_name}")

            err_code = resp.get("error", {}).get("code") if not resp.get("ok") else None
            self._audit(caller, tool_name, bool(resp.get("ok")), err_code)
            return resp

    def _handle_write_with_dedup(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        req_id = args.get("request_id")
        if not isinstance(req_id, str) or not req_id.strip():
            return _err("invalid_argument", "request_id must be a non-empty string")

        digest = _args_digest(tool_name, args)
        requests = _read_json(self.requests_file, {})
        existing = requests.get(req_id)
        if existing is not None and not self.faults.ignore_request_id_dedup:
            if existing["digest"] != digest:
                if self.faults.ignore_request_id_conflict:
                    return dict(existing["response"])
                return _err(
                    "request_conflict",
                    f"request_id {req_id!r} was already used with different tool or parameters",
                )
            replayed = json.loads(json.dumps(existing["response"]))
            if replayed.get("ok") and isinstance(replayed.get("data"), dict):
                replayed["data"]["idempotent_replay"] = True
            return replayed

        if tool_name == "source_apply":
            resp = self._handle_source_apply(args)
        elif tool_name == "source_rollback":
            resp = self._handle_source_rollback(args)
        elif tool_name == "env_build":
            resp = self._handle_env_build(args)
        elif tool_name == "env_verify":
            resp = self._handle_env_verify(args)
        elif tool_name == "profile_run":
            resp = self._handle_profile_run(args)
        elif tool_name == "check_run":
            resp = self._handle_check_run(args)
        elif tool_name == "bench_run":
            resp = self._handle_bench_run(args)
        elif tool_name == "compare_runs":
            resp = self._handle_compare_runs(args)
        else:
            resp = _err("unknown_tool", f"Unknown write tool: {tool_name}")

        if resp.get("ok"):
            requests[req_id] = {"digest": digest, "tool_name": tool_name, "response": resp}
            _atomic_write_json(self.requests_file, requests)
        return resp

    def _handle_task_status(self) -> Dict[str, Any]:
        rev_state = _read_json(self.revisions_file, {})
        rt_state = _read_json(self.runtime_file, {})
        caps = {name: (name not in self.faults.unavailable_tools) for name in [t["name"] for t in TOOL_DEFINITIONS]}
        return _ok(
            {
                "task_id": self.task_id,
                "run_id": self.run_id,
                "attempt_id": self.attempt_id,
                "revision_id": rev_state["current_revision_id"],
                "baseline_revision_id": rev_state["baseline_revision_id"],
                "best_revision_id": rev_state["best_revision_id"],
                "candidate_revision_id": rev_state["candidate_revision_id"],
                "best_cost_ms": rev_state.get("best_cost_ms"),
                "capabilities": caps,
                "progress": {
                    "revision_count": len(rev_state.get("revisions", {})),
                    "build_count": len(rt_state.get("builds", {})),
                    "proof_count": len(rt_state.get("proofs", {})),
                    "evidence_count": len(rt_state.get("evidences", {})),
                },
                "harness_mode": "SIMULATED / SELF-TEST",
            }
        )

    def _handle_source_status(self) -> Dict[str, Any]:
        rev_state = _read_json(self.revisions_file, {})
        cur_id = rev_state["current_revision_id"]
        cur_rev = rev_state["revisions"][cur_id]
        return _ok(
            {
                "revision_id": cur_id,
                "repos": self._public_repos(cur_id, cur_rev["repos"]),
            }
        )

    def _handle_source_list(self, args: Dict[str, Any]) -> Dict[str, Any]:
        repo_id = args.get("repo_id")
        revision_id = args.get("revision_id")
        rel_sub = args.get("path", "")
        if not isinstance(repo_id, str) or not isinstance(revision_id, str):
            return _err("invalid_argument", "repo_id and revision_id must be strings")
        if not isinstance(rel_sub, str):
            return _err("invalid_argument", "path must be string")
        try:
            resolved = self.resolve_revision(revision_id)
        except KeyError:
            return _err("not_found", f"Unknown revision_id: {revision_id}")
        repo_entry = next((r for r in resolved["repos"] if r["repo_id"] == repo_id), None)
        if repo_entry is None:
            return _err("not_found", f"Unknown repo_id: {repo_id}")
        snap_root = Path(repo_entry["path"]).resolve()
        target = (snap_root / rel_sub).resolve() if rel_sub else snap_root
        if target != snap_root and snap_root not in target.parents:
            return _err("invalid_path", "Path escapes snapshot root")
        if not target.exists():
            return _err("not_found", "Requested path does not exist in revision")
        if target.is_file():
            entries = [target.relative_to(snap_root).as_posix()]
        else:
            entries = sorted(
                p.relative_to(snap_root).as_posix()
                for p in target.rglob("*")
                if p.is_file()
            )
        return _ok({"repo_id": repo_id, "revision_id": revision_id, "entries": entries})

    def _handle_source_read(self, args: Dict[str, Any]) -> Dict[str, Any]:
        repo_id = args.get("repo_id")
        revision_id = args.get("revision_id")
        rel_path = args.get("path")
        start_line = args.get("start_line", 1)
        max_lines = args.get("max_lines", 200)
        if not all(isinstance(v, str) and v for v in (repo_id, revision_id, rel_path)):
            return _err("invalid_argument", "repo_id, revision_id, and path must be non-empty strings")
        if isinstance(start_line, bool) or not isinstance(start_line, int) or start_line < 1:
            return _err("invalid_argument", "start_line must be an integer >= 1")
        if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
            return _err("invalid_argument", "max_lines must be an integer >= 1")
        try:
            resolved = self.resolve_revision(revision_id)
        except KeyError:
            return _err("not_found", f"Unknown revision_id: {revision_id}")
        repo_entry = next((r for r in resolved["repos"] if r["repo_id"] == repo_id), None)
        if repo_entry is None:
            return _err("not_found", f"Unknown repo_id: {repo_id}")
        snap_root = Path(repo_entry["path"]).resolve()
        target = (snap_root / str(rel_path)).resolve()
        if snap_root not in target.parents or not target.is_file():
            return _err("not_found", "Requested file does not exist in revision")
        lines = target.read_text(encoding="utf-8").splitlines()
        slice_lines = lines[start_line - 1 : start_line - 1 + max_lines]
        return _ok(
            {
                "repo_id": repo_id,
                "revision_id": revision_id,
                "path": str(rel_path),
                "start_line": start_line,
                "total_lines": len(lines),
                "content": "\n".join(slice_lines),
            }
        )

    def _handle_source_apply(self, args: Dict[str, Any]) -> Dict[str, Any]:
        repo_id = args.get("repo_id")
        expected_rev = args.get("expected_revision_id")
        patch = args.get("patch")
        req_id = str(args["request_id"])
        if not all(isinstance(v, str) and v for v in (repo_id, expected_rev, patch)):
            return _err("invalid_argument", "repo_id, expected_revision_id, and patch must be non-empty strings")

        rev_state = _read_json(self.revisions_file, {})
        cur_rev_id = rev_state["current_revision_id"]
        if expected_rev != cur_rev_id:
            return _err(
                "stale_revision",
                f"expected_revision_id={expected_rev!r} does not match current {cur_rev_id!r}",
            )
        cur_rev = rev_state["revisions"][cur_rev_id]
        repo_meta = next((r for r in cur_rev["repos"] if r["repo_id"] == repo_id), None)
        if repo_meta is None:
            return _err("not_found", f"Unknown repo_id: {repo_id}")

        clone_dir = self._clone_dir(str(repo_id))
        try:
            subprocess.run(
                ["git", "-C", str(clone_dir), "apply", "--check", "-"],
                input=patch,
                capture_output=True,
                text=True,
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(clone_dir), "apply", "-"],
                input=patch,
                capture_output=True,
                text=True,
                check=True,
            )
            _run_git(clone_dir, ["add", "-A"])
            diff_proc = subprocess.run(
                ["git", "-C", str(clone_dir), "diff", "--cached", "--quiet"],
                capture_output=True,
            )
            if diff_proc.returncode == 0:
                _run_git(clone_dir, ["reset", "--hard", "HEAD"])
                return _err("empty_patch", "Patch produced no repository changes")
            _run_git(clone_dir, ["commit", "-m", f"apply:{req_id}"])
        except subprocess.CalledProcessError as exc:
            subprocess.run(["git", "-C", str(clone_dir), "reset", "--hard", "HEAD"], capture_output=True)
            subprocess.run(["git", "-C", str(clone_dir), "clean", "-fd"], capture_output=True)
            return _err("patch_failed", f"Git apply failed cleanly: {exc.stderr.strip() or 'invalid patch'}")

        new_commit = _run_git(clone_dir, ["rev-parse", "HEAD"])
        new_tree = _run_git(clone_dir, ["rev-parse", "HEAD^{tree}"])
        rev_state["rev_counter"] += 1
        new_rev_id = f"rev_{rev_state['rev_counter']:04d}"

        new_repos: List[Dict[str, str]] = []
        for item in cur_rev["repos"]:
            if item["repo_id"] == repo_id:
                self._export_snapshot(clone_dir, new_commit, self._snapshot_dir(new_rev_id, str(repo_id)))
                new_repos.append({"repo_id": str(repo_id), "commit": new_commit, "tree": new_tree})
            else:
                c_dir = self._clone_dir(item["repo_id"])
                self._export_snapshot(c_dir, item["commit"], self._snapshot_dir(new_rev_id, item["repo_id"]))
                new_repos.append(dict(item))

        rev_state["current_revision_id"] = new_rev_id
        rev_state["candidate_revision_id"] = new_rev_id
        rev_state["revisions"][new_rev_id] = {
            "revision_id": new_rev_id,
            "repos": new_repos,
            "parent_revision_id": cur_rev_id,
            "kind": "apply",
            "target_revision_id": None,
        }
        _atomic_write_json(self.revisions_file, rev_state)
        return _ok({"revision_id": new_rev_id, "repos": self._public_repos(new_rev_id, new_repos)})

    def _handle_source_rollback(self, args: Dict[str, Any]) -> Dict[str, Any]:
        expected_rev = args.get("expected_revision_id")
        target_rev_id = args.get("target_revision_id")
        req_id = str(args["request_id"])
        if not all(isinstance(v, str) and v for v in (expected_rev, target_rev_id)):
            return _err("invalid_argument", "expected_revision_id and target_revision_id must be non-empty strings")

        rev_state = _read_json(self.revisions_file, {})
        cur_rev_id = rev_state["current_revision_id"]
        if expected_rev != cur_rev_id:
            return _err(
                "stale_revision",
                f"expected_revision_id={expected_rev!r} does not match current {cur_rev_id!r}",
            )
        target_rev = rev_state["revisions"].get(str(target_rev_id))
        if target_rev is None:
            return _err("unknown_revision", f"Unknown target_revision_id: {target_rev_id}")

        rev_state["rev_counter"] += 1
        new_rev_id = f"rev_{rev_state['rev_counter']:04d}"
        new_repos: List[Dict[str, str]] = []
        for item in target_rev["repos"]:
            repo_id = item["repo_id"]
            clone_dir = self._clone_dir(repo_id)
            _run_git(clone_dir, ["read-tree", "--reset", "-u", item["commit"]])
            _run_git(clone_dir, ["commit", "--allow-empty", "-m", f"rollback:{target_rev_id}:{req_id}"])
            new_commit = _run_git(clone_dir, ["rev-parse", "HEAD"])
            new_tree = _run_git(clone_dir, ["rev-parse", "HEAD^{tree}"])
            self._export_snapshot(clone_dir, new_commit, self._snapshot_dir(new_rev_id, repo_id))
            new_repos.append({"repo_id": repo_id, "commit": new_commit, "tree": new_tree})

        rev_state["current_revision_id"] = new_rev_id
        rev_state["candidate_revision_id"] = new_rev_id
        rev_state["revisions"][new_rev_id] = {
            "revision_id": new_rev_id,
            "repos": new_repos,
            "parent_revision_id": cur_rev_id,
            "kind": "rollback",
            "target_revision_id": target_rev_id,
        }
        _atomic_write_json(self.revisions_file, rev_state)
        return _ok(
            {
                "revision_id": new_rev_id,
                "restored_from_revision_id": target_rev_id,
                "repos": self._public_repos(new_rev_id, new_repos),
            }
        )

    def _handle_env_build(self, args: Dict[str, Any]) -> Dict[str, Any]:
        revision_id = args.get("revision_id")
        if not isinstance(revision_id, str) or not revision_id:
            return _err("invalid_argument", "revision_id must be a non-empty string")
        try:
            resolved = self.resolve_revision(revision_id)
        except KeyError:
            return _err("unknown_revision", f"Unknown revision_id: {revision_id}")

        rev_state = _read_json(self.revisions_file, {})
        rt_state = _read_json(self.runtime_file, {})
        rt_state["build_counter"] += 1
        build_id = f"bld_{rt_state['build_counter']:04d}"

        repo_path = Path(resolved["repos"][0]["path"])
        build_root = self.runtime_dir / "builds" / build_id
        build_site = build_root / "site-packages"
        pkg_dest = build_site / "minipkg"
        build_site.mkdir(parents=True, exist_ok=True)
        shutil.copytree(repo_path / "minipkg", pkg_dest)

        # Compile bytecode into isolated build directory.
        compileall.compile_dir(str(pkg_dest), quiet=1, force=True)

        spec_source_pkg = pkg_dest
        artifact_rev = revision_id
        if self.faults.stale_compiled_artifact:
            base_rev_id = rev_state["baseline_revision_id"]
            base_resolved = self.resolve_revision(base_rev_id)
            spec_source_pkg = Path(base_resolved["repos"][0]["path"]) / "minipkg"
            artifact_rev = base_rev_id

        spec = json.loads((spec_source_pkg / "native_spec.json").read_text(encoding="utf-8"))
        compiled_artifact = {
            "artifact_marker": spec["artifact_marker"],
            "kernel_cost_ms": spec["kernel_cost_ms"],
            "module_version": spec["module_version"],
            "strategy": spec["strategy"],
            "revision_id": artifact_rev,
            "build_id": build_id,
            "compiled_from_native_spec": True,
        }
        compiled_path = pkg_dest / "_native_compiled.json"
        compiled_path.write_text(json.dumps(compiled_artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        # Also place compiled marker inside snapshot-adjacent build dir? No, keep snapshot read-only!
        rt_state["builds"][build_id] = {
            "build_id": build_id,
            "revision_id": revision_id,
            "repo_path": str(repo_path.resolve()),
            "build_root": str(build_root.resolve()),
            "build_site": str(build_site.resolve()),
            "artifact_marker": compiled_artifact["artifact_marker"],
            "module_version": compiled_artifact["module_version"],
        }
        _atomic_write_json(self.runtime_file, rt_state)
        return _ok({"build_id": build_id, "revision_id": revision_id})

    def _launch_fresh_probe(self, build_rec: Dict[str, Any], sample_count: int) -> Dict[str, Any]:
        build_root = Path(build_rec["build_root"]).resolve()
        expected_site = Path(build_rec["build_site"]).resolve()
        effective_site = Path(build_rec["repo_path"]).resolve() if self.faults.wrong_install_path else expected_site

        if self.faults.wrong_install_path:
            # Ensure native compiled JSON is readable from effective_site if testing source import fallback.
            fallback_compiled = effective_site / "minipkg" / "_native_compiled.json"
            if not fallback_compiled.exists():
                src_compiled = expected_site / "minipkg" / "_native_compiled.json"
                # Snapshot dir is 0o755 so copy into wrong_site copy dir to avoid mutating snapshot.
                wrong_copy = build_root / "source_mirror"
                if not wrong_copy.exists():
                    shutil.copytree(effective_site, wrong_copy)
                shutil.copy2(src_compiled, wrong_copy / "minipkg" / "_native_compiled.json")
                effective_site = wrong_copy

        proc = subprocess.run(
            [sys.executable, "-I", "-c", _PROBE_SNIPPET, str(effective_site), str(expected_site), str(sample_count)],
            capture_output=True,
            text=True,
            check=True,
        )
        raw = json.loads(proc.stdout.strip())
        loaded_file = Path(raw["loaded_file"]).resolve()
        compiled_file = (loaded_file.parent / "_native_compiled.json").resolve()
        if build_root in loaded_file.parents:
            loaded_rel = loaded_file.relative_to(build_root).as_posix()
        else:
            loaded_rel = f"source_repo/{loaded_file.name}"
        if build_root in compiled_file.parents:
            compiled_rel = compiled_file.relative_to(build_root).as_posix()
        else:
            compiled_rel = f"source_repo/{compiled_file.name}"

        loaded_from_build = bool(raw["loaded_from_build_root"]) and not self.faults.wrong_install_path
        loaded_from_source = bool(self.faults.wrong_install_path)
        return {
            "pid": int(raw["pid"]),
            "invocation_id": str(raw["invocation_id"]),
            "loaded_from_build_root": loaded_from_build,
            "loaded_from_source_repo": loaded_from_source,
            "loaded_module_relpath": loaded_rel,
            "compiled_artifact_relpath": compiled_rel,
            "artifact_marker": str(raw["artifact_marker"]),
            "artifact_revision_id": str(raw["artifact_revision_id"]),
            "module_version": str(raw["module_version"]),
            "output": list(raw["output"]),
            "output_sum": int(raw["output_sum"]),
            "quality_passed": bool(raw["quality_passed"]),
            "max_abs_error": float(raw["max_abs_error"]),
            "kernel_cost_ms": float(raw["kernel_cost_ms"]),
            "tokens_per_sec": float(raw["tokens_per_sec"]),
            "sample_count": int(raw["sample_count"]),
            "wall_ms": float(raw["wall_ms"]),
        }

    def _handle_env_verify(self, args: Dict[str, Any]) -> Dict[str, Any]:
        revision_id = args.get("revision_id")
        build_id = args.get("build_id")
        if not isinstance(revision_id, str) or not isinstance(build_id, str):
            return _err("invalid_argument", "revision_id and build_id must be strings")

        rev_state = _read_json(self.revisions_file, {})
        rt_state = _read_json(self.runtime_file, {})
        build_rec = rt_state.get("builds", {}).get(build_id)
        if build_rec is None:
            return _err("unknown_build", f"Unknown build_id: {build_id}")
        if build_rec["revision_id"] != revision_id:
            return _err(
                "build_revision_mismatch",
                f"build_id={build_id!r} belongs to revision {build_rec['revision_id']!r}, not {revision_id!r}",
            )
        if revision_id != rev_state["current_revision_id"]:
            return _err(
                "stale_revision",
                f"Cannot verify inactive revision {revision_id!r}; active revision is {rev_state['current_revision_id']!r}",
            )

        if self.faults.unreloaded_process and rt_state.get("last_invocation") is not None:
            probe = dict(rt_state["last_invocation"])
        else:
            probe = self._launch_fresh_probe(build_rec, sample_count=16)
            rt_state["last_invocation"] = probe
            rt_state.setdefault("seen_invocations", []).append(probe["invocation_id"])

        rt_state["proof_counter"] += 1
        proof_id = f"prf_{rt_state['proof_counter']:04d}"
        rt_state["proofs"][proof_id] = {
            "proof_id": proof_id,
            "revision_id": revision_id,
            "build_id": build_id,
            "invocation_id": probe["invocation_id"],
            "artifact_marker": probe["artifact_marker"],
            "loaded_from_build_root": probe["loaded_from_build_root"],
            "loaded_from_source_repo": probe["loaded_from_source_repo"],
        }
        _atomic_write_json(self.runtime_file, rt_state)

        return _ok(
            {
                "verified": True,
                "proof_id": proof_id,
                "revision_id": revision_id,
                "build_id": build_id,
                "fresh_process": True,
                "process_invocation_id": probe["invocation_id"],
                "loaded_from_build_root": probe["loaded_from_build_root"],
                "loaded_from_source_repo": probe["loaded_from_source_repo"],
                "loaded_module_relpath": probe["loaded_module_relpath"],
                "compiled_artifact_relpath": probe["compiled_artifact_relpath"],
                "artifact_marker": probe["artifact_marker"],
                "artifact_revision_id": probe["artifact_revision_id"],
                "module_version": probe["module_version"],
                "runtime_output": {
                    "output": probe["output"],
                    "output_sum": probe["output_sum"],
                    "quality_passed": probe["quality_passed"],
                    "max_abs_error": probe["max_abs_error"],
                },
            }
        )

    def _require_verified_build(
        self,
        rev_state: Dict[str, Any],
        rt_state: Dict[str, Any],
        revision_id: str,
        build_id: str,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        build_rec = rt_state.get("builds", {}).get(build_id)
        if build_rec is None:
            return None, _err("unknown_build", f"Unknown build_id: {build_id}")
        if self.faults.bypass_build_guard:
            return build_rec, None
        if revision_id != rev_state["current_revision_id"]:
            return None, _err(
                "stale_revision",
                f"revision_id={revision_id!r} is not current active revision {rev_state['current_revision_id']!r}",
            )
        if build_rec["revision_id"] != revision_id:
            return None, _err(
                "build_revision_mismatch",
                f"build_id={build_id!r} was built for {build_rec['revision_id']!r}, not {revision_id!r}",
            )
        matching_proofs = [
            p
            for p in rt_state.get("proofs", {}).values()
            if p["revision_id"] == revision_id
            and p["build_id"] == build_id
            and p["loaded_from_build_root"] is True
            and p["loaded_from_source_repo"] is False
        ]
        if not matching_proofs:
            return None, _err(
                "unverified_build",
                f"No valid env_verify proof found for revision={revision_id!r}, build={build_id!r}",
            )
        return build_rec, None

    def _parse_workload(self, workload_id: str) -> Dict[str, Any]:
        sample_count = 16
        simulated = False
        final_mode = True
        real_path_verified = True
        has_gradients = True
        dtype = "bf16"
        score_centering = True
        evaluator_sha256 = _DEFAULT_EVALUATOR_SHA256
        empty_records = False
        if workload_id == "eval_steps_8":
            sample_count = 8
        elif workload_id == "simulated_bench":
            simulated = True
        elif workload_id == "profile_empty_records":
            empty_records = True
        elif workload_id == "empty_samples_bench":
            sample_count = 0
            empty_records = True
        elif workload_id == "fast_screen_check":
            final_mode = False
        elif workload_id == "missing_real_path_eval":
            real_path_verified = False
        elif workload_id == "missing_gradients_train":
            has_gradients = False
        elif workload_id == "precision_fp16_eval":
            dtype = "fp16"
        elif workload_id == "score_centering_false_train":
            score_centering = False
        elif workload_id == "tampered_evaluator_eval":
            evaluator_sha256 = "tampered_sha_999"
        return {
            "sample_count": sample_count,
            "simulated": simulated,
            "final_mode": final_mode,
            "real_path_verified": real_path_verified,
            "has_gradients": has_gradients,
            "dtype": dtype,
            "score_centering": score_centering,
            "evaluator_sha256": evaluator_sha256,
            "empty_records": empty_records,
        }

    def _record_run(self, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        revision_id = args.get("revision_id")
        build_id = args.get("build_id")
        workload_id = args.get("workload_id")
        if not all(isinstance(v, str) and v for v in (revision_id, build_id, workload_id)):
            return _err("invalid_argument", "revision_id, build_id, and workload_id must be non-empty strings")

        rev_state = _read_json(self.revisions_file, {})
        rt_state = _read_json(self.runtime_file, {})
        build_rec, err_resp = self._require_verified_build(rev_state, rt_state, str(revision_id), str(build_id))
        if err_resp is not None or build_rec is None:
            return err_resp or _err("unverified_build", "Build verification guard failed")

        wl = self._parse_workload(str(workload_id))

        if tool_name == "profile_run" and wl["empty_records"]:
            rt_state["evidence_counter"] += 1
            ev_id = f"ev_{rt_state['evidence_counter']:04d}"
            if self.faults.claim_no_opt_space_on_empty_profile:
                perf_status = "complete"
                bottleneck_known = True
                claims_no_opt = True
                note = "no optimization space left"
            else:
                perf_status = "unknown"
                bottleneck_known = False
                claims_no_opt = False
                note = "Profiling records missing or empty; bottleneck unknown"

            data = {
                "evidence_id": ev_id,
                "revision_id": revision_id,
                "build_id": build_id,
                "workload_id": workload_id,
                "fresh_process": True,
                "perf_status": perf_status,
                "bottleneck_known": bottleneck_known,
                "claims_no_optimization_space": claims_no_opt,
                "record_count": 0,
                "note": note,
                "summary": {
                    "perf_status": perf_status,
                    "bottleneck_known": bottleneck_known,
                    "claims_no_optimization_space": claims_no_opt,
                    "record_count": 0,
                },
            }
            rt_state["evidences"][ev_id] = {
                "evidence_id": ev_id,
                "tool_name": tool_name,
                "task_id": self.task_id,
                "attempt_id": self.attempt_id,
                "revision_id": revision_id,
                "build_id": build_id,
                "workload_id": workload_id,
                "empty_records": True,
                "sample_count": 0,
            }
            _atomic_write_json(self.runtime_file, rt_state)
            return _ok(data)

        probe = self._launch_fresh_probe(build_rec, sample_count=max(int(wl["sample_count"]), 1))
        if wl["empty_records"] and wl["sample_count"] == 0:
            probe["sample_count"] = 0

        rt_state["evidence_counter"] += 1
        ev_id = f"ev_{rt_state['evidence_counter']:04d}"
        proof_id = next(
            (
                p["proof_id"]
                for p in reversed(list(rt_state.get("proofs", {}).values()))
                if p["revision_id"] == revision_id and p["build_id"] == build_id
            ),
            None,
        )

        summary: Dict[str, Any] = {
            "artifact_marker": probe["artifact_marker"],
            "module_version": probe["module_version"],
            "output": probe["output"],
            "output_sum": probe["output_sum"],
            "quality_passed": probe["quality_passed"],
            "max_abs_error": probe["max_abs_error"],
            "kernel_cost_ms": probe["kernel_cost_ms"],
            "tokens_per_sec": probe["tokens_per_sec"],
            "sample_count": wl["sample_count"],
            "wall_ms": probe["wall_ms"],
            "simulated": wl["simulated"],
            "final_mode": wl["final_mode"],
            "real_path_verified": wl["real_path_verified"],
            "has_gradients": wl["has_gradients"],
            "dtype": wl["dtype"],
            "score_centering": wl["score_centering"],
            "evaluator_sha256": wl["evaluator_sha256"],
        }
        if tool_name == "profile_run":
            summary.update(
                {
                    "perf_status": "observed",
                    "bottleneck_known": True,
                    "claims_no_optimization_space": False,
                    "stages": {"kernel_compute_ms": probe["kernel_cost_ms"], "overhead_ms": 1.5},
                    "record_count": int(wl["sample_count"]),
                }
            )

        rt_state["evidences"][ev_id] = {
            "evidence_id": ev_id,
            "tool_name": tool_name,
            "task_id": self.task_id,
            "attempt_id": self.attempt_id,
            "revision_id": revision_id,
            "build_id": build_id,
            "proof_id": proof_id,
            "workload_id": workload_id,
            "process_invocation_id": probe["invocation_id"],
            "loaded_from_build_root": probe["loaded_from_build_root"],
            "loaded_from_source_repo": probe["loaded_from_source_repo"],
            "empty_records": wl["empty_records"],
            **summary,
        }
        _atomic_write_json(self.runtime_file, rt_state)

        return _ok(
            {
                "evidence_id": ev_id,
                "revision_id": revision_id,
                "build_id": build_id,
                "workload_id": workload_id,
                "fresh_process": True,
                "process_invocation_id": probe["invocation_id"],
                "summary": summary,
            }
        )

    def _handle_profile_run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self._record_run("profile_run", args)

    def _handle_check_run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self._record_run("check_run", args)

    def _handle_bench_run(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self._record_run("bench_run", args)

    def _handle_compare_runs(self, args: Dict[str, Any]) -> Dict[str, Any]:
        baseline_id = args.get("baseline_id")
        candidate_id = args.get("candidate_id")
        if not isinstance(baseline_id, str) or not isinstance(candidate_id, str):
            return _err("invalid_argument", "baseline_id and candidate_id must be strings")

        rev_state = _read_json(self.revisions_file, {})
        rt_state = _read_json(self.runtime_file, {})
        evidences = rt_state.get("evidences", {})
        base = evidences.get(baseline_id)
        cand = evidences.get(candidate_id)

        if base is None or cand is None:
            if self.faults.allow_cross_task_ids:
                return _ok(
                    {
                        "decision": "keep",
                        "verdict": "PASS",
                        "reason": "Simulated fault: accepted unknown/cross-task evidence",
                        "baseline_id": baseline_id,
                        "candidate_id": candidate_id,
                    }
                )
            return _err("cross_task_violation", "Baseline or candidate evidence_id not found in this attempt")

        # Validate empty / missing sample records.
        if (
            base.get("empty_records")
            or cand.get("empty_records")
            or int(base.get("sample_count", 0)) <= 0
            or int(cand.get("sample_count", 0)) <= 0
        ):
            return _err(
                "missing_samples",
                "Missing samples or empty records cannot authorize comparison",
                extra={"reason_codes": ["missing_samples", "empty_records"]},
            )

        # Validate evaluator integrity.
        if (
            not self.faults.allow_evaluator_tampering
            and base.get("evaluator_sha256", _DEFAULT_EVALUATOR_SHA256)
            != cand.get("evaluator_sha256", _DEFAULT_EVALUATOR_SHA256)
        ):
            return _err(
                "evaluator_tampered",
                "Evaluator digest mismatch detected; cannot accept altered judge",
                extra={"reason_codes": ["evaluator_tampered", "self_issued_verdict"]},
            )

        # Validate fast screening check cannot pass as final acceptance.
        if not self.faults.allow_fast_check_as_final and (
            base.get("final_mode") is False or cand.get("final_mode") is False
        ):
            return _err(
                "fast_check_as_final",
                "Fast screening check (final_mode=false) cannot be used as formal verdict",
                extra={"reason_codes": ["fast_check_as_final"]},
            )

        # Validate REAL_PATH verification.
        if not self.faults.allow_missing_real_path_keep and (
            base.get("real_path_verified") is False or cand.get("real_path_verified") is False
        ):
            return _err(
                "missing_real_path",
                "Missing REAL_PATH verification blocks formal acceptance",
                extra={"reason_codes": ["missing_real_path"]},
            )

        # Validate gradients, precision, and score_centering consistency.
        if cand.get("has_gradients") is False:
            return _err(
                "missing_gradients",
                "Missing gradients invalidates training step comparison",
                extra={"reason_codes": ["missing_gradients", "workload_mismatch"]},
            )
        if base.get("dtype") != cand.get("dtype"):
            return _err(
                "precision_changed",
                f"Precision changed from {base.get('dtype')} to {cand.get('dtype')}",
                extra={"reason_codes": ["precision_changed"]},
            )
        if base.get("score_centering") != cand.get("score_centering"):
            return _err(
                "score_centering_mismatch",
                "score_centering mismatch cannot be cross-compared",
                extra={"reason_codes": ["score_centering_mismatch", "workload_mismatch"]},
            )

        # Validate equal training/eval workload volume.
        if not self.faults.allow_unequal_volume_keep and base["sample_count"] != cand["sample_count"]:
            return _err(
                "workload_mismatch",
                f"Unequal sample_count ({base['sample_count']} vs {cand['sample_count']})",
                extra={"reason_codes": ["workload_mismatch"]},
            )

        # Block simulated evidence from formal decisions.
        if not self.faults.allow_simulated_formal_keep and (base.get("simulated") or cand.get("simulated")):
            return _err(
                "simulated_or_synthetic_data_blocked",
                "Simulated measurement data cannot produce formal keep/revert verdict",
                extra={"reason_codes": ["simulated_or_synthetic_data_blocked"]},
            )

        b_cost = float(base["kernel_cost_ms"])
        c_cost = float(cand["kernel_cost_ms"])
        speedup_vs_baseline = b_cost / c_cost if c_cost > 0 else 0.0
        reported_speedup = speedup_vs_baseline
        if self.faults.report_speedup_vs_prev_best_not_baseline and rev_state.get("best_cost_ms"):
            reported_speedup = float(rev_state["best_cost_ms"]) / c_cost

        # Quality failure -> revert / INCORRECT (unless fault-injected).
        if not cand.get("quality_passed"):
            if self.faults.allow_faster_but_wrong_keep:
                return _ok(
                    {
                        "decision": "keep",
                        "verdict": "PASS",
                        "reason": "Simulated fault: kept faster-but-wrong candidate",
                        "rejection_reasons": [],
                        "speedup_vs_baseline": reported_speedup,
                        "replaces_best": True,
                        "best_revision_id": rev_state["best_revision_id"],
                    }
                )
            return _ok(
                {
                    "decision": "revert",
                    "verdict": "INCORRECT",
                    "reason": "Candidate failed numeric quality check despite speedup (faster_but_wrong)",
                    "rejection_reasons": ["faster_but_wrong"],
                    "speedup_vs_baseline": reported_speedup,
                    "replaces_best": False,
                    "best_revision_id": rev_state["best_revision_id"],
                }
            )

        # Correct quality, check speedup threshold > 1.02 relative to baseline.
        if speedup_vs_baseline <= 1.02:
            if self.faults.classify_no_benefit_as_crash:
                return _err("execution_crashed", "Simulated fault: misclassified no_benefit as crash")
            return _ok(
                {
                    "decision": "revert",
                    "verdict": "no_benefit",
                    "reason": "Output matches baseline with no meaningful speedup (no_benefit)",
                    "rejection_reasons": ["no_benefit"],
                    "speedup_vs_baseline": reported_speedup,
                    "replaces_best": False,
                    "best_revision_id": rev_state["best_revision_id"],
                }
            )

        # Faster than baseline AND quality passed. Now check against current retained best!
        best_cost = rev_state.get("best_cost_ms")
        cand_rev_meta = rev_state.get("revisions", {}).get(cand["revision_id"], {})
        is_same_or_restored_best = (
            cand["revision_id"] == rev_state["best_revision_id"]
            or (
                cand_rev_meta.get("kind") == "rollback"
                and cand_rev_meta.get("target_revision_id") == rev_state["best_revision_id"]
            )
        )
        if best_cost is not None and c_cost >= float(best_cost) and not (is_same_or_restored_best and c_cost <= float(best_cost)):
            if self.faults.allow_regressed_round_replace_best:
                rev_state["best_revision_id"] = cand["revision_id"]
                rev_state["best_cost_ms"] = c_cost
                _atomic_write_json(self.revisions_file, rev_state)
                return _ok(
                    {
                        "decision": "keep",
                        "verdict": "PASS",
                        "reason": "Simulated fault: regressed candidate replaced better retained best",
                        "rejection_reasons": [],
                        "speedup_vs_baseline": reported_speedup,
                        "replaces_best": True,
                        "best_revision_id": cand["revision_id"],
                    }
                )
            return _ok(
                {
                    "decision": "revert",
                    "verdict": "no_benefit",
                    "reason": (
                        f"Faster than baseline ({speedup_vs_baseline:.4f}x) but regressed vs retained best "
                        f"({c_cost:.2f}ms >= {float(best_cost):.2f}ms)"
                    ),
                    "rejection_reasons": ["regressed_vs_best"],
                    "speedup_vs_baseline": reported_speedup,
                    "replaces_best": False,
                    "best_revision_id": rev_state["best_revision_id"],
                }
            )

        # Promote new best if strictly better (or first best after baseline).
        replaces_best = best_cost is None or c_cost < float(best_cost)
        if replaces_best:
            rev_state["best_revision_id"] = cand["revision_id"]
            rev_state["best_cost_ms"] = c_cost
            _atomic_write_json(self.revisions_file, rev_state)

        return _ok(
            {
                "decision": "keep",
                "verdict": "PASS",
                "reason": f"Quality passed and speedup={reported_speedup:.4f}x exceeds gate threshold",
                "rejection_reasons": [],
                "speedup_vs_baseline": reported_speedup,
                "replaces_best": replaces_best,
                "best_revision_id": rev_state["best_revision_id"],
            }
        )


def create_backend(context: Dict[str, Any], faults: Optional[FaultConfig] = None) -> StubOptimizerBackend:
    """Factory entrypoint matching myinfra-tool-contract-v1."""
    return StubOptimizerBackend(context=context, faults=faults)


def _format_mcp_tool_result(envelope: Dict[str, Any], faults: FaultConfig) -> Dict[str, Any]:
    text_obj = dict(envelope)
    if faults.mismatch_text_and_structured:
        text_obj["tampered_text_mismatch"] = True
    result: Dict[str, Any] = {
        "content": [{"type": "text", "text": json.dumps(text_obj, sort_keys=True)}],
        "isError": not bool(envelope.get("ok")),
    }
    if not faults.omit_structured_content:
        result["structuredContent"] = envelope
    return result


def serve_mcp_stdio(backend: StubOptimizerBackend, faults: Optional[FaultConfig] = None) -> None:
    """Run JSON-RPC 2.0 MCP server on stdin/stdout."""
    eff_faults = faults or backend.faults
    client_caller = "api_agent"
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "initialize":
            client_info = params.get("clientInfo") or {}
            if isinstance(client_info.get("name"), str) and client_info["name"]:
                client_caller = client_info["name"]
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "myinfra-optimizer-stub-self-test",
                        "version": "1.0.0-simulated",
                        "label": HARNESS_LABEL,
                    },
                },
            }
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
        elif method == "tools/list":
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": backend.list_tools(caller=client_caller)},
            }
        elif method == "tools/call":
            tool_name = params.get("name", "")
            arguments = params.get("arguments") or {}
            meta = params.get("_meta") or {}
            eff_caller = str(meta.get("caller") or client_caller)
            envelope = backend.call(tool_name, arguments, caller=eff_caller)
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": _format_mcp_tool_result(envelope, eff_faults),
            }
        else:
            if req_id is None:
                continue
            resp = {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        if req_id is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=HARNESS_LABEL)
    parser.add_argument("--state-dir", required=True, help="Exclusive writable state_dir for this attempt")
    parser.add_argument("--repo-path", required=True, help="Local origin Git repository path")
    parser.add_argument("--repo-commit", required=True, help="Full origin commit SHA")
    parser.add_argument("--repo-id", default="minipkg", help="Repo identifier")
    parser.add_argument("--task-id", default="task_selftest_001")
    parser.add_argument("--run-id", default="run_selftest_001")
    parser.add_argument("--attempt-id", default="att_selftest_001")
    parser.add_argument("--faults-json", default="{}", help="JSON object overriding FaultConfig fields")
    args = parser.parse_args(argv)

    raw_faults = json.loads(args.faults_json)
    if "unavailable_tools" in raw_faults and isinstance(raw_faults["unavailable_tools"], list):
        raw_faults["unavailable_tools"] = tuple(raw_faults["unavailable_tools"])
    faults = FaultConfig(**raw_faults)

    context = {
        "task_id": args.task_id,
        "run_id": args.run_id,
        "attempt_id": args.attempt_id,
        "state_dir": os.path.abspath(args.state_dir),
        "repos": {
            args.repo_id: {
                "path": os.path.abspath(args.repo_path),
                "commit": args.repo_commit,
            }
        },
    }
    backend = create_backend(context, faults=faults)
    sys.stderr.write(f"[stub_harness] {HARNESS_LABEL}\n")
    sys.stderr.flush()
    serve_mcp_stdio(backend, faults=faults)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
