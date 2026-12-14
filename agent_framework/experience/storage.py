"""Local rehearsal storage. No connection is opened before policy checks."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import stat
import tempfile
import time

from agent_framework.schemas import canonical_digest

from .candidate import ApprovedEdit, approved_edits, target
from .evidence import OPERATIONS, conditions, identifier, number, require, staging_profile


@dataclass(frozen=True)
class Binding:
    project: Path
    state: Path
    actor: str
    group: str
    profile: str
    policy: str
    methods: frozenset
    ttl: float
    target: str | None
    edits: tuple[ApprovedEdit, ...]


def _directory(value):
    require(isinstance(value, str) and Path(value).is_absolute())
    path = Path(value)
    require(not path.is_symlink() and path.is_dir())
    return path.resolve(strict=True)


def authorize(context, tool=None):
    cfg = context["experience"]
    require(cfg["mode"] == "rehearsal" and cfg["history"] is True and cfg["learning"] is True)
    require(cfg["blind"] is False and cfg["cold_start"] is False)
    require(cfg.get("purpose") == "development")
    for key in ("blind", "cold_start"):
        require(context.get(key, False) is False)
    for key in ("history", "learning"):
        require(context.get(key, True) is True)
    require(number(cfg["expires_at"]) and time.time() < cfg["expires_at"])
    require(context["cancelled"]() is False, "cancelled")
    # Both policy layers must permit the operation if both are provided.
    policies = [source["allow_tools"] for source in (context, cfg) if "allow_tools" in source]
    require(policies and all(isinstance(p, (list, tuple, frozenset, set))
                             and all(isinstance(t, str) for t in p) for p in policies))
    allowed = set.intersection(*(set(p) for p in policies))
    if tool is None:
        require(cfg.get("curate") is True
                and {"recipe_match", "skills_read", "recipe_register"} <= allowed)
    elif tool:
        require(tool in allowed)
        if tool in ("recipe_match", "skills_read", "recipe_feedback"):
            require({"recipe_match", "skills_read"} <= allowed)

    ids = {key: context[key] for key in ("task_id", "run_id", "attempt_id")}
    require(all(identifier(v) for v in ids.values()))
    require(all(identifier(cfg[k]) for k in ("project_id", "scope", "policy_revision")))
    methods = cfg["methods"]
    require(isinstance(methods, list) and set(methods) <= OPERATIONS.keys())
    ttl = cfg.get("grant_ttl_s", 300)
    require(number(ttl))
    profile = cfg["profile"]
    fingerprint = conditions(profile)
    scope = {"project": cfg["project_id"], "scope": cfg["scope"],
             "task": profile["task"], "goal": profile["goal"]}
    if staging_profile(profile):
        # Prior latency-only observations cannot support byte-saving claims.
        scope["metric"] = "scratch_bytes"
    group = canonical_digest(scope)
    project = _directory(cfg["project_dir"])
    state = _directory(context["state_dir"])
    require(project != state and project not in state.parents and state not in project.parents)
    # The caller supplies a fresh dedicated directory, never a package or a
    # singleton production store. Resolve /tmp aliases on macOS before comparing.
    package = Path(__file__).resolve().parents[1]
    require(any(base.resolve() in project.parents
                for base in (Path(tempfile.gettempdir()), Path("/tmp"))))
    require(all(package != p and package not in p.parents for p in (project, state)))
    policy = canonical_digest({"revision": cfg["policy_revision"], "allowed": sorted(allowed),
                               "expires_at": cfg["expires_at"], "curate": cfg.get("curate", False)})
    edits = approved_edits(cfg, fingerprint) if "recipe_feedback" in allowed else ()
    return Binding(project, state, canonical_digest(ids), group, fingerprint,
                   policy, frozenset(methods), ttl, target(cfg) if edits else None, edits)


_SCHEMA = (
    """CREATE TABLE IF NOT EXISTS heads (
        skill TEXT PRIMARY KEY, owner TEXT, method TEXT, version INTEGER,
        epoch INTEGER, archived INTEGER)""",
    """CREATE TABLE IF NOT EXISTS versions (
        skill TEXT, version INTEGER, profile TEXT, label TEXT, source TEXT, expires REAL,
        frozen INTEGER DEFAULT 0, PRIMARY KEY(skill, version))""",
    """CREATE TABLE IF NOT EXISTS events (
        seq INTEGER PRIMARY KEY, skill TEXT, version INTEGER, actor TEXT, kind TEXT,
        at REAL, details TEXT)""",
    """CREATE TABLE IF NOT EXISTS observations (
        trial TEXT, skill TEXT, version INTEGER, source TEXT PRIMARY KEY, label TEXT,
        facts TEXT, observed REAL, expires REAL)""",
    """CREATE TABLE IF NOT EXISTS private.receipts (
        actor TEXT, request_hash TEXT, intent TEXT, result TEXT, PRIMARY KEY(actor, request_hash))""",
)


def _safe_file(path):
    require(not path.is_symlink())
    try:
        info = path.stat()
    except FileNotFoundError:
        return
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1)


@contextmanager
def transaction(binding):
    private = binding.state / "experience"
    require(not private.is_symlink())
    private.mkdir(mode=0o700, exist_ok=True)
    # Refuse a non-dedicated library. No general file or directory API is exposed.
    project_db = binding.project / "experience.sqlite3"
    if not project_db.exists():
        require(not any(p != project_db for p in binding.project.iterdir()) or project_db.exists())
    private_db = private / "receipts.sqlite3"
    for path in (project_db, private_db):
        for suffix in ("", "-journal", "-wal", "-shm"):
            _safe_file(Path(str(path) + suffix))
    with closing(sqlite3.connect(project_db, timeout=5)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("ATTACH DATABASE ? AS private", (str(private_db),))
        # The on-disk main DB and rollback journals allow a shared atomic commit
        # with the attempt receipt, including across independent processes.
        with db:
            db.execute("BEGIN IMMEDIATE")
            for statement in _SCHEMA:
                db.execute(statement)
            yield db
