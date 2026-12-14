"""Progressive-disclosure skill loader, site-scoping guard, and leakage auditor."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Optional


_STALE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("stale site reference 'lab-l40'", re.compile(r"\blab-l40\b", re.IGNORECASE)),
    ("stale torch 2.14.0 reference", re.compile(r"\btorch(?:\s*==|\s+)2\.14\.0\b", re.IGNORECASE)),
    ("stale vllm commit 566215bbbb", re.compile(r"\b566215bbbb\b", re.IGNORECASE)),
    (
        "stale merged kernel filename 'fused_qknorm_rope_cache_kernel.cu'",
        re.compile(r"fused_qknorm_rope_cache_kernel\.cu", re.IGNORECASE),
    ),
    (
        "stale sampler logprob path 'sample/logprob.py'",
        re.compile(r"sample/logprob\.py", re.IGNORECASE),
    ),
)

_SPEEDUP_LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "leaked candidate speedup multiplier in markdown table",
        re.compile(r"\|\s*[^|\n]*\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*[x×]\b[^|\n]*\|", re.IGNORECASE),
    ),
    (
        "leaked speedup claim",
        re.compile(
            r"\b(?:speedup|gain|gains|achieved|achieves|faster|baseline\s+target)\b"
            r"[^.\n]{0,40}\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\s*[x×]\b",
            re.IGNORECASE,
        ),
    ),
    (
        "leaked historical or target throughput benchmark number",
        re.compile(r"\b(?:1,200|1,800|433\.4|399\.5|1561\.8)\b"),
    ),
)

_SITE_L40_PRIVATE_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/(?:data|home|Users)/[^/\s]+/", re.IGNORECASE),
    re.compile(r"fused_qknorm_rope_kernel\.cu", re.IGNORECASE),
    re.compile(r"async_grpo_config\.py", re.IGNORECASE),
    re.compile(r"ChunkedLogProbFunction", re.IGNORECASE),
)


def _strip_quotes(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        return text[1:-1]
    return text


def parse_frontmatter(markdown_text: str) -> dict[str, Any]:
    """Parse simple YAML frontmatter (key: value scalars and lists) from SKILL.md."""
    lines = markdown_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("SKILL.md must begin with '---' YAML frontmatter")

    end_idx: Optional[int] = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError("SKILL.md YAML frontmatter is missing closing '---'")

    meta: dict[str, Any] = {}
    current_list_key: Optional[str] = None
    for raw_line in lines[1:end_idx]:
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        stripped = raw_line.lstrip()
        if stripped.startswith("- ") and current_list_key is not None:
            meta[current_list_key].append(_strip_quotes(stripped[2:]))
            continue
        current_list_key = None
        if ":" not in raw_line:
            raise ValueError(f"Malformed frontmatter line: {raw_line!r}")
        key, raw_val = raw_line.split(":", 1)
        key = key.strip()
        val = raw_val.strip()
        if val == "":
            meta[key] = []
            current_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            inner = val[1:-1].strip()
            meta[key] = [_strip_quotes(item) for item in inner.split(",") if item.strip()] if inner else []
        else:
            meta[key] = _strip_quotes(val)
    return meta


# Pin the reviewed source catalog. A filtered HOME snapshot is a delivery
# artifact, never a new authority for list/read or future installations.
INDEX_VERSION = "2.0"
INDEX_SHA256 = "6cf81943c9f6e80f38ef31001f88506eacb37bdf6c36edef439a43e9a31d8951"
_MARKER = ".myinfra-skills"


@dataclass(frozen=True)
class SkillContext:
    task_id: str
    site_id: str
    workload: str
    stage: str


@dataclass(frozen=True)
class SkillGrant:
    context: SkillContext
    names: frozenset[str]


def _authorized(context, grant):
    return (
        isinstance(context, SkillContext)
        and isinstance(grant, SkillGrant)
        and grant.context == context
        and all(isinstance(x, str) and x and x == x.strip()
                for x in (context.task_id, context.site_id, context.workload, context.stage))
        and isinstance(grant.names, frozenset)
        and all(isinstance(name, str) and name for name in grant.names)
        and bool(grant.names)
    )


def _verified(root: Path, relative: str, digest: str) -> bytes:
    # A trusted, immutable source directory is required for the whole call.
    path = root
    parts = Path(relative)
    if root.is_symlink() or parts.is_absolute() or ".." in parts.parts:
        raise ValueError("Unsafe catalog path")
    for name in parts.parts:
        path = path / name
        if path.is_symlink():
            raise ValueError("Linked catalog path")
    if not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Missing or shared catalog file")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Unreviewed catalog version")
    return data


def _discover_skills(root: Path) -> list[dict[str, Any]]:
    catalog = json.loads(_verified(root, "index.json", INDEX_SHA256))
    if catalog["version"] != INDEX_VERSION:
        raise ValueError("Unsupported catalog")
    return catalog["skills"]


def _eligible(item, context):
    if item["scope"] == "generic":
        return True
    site = item["scope"].removeprefix("site:")
    return (context.site_id in (site, site + "@" + item["site_revision"])
            and context.workload == item["workload"] and context.stage in item["stages"])


def list_skills(skills_root, *, context=None, grant=None, site_id=None):
    """Trusted Python API. Legacy site_id alone never grants access."""
    if not _authorized(context, grant) or site_id is not None:
        return []
    return [item for item in _discover_skills(Path(skills_root))
            if item["name"] in grant.names and _eligible(item, context)]


def _content(root, item):
    card = _verified(root, item["path"], item["sha256"]).decode("utf-8")
    for path in item["scripts"]:
        _verified(root, path, item["script_sha256"][path])
    return card


def read_skill(skills_root, name, *, context=None, grant=None, site_id=None):
    """Use the same filtered index as listing. Unknown and denied IDs look alike."""
    for item in list_skills(skills_root, context=context, grant=grant, site_id=site_id):
        if item["name"] == name:
            return _content(Path(skills_root), item)
    raise PermissionError("No matching authorized card")


def _withdraw(root, destination):
    if (destination.is_symlink() or root.resolve().is_relative_to(destination.resolve())
            or destination.resolve().is_relative_to(root.resolve())):
        raise ValueError("Separate, real delivery directory required")
    if not destination.exists():
        return
    if not destination.is_dir():
        raise ValueError("Invalid delivery directory")
    if not any(destination.iterdir()):
        destination.rmdir()
        return
    marker = destination / _MARKER
    if marker.is_symlink() or not marker.is_file() or marker.read_bytes() != b"managed-v1\n":
        raise ValueError("Unmanaged directory cannot be reused")
    shutil.rmtree(destination)


def install_skills_to_home(skills_root, dst_dir, names=None, *, context=None, grant=None, site_id=None):
    """Replace one exclusively owned HOME leaf before exposing it to a task.

    Revoke first so a missing index, stale script or narrower grant cannot
    leave previously delivered cards accessible. The parent must be private.
    """
    root, dst = Path(skills_root), Path(dst_dir)
    if dst.parent.is_symlink() or dst.name in ("", ".", ".."):
        raise ValueError("Invalid destination")
    _withdraw(root, dst)
    items = list_skills(root, context=context, grant=grant, site_id=site_id)
    if names is not None:
        requested = set(names)
        if requested - {item["name"] for item in items}:
            raise PermissionError("No matching authorized card")
        items = [item for item in items if item["name"] in requested]
    if not items:
        return []
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as folder:
        stage = Path(folder) / "skills"
        stage.mkdir(mode=0o700)
        (stage / _MARKER).write_bytes(b"managed-v1\n")
        for item in items:
            card = stage / item["path"]
            card.parent.mkdir()
            card.write_bytes(_verified(root, item["path"], item["sha256"]))
            for relative in item["scripts"]:
                target = stage / relative
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(_verified(root, relative, item["script_sha256"][relative]))
        index = {"version": INDEX_VERSION, "skills": items}
        (stage / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        stage.rename(dst)
    return [dst / item["name"] for item in items]


class SkillsBackend:
    """Bound by the service to one context. Resolve the current grant on each call."""

    def __init__(self, skills_root, context, resolve_grant):
        self.root = Path(skills_root)
        self.context = context
        self.resolve_grant = resolve_grant

    def install(self, dst_dir, names=None):
        """Refresh one private leaf while consumers are stopped."""
        try:
            grant = self.resolve_grant()
            paths = install_skills_to_home(self.root, dst_dir, names, context=self.context, grant=grant)
            if grant != self.resolve_grant():
                raise PermissionError("Authorization changed during delivery")
            return paths
        except Exception:
            install_skills_to_home(self.root, dst_dir)
            raise

    def call(self, name, arguments):
        if not isinstance(arguments, dict):
            return {"ok": False, "error": {"code": "invalid_arguments"}}
        listing = name == "skills_list" and not arguments
        reading = (name == "skills_read" and arguments.keys() == {"skill_id"}
                   and isinstance(arguments["skill_id"], str))
        if not (listing or reading):
            return {"ok": False, "error": {"code": "invalid_arguments"}}
        try:
            grant = self.resolve_grant()
            if not _authorized(self.context, grant):
                return {"ok": False, "error": {"code": "unavailable"}}
            if listing:
                entries = list_skills(self.root, context=self.context, grant=grant)
                data = {"skills": [{"skill_id": e["name"], "summary": e["description"]} for e in entries]}
            else:
                content = read_skill(self.root, arguments["skill_id"], context=self.context, grant=grant)
                data = {"content": content}
            if grant != self.resolve_grant():
                return {"ok": False, "error": {"code": "unavailable"}}
            return {"ok": True, "data": data}
        except PermissionError:
            return {"ok": False, "error": {"code": "not_found"}}
        except Exception:
            # Do not disclose host paths, backend exceptions or revoked metadata.
            return {"ok": False, "error": {"code": "unavailable"}}


def audit_skills_no_leakage(skills_root: str | Path, *, strict: bool = False) -> list[str]:
    """Offline maintainer audit. Never call this from a client query."""
    root = Path(skills_root)
    violations = []

    def scan(label, text, generic=False):
        for reason, pattern in _STALE_PATTERNS + _SPEEDUP_LEAK_PATTERNS:
            if pattern.search(text):
                violations.append(f"{label}: {reason}")
        if generic and any(p.search(text) for p in _SITE_L40_PRIVATE_MARKERS):
            violations.append(f"{label}: generic card includes a site anchor")

    try:
        items = _discover_skills(root)
        scan("index.json", json.dumps(items, ensure_ascii=False))
        seen = set()
        for item in items:
            name, path = item["name"], item["path"]
            if (name in seen or not re.fullmatch("[a-z0-9-]+", name)
                    or path != f"{name}/SKILL.md"):
                violations.append("Invalid or duplicate indexed name")
            seen.add(name)
            content = _content(root, item)
            meta = parse_frontmatter(content)
            if any(item[k] != meta.get(k) for k in ("name", "scope", "description")):
                violations.append(f"{path}: metadata drift")
            if (not item["description"].strip() or len(item["description"].splitlines()) != 1
                    or len(item["description"]) > 256 or len(content) > 65536):
                violations.append(f"{path}: invalid disclosure size")
            if item["scope"] != "generic" and not (
                    item["scope"].startswith("site:") and item.get("site_revision")
                    and item.get("workload") and item.get("stages")):
                violations.append(f"{path}: incomplete site constraints")
            if (set(item["scripts"]) != set(item["script_sha256"])
                    or any(not f.startswith(f"{name}/scripts/") for f in item["scripts"])):
                violations.append(f"{path}: script mismatch")
            scan(path, content, item["scope"] == "generic")
        if not seen or seen != {p.parent.name for p in root.glob("*/SKILL.md")}:
            violations.append("Missing or unindexed cards")
        if (root / "README.md").is_file() and not (root / "README.md").is_symlink():
            scan("README.md", (root / "README.md").read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError, KeyError):
        violations.append("Catalog, card or script missing, unsafe or modified")
    if strict and violations:
        raise ValueError("\n".join(violations))
    return violations
