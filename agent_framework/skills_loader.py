"""Progressive-disclosure skill loader, site-scoping guard, and leakage auditor."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
from typing import Any, Iterable, Optional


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


def _scope_matches(scope: str, site_id: Optional[str]) -> bool:
    if scope == "generic":
        return True
    if scope.startswith("site:"):
        required = scope[len("site:") :].strip()
        if not required or not site_id:
            return False
        candidate = site_id.strip()
        if candidate == required:
            return True
        if "@" not in required and candidate.split("@", 1)[0] == required:
            return True
        return False
    return False


def _safe_resolve(root: Path, rel_path: str) -> Path:
    root_resolved = root.resolve()
    target = (root_resolved / rel_path).resolve()
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Path escapes skills root: {rel_path!r}") from exc
    return target


def _discover_skills(skills_root: str | Path) -> list[dict[str, Any]]:
    root = Path(skills_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Skills root directory not found: {root}")

    index_path = root / "index.json"
    entries: list[dict[str, Any]] = []
    if index_path.is_file():
        payload = json.loads(index_path.read_text(encoding="utf-8"))
        raw_skills = payload.get("skills", []) if isinstance(payload, dict) else payload
        if not isinstance(raw_skills, list):
            raise ValueError(f"Invalid index.json format in {index_path}")
        for item in raw_skills:
            if not isinstance(item, dict):
                continue
            desc = " ".join(str(item.get("description", "")).splitlines()).strip()
            entries.append(
                {
                    "name": str(item["name"]),
                    "path": str(item["path"]),
                    "description": desc,
                    "scope": str(item.get("scope", "generic")),
                    "scripts": [str(s) for s in (item.get("scripts") or [])],
                }
            )
        return entries

    for skill_md in sorted(root.glob("*/SKILL.md")):
        meta = parse_frontmatter(skill_md.read_text(encoding="utf-8"))
        name = str(meta.get("name") or skill_md.parent.name)
        desc = " ".join(str(meta.get("description", "")).splitlines()).strip()
        scope = str(meta.get("scope", "generic"))
        scripts_dir = skill_md.parent / "scripts"
        scripts = (
            sorted(str(p.relative_to(root)) for p in scripts_dir.rglob("*") if p.is_file())
            if scripts_dir.is_dir()
            else []
        )
        entries.append(
            {
                "name": name,
                "path": str(skill_md.relative_to(root)),
                "description": desc,
                "scope": scope,
                "scripts": scripts,
            }
        )
    return entries


def list_skills(skills_root: str | Path, *, site_id: Optional[str] = None) -> list[dict[str, Any]]:
    """Return 1-line skill metadata entries authorized for site_id."""
    entries = _discover_skills(skills_root)
    return [dict(entry) for entry in entries if _scope_matches(entry["scope"], site_id)]


def read_skill(skills_root: str | Path, name: str, *, site_id: Optional[str] = None) -> str:
    """Load full SKILL.md content on demand, refusing cross-site cards on mismatch."""
    root = Path(skills_root)
    entries = _discover_skills(root)
    matched = next((entry for entry in entries if entry["name"] == name), None)
    if matched is None:
        raise FileNotFoundError(f"Unknown skill: {name!r}")
    if not _scope_matches(matched["scope"], site_id):
        raise PermissionError(
            f"Skill {name!r} has scope {matched['scope']!r} and is not authorized for site_id={site_id!r}"
        )
    skill_path = _safe_resolve(root, matched["path"])
    if not skill_path.is_file():
        raise FileNotFoundError(f"Skill file missing: {skill_path}")
    return skill_path.read_text(encoding="utf-8")


def install_skills_to_home(
    skills_root: str | Path,
    dst_dir: str | Path,
    names: Optional[Iterable[str]] = None,
    *,
    site_id: Optional[str] = None,
) -> list[Path]:
    """Copy authorized skill cards (and scripts/) into <dst_dir>/<name>/."""
    root = Path(skills_root)
    dst_root = Path(dst_dir)
    all_entries = _discover_skills(root)
    by_name = {entry["name"]: entry for entry in all_entries}

    if names is None:
        selected = [entry for entry in all_entries if _scope_matches(entry["scope"], site_id)]
    else:
        selected = []
        for req_name in names:
            entry = by_name.get(req_name)
            if entry is None:
                raise FileNotFoundError(f"Unknown skill: {req_name!r}")
            if not _scope_matches(entry["scope"], site_id):
                raise PermissionError(
                    f"Skill {req_name!r} has scope {entry['scope']!r} and is not authorized for site_id={site_id!r}"
                )
            selected.append(entry)

    installed: list[Path] = []
    for entry in selected:
        src_skill_file = _safe_resolve(root, entry["path"])
        src_skill_dir = src_skill_file.parent
        target_dir = dst_root / entry["name"]
        target_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_skill_file, target_dir / "SKILL.md")

        scripts_dir = src_skill_dir / "scripts"
        if scripts_dir.is_dir():
            shutil.copytree(
                scripts_dir,
                target_dir / "scripts",
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
            )

        for script_rel in entry.get("scripts", []):
            src_script = _safe_resolve(root, script_rel)
            if src_script.is_file():
                try:
                    rel_in_skill = src_script.relative_to(src_skill_dir)
                except ValueError:
                    rel_in_skill = Path("scripts") / src_script.name
                dst_script = target_dir / rel_in_skill
                dst_script.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_script, dst_script)

        installed.append(target_dir)
    return installed


def audit_skills_no_leakage(skills_root: str | Path, *, strict: bool = False) -> list[str]:
    """Scan all SKILL.md cards and index.json for stale refs, speedup leaks, and metadata drift."""
    root = Path(skills_root)
    violations: list[str] = []

    if not root.is_dir():
        violations.append(f"Skills root directory does not exist: {root}")
        if strict:
            raise ValueError("\n".join(violations))
        return violations

    skill_files = sorted(root.glob("*/SKILL.md"))
    if not skill_files:
        violations.append(f"No SKILL.md files found under {root}")

    parsed_cards: dict[str, tuple[Path, dict[str, Any]]] = {}
    for skill_file in skill_files:
        rel = str(skill_file.relative_to(root))
        text = skill_file.read_text(encoding="utf-8")
        try:
            meta = parse_frontmatter(text)
        except ValueError as exc:
            violations.append(f"{rel}: {exc}")
            continue

        name = str(meta.get("name") or "").strip()
        desc = str(meta.get("description") or "").strip()
        scope = str(meta.get("scope") or "").strip()
        if not name:
            violations.append(f"{rel}: missing frontmatter 'name'")
        if not desc or "\n" in desc:
            violations.append(f"{rel}: 'description' must be a non-empty single line")
        if scope != "generic" and not (scope.startswith("site:") and len(scope) > len("site:")):
            violations.append(f"{rel}: invalid frontmatter 'scope': {scope!r}")

        parsed_cards[rel] = (skill_file, meta)

        for label, pattern in _STALE_PATTERNS:
            if pattern.search(text):
                violations.append(f"{rel}: contains {label}")
        for label, pattern in _SPEEDUP_LEAK_PATTERNS:
            if pattern.search(text):
                violations.append(f"{rel}: contains {label}")
        if scope == "generic":
            for pattern in _SITE_L40_PRIVATE_MARKERS:
                if pattern.search(text):
                    violations.append(
                        f"{rel}: generic card leaks site-specific anchor {pattern.pattern!r}"
                    )

    index_path = root / "index.json"
    if index_path.is_file():
        index_text = index_path.read_text(encoding="utf-8")
        for label, pattern in _STALE_PATTERNS:
            if pattern.search(index_text):
                violations.append(f"index.json: contains {label}")
        for label, pattern in _SPEEDUP_LEAK_PATTERNS:
            if pattern.search(index_text):
                violations.append(f"index.json: contains {label}")

        try:
            index_data = json.loads(index_text)
        except json.JSONDecodeError as exc:
            violations.append(f"index.json: invalid JSON ({exc})")
            index_data = None

        if isinstance(index_data, dict) and isinstance(index_data.get("skills"), list):
            indexed_paths: set[str] = set()
            seen_names: set[str] = set()
            for entry in index_data["skills"]:
                if not isinstance(entry, dict):
                    violations.append(f"index.json: non-object entry {entry!r}")
                    continue
                ename = str(entry.get("name") or "")
                epath = str(entry.get("path") or "")
                edesc = str(entry.get("description") or "")
                escope = str(entry.get("scope") or "")
                if ename in seen_names:
                    violations.append(f"index.json: duplicate skill name {ename!r}")
                seen_names.add(ename)
                indexed_paths.add(epath)

                try:
                    resolved_card = _safe_resolve(root, epath)
                except ValueError as exc:
                    violations.append(f"index.json: {exc}")
                    continue
                if not resolved_card.is_file():
                    violations.append(f"index.json: missing skill file {epath!r}")
                elif epath in parsed_cards:
                    _, meta = parsed_cards[epath]
                    if meta.get("name") != ename:
                        violations.append(f"index.json: name mismatch for {epath!r}")
                    if meta.get("description") != edesc:
                        violations.append(f"index.json: description mismatch for {epath!r}")
                    if meta.get("scope") != escope:
                        violations.append(f"index.json: scope mismatch for {epath!r}")

                for script_rel in entry.get("scripts") or []:
                    try:
                        resolved_script = _safe_resolve(root, str(script_rel))
                    except ValueError as exc:
                        violations.append(f"index.json: {exc}")
                        continue
                    if not resolved_script.is_file():
                        violations.append(f"index.json: missing script {script_rel!r}")

            for card_rel in parsed_cards:
                if card_rel not in indexed_paths:
                    violations.append(f"index.json: unindexed skill card {card_rel!r}")
        else:
            violations.append("index.json: must contain a JSON object with a 'skills' list")

    readme_path = root / "README.md"
    if readme_path.is_file():
        readme_text = readme_path.read_text(encoding="utf-8")
        for label, pattern in _STALE_PATTERNS:
            if pattern.search(readme_text):
                violations.append(f"README.md: contains {label}")
        for label, pattern in _SPEEDUP_LEAK_PATTERNS:
            if pattern.search(readme_text):
                violations.append(f"README.md: contains {label}")

    if strict and violations:
        raise ValueError("\n".join(violations))
    return violations
