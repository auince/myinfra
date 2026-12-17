"""Read-only, uncached task catalog. The frozen kernel skill index is independent."""

from __future__ import annotations

import hashlib
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

SKILLS_ROOT = Path(__file__).resolve().parents[1] / "skills"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_MAX_BYTES = 512 * 1024


@contextmanager
def _directory(name, parent=None):
    fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def _parse(text, category):
    """The repository uses simple scalars and block or inline lists."""
    if not text.startswith("---\n"):
        return None
    header, separator, body = text[4:].partition("\n---\n")
    if not separator or not body.strip():
        return None
    fields = {}
    current = None
    for line in header.splitlines():
        item = line.strip()
        if item.startswith("- ") and current in ("roles", "tags"):
            fields[current].append(item[2:].strip().strip("'\""))
            continue
        current, _, value = item.partition(":")
        value = value.strip()
        if current in ("roles", "tags"):
            fields[current] = [s.strip().strip("'\"") for s in value.strip("[]").split(",") if s.strip()]
        else:
            fields[current] = value.strip("'\"")
    if category == "generic" and fields.get("scope") != "generic":
        return None
    if not _NAME.fullmatch(fields.get("name", "")) or not fields.get("description"):
        return None
    return dict(name=fields["name"], category=category, description=fields["description"],
                roles=fields.get("roles", ["director", "optimizer"]), tags=fields.get("tags", [])), body.strip()


def _scan(parent, category):
    with os.scandir(parent) as entries:
        folders = sorted(entry.name for entry in entries if entry.is_dir(follow_symlinks=False))
    for name in folders:
        if not _NAME.fullmatch(name) or (category == "generic" and name == "tasks"):
            continue
        try:
            with _directory(name, parent) as folder:
                flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
                with os.fdopen(os.open("SKILL.md", flags, dir_fd=folder), "rb") as stream:
                    info = os.fstat(stream.fileno())
                    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        continue
                    data = stream.read(_MAX_BYTES + 1)
            if len(data) <= _MAX_BYTES:
                entry = _parse(data.decode("utf-8").replace("\r\n", "\n"), category)
                if entry:
                    yield entry
        except (OSError, UnicodeError):
            continue


def _catalog():
    catalog = {}
    try:
        with _directory(SKILLS_ROOT) as root:
            for meta, body in _scan(root, "generic"):
                catalog[meta["name"]] = (meta, body)
            with _directory("tasks", root) as tasks:
                for meta, body in _scan(tasks, "task"):
                    catalog[meta["name"]] = (meta, body)
    except OSError:
        pass
    return catalog


class SkillCatalog:
    """A run pins one catalog. Never deliver a partial rule or a card for another role."""

    def __init__(self):
        self.entries = _catalog()

    def describe(self):
        return [meta.copy() for meta, _ in self.entries.values()]

    def select(self, names, role, *, max_skills=6, max_chars=24000):
        if not isinstance(names, (tuple, list)) or not all(isinstance(k, str) and k.strip() for k in names):
            raise ValueError("expected a list of skill names")
        bodies, issues = {}, {}
        for name in dict.fromkeys(names):
            if name not in self.entries:
                issues[name] = "unknown"
                continue
            meta, body = self.entries[name]
            if role is not None and role not in meta["roles"]:
                issues[name] = "role_mismatch"
            elif len(bodies) >= max_skills or len(body) > max_chars:
                issues[name] = "budget_exceeded"
            else:
                bodies[name] = body
                max_chars -= len(body)
        return bodies, issues

    @staticmethod
    def digests(cards):
        return {name: hashlib.sha256(text.encode()).hexdigest() for name, text in cards.items()}


def list_skill_catalog():
    return SkillCatalog().describe()


def load_skills(names, *, max_skills=6, max_chars=24000):
    """Standalone callers get all unresolved names, including cards that did not fit."""
    names = [names] if isinstance(names, str) else (names or [])
    bodies, issues = SkillCatalog().select(names, None, max_skills=max_skills, max_chars=max_chars)
    return bodies, list(issues)
