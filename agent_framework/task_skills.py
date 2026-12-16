"""Read-only, uncached task catalog. The frozen kernel skill index is independent."""

from __future__ import annotations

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


def list_skill_catalog() -> list[dict]:
    return [meta for meta, _ in _catalog().values()]


def load_skills(names, *, max_skills=6, max_chars=24000) -> tuple[dict[str, str], list[str]]:
    """Resolve by catalog key only. Bound the total body text in request order."""
    catalog = _catalog()
    bodies, unknown = {}, []
    seen = set()
    if isinstance(names, str):
        names = [names]
    for name in names or ():
        if not isinstance(name, str) or name in seen:
            continue
        seen.add(name)
        if name not in catalog:
            unknown.append(name)
        elif len(bodies) < max_skills and max_chars > 0:
            bodies[name] = catalog[name][1][:max_chars]
            max_chars -= len(bodies[name])
    return bodies, unknown
