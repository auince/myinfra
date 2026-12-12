"""Local launch configuration. No import strings or execution grants on the wire."""

import json
import os
from pathlib import Path
import re
import stat

from .registry import TOOLS, TREE_NAMES, valid_id


IDENTITY = ("task_id", "run_id", "attempt_id")
KEYS = {*IDENTITY, "state_dir", "allow_tools", "repos", "runtime", "workload_ids", "caller", "experience"}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _trusted_parent(path):
    # Resolve OS aliases such as macOS /var. Do not accept redirects in a
    # writable parent. The operator controls the launcher and deployment root.
    resolved = path.parent.resolve(strict=True)
    for parent in {*path.parents, resolved, *resolved.parents}:
        info = parent.lstat()
        if stat.S_ISLNK(info.st_mode):
            if info.st_uid != 0:
                raise ValueError
        elif info.st_uid not in (0, os.geteuid()) or (info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX):
            raise ValueError


def private_directory(path):
    _trusted_parent(path)
    path.mkdir(mode=0o700, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise ValueError
    return path.resolve(strict=True)


def trusted_json(path):
    path = Path(path).absolute()
    _trusted_parent(path)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as handle:
        info = os.fstat(handle.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o077 or info.st_nlink != 1 or info.st_size > 1048576):
            raise ValueError
        return json.load(handle, object_pairs_hook=_unique)


def load(path):
    config = trusted_json(path)
    if (type(config) is not dict or config.keys() - KEYS
            or not all(valid_id(config.get(k)) for k in IDENTITY)
            or not valid_id(config.get("caller", "local"))):
        raise ValueError
    root = Path(config["state_dir"])
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError
    allow = config["allow_tools"]
    workloads = config.setdefault("workload_ids", [])
    if (type(allow) is not list or not set(allow) <= (TOOLS.keys() | set(TREE_NAMES))
            or type(workloads) is not list or not all(map(valid_id, workloads))
            or type(config.setdefault("runtime", {})) is not dict):
        raise ValueError
    for name, repo in config.setdefault("repos", {}).items():
        if (not valid_id(name) or set(repo) != {"path", "commit"}
                or not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", repo["commit"])
                or not Path(repo["path"]).is_absolute()):
            raise ValueError
        source = Path(repo["path"]).resolve()
        if source.is_relative_to(root.resolve()) or root.resolve().is_relative_to(source):
            raise ValueError
    config["state_dir"] = str(private_directory(root))
    return config
