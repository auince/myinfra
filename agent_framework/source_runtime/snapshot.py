"""Materialize only tree-verified bytes. Never run checkout hooks, filters or submodule fetch."""

import hashlib
import os
from pathlib import Path
import re
import subprocess

from agent_framework.schemas import canonical_digest
from .policy import require


def _oid(kind, data, size):
    header = f"{kind} {len(data)}\0".encode()
    return hashlib.new({40: "sha1", 64: "sha256"}[size], header + data).hexdigest()


def _commit_tree(root, commit, policy):
    if not (root / ".git").exists():
        # For a resolver exporting just files, the operator must pin the association.
        return policy.exported_trees[commit]
    raw = subprocess.run(
        ["git", "--no-replace-objects", "-C", str(root), "cat-file", "commit", commit],
        env={"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
             "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_OPTIONAL_LOCKS": "0"},
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=15,
    ).stdout
    require(_oid("commit", raw, len(commit)) == commit and raw.startswith(b"tree "), "Git commit")
    return raw.splitlines()[0][5:].decode()


def _copy_tree(root, dest, size, files, submodules, policy, prefix=""):
    records = []
    if dest:
        dest.mkdir()
    for path in root.iterdir():
        if path.name == ".git":
            continue
        require(path.name.casefold() != ".git", "reserved path")
        relative = prefix + path.name
        out = dest / path.name if dest else None
        if path.is_symlink():
            link = os.readlink(path)
            require(not os.path.isabs(link), "absolute symlink")
            data = os.fsencode(link)
            mode = "120000"
            if out:
                out.symlink_to(link)
        elif path.is_dir():
            subtree = _copy_tree(path, out, size, files, submodules, policy, relative + "/")
            mode = "40000"
            if (path / ".git").exists():
                # A gitlink is the nested commit, not the nested tree.
                sub = subprocess.check_output(
                    ["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
                    env={"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull,
                         "GIT_CONFIG_NOSYSTEM": "1", "GIT_ALLOW_PROTOCOL": ""},
                    timeout=15, stderr=subprocess.DEVNULL,
                ).decode().strip()
                require(re.fullmatch(f"[0-9a-f]{{{size}}}", sub)
                        and _commit_tree(path, sub, policy) == subtree, "submodule mismatch")
                submodules[relative] = sub
                subtree, mode = sub, "160000"
            records.append((os.fsencode(path.name), mode, subtree))
            continue
        else:
            require(path.is_file() and not re.search(
                r"\.(?:py[co]|whl|egg|so(?:\.\d+)*|dylib|pyd|dll|o|a|cubin|fatbin)$",
                path.name, re.I), "source contains a non-source artifact")
            data = path.read_bytes()
            mode = "100755" if path.stat().st_mode & 0o100 else "100644"
            if out:
                with out.open("xb") as handle:
                    handle.write(data)
                out.chmod(0o755 if mode == "100755" else 0o644)
        files[relative] = [mode, hashlib.sha256(data).hexdigest()]
        records.append((os.fsencode(path.name), mode, _oid("blob", data, size)))
    records.sort(key=lambda item: item[0] + (b"/" if item[1] == "40000" else b""))
    tree = b"".join(mode.encode() + b" " + name + b"\0" + bytes.fromhex(oid)
                    for name, mode, oid in records)
    return _oid("tree", tree, size)


def snapshot(resolve, revision, policy, runtime, destination=None):
    doc = resolve(revision)
    require(doc["revision_id"] == revision, "wrong revision")
    repos = {item["repo_id"]: item for item in doc["repos"]}
    require(len(repos) == len(doc["repos"]), "duplicate repo")
    policy.check({key: item["commit"] for key, item in repos.items()})
    result = {}
    for key, project in policy.projects.items():
        item = repos[key]
        commit, tree = item["commit"], item["tree"]
        path = Path(item["path"])
        require(path.is_absolute() and path.is_dir() and not path.is_symlink(), "checkout")
        path = path.resolve(strict=True)
        require(not path.is_relative_to(runtime) and not runtime.is_relative_to(path),
                "overlapping source and build roots")
        require(_commit_tree(path, commit, policy) == tree, "commit/tree mismatch")
        files, submodules = {}, {}
        out = destination / key if destination else None
        actual = _copy_tree(path, out, len(commit), files, submodules, policy)
        require(tree == actual and files, "dirty or incomplete snapshot")
        for name, (mode, _) in files.items():
            if mode == "120000":
                root = out or path
                require((root / name).resolve(strict=True).is_relative_to(root), "escaping link")
        result[project.name] = {
            "repo_id": key, "commit": commit, "tree": tree, "submodules": submodules,
            "source_sha256": canonical_digest({"files": files, "submodules": submodules}),
        }
    return result
