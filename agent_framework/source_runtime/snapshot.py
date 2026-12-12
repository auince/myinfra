"""Materialize only tree-verified bytes. Never run checkout hooks, filters or submodule fetch."""

import hashlib
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from agent_framework.schemas import canonical_digest
from .policy import require


def _oid(kind, data, size):
    header = f"{kind} {len(data)}\0".encode()
    return hashlib.new({40: "sha1", 64: "sha256"}[size], header + data).hexdigest()


def _git(root, *args):
    # Old Git may ignore GIT_CONFIG_GLOBAL. Do not expose a real HOME or inherit
    # Git's repository, replacement, config or transport overrides.
    return subprocess.run(
        ["git", "--no-replace-objects", "-C", str(root), *args],
        env={"PATH": os.defpath, "HOME": os.devnull, "XDG_CONFIG_HOME": os.devnull,
             "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull,
             "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_OPTIONAL_LOCKS": "0",
             "GIT_CEILING_DIRECTORIES": str(root.parent), "GIT_TERMINAL_PROMPT": "0"},
        input=b"", stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=15,
    ).stdout


def _check_object_format(root, size):
    # Do not rely on an exit code or a version string: an unsupported rev-parse
    # option can simply be echoed. Hash a known blob without writing an object.
    expected = _oid("blob", b"", size).encode() + b"\n"
    require(_git(root, "hash-object", "--stdin") == expected, "Git object format mismatch")


def _check_export_sha256(runtime):
    # A pure export has no object store to probe. Never retry as SHA-1.
    with TemporaryDirectory(dir=runtime) as tmp:
        try:
            _git(Path(tmp), "init", "--bare", "--template=", "--object-format=sha256", ".")
            _check_object_format(Path(tmp), 64)
        except subprocess.CalledProcessError as exc:
            raise ValueError("Git SHA-256 unavailable") from exc


def _commit_tree(root, commit):
    require(_git(root, "rev-parse", "--show-toplevel") == os.fsencode(root) + b"\n",
            "unexpected Git checkout root")
    _check_object_format(root, len(commit))
    raw = _git(root, "cat-file", "commit", commit)
    require(_oid("commit", raw, len(commit)) == commit and raw.startswith(b"tree "), "Git commit")
    return raw.partition(b"\n")[0][5:].decode("ascii")


def _bindings(item, tree_pins):
    """Only the trusted resolver can associate an exported gitlink with its tree."""
    size = len(item["commit"])
    modules = item.get("submodules", [])
    require(type(modules) is list, "invalid submodule metadata")
    result = {}
    for entry in modules:
        require(type(entry) is dict and entry.keys() == {"path", "commit", "tree"},
                "invalid submodule binding")
        path, commit, tree = entry["path"], entry["commit"], entry["tree"]
        require(isinstance(path, str) and path not in result and "\\" not in path and "\0" not in path
                and all(p.casefold() not in ("", ".", "..", ".git") for p in path.split("/")),
                "invalid submodule path")
        for oid in (commit, tree):
            require(isinstance(oid, str) and re.fullmatch(f"[0-9a-f]{{{size}}}", oid)
                    and oid != "0" * size, "invalid submodule object")
        require(tree_pins.setdefault(commit, tree) == tree, "conflicting tree pin")
        result[path] = (commit, tree)
    return result


def _copy_tree(root, dest, size, files, pending, checkout, prefix=""):
    records = []
    if dest:
        dest.mkdir()
    for path in root.iterdir():
        if path.name == ".git" and checkout and (not prefix or prefix[:-1] in pending):
            require(not path.is_symlink(), "linked Git metadata")
            continue
        require(path.name.casefold() != ".git", "reserved path")
        relative = prefix + path.name
        out = dest / path.name if dest else None
        if not path.is_symlink() and path.is_dir():
            subtree = _copy_tree(path, out, size, files, pending, checkout, relative + "/")
            mode = "40000"
            if relative in pending:
                # Verify the expanded bytes first. The parent hashes the commit,
                # never the expanded directory tree or a moving submodule HEAD.
                commit, tree = pending.pop(relative)
                require(subtree == tree, "expanded submodule differs from its tree")
                if checkout and (path / ".git").exists():
                    require(_commit_tree(path, commit) == tree, "submodule commit")
                subtree, mode = commit, "160000"
            records.append((os.fsencode(path.name), mode, subtree))
            continue
        require(relative not in pending and path.lstat().st_nlink == 1 and not re.search(
            r"\.(?:py[co]|whl|egg|so(?:\.\d+)*|dylib|pyd|dll|o|a|cubin|fatbin)$",
            path.name, re.I), "invalid source file or artifact")
        if path.is_symlink():
            link = os.readlink(path)
            require(not os.path.isabs(link), "absolute symlink")
            data = os.fsencode(link)
            mode = "120000"
            if out:
                out.symlink_to(link)
        else:
            require(path.is_file(), "non-regular file")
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


def _check_links(root, files, bindings):
    # Resolve each hop inside its owning tree, including submodules nested at the
    # same basename. Reject links that leave and re-enter the tree.
    links = {name: os.readlink(root / name) for name, (mode, _) in files.items()
             if mode == "120000"}
    for name, target in links.items():
        parts = name.split("/")[:-1]
        boundary = max((i for i in range(1, len(parts) + 1)
                        if "/".join(parts[:i]) in bindings), default=0)
        todo = target.split("/")[::-1]
        follows = 0
        while todo:
            part = todo.pop()
            if part == "..":
                require(len(parts) > boundary, "escaping link")
                parts.pop()
            elif part not in ("", "."):
                require(part.casefold() != ".git", "linked Git metadata")
                parts.append(part)
                link = links.get("/".join(parts))
                if link is not None:
                    follows += 1
                    require(follows <= 40, "link cycle")
                    parts.pop()
                    todo.extend(link.split("/")[::-1])
        require((root / name).resolve(strict=True).is_relative_to(root), "escaping link")


def _contents(root, dest, tree, bindings, checkout=False):
    files, pending = {}, bindings.copy()
    actual = _copy_tree(root, dest, len(tree), files, pending, checkout)
    require(not pending and tree == actual and files, "dirty or incomplete snapshot")
    _check_links(dest or root, files, bindings)
    return canonical_digest({"files": files, "submodules": {
        name: {"commit": commit, "tree": tree_id} for name, (commit, tree_id) in bindings.items()
    }})


def verify_copy(root, record, *, submodules_only=False):
    """Re-read a staged copy. Build tools may change top-level files, never gitlinks."""
    require(root.is_dir() and not root.is_symlink(), "invalid build root")
    bindings = {name: (commit, record["submodule_trees"][name])
                for name, commit in record["submodules"].items()}
    if not submodules_only:
        require(_contents(root, None, record["tree"], bindings) == record["source_sha256"],
                "unverified build copy")
        return
    # Each outer tree recursively checks and consumes all its nested gitlinks.
    for name in sorted(bindings):
        if name in bindings:
            _, tree = bindings.pop(name)
            path = root / name
            require(path.resolve(strict=True) == path and path.is_dir()
                    and _copy_tree(path, None, len(tree), {}, bindings, False, name + "/") == tree,
                    "changed build submodule")


def snapshot(resolve, revision, policy, runtime, destination=None):
    doc = resolve(revision)
    require(doc["revision_id"] == revision, "wrong revision")
    repos = {item["repo_id"]: item for item in doc["repos"]}
    require(len(repos) == len(doc["repos"]), "duplicate repo")
    policy.check({key: item["commit"] for key, item in repos.items()})
    result = {}
    tree_pins = policy.exported_trees.copy()
    checked_sha256 = False
    for key, project in policy.projects.items():
        item = repos[key]
        commit, tree = item["commit"], item["tree"]
        path = Path(item["path"])
        require(path.is_absolute() and path.is_dir() and not path.is_symlink(), "checkout")
        path = path.resolve(strict=True)
        require(not path.is_relative_to(runtime) and not runtime.is_relative_to(path),
                "overlapping source and build roots")
        require(isinstance(tree, str) and re.fullmatch(f"[0-9a-f]{{{len(commit)}}}", tree)
                and not (path / ".git").is_symlink(), "invalid tree or Git metadata")
        checkout = (path / ".git").exists()
        if checkout:
            require(_commit_tree(path, commit) == tree, "commit/tree mismatch")
        else:
            require(policy.exported_trees.get(commit) == tree, "missing or incorrect export pin")
            if len(commit) == 64 and not checked_sha256:
                _check_export_sha256(runtime)
                checked_sha256 = True
        require(tree_pins.setdefault(commit, tree) == tree, "conflicting tree pin")
        bindings = _bindings(item, tree_pins)
        out = destination / key if destination else None
        source_hash = _contents(path, out, tree, bindings, checkout)
        result[project.name] = {
            "repo_id": key, "commit": commit, "tree": tree,
            "submodules": {name: binding[0] for name, binding in bindings.items()},
            "submodule_trees": {name: binding[1] for name, binding in bindings.items()},
            "source_sha256": source_hash,
        }
    return result
