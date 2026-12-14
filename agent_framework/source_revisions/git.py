"""Git plumbing for private, shallow, offline object stores."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess

from .policy import COMMIT, MAX_FILE, SourceError, patch_paths, require, text_blob


ENV = {
    "PATH": "/usr/bin:/bin", "LC_ALL": "C", "HOME": "/dev/null",
    "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_ATTR_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0",
    "GIT_OPTIONAL_LOCKS": "0", "GIT_ALLOW_PROTOCOL": "",
    "GIT_NO_REPLACE_OBJECTS": "1", "GIT_NO_LAZY_FETCH": "1",
    "GIT_AUTHOR_NAME": "MyInfra", "GIT_AUTHOR_EMAIL": "source@localhost",
    "GIT_COMMITTER_NAME": "MyInfra", "GIT_COMMITTER_EMAIL": "source@localhost",
}
GIT = ("git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
       "-c", "gc.auto=0", "-c", "commit.gpgSign=false", "-c", "core.attributesFile=/dev/null")


def git(repo: Path, *args: str, data=b"", **env: str) -> bytes:
    return subprocess.run(
        (*GIT, *args), cwd=repo, env=ENV | env, input=data,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=600,
    ).stdout


def _check_format(repo: Path, fmt: str):
    # Older rev-parse can echo unknown options successfully. Check real object
    # bytes instead, without writing a probe object or invoking filters.
    expected = hashlib.new(fmt, b"blob 0\0").hexdigest().encode("ascii") + b"\n"
    require(git(repo, "hash-object", "--stdin") == expected,
            "unavailable", "Git object format differs from the pinned ID")


def _init_store(repo: Path, fmt: str):
    options = ("--object-format=sha256",) if fmt == "sha256" else ()
    try:
        git(repo, "init", "--bare", "--template=", *options, ".")
    except subprocess.CalledProcessError:
        if fmt == "sha256":
            raise SourceError("unavailable", "System Git cannot initialize SHA-256 storage") from None
        raise
    _check_format(repo, fmt)


def _git_directory(root: Path, *args: str) -> Path:
    # Git 2.25 does not need --path-format: relative output is relative to
    # this command's cwd, which need not be the service's working directory.
    raw = git(root, "rev-parse", *args)
    value = raw.removesuffix(b"\n").decode("utf-8")
    require(value and value.isprintable() and not value.startswith("-"),
            "unavailable", "Invalid Git directory response")
    path = (root / value).resolve(strict=True)
    require(path.is_dir(), "unavailable", "Expected a local Git directory")
    return path


@dataclass(frozen=True)
class Entry:
    mode: str
    oid: str
    size: int

    @property
    def file(self):
        return self.mode in {"100644", "100755"}


def entries(repo: Path, tree: str) -> dict[str, Entry]:
    files = {}
    for record in git(repo, "ls-tree", "-rlz", tree).split(b"\0"):
        if not record:
            continue
        meta, name = record.split(b"\t", 1)
        mode, _, oid, size = meta.decode("ascii").split()
        path = name.decode("utf-8")
        require(path not in files and mode in ("100644", "100755", "120000", "160000")
                and (mode != "160000" or path.isprintable())
                and "\\" not in path and all(part.lower() not in ("", ".", "..", ".git")
                                             for part in path.split("/")),
                "path_denied", "Unsafe Git tree entry")
        files[path] = Entry(mode, oid, int(size) if size != "-" else 0)
    return files


def _object(repo: Path, kind: str, oid: str) -> bytes:
    require(COMMIT.fullmatch(oid), "unavailable", "Invalid object ID")
    raw = git(repo, "cat-file", kind, oid)
    digest = hashlib.new("sha1" if len(oid) == 40 else "sha256")
    digest.update(f"{kind} {len(raw)}\0".encode("ascii"))
    digest.update(raw)
    require(digest.hexdigest() == oid, "unavailable", "Git object identity mismatch")
    return raw


def tree_id(repo: Path, commit: str) -> str:
    header = _object(repo, "commit", commit).partition(b"\n")[0]
    require(header.startswith(b"tree ") and len(header) == 5 + len(commit),
            "unavailable", "Missing commit tree")
    tree = header[5:].decode("ascii")
    _object(repo, "tree", tree)
    return tree


def _git_admin(root: Path) -> Path:
    admin = root / ".git"
    require(not admin.is_symlink(), "unavailable", "Invalid Git metadata")
    if admin.is_dir():
        return admin
    require(admin.is_file() and admin.stat().st_size <= 4096,
            "unavailable", "Repository is not initialized")
    pointer = admin.read_text().rstrip("\n")
    require(pointer.startswith("gitdir: ") and "\n" not in pointer,
            "unavailable", "Invalid Git metadata")
    return (root / pointer[8:]).resolve(strict=True)


def _source_dirs(root: Path, source: Path, top_common: Path | None) -> tuple[Path, Path]:
    """Bind Git's directory answers to this checkout, including linked worktrees."""
    admin = _git_admin(root)
    if top_common is not None:
        require(admin.is_relative_to(top_common / "modules") or admin.is_relative_to(source),
                "unavailable", "Submodule metadata outside repository")
    expected = admin
    pointer = admin / "commondir"
    if pointer.exists():
        require(pointer.is_file() and not pointer.is_symlink() and pointer.stat().st_size <= 4096,
                "unavailable", "Invalid Git common directory")
        expected = (admin / pointer.read_text().rstrip("\n")).resolve(strict=True)
        if top_common is not None:
            require(expected.is_relative_to(top_common / "modules") or expected.is_relative_to(source),
                    "unavailable", "Submodule common directory outside repository")
    require(_git_directory(root, "--show-toplevel") == root,
            "unavailable", "Expected a local Git repository")
    common = _git_directory(root, "--git-common-dir")
    objects = _git_directory(root, "--git-path", "objects")
    require(common == expected and objects == common / "objects" and ":" not in str(objects),
            "unavailable", "Git directories do not belong to this checkout")
    return common, objects


def _pack_pinned(repo: Path, objects: Path, commits: list[str]):
    """Import only these commits and their trees. No persistent alternates or hardlinks."""
    tips = "".join(oid + "\n" for oid in dict.fromkeys(commits))
    with (repo / "shallow").open("a", encoding="ascii") as shallow:
        shallow.write(tips)
    # Node IDs may contain ':'. Git accepts a C-quoted single alternate,
    # preventing a path component from becoming another search directory.
    alternate = str(objects)
    if ":" in alternate:
        alternate = json.dumps(alternate, ensure_ascii=False)
    git(repo, "pack-objects", "--revs", "objects/pack/pack", data=tips.encode("ascii"),
        GIT_ALTERNATE_OBJECT_DIRECTORIES=alternate)


def import_snapshot(repo: Path, parent: Path, info: dict):
    """Copy a verified private snapshot, independently of upstream and parent HEAD."""
    objects = parent / "objects"
    require(objects.resolve(strict=True) == objects and str(objects).isprintable(),
            "unavailable", "Invalid parent object directory")
    repo.mkdir()
    fmt = "sha1" if len(info["commit"]) == 40 else "sha256"
    _init_store(repo, fmt)
    _check_format(parent, fmt)
    _pack_pinned(repo, objects, [info["commit"], *(m["commit"] for m in info["submodules"])])
    for module in info["submodules"]:
        retain(repo, module["commit"])


def import_repo(repo: Path, repo_id: str, source: Path, commit: str) -> dict:
    """Copy only pinned commits and reachable trees. Never clone, fetch, or checkout upstream."""
    repo.mkdir()
    fmt = "sha1" if len(commit) == 40 else "sha256"
    _init_store(repo, fmt)
    modules = []

    def load(root, oid, prefix="", depth=0, top_common=None):
        require(depth <= 12 and root.resolve(strict=True) == root,
                "unavailable", "Submodule source is unavailable")
        common, objects = _source_dirs(root, source, top_common)
        _check_format(root, fmt)
        require(git(root, "cat-file", "-t", oid) == b"commit\n",
                "unavailable", "Pinned commit is unavailable")
        _pack_pinned(repo, objects, [oid])
        tree = tree_id(repo, oid)
        if prefix:
            modules.append({"path": prefix, "commit": oid, "tree": tree})
            retain(repo, oid)
        for path, entry in entries(repo, tree).items():
            if entry.mode == "160000":
                load(root / path, entry.oid, (prefix + "/" if prefix else "") + path,
                     depth + 1, top_common or common)
        return tree

    tree = load(source, commit)
    return {"repo_id": repo_id, "commit": commit, "tree": tree,
            "submodules": sorted(modules, key=lambda item: item["path"])}


def retain(repo: Path, commit: str):
    # Distinct immutable refs keep rejected candidates alive under Git GC.
    git(repo, "update-ref", "refs/myinfra/" + commit, commit)


def read_blob(repo: Path, entry: Entry) -> str:
    require(entry.file, "path_denied", "Not a regular source file")
    require(entry.size <= MAX_FILE, "limit_exceeded", "Source file exceeds size limit")
    return text_blob(git(repo, "cat-file", "blob", entry.oid))


def apply(repo: Path, parent: dict, index: Path, patch: bytes, roots: tuple[str, ...]) -> str:
    """Only an isolated index sees the raw patch. Check actual tree deltas before export."""
    paths = patch_paths(patch.decode(), roots)
    for module in parent["submodules"]:
        prefix = module["path"]
        require(not any(path == prefix or path.startswith(prefix + "/") for path in paths),
                "path_denied", "Submodules are read-only")
    env = {"GIT_INDEX_FILE": str(index)}
    git(repo, "read-tree", parent["tree"], **env)
    try:
        git(repo, "apply", "--cached", "--whitespace=nowarn", "--unidiff-zero", "-",
            data=patch, **env)
    except subprocess.CalledProcessError:
        raise SourceError("invalid_patch", "Patch does not apply to the pinned tree") from None
    tree = git(repo, "write-tree", **env).decode().strip()
    before, after = entries(repo, parent["tree"]), entries(repo, tree)
    changed = {path for path in before.keys() | after.keys() if before.get(path) != after.get(path)}
    require(changed == paths, "invalid_patch", "Changed paths do not match patch")
    for path in changed:
        old, new = before.get(path), after.get(path)
        require(not (old and new and old.mode != new.mode)
                and not (new and not old and new.mode != "100644"),
                "path_denied", "Mode changes are forbidden")
        for entry in (old, new):
            if entry:
                read_blob(repo, entry)
    return tree


def commit_tree(repo: Path, tree: str, parent: str, message: bytes, timestamp: int) -> str:
    date = f"{timestamp} +0000"
    return git(repo, "commit-tree", tree, "-p", parent, data=message,
               GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date).decode().strip()
