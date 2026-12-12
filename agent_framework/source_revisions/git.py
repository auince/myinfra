"""Git plumbing for private, shallow, offline object stores."""

from dataclasses import dataclass
from pathlib import Path
import subprocess

from .policy import MAX_FILE, MAX_FILES, SourceError, allowed, require, text_blob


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
        require(mode in ("100644", "100755", "120000", "160000")
                and "\\" not in path and all(part.lower() not in ("", ".", "..", ".git")
                                             for part in path.split("/")),
                "path_denied", "Unsafe Git tree entry")
        files[path] = Entry(mode, oid, int(size) if size != "-" else 0)
    return files


def tree_id(repo: Path, commit: str) -> str:
    require(git(repo, "cat-file", "-t", commit) == b"commit\n",
            "unavailable", "Expected a full commit object")
    return git(repo, "rev-parse", commit + "^{tree}").decode().strip()


def import_repo(repo: Path, repo_id: str, source: Path, commit: str) -> dict:
    """Copy only pinned commits and reachable trees. Never clone, fetch, or checkout upstream."""
    repo.mkdir()
    fmt = "sha1" if len(commit) == 40 else "sha256"
    git(repo, "init", "--bare", "--template=", "--object-format=" + fmt, ".")
    modules = []

    def load(root, oid, prefix="", depth=0):
        require(depth <= 12 and root.resolve(strict=True) == root,
                "unavailable", "Submodule source is unavailable")
        top = git(root, "rev-parse", "--show-toplevel").decode().rstrip("\n")
        require(Path(top).resolve() == root, "unavailable", "Expected a local Git repository")
        require(git(root, "cat-file", "-t", oid) == b"commit\n",
                "unavailable", "Pinned commit is unavailable")
        objects = git(root, "rev-parse", "--path-format=absolute", "--git-path", "objects")
        objects = objects.decode().rstrip("\n")
        require(":" not in objects and "\n" not in objects, "unavailable", "Invalid object store")
        # Alternates exist only for this pack operation. The resulting pack has no
        # external dependencies, including on the lifetime of upstream branches.
        with (repo / "shallow").open("a", encoding="ascii") as shallow:
            shallow.write(oid + "\n")
        git(repo, "pack-objects", "--revs", "objects/pack/pack", data=(oid + "\n").encode(),
            GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)
        tree = tree_id(repo, oid)
        if prefix:
            modules.append({"path": prefix, "commit": oid, "tree": tree})
            retain(repo, oid)
        for path, entry in entries(repo, tree).items():
            if entry.mode == "160000":
                load(root / path, entry.oid, (prefix + "/" if prefix else "") + path, depth + 1)
        return tree

    return {"repo_id": repo_id, "commit": commit, "tree": load(source, commit),
            "submodules": modules}


def retain(repo: Path, commit: str):
    # Distinct immutable refs keep rejected candidates alive under Git GC.
    git(repo, "update-ref", "refs/myinfra/" + commit, commit)


def read_blob(repo: Path, entry: Entry) -> str:
    require(entry.file, "path_denied", "Not a regular source file")
    require(entry.size <= MAX_FILE, "limit_exceeded", "Source file exceeds size limit")
    return text_blob(git(repo, "cat-file", "blob", entry.oid))


def apply(repo: Path, parent: dict, index: Path, patch: bytes, roots: tuple[str, ...]) -> str:
    """Only an isolated index sees the raw patch. Check actual tree deltas before export."""
    env = {"GIT_INDEX_FILE": str(index)}
    git(repo, "read-tree", parent["tree"], **env)
    try:
        git(repo, "apply", "--cached", "--whitespace=nowarn", "--unidiff-zero", "-",
            data=patch, **env)
    except subprocess.CalledProcessError:
        raise SourceError("invalid_patch", "Patch does not apply to the pinned tree") from None
    tree = git(repo, "write-tree", **env).decode().strip()
    before, after = entries(repo, parent["tree"]), entries(repo, tree)
    changed = [path for path in before.keys() | after.keys() if before.get(path) != after.get(path)]
    require(0 < len(changed) <= MAX_FILES, "invalid_patch", "Expected 1 to 32 changed files")
    for path in changed:
        require(allowed(path, roots), "path_denied", "Change outside source scope")
        old, new = before.get(path), after.get(path)
        require(not (old and new and old.mode != new.mode)
                and not (new and not old and new.mode != "100644"),
                "path_denied", "Mode changes are forbidden")
        for entry in (old, new):
            if entry:
                read_blob(repo, entry)
    return tree


def commit_tree(repo: Path, tree: str, parent: str, message: str, timestamp: int) -> str:
    date = f"{timestamp} +0000"
    return git(repo, "commit-tree", tree, "-p", parent, data=message.encode(),
               GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date).decode().strip()
