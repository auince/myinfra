"""Materialize exact Git bytes without filters, .git pointers, or shared inodes."""

import hashlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile

from . import git
from .policy import require


def clean(ok):
    require(ok, "dirty_workspace", "Checkout differs from the registered Git tree")


def inventory(repo: Path, info: dict) -> dict[str, git.Entry]:
    """Expand gitlinks from the private object store, never from current submodule HEADs."""
    files = git.entries(repo, info["tree"])
    clean(isinstance(info["submodules"], list))
    for module in info["submodules"]:
        clean(isinstance(module, dict) and module.keys() == {"path", "commit", "tree"})
        prefix = module["path"]
        # Only a still-unconsumed gitlink can authorize a path. This rejects
        # aliases, duplicates, unknown paths and children without their parent.
        link = files.pop(prefix, None)
        clean(link and link.mode == "160000" and link.oid == module["commit"])
        clean(git.tree_id(repo, link.oid) == module["tree"])
        files.update((prefix + "/" + path, item)
                     for path, item in git.entries(repo, module["tree"]).items())
    clean(all(entry.mode != "160000" for entry in files.values()))
    return files


def directories(files, modules=()):
    dirs = {""}
    for name in list(files) + [module["path"] + "/_" for module in modules]:
        while "/" in name:
            name = name.rsplit("/", 1)[0]
            if name in dirs:
                break
            dirs.add(name)
    return dirs


def permissions(entry):
    return 0o555 if entry.mode == "100755" else 0o444


def check_links(links, names):
    """Resolve chains lexically against registered paths, without touching host targets."""
    for name, target in links.items():
        stack = name.split("/")[:-1]
        pending = target.split("/")[::-1]
        followed = 0
        while pending:
            part = pending.pop()
            clean(part and part.lower() != ".git" and "\\" not in part)
            if part == ".":
                continue
            if part == "..":
                clean(stack)
                stack.pop()
                continue
            stack.append(part)
            path = "/".join(stack)
            clean(path in names)
            if path in links:
                followed += 1
                clean(followed <= 40)
                stack.pop()
                pending.extend(links[path].split("/")[::-1])


def materialize(repo: Path, info: dict, root: Path):
    files = inventory(repo, info)
    dirs = directories(files, info["submodules"])
    for name in sorted(dirs):
        (root / name).mkdir(mode=0o700)

    # Read blobs in one process, without an unbounded in-memory buffer or
    # deadlocking on a full pipe when materializing large framework trees.
    with tempfile.TemporaryFile(dir=root.parent) as requests:
        for entry in files.values():
            requests.write((entry.oid + "\n").encode("ascii"))
        requests.seek(0)
        with subprocess.Popen((*git.GIT, "cat-file", "--batch"), cwd=repo, env=git.ENV,
                              stdin=requests, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL) as proc:
            stream = proc.stdout
            for name, entry in files.items():
                clean(stream.readline() == f"{entry.oid} blob {entry.size}\n".encode())
                dest = root / name
                if entry.mode == "120000":
                    clean(0 < entry.size <= 4096)
                    dest.symlink_to(stream.read(entry.size).decode())
                else:
                    remaining = entry.size
                    with dest.open("xb") as output:
                        while remaining:
                            chunk = stream.read(min(remaining, 1024 * 1024))
                            clean(chunk)
                            output.write(chunk)
                            remaining -= len(chunk)
                    dest.chmod(permissions(entry))
                clean(stream.read(1) == b"\n")
            clean(proc.wait(timeout=60) == 0)
    for name in sorted(dirs, reverse=True):
        (root / name).chmod(0o555)


def verify(repo: Path, info: dict, root: Path):
    """Reject missing, additional (including ignored), linked or altered files."""
    clean(git.tree_id(repo, info["commit"]) == info["tree"])
    files = inventory(repo, info)
    _verify_files(root, files, directories(files, info["submodules"]), local=False)


def verify_local_modules(repo: Path, info: dict, source: Path):
    """Check each initialized checkout once, before publishing the offline baseline."""
    for module in info["submodules"]:
        root = source / module["path"]
        clean(root.resolve(strict=True) == root)
        clean(git.git(root, "rev-parse", "--verify", "HEAD").strip() == module["commit"].encode())
        files = git.entries(repo, module["tree"])
        # Avoid status/diff: a local clean filter must never be invoked.
        index = git.git(root, "ls-files", "--stage", "-z").split(b"\0")
        expected = [f"{item.mode} {item.oid} 0\t{name}".encode() for name, item in files.items()]
        clean(sorted(index) == sorted(expected + [b""]))
        _verify_files(root, files, directories(files), local=True)


def _verify_files(root, files, dirs, *, local):
    names = files.keys() | dirs
    links = {}
    todo = [""]
    clean(root.parent.resolve() == root.parent)
    while todo:
        name = todo.pop()
        directory = root / name
        mode = directory.lstat().st_mode
        clean(name in dirs and stat.S_ISDIR(mode) and (local or stat.S_IMODE(mode) == 0o555))
        dirs.remove(name)
        for path in directory.iterdir():
            if local and not name and path.name == ".git":
                continue
            relative = path.relative_to(root).as_posix()
            if relative in dirs:
                todo.append(relative)
                continue
            item = files.pop(relative, None)
            clean(item)
            meta = path.lstat()
            if local and item.mode == "160000":
                # The corresponding child is checked as a separate repository.
                clean(stat.S_ISDIR(meta.st_mode))
                continue
            clean(local or meta.st_nlink == 1)
            digest = hashlib.new("sha1" if len(item.oid) == 40 else "sha256")
            digest.update(f"blob {item.size}\0".encode("ascii"))
            if item.mode == "120000":
                clean(stat.S_ISLNK(meta.st_mode))
                links[relative] = os.readlink(path)
                digest.update(links[relative].encode())
            else:
                clean(stat.S_ISREG(meta.st_mode) and meta.st_size == item.size)
                if local:
                    clean(bool(meta.st_mode & stat.S_IXUSR) == (item.mode == "100755"))
                else:
                    clean(stat.S_IMODE(meta.st_mode) == permissions(item))
                with path.open("rb") as source:
                    hashlib.file_digest(source, lambda: digest)
            clean(digest.hexdigest() == item.oid)
    clean(not dirs and not files)
    if not local:
        check_links(links, names)


def discard_stage(stage: Path):
    """Only used for unpublished scratch space under the attempt lock."""
    clean(not stage.is_symlink())
    if stage.exists():
        for root, _, _ in os.walk(stage):
            Path(root).chmod(0o700)
        shutil.rmtree(stage)
