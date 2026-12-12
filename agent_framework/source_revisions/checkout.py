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
    for module in info["submodules"]:
        prefix = module["path"]
        link = files.pop(prefix, None)
        clean(link and link.mode == "160000" and link.oid == module["commit"])
        clean(git.tree_id(repo, link.oid) == module["tree"])
        files.update((prefix + "/" + path, item)
                     for path, item in git.entries(repo, module["tree"]).items())
    clean(all(entry.mode != "160000" for entry in files.values()))
    return files


def directories(files, info):
    dirs = {""}
    for name in list(files) + [module["path"] + "/_" for module in info["submodules"]]:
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
    dirs = directories(files, info)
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
    dirs = directories(files, info)
    names = files.keys() | dirs
    links = {}
    todo = [""]
    clean(root.parent.resolve() == root.parent)
    while todo:
        name = todo.pop()
        directory = root / name
        clean(name in dirs and directory.lstat().st_mode == stat.S_IFDIR | 0o555)
        dirs.remove(name)
        for path in directory.iterdir():
            relative = path.relative_to(root).as_posix()
            if relative in dirs:
                todo.append(relative)
                continue
            item = files.pop(relative, None)
            clean(item)
            meta = path.lstat()
            clean(meta.st_nlink == 1)
            digest = hashlib.new("sha1" if len(item.oid) == 40 else "sha256")
            digest.update(f"blob {item.size}\0".encode("ascii"))
            if item.mode == "120000":
                clean(stat.S_ISLNK(meta.st_mode))
                links[relative] = os.readlink(path)
                digest.update(links[relative].encode())
            else:
                clean(meta.st_mode == stat.S_IFREG | permissions(item) and meta.st_size == item.size)
                with path.open("rb") as source:
                    hashlib.file_digest(source, lambda: digest)
            clean(digest.hexdigest() == item.oid)
    clean(not dirs and not files)
    check_links(links, names)


def discard_stage(stage: Path):
    """Only used for unpublished scratch space under the attempt lock."""
    clean(not stage.is_symlink())
    if stage.exists():
        for root, _, _ in os.walk(stage):
            Path(root).chmod(0o700)
        shutil.rmtree(stage)
