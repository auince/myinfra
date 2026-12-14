"""Read only a controller-owned archive. Never resolve filenames from FINAL.json."""

from contextlib import contextmanager
from hashlib import sha256
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import stat

from agent_framework.schemas import canonical_digest


class Refusal(Exception):
    def __init__(self, reason, status="INVALID"):
        self.reason = reason
        self.status = status
        super().__init__(reason)


def require(condition, reason, status="INVALID"):
    if not condition:
        raise Refusal(reason, status)


def fields(value, names):
    require(type(value) is dict and set(value) == set(names.split()), "fields")
    return value


def identifier(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:@-]{0,159}", value),
            "identifier")
    return value


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "digest")
    return value


def decode(data):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate_key")
        return obj

    obj = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    canonical_digest(obj)  # B0 rejects non-object documents and nested nonfinite numbers.
    return obj


def read(path):
    info = path.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size, "unsafe_file")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as fd:
        require(os.path.samestat(info, os.fstat(fd.fileno())), "changed_file")
        raw = fd.read()
    require(len(raw) == info.st_size, "changed_file")
    return raw


def directory(path):
    require(stat.S_ISDIR(path.lstat().st_mode), "unsafe_directory")
    return path


def private_root(root):
    root = directory(Path(root))
    info = root.stat()
    require(info.st_uid == os.getuid() and info.st_mode & 0o077 == 0, "private_root")
    return root


def verifier_sha256():
    """Pin this replay program and the installed contract, timing and numerical code."""
    paths = {"external": Path(__file__).parent}
    for name in ("schemas", "numerics", "bench"):
        spec = find_spec("agent_framework." + name)
        if spec and spec.submodule_search_locations:
            paths[name] = Path(next(iter(spec.submodule_search_locations)))
    return canonical_digest({
        f"{name}/{path.name}": sha256(read(path)).hexdigest()
        for name, folder in paths.items() for path in directory(folder).glob("*.py")
    })


def manifest(root):
    """Recompute the entire protected set. The digest of this file is pinned separately."""
    directory(root / "ws")
    files = {}

    def collect(folder):
        for entry in directory(folder).iterdir():
            name = entry.relative_to(root).as_posix()
            require(all(c.isprintable() for c in name), "unsafe_name")
            if stat.S_ISDIR(entry.lstat().st_mode):
                if entry.name != "__pycache__":
                    collect(entry)
            elif name != "harness/judge.sha256":
                files[name] = sha256(read(entry)).hexdigest()

    for name in ("harness", "ws/bench", "ws/numerics", "ws/task"):
        collect(root / name)
        require(any(key.startswith(name + "/") for key in files), "empty_judge")
    required = {"harness/" + name for name in
                ("judge.sh", "accept.py", "sandbox.sh", "real_path.sh", "contract.json")}
    require(required <= files.keys() and "ws/task/final-evaluation" not in files, "judge_files")
    return "".join(f"{files[key]}  {key}\n" for key in sorted(files)).encode()


def unchanged(root, pinned):
    actual = read(directory(root / "harness") / "judge.sha256")
    require(sha256(actual).hexdigest() == digest(pinned) and manifest(root) == actual,
            "judge_changed")


@contextmanager
def final_marker(root, binding):
    """Only on the private replay copy. Never remove a pre-existing marker."""
    marker = root / "ws" / "task" / "final-evaluation"
    try:
        fd = os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError as exc:
        raise Refusal("unexpected_marker") from exc
    try:
        with os.fdopen(fd, "wb") as stream:
            identity = os.fstat(stream.fileno())
            stream.write(binding.encode())
        yield
        require(os.path.samestat(identity, marker.lstat()) and read(marker) == binding.encode(),
                "marker_changed")
    finally:
        marker.unlink(missing_ok=True)


class Archive:
    """Pins are supplied by the external controller, never by a caller or process under test."""

    def __init__(self, root):
        self.root = private_root(root)
        self.path = directory(self.root / "evidence")
        self.raw = read(self.root / "assignment.json")
        obj = fields(decode(self.raw), "scope pins")
        self.scope = obj["scope"]
        self.pins = obj["pins"]
        self.binding = canonical_digest(self.scope)
        self.used = set()

    def blob(self, key):
        raw = read(self.path / digest(key))
        require(sha256(raw).hexdigest() == key, "artifact_changed")
        self.used.add(key)
        return raw

    def record(self, name, producer):
        doc = fields(decode(self.blob(self.pins[name])), "binding producer purpose payload")
        require(doc["binding"] == self.binding and doc["purpose"] == name
                and doc["producer"] == self.scope["producers"][producer], "provenance")
        return doc["payload"]

    def recheck(self):
        require(read(self.root / "assignment.json") == self.raw, "assignment_changed")
        unchanged(self.root, self.scope["judge_sha256"])
        for key in tuple(self.used):
            self.blob(key)
