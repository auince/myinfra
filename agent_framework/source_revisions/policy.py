"""Bounds shared by the read surface and the Git tree diff check."""

from pathlib import PurePosixPath
import re


MAX_FILE = 2 * 1024 * 1024
MAX_PATCH = 256 * 1024
MAX_FILES = 32
MAX_CONTENT = 64 * 1024
EXTENSIONS = {
    ".py", ".pyi", ".pyx", ".pxd", ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh",
    ".h", ".hh", ".hpp", ".hxx", ".hip", ".inl", ".mm", ".rs", ".s", ".triton",
}
PROTECTED = {
    "a0", "bench", "benchmark", "benchmarks", "benches", "checkpoints", "data",
    "dataset", "datasets", "eval", "evaluation", "evaluations", "evaluator",
    "evidence", "fixtures", "frozen", "harness", "judge", "judges", "ledger",
    "measurement", "metrics", "numerics", "oracle", "reference", "registry",
    "reward", "secrets", "task", "tasks", "test", "testing", "tests", "tools",
    "verifier", "verify", "validation", "conftest", "setup", "sitecustomize",
    "usercustomize", "credential", "credentials", "password", "privatekey", "secret",
    "token", "tokens", "key", "apikey", "keys", "scorer", "scoring", "grader", "golden",
}
IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
COMMIT = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
REVISION = re.compile(r"[0-9a-f]{64}")


class SourceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def require(ok, code="invalid_arguments", message="Invalid source tool arguments"):
    if not ok:
        raise SourceError(code, message)


def safe_name(name: str) -> bool:
    """Validate the literal spelling before any path normalization."""
    return (isinstance(name, str) and 0 < len(name) <= 512
            and all(re.fullmatch(r"[A-Za-z0-9_+][A-Za-z0-9_.+-]{0,199}", part)
                    for part in name.split("/"))
            and not PROTECTED.intersection(re.split(r"[^a-z0-9]+", name.lower())))


def allowed(name: str, roots: tuple[str, ...]) -> bool:
    return (safe_name(name) and PurePosixPath(name).suffix.lower() in EXTENSIONS
            and (not roots or any(name.startswith(root + "/") for root in roots)))


def text_blob(data: bytes) -> str:
    require(len(data) <= MAX_FILE, "limit_exceeded", "Source file exceeds size limit")
    try:
        if b"\0" not in data:
            return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    raise SourceError("path_denied", "Source must be UTF-8 text")


def patch_bytes(patch: str) -> bytes:
    require(isinstance(patch, str) and 0 < len(patch) <= MAX_PATCH and "\0" not in patch)
    raw = patch.encode("utf-8")
    require(len(raw) <= MAX_PATCH, "limit_exceeded", "Patch exceeds size limit")
    return raw


def patch_paths(patch: str, roots: tuple[str, ...]) -> set[str]:
    """Permit literal Git prefixes only, including when diff --git is omitted."""
    headers = set()
    for line in patch.split("\n"):
        require(not line.startswith(("GIT binary patch", "Binary files ", "rename from ",
                                     "rename to ", "copy from ", "copy to ", "old mode ",
                                     "new mode ")), "invalid_patch", "Only text edits are supported")
        if line.startswith("diff --git "):
            fields = line.split(" ")
            require(len(fields) == 4 and fields[2].startswith("a/")
                    and fields[3] == "b/" + fields[2][2:] and allowed(fields[2][2:], roots),
                    "path_denied", "Patch header is outside source scope")
            headers.add(fields[2][2:])
    paths = set()
    for match in re.finditer(r"^--- ([^\n]*)\n\+\+\+ ([^\n]*)\n@@ ", patch, re.MULTILINE):
        old, new = (field.split("\t", 1)[0] for field in match.groups())
        names = {value[2:] for value in (old, new) if value != "/dev/null"}
        require((old == "/dev/null" or old.startswith("a/"))
                and (new == "/dev/null" or new.startswith("b/"))
                and len(names) == 1 and allowed(next(iter(names)), roots),
                "path_denied", "Invalid source patch paths")
        paths.update(names)
    require(0 < len(paths) <= MAX_FILES and (not headers or paths == headers),
            "invalid_patch", "Expected consistent Git text patch headers")
    return paths
