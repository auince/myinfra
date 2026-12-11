import hashlib
from pathlib import Path


MANIFEST_FILES = (
    "bench/a0_probe.py",
    "harness/integrity.py",
    "harness/sandbox.py",
    "site.py",
    "sites/l40-frp.json",
    "store.py",
)


def verify(package: Path) -> str:
    manifest = (package / "harness" / "judge.sha256").read_bytes()
    expected = "".join(
        f"{hashlib.sha256((package / path).read_bytes()).hexdigest()}  {path}\n"
        for path in MANIFEST_FILES
    ).encode()
    if manifest != expected:
        raise ValueError("Frozen A0 files fail judge.sha256")
    return hashlib.sha256(manifest).hexdigest()
