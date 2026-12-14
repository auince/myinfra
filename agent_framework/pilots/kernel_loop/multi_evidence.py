"""Read-only identity checks for single-file and atomic bundle materializations."""

import hashlib
import importlib.util
import os
from pathlib import Path

from .materialize import _check_path, bundle_sha256

_KEYS = ("base_sha256", "source_sha256", "compiled_sha256")


def _require(ok):
    if not ok:
        raise ValueError("candidate identity mismatch")


def _bytes(path):
    _require(path.resolve(strict=True) == path and path.is_file())
    info = path.stat()
    _require(info.st_nlink == 1 and 0 < info.st_size <= 32 * 1024 * 1024)
    return path.read_bytes()


def entries(build, meta, source, *, checkout=None):
    """Return (row, original, edited) for each canonical path in manifest order.

    source and optional checkout denote repository roots. Callers must still bind
    the enclosing metadata to the run, patch, proposal and independent verdict.
    This function does not import bytecode or execute Git.
    """
    try:
        build, source = Path(build).absolute(), Path(source).absolute()
        roots = [build, source]
        if checkout is not None:
            checkout = Path(checkout).absolute()
            roots.append(checkout)
        for directory in roots:
            _require(directory.is_dir() and directory.resolve(strict=True) == directory)
            _require(sum(directory.is_relative_to(d) for d in roots) == 1)
        _require(type(meta) is dict and ("file" in meta) != ("files" in meta))
        bundle = "files" in meta
        rows = meta["files"] if bundle else [meta]
        if bundle:
            for key in _KEYS:
                _require(bundle_sha256(rows, key) == meta[key])
            names = [r["file"] for r in rows]
            _require(names == sorted(names))
            _require(all(set(row) == {"file", *_KEYS} for row in rows))
            _require(not any(os.path.lexists(build / name) for name in ("edited.py", "module.pyc")))
            for folder, suffix in (("edited", ""), ("compiled", "c")):
                tree = build / folder
                _require(tree.is_dir() and not tree.is_symlink())
                expected = {tree / (name + suffix) for name in names}
                for entry in tree.rglob("*"):
                    _require(not entry.is_symlink() and (entry.is_dir() or entry in expected))
        result = []
        for row in rows:
            path = row["file"]
            _check_path(path)
            original = source / path
            edited = build / "edited" / path if bundle else build / "edited.py"
            raw, changed = _bytes(original), _bytes(edited)
            _require(hashlib.sha256(raw).hexdigest() == row["base_sha256"])
            _require(
                hashlib.sha256(changed).hexdigest() == row["source_sha256"] != row["base_sha256"]
            )
            if checkout is not None:
                _require(_bytes(checkout / path) == changed)
            if bundle or "compiled_sha256" in row:
                compiled = build / "compiled" / (path + "c") if bundle else build / "module.pyc"
                blob = _bytes(compiled)
                _require(hashlib.sha256(blob).hexdigest() == row["compiled_sha256"])
                # PEP 552 checked-hash header. No unmarshal, import or execution.
                header = importlib.util.MAGIC_NUMBER + (3).to_bytes(4, "little")
                _require(blob[:16] == header + importlib.util.source_hash(changed))
            result.append((row, original, edited))
        return result
    except (KeyError, TypeError, OSError, RuntimeError) as exc:
        raise ValueError("unavailable candidate evidence") from exc
