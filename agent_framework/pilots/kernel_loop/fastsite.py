"""Derive a separate Qwen pilot site from an attested cold launcher.

Only the host launcher changes. No observations, writable caches, checkout,
lease, previous response, or GPU state is migrated into the new site.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .observe import save, sha
from .verifier import EXTRACT_SHA256, JUDGE_SHA256

_CONTROLS = (
    "requests.json",
    "holdout.json",
    "queue-plan.json",
    "reference.json",
    "trial.py",
    "tracing.py",
)
_SUPPORT = ("server.py", "linkage.py", "build.json", "original-args.json")


def _restore_guard(root, task, source, installed, base, stock):
    """Standalone host check, embedded in the new launcher ahead of device acquisition."""
    import hashlib
    import json
    import os
    import re
    import subprocess
    import time

    if not task.startswith("UR"):
        return
    start = time.monotonic_ns()
    if not stock or not re.fullmatch(r"UR[A-Z][0-9]+R[0-9]+", task):
        raise ValueError("rollback cannot use a candidate overlay")
    label = task[2:].lower()
    build = root / ("build-" + label) / "build.json"
    if build.resolve(strict=True) != build:
        raise ValueError("linked rollback metadata")
    meta = json.loads(build.read_bytes())
    path = meta["file"]
    if not re.fullmatch(r"vllm/(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_]+\.py", path):
        raise ValueError("unexpected rollback path")
    if meta["base"] != base or not re.fullmatch("[a-f0-9]{40}", base):
        raise ValueError("rollback commit mismatch")
    # Read the immutable Git object directly. Never reset or write the user's checkout.
    blob = subprocess.run(
        ["git", "-C", str(source), "--no-replace-objects", "cat-file", "blob", base + ":" + path],
        check=True,
        capture_output=True,
        timeout=15,
        env={"PATH": os.defpath, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull},
    ).stdout
    original = hashlib.sha256(blob).hexdigest()
    if original != meta["base_sha256"] or original == meta["source_sha256"]:
        raise ValueError("rollback digest mismatch")
    for file in (source / path, installed / path):
        if file.resolve(strict=True) != file or not file.is_file() or file.read_bytes() != blob:
            raise ValueError("base source is not restored")
    with (root / (task + ".restore.json")).open("x") as stream:
        json.dump(
            dict(
                task=task,
                base=base,
                sha256=original,
                overlay=False,
                guard_ns=time.monotonic_ns() - start,
            ),
            stream,
            sort_keys=True,
        )


def guarded_launcher(text, pins):
    """Bind immutable site inputs into bin/run.py, which is itself pinned by the observation."""
    anchor = "print('framework',sha,flush=True)"
    if text.count(anchor) != 1 or "_restore_guard(" in text:
        raise ValueError("unexpected launcher version")
    preamble = inspect.getsource(_restore_guard)
    preamble += f"""
import hashlib as _digest
for _name, _pin in {pins!r}.items():
    _file = root / _name
    if _file.resolve(strict=True) != _file or _digest.sha256(_file.read_bytes()).hexdigest() != _pin:
        raise ValueError("pinned launcher input changed")
_restore_guard(root, task, vsrc, pkg, sha, len(sys.argv)==3 and not overlays)
"""
    rendered = text.replace(anchor, preamble + "\n" + anchor)
    compile(rendered, "<site-launcher>", "exec")
    return rendered


def _check_source(site, observation):
    if not re.fullmatch("[A-Z][0-9]{1,8}", observation):
        raise ValueError("bad observation")
    record = json.loads((site / observation / "observation.json").read_bytes())
    if record["baseline"] != "UB" + observation:
        raise ValueError("wrong control")
    hashes = record["inputs"]
    if hashes["judge.py"] != JUDGE_SHA256 or hashes["extract.py"] != EXTRACT_SHA256:
        raise ValueError("unrecognized judge")
    for k in ("judge.py", "extract.py", "bin/run.py", *("bin/" + n for n in _CONTROLS)):
        file = site / k
        if file.resolve(strict=True) != file or sha(file) != hashes[k]:
            raise ValueError("site input drift")
    if sha(site / "checked.json") != sha(site / "bin" / "build.json"):
        raise ValueError("site build drift")
    return hashes


def install(site, dest, cache, digest, observation="F1"):
    """Publish into a new sibling only. Preserve the old execution environment and proofs."""
    from .coldstart import render

    site = site.absolute()
    dest = dest.absolute()
    if (
        site.resolve(strict=True) != site
        or dest.parent != site.parent
        or os.path.lexists(dest)
        or not re.fullmatch("[a-f0-9]{64}", digest)
    ):
        raise ValueError("expected a new sibling site and a pinned cache")
    hashes = _check_source(site, observation)
    with tempfile.TemporaryDirectory(prefix=".warm-", dir=dest.parent) as tmp:
        root = Path(tmp) / "site"
        root.mkdir(mode=0o700)
        for child in ("bin", "scratch"):
            (root / child).mkdir(mode=0o700)
        if any(
            p.is_symlink() or not (p.is_dir() or p.is_file())
            for p in [site / "src", *(site / "src").rglob("*")]
        ):
            raise ValueError("unsafe source bundle")
        shutil.copytree(
            site / "src", root / "src", ignore=shutil.ignore_patterns("__pycache__", "._*")
        )
        for name in (
            "checked.json",
            "judge.py",
            "extract.py",
            *("bin/" + n for n in _CONTROLS + _SUPPORT),
        ):
            f = site / name
            if not f.is_file() or f.resolve(strict=True) != f:
                raise ValueError("unsafe site file")
            shutil.copyfile(f, root / name)
            if name in hashes and sha(root / name) != hashes[name]:
                raise ValueError("copied input drift")
        text = (site / "bin/run.py").read_text()
        if sha(site / "bin/run.py") != hashes["bin/run.py"]:
            raise ValueError("launcher drift")
        pins = {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
        launcher = guarded_launcher(render(text, cache, digest), pins)
        (root / "bin/run.py").write_text(launcher)
        save(
            root / "runtime-release.json",
            dict(
                version=1,
                source_launcher=hashes["bin/run.py"],
                launcher=sha(root / "bin/run.py"),
                cache_manifest=digest,
                immutable=pins,
            ),
        )
        if os.path.lexists(dest):
            raise ValueError("site already exists")
        root.rename(dest)


def main():
    from .coldstart import make_cache

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--site",
        nargs=2,
        type=Path,
        action="append",
        required=True,
        metavar=("ORIGINAL", "DESTINATION"),
    )
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--observation", default="F1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--manifest", help="reuse an already pinned cache by exact digest")
    args = parser.parse_args()
    os.umask(0o077)
    cache = args.cache.absolute()
    for source, dest in args.site:
        _check_source(source.absolute(), args.observation)
        if os.path.lexists(dest):
            parser.error("site already exists")
    digest = args.manifest or make_cache(
        args.site[0][0].absolute(), cache, baseline="UB" + args.observation, workers=args.workers
    )
    for source, dest in args.site:
        install(source, dest, cache, digest, args.observation)
    print(json.dumps({"sites": len(args.site), "cache_manifest": digest}))


if __name__ == "__main__":
    main()
