#!/usr/bin/env python3.11
"""Compose trusted local Git objects in a new private directory. No model interface."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unicodedata


# Each entry is required. Only a trailing slash admits descendants.
SCOPES = {
    "vllm": ("agent_framework/pilots/vllm_baseline/", "tests/test_vllm_baseline.py"),
    "grpo": ("agent_framework/pilots/grpo_baseline/", "tests/test_grpo_baseline.py"),
    "bench": ("agent_framework/bench/gate0.py", "agent_framework/bench/timing.py",
              "agent_framework/bench/telemetry.py", "agent_framework/bench/README.md",
              "tests/test_bench_timing.py", "tests/test_bench_telemetry.py"),
    "measurements": ("agent_framework/integration/measurements/",
                     "tests/test_integration_measurements.py"),
    "agent_tools": ("agent_framework/integration/agent_tools/",
                    "tests/test_integration_agent_tools.py"),
}
OPTIONAL = ("measurements", "agent_tools")
OFFLINE = {
    "PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_NO_REPLACE_OBJECTS": "1",
    "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "GIT_ATTR_NOSYSTEM": "1",
}


class BundleError(ValueError):
    pass


def git(repo, *args, env=OFFLINE):
    result = subprocess.run(["git", *args],
                            cwd=repo, env=env, capture_output=True)
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip() or f"exit {result.returncode}"
        raise BundleError(f"git {' '.join(args)}: {detail}")
    return result.stdout


def require_commit(repo, name, sha, base=None):
    if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha):
        raise BundleError(f"{name}: expected a full 40-character lowercase commit SHA")
    try:
        if git(repo, "cat-file", "-t", sha) != b"commit\n":
            raise BundleError("object is not a commit")
        if base is not None:
            git(repo, "merge-base", "--is-ancestor", base, sha)
    except BundleError as exc:
        raise BundleError(f"{name} {sha}: missing local commit or invalid ancestry: {exc}") from exc


def read_versions(repo, entry, overrides):
    require_commit(repo, "entry", entry)
    prefix = entry + ":integration/local_bundle/"
    if Path(__file__).read_bytes() != git(repo, "cat-file", "blob", prefix + "bundle.py"):
        raise BundleError("running bundle.py differs from the locked entry")
    versions = json.loads(git(repo, "cat-file", "blob", prefix + "versions.json"))
    modules = versions["modules"]
    if set(modules) != set(SCOPES):
        raise BundleError("versions.json does not match the approved module scopes")
    for name, sha in overrides.items():
        if sha is not None:
            if name not in OPTIONAL or modules[name] not in (None, sha):
                raise BundleError(f"{name}: cannot replace a locked commit")
            modules[name] = sha
    versions["entry"] = entry
    return versions


def safe_path(path):
    for part in path.split("/"):
        if (part in ("", ".", "..") or part.casefold() == ".git"
                or part.endswith((" ", ".")) or "\\" in part or ":" in part
                or not part.isprintable()):
            raise BundleError(f"unsafe Git path {path!r}")


def tree(repo, sha):
    files = {}
    for record in git(repo, "ls-tree", "-rz", "--full-tree", sha).split(b"\0"):
        if not record:
            continue
        header, path = record.decode().split("\t", 1)
        mode, kind, oid = header.split()
        safe_path(path)
        if kind != "blob" or mode not in ("100644", "100755") or path in files:
            raise BundleError(f"{sha}: unsupported or duplicate entry {mode} {path}")
        files[path] = (mode, oid)
    return files


def check_collisions(owners):
    # Reject aliases on case-insensitive and Unicode-normalizing filesystems too.
    seen = {}
    for path in owners:
        parts = path.split("/")
        for depth in range(1, len(parts) + 1):
            name = "/".join(parts[:depth])
            key = unicodedata.normalize("NFD", name).casefold()
            previous, source = seen.setdefault(key, (name, path))
            if name in owners and name != path:
                raise BundleError(f"path conflict: {owners[name]} {name} vs {owners[path]} {path}")
            if previous != name:
                raise BundleError(f"path conflict: {owners[source]} {source} vs {owners[path]} {path}")


def in_scope(path, rule):
    return path.startswith(rule) if rule.endswith("/") else path == rule


def plan(repo, versions):
    base = versions["base"]
    require_commit(repo, "base", base)
    require_commit(repo, "entry", versions["entry"], base)
    original = tree(repo, base)
    files = original.copy()
    owners = dict.fromkeys(original, "base")
    for name, scope in SCOPES.items():
        sha = versions["modules"][name]
        if sha is None and name in versions["pending"]:
            continue
        require_commit(repo, name, sha, base)
        # Compare final trees, including modes, never just the last commit's patch.
        current = tree(repo, sha)
        for path, blob in original.items():
            if current.get(path) != blob:
                raise BundleError(f"{name} {sha}: deletion or rewrite of base path {path}")
        missing = set(scope)
        for path, blob in current.items():
            if path in original:
                continue
            if path in files:
                raise BundleError(f"path conflict at {path}: {owners[path]} vs {name} {sha}")
            match = next((s for s in scope if in_scope(path, s)), None)
            if match is None:
                raise BundleError(f"{name} {sha}: outside approved scope: {path}")
            missing.discard(match)
            files[path] = blob
            owners[path] = name
        if missing:
            raise BundleError(f"{name} {sha}: missing required paths: {sorted(missing)}")
        if name in OPTIONAL and scope[0] + "__main__.py" not in current:
            raise BundleError(f"{name} {sha}: missing module entry {scope[0]}__main__.py")
    check_collisions(owners)
    return files, owners


def snapshot(root, files):
    # The vLLM collector reads real Git metadata. Only the freshly initialized
    # repository here receives an index and a parentless commit.
    git(root, "init", "-q", "--template=", "--object-format=sha1", "-b", "snapshot", ".")
    git(root, "add", "--force", "--all", "--", ".")
    identity = {f"GIT_{role}_{key}": value for role in ("AUTHOR", "COMMITTER")
                for key, value in (("NAME", "Local bundle"), ("EMAIL", "bundle@local.invalid"),
                                   ("DATE", "2000-01-01T00:00:00Z"))}
    git(root, "commit", "-q", "--no-gpg-sign", "-m", "Isolated local bundle",
        env={**OFFLINE, **identity})
    commit = git(root, "rev-parse", "HEAD").decode().strip()
    if tree(root, commit) != files or git(root, "status", "--porcelain", "--ignored"):
        raise BundleError("snapshot differs from the planned paths, modes or Git blobs")
    return {"commit": commit, "tree": git(root, "rev-parse", "HEAD^{tree}").decode().strip()}


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def export(repo, versions):
    files, owners = plan(repo, versions)
    parent = Path(tempfile.gettempdir()).resolve()
    if parent.is_relative_to(repo.resolve()):
        raise BundleError("temporary directory must be outside the source repository")
    run = Path(tempfile.mkdtemp(prefix="myinfra-bundle-", dir=parent))
    root = run / "src"
    root.mkdir(mode=0o700)
    (run / "state").mkdir(mode=0o700)
    inventory = {}
    for path, (mode, oid) in sorted(files.items()):
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = git(repo, "cat-file", "blob", oid)
        with dest.open("xb") as handle:
            handle.write(data)
            os.fchmod(handle.fileno(), int(mode, 8) & 0o777)
        inventory[path] = {"owner": owners[path], "mode": mode, "blob": oid,
                           "sha256": hashlib.sha256(data).hexdigest()}
    manifest = {"versions": versions, "files": inventory, "local_snapshot": snapshot(root, files),
                "inventory_sha256": hashlib.sha256(encode(inventory)).hexdigest()}
    with (run / "manifest.json").open("xb") as handle:
        handle.write(encode(manifest))
    return root


def check(root):
    head = git(root, "rev-parse", "HEAD")
    state = str(root.parent / "state")
    env = {**OFFLINE, "HOME": state, "TMPDIR": state,
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    checks = {
        "unittest": ["-m", "unittest", "discover", "-s", "tests", "-v"],
        "a0": ["-c", "from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))"],
    }
    failed = []
    for name, args in checks.items():
        log = root.parent / f"{name}.log"
        with log.open("xb") as output:
            result = subprocess.run([sys.executable, "-B", *args], cwd=root, env=env,
                                    stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print(f"{name} exit={result.returncode} {log}", file=sys.stderr)
        if result.returncode:
            failed.append(name)
    if git(root, "rev-parse", "HEAD") != head or git(root, "status", "--porcelain", "--ignored"):
        failed.append("snapshot changed during checks")
    if failed:
        raise BundleError("local check failed: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--entry", required=True, help="approved full commit of this exporter")
    parser.add_argument("--check", action="store_true", help="run offline unit tests and verify A0")
    for name in OPTIONAL:
        parser.add_argument("--" + name.replace("_", "-"), metavar="SHA")
    args = parser.parse_args()
    repo = Path.cwd()
    try:
        if not (repo / ".git").exists():
            raise BundleError("run from the project Git root")
        versions = read_versions(repo, args.entry, {k: getattr(args, k) for k in OPTIONAL})
        root = export(repo, versions)
        print(root, flush=True)
        if args.check:
            check(root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
