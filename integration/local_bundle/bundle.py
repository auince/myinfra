#!/usr/bin/env python3.11
"""Compose trusted local Git objects in a new private directory. No model interface."""

import argparse
from contextlib import ExitStack, contextmanager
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
    "numerics": ("agent_framework/numerics/", "tests/numerics_examples.py",
                 "tests/test_numerics_cli.py", "tests/test_numerics_steps.py",
                 "tests/test_numerics_trajectory.py"),
    "task_isolation": (
        "agent_framework/harness/task_policy.py", "agent_framework/harness/task_sandbox.py",
        "agent_framework/harness/task_workspace.md", "agent_framework/harness/workspace.py",
        "agent_framework/sites/l40-frp-profile.json", "scripts/init_task.sh",
        "scripts/sandbox.sh", "scripts/setup_home.sh", "tests/test_task_policy.py",
        "tests/test_task_workspace.py"),
    "profile": (
        "agent_framework/skills_loader.py", "skills/README.md", "skills/index.json",
        "skills/kernel-utilization-analysis/scripts/kernel_util.py",
        *(f"skills/{name}/SKILL.md" for name in (
            "action-ladder", "fusion-patterns", "kernel-utilization-analysis",
            "l40-trl-grpo-fast-paths", "l40-vllm-fast-paths", "measurement-and-fingerprints",
            "numerics-validation", "tiered-profiling")),
        "tests/test_kernel_util.py", "tests/test_skills_loader.py"),
    "experience": ("agent_framework/experience/", "tests/test_experience.py",
                   "tests/test_experience_candidate.py", "tests/test_experience_replay.py"),
    "external": ("agent_framework/harness/external/", "tests/external_case.py",
                 "tests/test_external_review.py"),
    "source_revisions": ("agent_framework/source_revisions/", "tests/test_source_revisions.py"),
    "source_runtime": ("agent_framework/source_runtime/", "tests/test_source_runtime.py",
                       "tests/test_source_runtime_adapters.py", "tests/test_source_runtime_git.py",
                       "tests/test_source_runtime_submodules.py"),
    "optimizer_tools": ("agent_framework/optimizer_tools/", "tests/test_optimizer_tools.py",
                        "tests/test_optimizer_tools_stdio.py", "tests/test_optimizer_tools_retest.py"),
    "api_agent": tuple("agents/api-optimizer/" + name for name in (
        ".gitignore", "CAPABILITIES.md", "README.md", "cli.js", "package.json",
        "package-lock.json", "src/", "test/")),
    "measurements": ("agent_framework/integration/measurements/",
                     "tests/test_integration_measurements.py"),
    "agent_tools": ("agent_framework/integration/agent_tools/",
                    "tests/test_integration_agent_tools.py", "tests/test_integration_agent_tools_mcp.py",
                    "tests/test_integration_agent_tools_source.py",
                    "tests/test_integration_agent_tools_knowledge.py"),
}
ADAPTERS = ("measurements", "agent_tools")
ROLLBACK_TEST = "tests/test_integration_agent_tools_rollback.py"
LOOP = "continuous-loop"
PAUSE = "continuous-pause"
DIAGNOSTIC = "continuous-diagnostic"
SYNC = "continuous-20261214"
LOOP_GROUPS = {LOOP: "loop", PAUSE: "pause", DIAGNOSTIC: "diagnostic", SYNC: "sync"}
LOOP_TEST = "tests/test_integration_agent_tools_loop.py"
LOOP_SCRIPTS = {"test/fixture.js", "test/loop-script.js", "test/loop-loopback.js"}
VARIANTS = {
    "primary": (),
    "host": ("host",),
    "host-selection": ("host", "selection"),
    "grant-count": ("host", "wiring"),
    "grant-select": ("host", "wiring", "selection"),
    "profile-search": ("host", "wiring", "search"),
    "edit-rollback": ("host", "wiring", "search", "rollback"),
    "edit-rollback-confirmed": ("host", "wiring", "search", "rollback", "confirmed"),
    "time-inspector": ("host", "wiring", "search", "rollback", "confirmed", "inspector"),
    "optimization-tree": ("host", "wiring", "search", "rollback", "confirmed", "inspector", "tree"),
    LOOP: ("host", "wiring", "search", "rollback", "confirmed", "inspector", "tree", "loop"),
}
VARIANTS[PAUSE] = (*VARIANTS[LOOP], "pause")
VARIANTS[DIAGNOSTIC] = (*VARIANTS[PAUSE], "diagnostic")
VARIANTS[SYNC] = (*VARIANTS[DIAGNOSTIC], "sync")
# Exact files required only by the independently approved comparison commits.
EXTRA_FILES = {
    "host": {
        "api_agent": ("agents/api-optimizer/test/methods.test.js",),
        "optimizer_tools": ("agent_framework/optimizer_tools/host.py",
                            "tests/test_optimizer_tools_host.py"),
    },
    "selection": {"experience": ("tests/test_experience_selection.py",)},
    "wiring": {"agent_tools": ("agent_framework/integration/agent_tools/__init__.py",)},
    "search": {
        "agent_tools": ("tests/test_integration_agent_tools_host.py",
                        "tests/test_integration_agent_tools_search.py"),
        "optimizer_tools": ("agent_framework/optimizer_tools/evaluation.py",
                            "agent_framework/optimizer_tools/journal.py",
                            "agent_framework/optimizer_tools/receipts.py"),
    },
    "rollback": {"agent_tools": ("agent_framework/integration/agent_tools/README.md", ROLLBACK_TEST)},
    "confirmed": {
        "api_agent": ("agents/api-optimizer/src/loop.js", "agents/api-optimizer/src/runtime.js"),
        "agent_tools": ("agent_framework/integration/agent_tools/__init__.py", ROLLBACK_TEST),
    },
    "inspector": {
        "measurements": ("agent_framework/integration/measurements/__init__.py",
                         "agent_framework/integration/measurements/validation.py",
                         "tests/test_integration_measurements.py"),
        "agent_tools": ("agent_framework/integration/agent_tools/__init__.py",
                        "agent_framework/integration/agent_tools/inspector.py",
                        "tests/test_integration_agent_tools_host.py"),
    },
    "tree": {
        "api_agent": ("agents/api-optimizer/TREE.md", "agents/api-optimizer/src/tree.js",
                      "agents/api-optimizer/test/tree-loopback.js", "agents/api-optimizer/test/tree-fixture.js"),
        "optimizer_tools": ("agent_framework/optimizer_tools/tree.py",
                            "agent_framework/optimizer_tools/tree_schema.py",
                            "agent_framework/optimizer_tools/examples/tree-session.json",
                            "tests/test_optimizer_tools_tree.py"),
        "source_revisions": ("agent_framework/source_revisions/store.py", "tests/test_source_revisions.py"),
        "optimization_tree": tuple("agent_framework/optimization_tree/" + file for file in (
            "README.md", "__init__.py", "contract.py", "demo.py", "ledger.py", "runtime.py",
            "tree-contract.md", "tree-examples.json", "tree.py",
        )) + ("tests/test_optimization_tree.py",),
        "agent_tools": ("agent_framework/integration/agent_tools/__init__.py",
                        "agent_framework/integration/agent_tools/tree.py",
                        "agent_framework/integration/agent_tools/_tree_cpu.py",
                        "agent_framework/integration/agent_tools/_tree_review.py",
                        "tests/test_integration_agent_tools_tree.py"),
    },
    "loop": {
        "api_agent": tuple("agents/api-optimizer/" + path for path in (
            "cli.js", "src/continuous.js", "test/loop-script.js", "test/loop-loopback.js")),
        "optimizer_tools": ("agent_framework/optimizer_tools/tree.py",
                            "tests/test_optimizer_tools_loop.py"),
        "optimization_tree": tuple("agent_framework/optimization_tree/" + path for path in (
            "continuous.py", "loop-contract.md", "loop-continuation.md", "loop-examples.json",
            "loop-host.md")) + ("tests/test_optimization_tree_loop.py",),
        "agent_tools": tuple("agent_framework/integration/agent_tools/" + path for path in (
            "__init__.py", "_loop_controller.py", "_loop_host.py", "_loop_proxy.py", "_shared.py", "loop.py",
        )) + (LOOP_TEST,),
    },
    "pause": {
        "optimization_tree": ("agent_framework/optimization_tree/runtime.py",
                              "tests/test_optimization_tree_loop.py"),
        "agent_tools": tuple("agent_framework/integration/agent_tools/" + name for name in (
            "__init__.py", "_loop_controller.py", "_loop_host.py", "loop.py",
        )) + (LOOP_TEST,),
    },
    "diagnostic": {
        "api_agent": tuple("agents/api-optimizer/" + name for name in (
            "cli.js", "src/index.js", "src/responses.js", "src/runtime.js", "src/tree.js",
        )),
        "agent_tools": ("agent_framework/integration/agent_tools/__init__.py",
                        "agent_framework/integration/agent_tools/loop.py", LOOP_TEST),
    },
    "sync": {
        "api_agent": ("agents/api-optimizer/src/proposal-plan.js",
                      "agents/api-optimizer/src/received-recovery.js"),
        "agent_tools": ("agent_framework/integration/agent_tools/__init__.py",
                        "agent_framework/integration/agent_tools/loop.py", LOOP_TEST),
        "optimization_tree": ("tests/test_optimization_tree.py",),
        "optimizer_tools": ("tests/test_optimizer_tools_loop_core.py",),
        "experience": ("tests/test_experience_selection.py", "tests/test_experience_staging.py",
                       "agent_framework/experience/candidate.py"),
    },
}
SEARCH_SOURCES = {
    "registry": "base", "inference": "vllm", "training": "grpo", "timing": "bench",
    "measurements": "measurements", "mcp_service": "optimizer_tools",
    "source_revisions": "source_revisions", "source_runtime": "source_runtime",
    "api_agent": "api_agent", "experience": "experience", "methods": "profile", "kernel": "profile",
}
INDEPENDENT = ("numerics", "task_isolation", "profile", "api_agent", "optimization_tree")
DEPENDENCIES = {
    "measurements": ("vllm", "grpo", "bench"),
    "external": ("bench", "numerics", "optimizer_tools"),
    "source_runtime": ("source_revisions", "vllm", "grpo"),
}
REQUIRED = {
    "numerics": ("__init__.py", "__main__.py", "adapter.py"),
    "experience": ("__init__.py", "candidate.py"),
    "external": ("__init__.py", "__main__.py", "review.py"),
    "source_revisions": ("__init__.py",),
    "source_runtime": ("__init__.py", "adapters.py", "build.py", "snapshot.py"),
    "optimizer_tools": ("__main__.py", "requirements.txt", "retest.py"),
    "measurements": ("__main__.py",),
    "agent_tools": ("__main__.py", "local.py"),
}
OFFLINE = {
    "PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_NO_LAZY_FETCH": "1", "GIT_ALLOW_PROTOCOL": "", "GIT_NO_REPLACE_OBJECTS": "1",
    "GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0", "GIT_ATTR_NOSYSTEM": "1",
}


class BundleError(ValueError):
    pass


def git(repo, *args, env=OFFLINE, data=b""):
    result = subprocess.run(["git", *args], cwd=repo, env=env, input=data, capture_output=True)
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


def read_versions(repo, entry, expected, variant="primary", *, require_rollback_test=False,
                  projection=None):
    require_commit(repo, "entry", entry)
    prefix = entry + ":integration/local_bundle/"
    if Path(__file__).read_bytes() != git(repo, "cat-file", "blob", prefix + "bundle.py"):
        raise BundleError("running bundle.py differs from the locked entry")
    versions = json.loads(git(repo, "cat-file", "blob", prefix + "versions.json"))
    modules = versions["modules"]
    if set(modules) != set(SCOPES):
        raise BundleError("versions.json does not match the approved module scopes")
    if variant not in VARIANTS:
        raise BundleError("unknown comparison")
    if require_rollback_test and "rollback" not in VARIANTS[variant]:
        raise BundleError("--require-rollback-test requires --variant edit-rollback or edit-rollback-confirmed")
    comparisons = versions.pop("comparisons")
    digests = versions.pop("tree_files_sha256", None)
    inventories = {name: versions.pop(group + "_inventory_sha256", None)
                   for name, group in LOOP_GROUPS.items()}
    if variant in LOOP_GROUPS:
        loop_pins = inventories[variant]
        if projection not in ("runtime", "entry"):
            raise BundleError(f"{variant} requires --projection runtime or entry")
        if (not isinstance(loop_pins, dict) or set(loop_pins) != {"all", "runtime", "entry"}
                or not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
                           for v in loop_pins.values()) or len(set(loop_pins.values())) != 3):
            raise BundleError(f"{variant} requires three distinct inventory pins")
        versions.update(projection=projection, loop_inventory_sha256=loop_pins)
    elif projection is not None:
        raise BundleError("--projection requires " + ", ".join(LOOP_GROUPS))
    if variant == "optimization-tree":
        if not isinstance(digests, dict) or digests.keys() != EXTRA_FILES["tree"].keys():
            raise BundleError("optimization-tree requires all five cumulative file digests")
        versions["tree_files_sha256"] = digests
    for group in VARIANTS[variant]:
        if group not in comparisons or group not in EXTRA_FILES:
            raise BundleError(f"{variant} unavailable: missing approved {group} commit or required files")
        pins = comparisons[group]
        if not isinstance(pins, dict) or set(pins) != set(EXTRA_FILES[group]):
            raise BundleError(f"{group}: unexpected comparison modules")
        if group == "rollback":
            previous = modules["agent_tools"]
            if not previous or set(pins) != {"agent_tools"} or pins["agent_tools"] == previous:
                raise BundleError("edit-rollback requires new agent_tools beyond profile-search")
            require_commit(repo, "edit-rollback agent_tools", pins["agent_tools"], previous)
            if ROLLBACK_TEST not in EXTRA_FILES[group]["agent_tools"]:
                if require_rollback_test:
                    raise BundleError(f"edit-rollback unavailable: missing required test {ROLLBACK_TEST}")
                versions["pending_tests"] = [ROLLBACK_TEST]
        if group in ("confirmed", "inspector", "tree", *LOOP_GROUPS.values()):
            # Check changed files against the preceding composition, or main for the new core.
            for name, sha in pins.items():
                previous = modules.get(name, versions["independent_base"])
                require_commit(repo, name, previous)
                require_commit(repo, name, sha, previous)
                # Compare immutable trees directly. diff-tree may consult the working index.
                before, after = tree(repo, previous), tree(repo, sha)
                missing = {path for path in EXTRA_FILES[group][name]
                           if path not in after or after[path] == before.get(path)}
                if missing:
                    raise BundleError(f"{variant} requires updated {name} files: {sorted(missing)}")
        modules.update(pins)
    versions["variant"] = variant
    if "search" in VARIANTS[variant]:
        for key in ("agent_tools", *SEARCH_SOURCES.values()):
            if key != "base" and modules[key] is None:
                raise BundleError(f"{variant} requires pinned module: {key}")
    if sorted(versions["pending"]) != sorted(k for k, v in modules.items() if v is None):
        raise BundleError("pending list must identify exactly the unpinned modules")
    for name, dependencies in DEPENDENCIES.items():
        missing = [k for k in dependencies if modules[k] is None]
        if modules[name] is not None and missing:
            raise BundleError(f"{name} requires pinned modules: {', '.join(missing)}")
    for name, sha in expected.items():
        if sha is not None and (name not in ADAPTERS or modules[name] != sha):
            raise BundleError(f"{name}: cannot replace a locked commit")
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
    scopes = SCOPES
    if "tree" in VARIANTS[versions["variant"]]:
        # Tree selections include the core, with exactly the reviewed paths.
        scopes = {**SCOPES, "optimization_tree": ()}
    for name, scope in scopes.items():
        rules = scope + tuple(path for group in VARIANTS[versions["variant"]]
                              for path in EXTRA_FILES[group].get(name, ()))
        sha = versions["modules"][name]
        if sha is None and name in versions["pending"]:
            continue
        baseline = original
        if name in INDEPENDENT:
            # Only accept the pinned common ancestor for independent deliveries.
            fork = versions["independent_base"]
            require_commit(repo, "independent_base", fork)
            require_commit(repo, name, sha, fork)
            if git(repo, "merge-base", "--all", base, sha).decode().splitlines() != [fork]:
                raise BundleError(f"{name} {sha}: expected unique common ancestor {fork}")
            baseline = tree(repo, fork)
        else:
            require_commit(repo, name, sha, base)
        # Compare final trees, including modes, never just the last commit's patch.
        current = tree(repo, sha)
        for path, blob in baseline.items():
            if current.get(path) != blob:
                raise BundleError(f"{name} {sha}: deletion or rewrite of base path {path}")
        missing = set(rules)
        for path, blob in current.items():
            if path in baseline:
                continue
            if path in files:
                raise BundleError(f"path conflict at {path}: {owners[path]} vs {name} {sha}")
            if {".env", ".venv", "node_modules", "__pycache__"}.intersection(path.split("/")):
                raise BundleError(f"{name} {sha}: forbidden local dependency or state: {path}")
            matches = [rule for rule in rules if in_scope(path, rule)]
            if not matches:
                raise BundleError(f"{name} {sha}: outside approved scope: {path}")
            missing.difference_update(matches)
            files[path] = blob
            owners[path] = name
        if missing:
            raise BundleError(f"{name} {sha}: missing required paths: {sorted(missing)}")
        for required in REQUIRED.get(name, ()):
            if scope[0] + required not in current:
                raise BundleError(f"{name} {sha}: missing module file {scope[0]}{required}")
    check_collisions(owners)
    return files, owners


def snapshot(root, files):
    # The vLLM collector reads real Git metadata. Only the freshly initialized
    # repository here receives an index and a parentless commit.
    git(root, "init", "-q", "--template=", ".")
    git(root, "symbolic-ref", "HEAD", "refs/heads/snapshot")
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


def include_pilot_objects(repo, root, modules):
    """Runtime's consumer test reads two exact Git commits, even in a combined tree.

    All their blobs were checked into the local snapshot already. Import just the
    two commits and their directory trees, without parents, branches or alternates.
    """
    pins = [modules[key] for key in ("vllm", "grpo")]
    trees = set()
    for sha in pins:
        trees.add(git(repo, "rev-parse", sha + "^{tree}").decode().strip())
        for row in git(repo, "ls-tree", "-rdz", sha).split(b"\0"):
            if row:
                trees.add(row.split(b"\t", 1)[0].split()[2].decode())
    for kind, ids in (("tree", sorted(trees)), ("commit", pins)):
        for oid in ids:
            raw = git(repo, "cat-file", kind, oid)
            actual = git(root, "hash-object", "-w", "-t", kind, "--stdin", data=raw)
            if actual.decode().strip() != oid:
                raise BundleError(f"pilot {kind} digest mismatch: {oid}")
    with (root / ".git/shallow").open("x") as shallow:
        shallow.writelines(sha + "\n" for sha in pins)
    git(root, "fsck", "--no-dangling", *pins, "HEAD")
    return pins


def encode(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def loop_path(path, owner, projection):
    """Keep controller test code out of the runtime source projection."""
    if owner == "api_agent":
        name = path.removeprefix("agents/api-optimizer/")
        return (name in {"cli.js", "package.json", "package-lock.json"}
                or (name.startswith("src/") and name.endswith(".js") and name.count("/") == 1)
                or (projection == "entry" and name in LOOP_SCRIPTS))
    if owner == "agent_tools":
        host = "agent_framework/integration/agent_tools/"
        runtime = {"__init__.py", "_loop_controller.py", "_loop_host.py", "_loop_proxy.py",
                   "_shared.py", "local.py", "loop.py", "observations.py"}
        offline = {"__main__.py", "_tree_cpu.py", "_tree_review.py", "inspector.py", "tree.py"}
        if projection == "entry" and path == LOOP_TEST:
            return True
        return path.startswith(host) and path[len(host):] in (
            runtime | offline if projection == "entry" else runtime)
    if owner in ("optimizer_tools", "optimization_tree"):
        return ((path.startswith("agent_framework/") and path.endswith(".py"))
                or path.endswith(("/examples/codex.toml", "/examples/pi-mcp.json")))
    return path.startswith(("agent_framework/", "skills/"))


def loop_projection(repo, files, owners, versions):
    # Validate the entire cross-base inventory, including excluded tests, before filtering.
    rows = {}
    for path, (mode, oid) in files.items():
        content = git(repo, "cat-file", "blob", oid)
        rows[path] = dict(owner=owners[path], mode=mode, blob=oid,
                          sha256=hashlib.sha256(content).hexdigest())
    pins = versions["loop_inventory_sha256"]
    if hashlib.sha256(encode(rows)).hexdigest() != pins["all"]:
        raise BundleError(versions["variant"] + " cumulative inventory mismatch")
    return {p: item for p, item in files.items()
            if loop_path(p, owners[p], versions["projection"])}


def verify_tree_files(inventory, digests):
    """Verify all cumulative module files, including tests outside the runtime preflight."""
    for module in EXTRA_FILES["tree"]:
        digest = hashlib.sha256()
        paths = [Path(path) for path, row in inventory.items() if row["owner"] == module]
        for path in sorted(paths):
            name = path.as_posix()
            digest.update(name.encode() + b"\0" + bytes.fromhex(inventory[name]["sha256"]))
        if not paths or digest.hexdigest() != digests.get(module):
            raise BundleError(f"optimization-tree cumulative file mismatch: {module}")


def seal_release(directory):
    # Only touch the new private export, including its independent Git metadata.
    # This prevents accidental edits, not changes by the owning account.
    for path in directory.iterdir():
        if path.is_symlink():
            raise BundleError("unexpected link in read-only export")
        if path.is_dir():
            seal_release(path)
        elif path.is_file():
            path.chmod(path.stat().st_mode & 0o555, follow_symlinks=False)
        else:
            raise BundleError("unexpected file type in read-only export")
    directory.chmod(0o500, follow_symlinks=False)


def export(repo, versions, *, expect_manifest_sha256=None, read_only_parent=None):
    if expect_manifest_sha256 is not None and not re.fullmatch("[0-9a-f]{64}", expect_manifest_sha256):
        raise BundleError("expected a full 64-character lowercase manifest SHA-256")
    if read_only_parent is None:
        parent = Path(tempfile.gettempdir()).resolve()
    else:
        if not expect_manifest_sha256:
            raise BundleError("read-only export requires --expect-manifest-sha256")
        if versions["pending"] or versions.get("pending_tests"):
            raise BundleError("read-only export requires complete module and test pins")
        parent = Path(read_only_parent)
        if (not parent.is_absolute() or parent.is_symlink() or not parent.is_dir()
                or parent.stat().st_uid != os.geteuid() or parent.stat().st_mode & 0o077
                or any(parent.iterdir())):
            raise BundleError("read-only export requires a new empty private parent directory")
        parent = parent.resolve(strict=True)
    if parent.is_relative_to(repo.resolve()):
        raise BundleError("temporary directory must be outside the source repository")
    files, owners = plan(repo, versions)
    if versions["variant"] in LOOP_GROUPS:
        files = loop_projection(repo, files, owners, versions)
    run = Path(tempfile.mkdtemp(prefix="myinfra-bundle-", dir=parent))
    root = run / "src"
    root.mkdir(mode=0o700)
    if read_only_parent is None:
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
    if versions["variant"] == "optimization-tree":
        verify_tree_files(inventory, versions["tree_files_sha256"])
    inventory_sha = hashlib.sha256(encode(inventory)).hexdigest()
    if versions["variant"] in LOOP_GROUPS and inventory_sha != versions["loop_inventory_sha256"][versions["projection"]]:
        raise BundleError(versions["variant"] + " projection inventory mismatch")
    manifest = {"versions": versions, "files": inventory, "local_snapshot": snapshot(root, files),
                "inventory_sha256": inventory_sha}
    if versions["variant"] not in LOOP_GROUPS and versions["modules"]["vllm"] and versions["modules"]["grpo"]:
        manifest["pilot_objects"] = include_pilot_objects(repo, root, versions["modules"])
    data = encode(manifest)
    if expect_manifest_sha256 is not None and hashlib.sha256(data).hexdigest() != expect_manifest_sha256:
        raise BundleError("manifest SHA-256 mismatch for " + versions["variant"])
    with (run / "manifest.json").open("xb") as handle:
        handle.write(data)
    if read_only_parent is not None:
        seal_release(run)
    return root


@contextmanager
def protected_source(root):
    # MCP tests launch Python with a fresh environment and no -B. Prevent
    # bytecode writes without deleting files or excluding them from git status.
    with ExitStack() as restore:
        for directory, children, _ in os.walk(root):
            if Path(directory) == root:
                # Restrict only the two import roots used by MCP subprocesses.
                # Other trees are copied with their modes into writable test fixtures.
                children[:] = [d for d in children if d in ("agent_framework", "tests")]
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            restore.callback(os.close, fd)
            mode = os.fstat(fd).st_mode & 0o777
            restore.callback(os.fchmod, fd, mode)
            os.fchmod(fd, mode & ~0o222)
        yield


def check_environment(root, variant):
    state = str(root.parent / "state")
    env = {**OFFLINE, "HOME": state, "TMPDIR": state,
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1"}
    if "wiring" in VARIANTS[variant]:
        env["MYINFRA_AGENT_TOOLS_PROFILE"] = variant
    return env


def check_search_sources(report, versions):
    """The blocked offline preflight can still verify all locked file sources."""
    variant = versions["variant"]
    if (not isinstance(report, dict) or report.get("profile") != variant
            or report.get("ok") is not False or not isinstance(report.get("error"), dict)
            or report["error"].get("code") != "unavailable"):
        raise BundleError(f"expected a blocked {variant} preflight")
    observed = report.get("modules")
    sources = SEARCH_SOURCES
    if "tree" in VARIANTS[variant]:
        sources = {**sources, "optimization_tree": "optimization_tree"}
    if not isinstance(observed, dict) or set(observed) != set(sources):
        raise BundleError(f"unexpected {variant} sources")
    pins = {**versions["modules"], "base": versions["base"]}
    for name, module in sources.items():
        item = observed[name]
        if not isinstance(item, dict) or item.get("pin") != pins[module] or item.get("files") != "match":
            raise BundleError(f"{variant} source mismatch: {name}")


def check(root, versions):
    head = git(root, "rev-parse", "HEAD")
    env = check_environment(root, versions["variant"])
    inspector = versions["variant"] == "time-inspector"
    python = [sys.executable, "-B"] + (["-S"] if inspector else [])
    if "search" in VARIANTS[versions["variant"]]:
        command = ["-m", "agent_framework.integration.agent_tools"]
        if versions.get("projection") == "runtime":
            # The runtime manifest excludes the offline CLI. Call the same pinned preflight.
            command = ["-c", "import json; from agent_framework.integration.agent_tools import preflight; "
                       "r = preflight(); print(json.dumps(r, allow_nan=False)); exit_code = 0 if r['ok'] else 2; "
                       "raise SystemExit(exit_code)"]
        result = subprocess.run(
            [*python, *command],
            cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True,
        )
        with (root.parent / "preflight.json").open("xb") as output:
            output.write(result.stdout)
        if result.returncode != 2 or result.stderr:
            raise BundleError(f"unexpected {versions['variant']} preflight exit {result.returncode}")
        check_search_sources(json.loads(result.stdout), versions)
    checks = {
        "unittest": ["-m", "unittest", "discover", "-s", "tests", "-v"],
        "a0": ["-c", "from agent_framework.site import PACKAGE, verify; print(verify(PACKAGE))"],
    }
    if inspector:
        # The pinned entry runs only the refusal case and exits nonzero on a skip.
        checks = {"time-inspector": ["-m", "tests.test_integration_agent_tools_host"]}
    elif "tree" in VARIANTS[versions["variant"]]:
        # Installation and the single host launch run separately in a disposable copy.
        checks = {"a0": checks["a0"]}
    elif versions["modules"]["profile"]:
        checks["skills"] = [
            "-S", "-c", "from agent_framework.skills_loader import audit_skills_no_leakage; "
            "print(audit_skills_no_leakage('skills', strict=True))",
        ]
    failed = []
    for name, args in checks.items():
        log = root.parent / f"{name}.log"
        with log.open("xb") as output:
            result = subprocess.run([*python, *args], cwd=root, env=env,
                                    stdout=output, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        print(f"{name} exit={result.returncode} {log}", file=sys.stderr)
        if name == "unittest":
            for line in log.read_text(errors="replace").splitlines():
                if line.startswith(("Ran ", "OK (skipped=", "FAILED (")):
                    print(line, file=sys.stderr)
        if result.returncode:
            failed.append(name)
    if git(root, "rev-parse", "HEAD") != head or git(root, "status", "--porcelain", "--ignored"):
        failed.append("snapshot changed during checks")
    if failed:
        raise BundleError("local check failed: " + ", ".join(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--entry", required=True, help="approved full commit of this exporter")
    parser.add_argument("--expect-manifest-sha256",
                        help="require the independently pinned manifest.json digest before running checks")
    parser.add_argument("--read-only-parent", type=Path,
                        help="export a locked read-only copy into a fresh private directory without state")
    parser.add_argument("--variant", choices=VARIANTS,
                        help="select one locked composition (default: primary)")
    parser.add_argument("--projection", choices=("runtime", "entry"),
                        help="continuous variants only: runtime sources or isolated offline test entry")
    parser.add_argument("--check", action="store_true",
                        help="tree: preflight and A0, time-inspector: refusal, otherwise tests and audits")
    parser.add_argument("--require-rollback-test", action="store_true",
                        help="require the dedicated rollback test file in rollback-derived exports")
    for name in ADAPTERS:
        parser.add_argument("--" + name.replace("_", "-"), metavar="SHA",
                            help="assert that the pinned adapter has this exact SHA")
    args = parser.parse_args()
    if args.read_only_parent is not None:
        if args.check:
            parser.error("run --check in a separate writable export")
        if args.variant is None:
            parser.error("read-only export requires an explicit --variant")
    repo = Path.cwd()
    try:
        if not (repo / ".git").exists():
            raise BundleError("run from the project Git root")
        versions = read_versions(repo, args.entry, {k: getattr(args, k) for k in ADAPTERS},
                                 args.variant or "primary", require_rollback_test=args.require_rollback_test,
                                 projection=args.projection)
        if versions.get("pending_tests"):
            print("compatibility only, pending tests:", *versions["pending_tests"], file=sys.stderr)
        if versions["pending"]:
            print("excluded pending modules:", ", ".join(versions["pending"]), file=sys.stderr)
        root = export(repo, versions, expect_manifest_sha256=args.expect_manifest_sha256,
                      read_only_parent=args.read_only_parent)
        print(root, flush=True)
        if args.check:
            with protected_source(root):
                check(root, versions)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
