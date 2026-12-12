"""Exercise real local Git stores, without any real framework or site."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from agent_framework.source_revisions import SourceError, create_backend, derive_backend
from agent_framework.source_revisions import checkout, git as source_git, store


ENV = {"PATH": "/usr/bin:/bin", "HOME": "/dev/null", "LC_ALL": "C",
       "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_ALLOW_PROTOCOL": "",
       "GIT_AUTHOR_NAME": "Fixture", "GIT_COMMITTER_NAME": "Fixture",
       "GIT_AUTHOR_EMAIL": "a@localhost", "GIT_COMMITTER_EMAIL": "a@localhost"}


def git(root, *args):
    return subprocess.check_output(["git", *args], env=ENV, cwd=root,
                                   stderr=subprocess.PIPE, text=True).strip()


def fixture(root, files, fmt="sha1", *, gitdir=None):
    root.mkdir(parents=True)
    options = []
    if fmt == "sha256":
        options.append("--object-format=sha256")
    elif fmt != "sha1":
        raise ValueError("Unknown test object format")
    if gitdir is not None:
        gitdir.parent.mkdir(parents=True, exist_ok=True)
        options.append("--separate-git-dir=" + str(gitdir))
    git(root, "init", "-q", "--template=", *options)
    for path, content in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content if isinstance(content, bytes) else content.encode())
    return pin(root)


def pin(root):
    git(root, "add", "--all")
    git(root, "commit", "-qm", "fixture")
    return {"path": str(root), "commit": git(root, "rev-parse", "HEAD")}


def gitlink(parent, relative, name="local"):
    """Register an already initialized local repository without cloning or fetching."""
    oid = git(parent / relative, "rev-parse", "HEAD")
    git(parent, "config", "-f", ".gitmodules", f"submodule.{name}.path", relative)
    git(parent, "add", ".gitmodules")
    git(parent, "update-index", "--add", "--cacheinfo", f"160000,{oid},{relative}")
    git(parent, "commit", "-qm", "pinned gitlink")
    return git(parent, "rev-parse", "HEAD")


def fingerprint(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file() and not path.is_symlink()}


def change(path="pkg/main.py", old="print(0)", new="print(1)"):
    return (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
            f"@@ -1 +1 @@\n-{old}\n+{new}\n")


def apply_args(record, request_id="edit-1", repo="vllm", diff=None):
    return dict(repo_id=repo, request_id=request_id, expected_revision_id=record["revision_id"],
                patch=change() if diff is None else diff)


def rollback_args(current, target, request_id="recover"):
    return dict(request_id=request_id, expected_revision_id=current["revision_id"],
                target_revision_id=target["revision_id"])


def repos(data):
    return {item["repo_id"]: item for item in data["repos"]}


class Sources(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.origin = self.root / "original"
        self.state = self.root / "attempt"
        self.spec = fixture(self.origin, {"pkg/main.py": "print(0)\n", "pkg/x.py": "x=5\n",
                                          "judge/check.py": "SECRET\n", "ignored.txt": "other\n",
                                          ".gitignore": "*.pyc\n"})
        self.context = dict(state_dir=str(self.state), task_id="task", run_id="run",
                            attempt_id="try", repos={"vllm": self.spec})

    def start(self):
        self.backend = create_backend(self.context)
        return self.call("source_status")

    def call(self, name, **args):
        result = self.backend.call(name, args)
        self.assertTrue(result["ok"], result)
        self.assertNotIn(str(self.root), json.dumps(result))
        return result["data"]

    def fail(self, name, code=None, **args):
        result = self.backend.call(name, args)
        self.assertFalse(result["ok"], result)
        if code:
            self.assertEqual(result["error"]["code"], code, result)
        self.assertFalse(result["error"]["retryable"])
        self.assertNotIn(str(self.root), json.dumps(result))

    def resolve(self, record, name="vllm"):
        data = self.backend.resolve_revision(record["revision_id"])
        self.assertEqual(data["revision_id"], record["revision_id"])
        return Path(repos(data)[name]["path"])

    def multiple(self):
        self.context["repos"]["torch"] = fixture(self.root / "torch", {"pkg/main.py": "print(0)\n"})
        return self.start()

    def test_multirepo_history_checkout_and_new_process_reads(self):
        # The pinned commit is neither HEAD nor the index nor the dirty work tree.
        (self.origin / "pkg/main.py").write_text("print(80)\n")
        pin(self.origin)
        (self.origin / "pkg/main.py").write_text("print(90)\n")
        git(self.origin, "add", "pkg/main.py")
        (self.origin / "pkg/main.py").write_text("print(99)\n")
        (self.origin / "untracked.py").write_text("untouched\n")
        original = fingerprint(self.origin)
        base = self.multiple()
        original_torch = fingerprint(self.root / "torch")
        first_args = apply_args(base)
        first = self.call("source_apply", **first_args)
        second = self.call("source_apply", **apply_args(first, "edit-2", "torch",
                                                       change(new="print(2)")))
        retained = self.resolve(second, "torch")
        undo = self.call("source_rollback", **rollback_args(second, first, "undo-2"))
        reset = self.call("source_rollback", **rollback_args(undo, base, "back"))
        replay = self.call("source_rollback", **rollback_args(reset, second))
        history = [base, first, second, undo, reset, replay]
        self.assertEqual(len({s["revision_id"] for s in history}), 6)
        self.assertEqual(self.start(), replay)
        self.assertEqual(self.call("source_apply", **first_args), first)
        self.assertEqual(self.call("source_status"), replay)
        self.assertEqual(self.resolve(second, "torch"), retained)
        self.assertEqual(undo["target_revision_id"], first["revision_id"])
        self.assertEqual(replay["target_revision_id"], second["revision_id"])
        outputs = [(0, 0), (1, 0), (1, 2), (1, 0), (0, 0), (1, 2)]
        for i, (record, values) in enumerate(zip(history, outputs)):
            previous = history[i - 1] if i else None
            self.assertEqual(record["parent_revision_id"], previous and previous["revision_id"])
            for name, expected in zip(("vllm", "torch"), values):
                entry = repos(record)[name]
                oid = entry["commit"]
                repo = self.backend.store.repo(name)
                self.assertEqual(git(repo, "rev-parse", oid + "^{tree}"), entry["tree"])
                self.assertEqual(git(repo, "rev-parse", "refs/myinfra/" + oid), oid)
                if previous and repos(previous)[name]["commit"] != oid:
                    self.assertEqual(git(repo, "rev-parse", oid + "^"), repos(previous)[name]["commit"])
                path = self.resolve(record, name)
                self.assertTrue(path.is_absolute())
                self.assertFalse((path / ".git").exists())
                self.assertEqual(path.stat().st_mode & 0o222, 0)
                self.assertEqual((path / "pkg/main.py").stat().st_mode & 0o222, 0)
                result = subprocess.check_output(
                    [sys.executable, "-IB", str(path / "pkg/main.py")], text=True, env=ENV)
                self.assertEqual(result.strip(), str(expected))
        self.assertEqual(original, fingerprint(self.origin))
        self.assertEqual(original_torch, fingerprint(self.root / "torch"))

    def test_segmented_reads_list_and_multifile_edit(self):
        base = self.start()
        args = dict(repo_id="vllm", revision_id=base["revision_id"])
        self.assertEqual([e["name"] for e in self.call("source_list", **args)["entries"]], ["pkg"])
        self.assertEqual(len(self.call("source_list", **args, path="pkg")["entries"]), 2)
        diff = (change() + change("pkg/x.py", "x=5", "x=6") +
                "diff --git a/pkg/new.py b/pkg/new.py\nnew file mode 100644\n"
                "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1,3 @@\n+one\n+two\n+three\n")
        current = self.call("source_apply", **apply_args(base, diff=diff))
        self.assertEqual(self.call("source_read", **args, path="pkg/main.py")["content"], "print(0)\n")
        args["revision_id"] = current["revision_id"]
        result = self.call("source_read", **args, path="pkg/new.py", start_line=2, max_lines=1)
        self.assertEqual((result["content"], result["next_line"]), ("two\n", 3))
        path = self.resolve(current)
        self.assertEqual((path / "pkg/x.py").read_text(), "x=6\n")
        self.assertEqual((path / "pkg/new.py").read_text(), "one\ntwo\nthree\n")
        self.assertEqual(git(self.backend.store.repo("vllm"), "rev-list", "--count",
                             current["repos"][0]["commit"]), "2")

    def test_pinned_submodule_and_offline_reopen(self):
        module = self.origin / "vendor/lib"
        pin0 = fixture(module, {"module.py": "original\n"})
        self.spec["commit"] = gitlink(self.origin, "vendor/lib")
        before = fingerprint(self.origin)
        base = self.start()
        self.assertEqual(set(base["repos"][0]), {"repo_id", "commit", "tree"})
        private = self.backend.resolve_revision(base["revision_id"])
        self.assertEqual(private["repos"][0]["submodules"], [
            {"path": "vendor/lib", "commit": pin0["commit"],
             "tree": git(module, "rev-parse", pin0["commit"] + "^{tree}")}])
        self.assertEqual(before, fingerprint(self.origin))
        (module / "module.py").write_text("later\n")
        pin(module)
        self.origin.rename(self.root / "offline")
        self.assertEqual(self.start(), base)
        first = self.call("source_apply", **apply_args(base))
        self.assertEqual((self.resolve(first) / "vendor/lib/module.py").read_text(), "original\n")
        self.fail("source_read", repo_id="vllm", revision_id=base["revision_id"],
                  path="vendor/lib/module.py")

    def nested_modules(self):
        module = self.origin / "vendor/lib"
        child = module / "deps/core"
        admin = self.origin / ".git/modules/local"
        fixture(module, {"module.py": "original\n", ".gitignore": "*.pyc\n"}, gitdir=admin)
        fixture(child, {"leaf.py": "locked\n"}, gitdir=admin / "modules/local")
        gitlink(module, "deps/core")
        self.spec["commit"] = gitlink(self.origin, "vendor/lib")
        return module, child

    def test_nested_submodules_reverified_in_fresh_process_after_changes_and_recovery(self):
        module, child = self.nested_modules()
        expected = [{"path": path.relative_to(self.origin).as_posix(),
                     "commit": git(path, "rev-parse", "HEAD"),
                     "tree": git(path, "rev-parse", "HEAD^{tree}")}
                    for path in (module, child)]
        before = fingerprint(self.origin)
        base = self.multiple()
        one = self.call("source_apply", **apply_args(base))
        two = self.call("source_apply", **apply_args(one, "second", "torch"))
        undo = self.call("source_rollback", **rollback_args(two, one, "undo"))
        reset = self.call("source_rollback", **rollback_args(undo, base, "reset"))
        redo = self.call("source_rollback", **rollback_args(reset, two, "redo"))
        self.assertEqual(before, fingerprint(self.origin))
        self.origin.rename(self.root / "offline")
        script = """
import json, sys
from pathlib import Path
from agent_framework.source_revisions import create_backend
context, revision = json.load(sys.stdin)
resolved = create_backend(context).resolve_revision(revision)
repos = {item["repo_id"]: item for item in resolved["repos"]}
root = Path(repos["vllm"]["path"])
assert not list(root.rglob(".git"))
assert (root / "vendor/lib/deps/core/leaf.py").read_text() == "locked\\n"
print(json.dumps({name: info["submodules"] for name, info in repos.items()}))
"""
        for record in (base, one, two, undo, reset, redo):
            for info in record["repos"]:
                self.assertEqual(set(info), {"repo_id", "commit", "tree"})
            result = subprocess.check_output(
                [sys.executable, "-B", "-c", script], env=ENV, text=True,
                input=json.dumps([self.context, record["revision_id"]]), timeout=30)
            self.assertEqual(json.loads(result), {"torch": [], "vllm": expected})
        self.fail("source_apply", "path_denied", **apply_args(
            redo, "nested-edit", diff=change("vendor/lib/deps/core/leaf.py", "locked", "new")))
        self.fail("source_list", "path_denied", repo_id="vllm",
                  revision_id=redo["revision_id"], path="vendor/lib")
        self.fail("source_status", "invalid_arguments", submodules=expected)
        self.assertEqual(self.call("source_status"), redo)

    def test_submodule_wrong_head_including_same_tree_and_nested_commit(self):
        module, child = self.nested_modules()
        self.backend = create_backend(self.context)
        for root in (child, module):
            with self.subTest(root=root.name):
                old = git(root, "rev-parse", "HEAD")
                git(root, "commit", "--allow-empty", "-qm", "same files, different commit")
                before = fingerprint(self.origin)
                self.fail("source_status", "dirty_workspace")
                self.assertFalse(self.backend.store.db.exists())
                self.assertEqual(before, fingerprint(self.origin))
                git(root, "checkout", "--detach", "-q", old)
        self.start()

    def test_submodule_paths_sorted_and_derived_only_from_gitlinks(self):
        self.nested_modules()
        fixture(self.origin / "vendor/lib-extra", {"extra.py": "separate\n"})
        git(self.origin, "config", "-f", ".gitmodules", "submodule.fake.path", "../unknown")
        self.spec["commit"] = gitlink(self.origin, "vendor/lib-extra", "extra")
        self.spec["submodules"] = [{"path": "/fake", "commit": "0" * 40, "tree": "0" * 40}]
        base = self.start()
        private = repos(self.backend.resolve_revision(base["revision_id"]))["vllm"]
        self.assertEqual([item["path"] for item in private["submodules"]],
                         ["vendor/lib", "vendor/lib-extra", "vendor/lib/deps/core"])
        self.fail("source_read", repo_id="vllm", revision_id=base["revision_id"], path=".gitmodules")

    def test_missing_submodule_git_objects_block_even_intact_exports(self):
        self.nested_modules()
        key = self.start()["revision_id"]
        private = repos(self.backend.resolve_revision(key))["vllm"]
        leaf = private["submodules"][-1]
        repo = self.backend.store.repo("vllm")
        indexes = list((repo / "objects/pack").glob("*.idx"))
        index = next(path for path in indexes if leaf["commit"] in git(repo, "verify-pack", "-v", str(path)))
        pack = index.with_suffix(".pack")
        pack.rename(self.root / pack.name)
        index.rename(self.root / index.name)
        self.assertEqual((Path(private["path"]) / leaf["path"] / "leaf.py").read_text(), "locked\n")
        with self.assertRaises(SourceError):
            self.backend.resolve_revision(key)
        (self.root / pack.name).rename(pack)
        (self.root / index.name).rename(index)
        self.assertEqual(repos(self.backend.resolve_revision(key))["vllm"], private)

    def test_submodule_missing_ignored_untracked_staged_or_replaced_source(self):
        module, child = self.nested_modules()
        self.backend = create_backend(self.context)
        leaf = child / "leaf.py"
        for extra in (module / "stale.pyc", child / "extra.py"):
            extra.write_text("untracked\n")
            self.fail("source_status", "dirty_workspace")
            self.assertEqual(extra.read_text(), "untracked\n")
            extra.unlink()
        leaf.unlink()
        self.fail("source_status", "dirty_workspace")
        leaf.write_text("forged\n")
        self.fail("source_status", "dirty_workspace")
        git(child, "add", "leaf.py")
        leaf.write_text("locked\n")
        before = fingerprint(self.origin)
        self.fail("source_status", "dirty_workspace")
        self.assertEqual(before, fingerprint(self.origin))

    def test_submodule_uninitialized_and_escaping_admin_or_checkout(self):
        _, child = self.nested_modules()
        self.backend = create_backend(self.context)
        admin = child / ".git"
        pointer = admin.read_bytes()
        admin.unlink()
        self.fail("source_status", "unavailable")
        admin.write_text(f"gitdir: {self.root}\n")
        self.fail("source_status", "unavailable")
        admin.write_bytes(pointer)
        moved = self.root / "external"
        child.rename(moved)
        child.symlink_to(moved)
        self.fail("source_status", "unavailable")

    def test_submodule_rejects_unregistered_bindings_and_dirty_export(self):
        self.nested_modules()
        base = self.start()
        key = base["revision_id"]
        private = repos(self.backend.resolve_revision(key))["vllm"]
        root = Path(private["path"])
        first, second = private["submodules"]
        invalid = [
            [], [first], [second], [first, first, second],
            [first, {**second, "commit": first["commit"]}],
            [first, {**second, "tree": first["tree"]}],
            [first, {**second, "extra": "invalid"}],
        ]
        for path in ("/absolute", "../escape", "vendor//lib", "vendor/lib/../lib",
                     "vendor/lib/module.py", "not-a-gitlink", "vendor/lib/.git"):
            invalid.append([{**first, "path": path}, second])
        repo = self.backend.store.repo("vllm")
        for bindings in invalid:
            with self.subTest(bindings=bindings), self.assertRaises(SourceError):
                checkout.verify(repo, {**private, "submodules": bindings}, root)
        leaf = root / second["path"] / "leaf.py"
        leaf.chmod(0o600)
        leaf.write_text("forged\n")
        leaf.chmod(0o444)
        with self.assertRaises(SourceError):
            self.backend.resolve_revision(key)
        self.fail("source_apply", "dirty_workspace", **apply_args(base))
        leaf.chmod(0o600)
        leaf.write_text("locked\n")
        leaf.chmod(0o444)
        self.backend.resolve_revision(key)
        leaf.parent.chmod(0o755)
        (leaf.parent / "untracked.py").touch()
        leaf.parent.chmod(0o555)
        with self.assertRaises(SourceError):
            self.backend.resolve_revision(key)

    def test_missing_gitlink_cannot_fall_back_to_network_or_parent(self):
        git(self.origin, "update-index", "--add", "--cacheinfo",
            f"160000,{self.spec['commit']},missing")
        git(self.origin, "commit", "-qm", "uninitialized")
        self.spec["commit"] = git(self.origin, "rev-parse", "HEAD")
        (self.origin / "missing").mkdir()
        self.backend = create_backend(self.context)
        self.fail("source_status", "unavailable")
        self.assertFalse(self.backend.store.db.exists())

    def test_concurrent_compare_and_swap_and_conflicting_requests(self):
        base = self.start()
        barrier = threading.Barrier(2)

        def submit(number):
            other = create_backend(self.context)
            barrier.wait(timeout=10)
            return other.call("source_apply", apply_args(base, f"r-{number}"))

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(submit, [1, 2]))
        self.assertEqual(sum(result["ok"] for result in results), 1)
        loser = next(r for r in results if not r["ok"])
        self.assertEqual(loser["error"]["code"], "revision_conflict")
        current = self.call("source_status")
        used = current["request_id"]
        self.assertEqual(self.call("source_apply", **apply_args(base, used)), current)
        self.fail("source_apply", "request_conflict", **apply_args(base, used, diff=change(new="99")))
        self.fail("source_rollback", "request_conflict", **rollback_args(current, base, used))
        self.fail("source_rollback", "invalid_target", **rollback_args(current, current, "self"))
        self.fail("source_rollback", "unknown_revision",
                  **rollback_args(current, {"revision_id": "0" * 64}))

    def test_attempt_and_repo_binding(self):
        first = self.start()
        other = deepcopy(self.context)
        other["attempt_id"] = "elsewhere"
        self.assertEqual(create_backend(other).call("source_status", {})["error"]["code"], "unavailable")
        other["state_dir"] = str(self.root / "elsewhere")
        another = create_backend(other)
        second = another.call("source_status", {})["data"]
        self.assertNotEqual(first["revision_id"], second["revision_id"])
        with self.assertRaises(SourceError):
            another.resolve_revision(first["revision_id"])
        self.fail("source_rollback", "unknown_revision", **rollback_args(first, second))
        (self.resolve(first) / "pkg/main.py").chmod(0o600)
        another.resolve_revision(second["revision_id"])
        self.context["repos"]["vllm"]["commit"] = "0" * 40
        self.assertEqual(create_backend(self.context).call("source_status", {})["error"]["code"],
                         "unavailable")

    def test_context_and_arguments(self):
        for bad in ("../repo", "/abs", "", ".git", "a:b"):
            with self.assertRaises(SourceError):
                create_backend({**self.context, "repos": {bad: self.spec}})
        for bad in ("HEAD", "aabbcc", "--help", self.spec["commit"] + "^"):
            with self.assertRaises(SourceError):
                create_backend({**self.context, "repos": {"test": {**self.spec, "commit": bad}}})
        with self.assertRaises(SourceError):
            create_backend({**self.context, "state_dir": str(self.origin / "state")})
        base = self.start()
        for value in (0, -1, True, "1", 1001):
            self.fail("source_read", "invalid_arguments", repo_id="vllm", path="pkg/main.py",
                      revision_id=base["revision_id"], max_lines=value)
        self.fail("source_status", "invalid_arguments", task_id="tamper")
        self.fail("source_apply", "invalid_arguments", **apply_args(base), command="touch")
        self.fail("run", "unavailable")
        self.fail("source_list", "unknown_repo", repo_id="../other", revision_id=base["revision_id"])

    def test_source_scope_links_modes_and_paths(self):
        (self.origin / "pkg/link.py").symlink_to("main.py")
        (self.origin / "outside.py").write_text("print(0)\n")
        self.context["repos"]["vllm"] = {**pin(self.origin), "source_roots": ["pkg"]}
        base = self.start()
        args = dict(repo_id="vllm", revision_id=base["revision_id"])
        self.assertEqual(self.resolve(base).joinpath("pkg/link.py").readlink(), Path("main.py"))
        paths = ["pkg/link.py", "../pkg/main.py", "pkg/../main.py", "/pkg/main.py", "pkg//main.py",
                 ".git/config", "pkg/.git/hooks/update.py", "pkg/a0.py", "pkg/bench/probe.py",
                 "pkg/datasets/labels.py", "pkg/numerics/check.py", "pkg/judge.py",
                 "pkg/setup.py", "pkg/harness/validate.py", "pkg/x.so", "pkg/x.json", "outside.py",
                 "pkg/.env", "pkg\\escape.py", "judge/check.py"]
        for i, path in enumerate(paths):
            with self.subTest(path=path):
                self.fail("source_read", **args, path=path)
                self.fail("source_apply", **apply_args(base, f"denied{i}", diff=change(path)))
        for i, diff in enumerate([
            "--- ../pkg/main.py\n+++ ../pkg/main.py\n@@ -1 +1 @@\n-print(0)\n+evil\n",
            "--- a/pkg/main.py\n+++ b/pkg/other.py\n@@ -1 +1 @@\n-print(0)\n+evil\n",
            change().replace("diff --git a/pkg/main.py b/pkg/main.py", "diff --git a/pkg/x.py b/pkg/x.py"),
            "diff --git a/pkg/main.py b/pkg/main.py\nold mode 100644\nnew mode 100755\n",
            "diff --git a/pkg/new.py b/pkg/new.py\nnew file mode 120000\n"
            "--- /dev/null\n+++ b/pkg/new.py\n@@ -0,0 +1 @@\n+../../escape\n",
            change() + change("judge/check.py", "SECRET", "replaced"),
            change() + change("pkg/x.py", "mismatch", "partial"),
            change(new="print(0)"), "GIT binary patch\n", "x" * 262145,
        ]):
            with self.subTest(number=i):
                self.fail("source_apply", **apply_args(base, f"invalid{i}", diff=diff))
        self.assertEqual(self.call("source_status"), base)
        self.assertEqual((self.resolve(base) / "pkg/main.py").read_text(), "print(0)\n")
        self.assertEqual((self.resolve(base) / "judge/check.py").read_text(), "SECRET\n")

    def test_escaping_symlink_chain_rejected_at_import(self):
        (self.origin / "up").symlink_to(".")
        (self.origin / "pkg/link.py").symlink_to("../up/../../outside.py")
        self.context["repos"]["vllm"] = pin(self.origin)
        self.backend = create_backend(self.context)
        self.fail("source_status", "dirty_workspace")
        self.assertFalse(self.backend.store.db.exists())

    def test_limits_and_binary(self):
        (self.origin / "pkg/oversize.py").write_bytes(b"a\n" + b"b" * (2 * 1024 * 1024))
        (self.origin / "pkg/binary.py").write_bytes(b"a\nb\0c\n")
        (self.origin / "pkg/long.py").write_bytes(b"a" * 65537 + b"\n")
        self.context["repos"]["vllm"] = pin(self.origin)
        base = self.start()
        args = dict(repo_id="vllm", revision_id=base["revision_id"])
        for name in ("oversize", "binary", "long"):
            self.fail("source_read", **args, path=f"pkg/{name}.py")
        for name in ("oversize", "binary"):
            self.fail("source_apply", **apply_args(base, name, diff=change(f"pkg/{name}.py", "a", "c")))
        self.assertEqual(self.call("source_status"), base)

    def test_git_hooks_filters_and_inherited_environment_are_inert(self):
        marker = self.root / "executed"
        (self.origin / ".gitattributes").write_text("*.py filter=unsafe\n")
        self.context["repos"]["vllm"] = pin(self.origin)
        hooks = self.origin / ".git/hooks"
        hooks.mkdir(exist_ok=True)
        for name in ("post-checkout", "pre-commit", "post-commit", "reference-transaction"):
            hook = hooks / name
            hook.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
            hook.chmod(0o700)
        git(self.origin, "config", "core.hooksPath", str(hooks))
        git(self.origin, "config", "core.fsmonitor", f'touch "{marker}"')
        git(self.origin, "config", "filter.unsafe.smudge", f'touch "{marker}"')
        self.assertFalse(marker.exists())
        before = fingerprint(self.origin)
        with patch.dict(os.environ, {"GIT_DIR": str(self.origin / ".git"),
                                     "GIT_INDEX_FILE": str(self.origin / ".git/index"),
                                     "GIT_CONFIG_GLOBAL": str(self.origin / ".git/config"),
                                     "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath",
                                     "GIT_CONFIG_VALUE_0": str(hooks)}):
            current = self.start()
            self.call("source_apply", **apply_args(current))
        self.assertFalse(marker.exists())
        self.assertEqual(fingerprint(self.origin), before)

    def test_dirty_checkout_blocks_mutation_and_runtime(self):
        current = self.multiple()
        path = self.resolve(current, "torch") / "pkg/main.py"
        path.chmod(0o600)
        path.write_text("print(9)\n")
        path.chmod(0o444)
        self.fail("source_apply", "dirty_workspace", **apply_args(current))
        with self.assertRaises(SourceError):
            self.backend.resolve_revision(current["revision_id"])
        self.assertEqual(self.call("source_read", repo_id="torch", revision_id=current["revision_id"],
                                   path="pkg/main.py")["content"], "print(0)\n")
        path.chmod(0o600)
        path.write_text("print(0)\n")
        path.chmod(0o444)
        path.parent.chmod(0o755)
        (path.parent / "ignored.pyc").write_bytes(b"stale")
        path.parent.chmod(0o555)
        self.fail("source_apply", "dirty_workspace", **apply_args(current))
        self.assertEqual(current, self.call("source_status"))

    def test_partial_materialization_stays_private_and_retry_is_safe(self):
        base = self.start()
        apply = apply_args(base, diff=change() + change("pkg/x.py", "x=5", "x=6"))

        def interrupted(_repo, _info, path):
            path.mkdir()
            (path / "partial.py").write_text("incomplete")
            raise OSError("disk full")

        with patch.object(checkout, "materialize", side_effect=interrupted):
            self.fail("source_apply", "unavailable", **apply)
        self.assertEqual(self.start(), base)
        self.assertFalse(self.backend.store.stage.exists())
        self.assertEqual((self.resolve(base) / "pkg/main.py").read_text(), "print(0)\n")
        self.fail("source_apply", "request_conflict", **apply_args(base))
        result = self.call("source_apply", **apply)
        self.assertEqual((self.resolve(result) / "pkg/x.py").read_text(), "x=6\n")

    def test_real_process_exit_after_commit_before_registration(self):
        base = self.start()
        args = apply_args(base)
        # No exception handlers or normal interpreter shutdown run in the writer.
        script = """
import json, os, sys
from agent_framework.source_revisions import create_backend, git
context, args, witness = json.load(sys.stdin)
original = git.commit_tree
def interrupt(*a, **kw):
    commit = original(*a, **kw)
    with open(witness, "w") as output:
        output.write(commit)
    os._exit(77)
git.commit_tree = interrupt
create_backend(context).call("source_apply", args)
"""
        witness = self.root / "commit"
        proc = subprocess.run([sys.executable, "-B", "-c", script], text=True, env=ENV,
                              input=json.dumps([self.context, args, str(witness)]), timeout=30)
        self.assertEqual(proc.returncode, 77)
        self.assertEqual(self.start(), base)
        self.assertEqual((self.resolve(base) / "pkg/main.py").read_text(), "print(0)\n")
        applied = self.call("source_apply", **args)
        self.assertEqual(repos(applied)["vllm"]["commit"], witness.read_text())
        self.assertEqual(self.call("source_apply", **args), applied)

    def test_partial_cross_repo_publication_resumes_and_blocks_when_unavailable(self):
        base = self.multiple()
        first = self.call("source_apply", **apply_args(base))
        second = self.call("source_apply", **apply_args(first, "two", "torch"))
        args = rollback_args(second, base)
        db = self.backend.store
        before = self.resolve(second)
        original = Path.rename

        def interrupt(path, target):
            if path == db.stage / "vllm":
                raise OSError("interrupted during second move")
            return original(path, target)

        with patch.object(Path, "rename", interrupt):
            self.fail("source_rollback", "unavailable", **args)
            pending = json.loads(db.manifest.read_bytes())
            self.assertEqual(len(pending["history"]), 3)
            self.assertIsNotNone(pending["pending"])
            self.assertFalse((db.stage / "torch").exists())
            self.assertTrue((db.stage / "vllm").exists())
            self.fail("source_status", "unavailable")
            with self.assertRaises(SourceError):
                self.backend.resolve_revision(pending["pending"]["revision_id"])
        self.assertEqual((before / "pkg/main.py").read_text(), "print(1)\n")
        restored = self.start()
        self.assertEqual(restored["revision_id"], pending["pending"]["revision_id"])
        self.assertEqual(self.call("source_rollback", **args), restored)
        self.assertEqual(len(json.loads(db.manifest.read_bytes())["history"]), 4)
        for repo in ("torch", "vllm"):
            self.assertEqual(repos(base)[repo]["tree"], repos(restored)[repo]["tree"])
            self.assertNotEqual(repos(base)[repo]["commit"], repos(restored)[repo]["commit"])
            self.assertEqual((self.resolve(restored, repo) / "pkg/main.py").read_text(), "print(0)\n")

    def test_manifest_write_failure_after_publication_is_idempotent(self):
        base = self.start()
        original = store.save

        def interrupt(path, state):
            if len(state["history"]) > 1:
                raise OSError("interrupted final registration")
            original(path, state)

        with patch.object(store, "save", interrupt):
            self.fail("source_apply", "unavailable", **apply_args(base))
        current = self.start()
        self.assertEqual(self.call("source_apply", **apply_args(base)), current)
        self.assertEqual(current["parent_revision_id"], base["revision_id"])
        self.assertEqual((self.resolve(current) / "pkg/main.py").read_text(), "print(1)\n")

    def test_legacy_git_sha1_commands_with_real_nested_repositories(self):
        # Guard the argument subset shared with 2.25.1, using the actual system
        # binary for all fixture and backend operations. Do not swap PATH.
        run = subprocess.run
        calls = []

        def compatible(command, *args, **kwargs):
            if Path(command[0]).name == "git":
                calls.append(command)
                self.assertFalse(any(arg.startswith(("--object-format", "--path-format"))
                                     for arg in command))
                env = kwargs["env"]
                self.assertEqual(env["PATH"], "/usr/bin:/bin")
                self.assertEqual(env["HOME"], "/dev/null")
                self.assertEqual(env["GIT_CONFIG_NOSYSTEM"], "1")
                self.assertEqual(env["GIT_ALLOW_PROTOCOL"], "")
            return run(command, *args, **kwargs)

        with patch.object(subprocess, "run", compatible):
            self.nested_modules()
            base = self.multiple()
            applied = self.call("source_apply", **apply_args(base))
            restored = self.call("source_rollback", **rollback_args(applied, base))
            self.assertEqual((self.resolve(restored) / "vendor/lib/deps/core/leaf.py").read_text(),
                             "locked\n")
        self.assertTrue(any("init" in call and "--bare" in call for call in calls))
        self.assertTrue(any("init" in call and "--bare" not in call for call in calls))

    def test_legacy_git_relative_paths_resolve_from_each_repository(self):
        root = self.root / "separate checkout"
        admin = self.root / "separate gitdir"
        self.context["repos"] = {"vllm": fixture(root, {"pkg/main.py": "print(0)\n"}, gitdir=admin)}
        original = source_git.git

        def relative(cwd, *args, **kwargs):
            if args == ("rev-parse", "--git-common-dir"):
                return b"../separate gitdir\n"
            if args == ("rev-parse", "--git-path", "objects"):
                return b"../separate gitdir/objects\n"
            if "GIT_ALTERNATE_OBJECT_DIRECTORIES" in kwargs:
                self.assertEqual(kwargs["GIT_ALTERNATE_OBJECT_DIRECTORIES"], str(admin / "objects"))
            return original(cwd, *args, **kwargs)

        before = fingerprint(admin)
        with patch.object(source_git, "git", relative):
            base = self.start()
            self.assertEqual((self.resolve(base) / "pkg/main.py").read_text(), "print(0)\n")
        self.assertEqual(before, fingerprint(admin))

    def test_legacy_git_echoed_option_and_foreign_paths_block_import(self):
        self.backend = create_backend(self.context)
        original = source_git.git
        outside = self.root / "other"
        (outside / "objects").mkdir(parents=True)
        # Even a single echoed option must not be accepted as a relative directory.
        (self.origin / "--git-common-dir").mkdir()
        for flag, response in [
            ("--git-common-dir", b"--path-format=absolute\n.git\n"),
            ("--git-common-dir", b"--git-common-dir\n"),
            ("--git-common-dir", b""),
            ("--git-path", b"--path-format=absolute\n.git/objects\n"),
            ("--git-path", b"../other/objects\n"),
            ("--git-path", b".git/objects\n\n"),
            ("--show-toplevel", b"../other\n"),
        ]:
            def echo(cwd, *args, **kwargs):
                if args[:2] == ("rev-parse", flag):
                    return response
                return original(cwd, *args, **kwargs)

            with self.subTest(flag=flag, response=response), patch.object(source_git, "git", echo):
                self.fail("source_status", "unavailable")
                self.assertFalse(self.backend.store.db.exists())

        def foreign(cwd, *args, **kwargs):
            if args == ("rev-parse", "--git-common-dir"):
                return b"../other\n"
            if args == ("rev-parse", "--git-path", "objects"):
                return b"../other/objects\n"
            return original(cwd, *args, **kwargs)

        with patch.object(source_git, "git", foreign):
            self.fail("source_status", "unavailable")
            self.assertFalse(self.backend.store.db.exists())

    def test_legacy_git_linked_fixture_uses_its_own_common_directory(self):
        linked = self.root / "temp-linked-source"
        git(self.origin, "worktree", "add", "-q", "--detach", str(linked), self.spec["commit"])
        self.spec["path"] = str(linked)
        before = fingerprint(self.origin), fingerprint(linked)
        base = self.start()
        applied = self.call("source_apply", **apply_args(base))
        self.assertEqual((self.resolve(applied) / "pkg/main.py").read_text(), "print(1)\n")
        self.assertEqual(before, (fingerprint(self.origin), fingerprint(linked)))

    def test_legacy_git_sha256_rejection_and_silent_sha1_fallback(self):
        self.spec["commit"] = "f" * 64
        self.backend = create_backend(self.context)
        original = source_git.git
        for reject in (True, False):
            attempts = []

            def simulate(cwd, *args, **kwargs):
                if args[0] == "init":
                    attempts.append(args)
                    self.assertIn("--object-format=sha256", args)
                    if reject:
                        raise subprocess.CalledProcessError(129, args)
                    args = tuple(arg for arg in args if arg != "--object-format=sha256")
                return original(cwd, *args, **kwargs)

            with self.subTest(reject=reject), patch.object(source_git, "git", simulate):
                result = self.backend.call("source_status", {})
                self.assertEqual(result["error"]["code"], "unavailable")
                self.assertIn("SHA-256" if reject else "format", result["error"]["message"])
                self.assertEqual(len(attempts), 1)
                self.assertFalse(self.backend.store.db.exists())

    def test_sha256_repository_or_explicit_rejection(self):
        try:
            spec = fixture(self.root / "sha256", {"pkg/main.py": "print(0)\n"}, "sha256")
        except subprocess.CalledProcessError as exc:
            # Git 2.25 rejects init --object-format. Still exercise the
            # production rejection path, and never skip unrelated failures.
            if (exc.cmd[1] != "init" or exc.returncode not in (128, 129)
                    or not any(term in exc.stderr for term in ("object-format", "sha256"))):
                raise
            self.spec["commit"] = "f" * 64
            result = create_backend(self.context).call("source_status", {})
            self.assertEqual(result["error"]["code"], "unavailable")
            self.assertIn("SHA-256", result["error"]["message"])
            return
        self.assertEqual(len(spec["commit"]), 64)
        self.context["repos"] = {"vllm": {**spec, "commit": spec["commit"][:40]}}
        self.backend = create_backend(self.context)
        self.fail("source_status", "unavailable")
        self.assertFalse(self.backend.store.db.exists())
        self.context["repos"] = {"vllm": spec}
        base = self.start()
        new = self.call("source_apply", **apply_args(base))
        self.assertEqual(len(repos(new)["vllm"]["tree"]), 64)
        self.assertEqual((self.resolve(new) / "pkg/main.py").read_text(), "print(1)\n")

    def test_overlapping_build_reader(self):
        base = self.start()
        old = self.resolve(base)
        script = """
from pathlib import Path
source = Path("pkg/main.py")
print(source.read_text().strip(), flush=True)
input()
print(source.read_text().strip())
"""
        with subprocess.Popen([sys.executable, "-IB", "-c", script], cwd=old, env=ENV,
                              text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as reader:
            self.assertEqual(reader.stdout.readline(), "print(0)\n")
            new = self.call("source_apply", **apply_args(base))
            self.assertEqual(reader.communicate("\n", timeout=10)[0], "print(0)\n")
            self.assertEqual(reader.returncode, 0)
        self.assertEqual((self.resolve(new) / "pkg/main.py").read_text(), "print(1)\n")
        self.assertEqual(self.resolve(base), old)

    def test_parseable_manifest_corruption_cannot_rebind_or_load(self):
        first = self.start()
        current = self.call("source_apply", **apply_args(first))
        manifest = self.backend.store.manifest
        original = manifest.read_bytes()
        state = json.loads(original)
        state["history"].pop()
        manifest.write_text(json.dumps(state))
        self.fail("source_status", "unavailable")
        with self.assertRaises(SourceError):
            self.backend.resolve_revision(first["revision_id"])
        manifest.write_bytes(original)
        self.assertEqual(self.start(), current)

    def test_hardlink_and_symlink_checkout_substitutions_blocked(self):
        base = self.start()
        path = self.resolve(base) / "pkg/main.py"
        path.parent.chmod(0o755)
        path.unlink()
        original = self.origin / "pkg/main.py"
        path.hardlink_to(original)
        path.parent.chmod(0o555)
        self.fail("source_apply", "dirty_workspace", **apply_args(base))
        path.parent.chmod(0o755)
        path.unlink()
        path.symlink_to(original)
        path.parent.chmod(0o555)
        self.fail("source_apply", "dirty_workspace", **apply_args(base))
        self.assertEqual(original.read_text(), "print(0)\n")


class RevisionTreeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name).resolve()
        self.source = self.work / "upstream"
        spec = fixture(self.source, {"pkg/main.py": "print(0)\n", "other.py": "print(0)\n"})
        spec["source_roots"] = ["pkg"]
        self.root_context = {**self.context("root"), "repos": {"vllm": spec}}

    def context(self, node):
        return dict(task_id="t", tree_id="tree@1", node_id=node, run_id="run-" + node,
                    attempt_id="attempt-" + node, state_dir=str(self.work / "nodes" / node))

    def call(self, backend, name="source_status", **args):
        result = backend.call(name, args)
        self.assertTrue(result["ok"], result)
        self.assertNotIn(str(self.work), json.dumps(result))
        return result["data"]

    def child(self, parent, receipt, node, *, parent_id="root", **overrides):
        return derive_backend({**self.context(node), **overrides}, parent=parent,
                              parent_node_id=parent_id, parent_revision_id=receipt["revision_id"],
                              parent_snapshot=receipt)

    def run_fixture(self, backend, record):
        result = backend.resolve_revision(record["revision_id"])
        root = Path(repos(result)["vllm"]["path"])
        return subprocess.check_output([sys.executable, "-IB", str(root / "pkg/main.py")],
                                       env=ENV, text=True, timeout=15).strip()

    def test_parallel_forks_rollback_and_restart(self):
        self.root_context["repos"]["torch"] = fixture(
            self.work / "torch", {"pkg/main.py": "print(0)\n"})
        before = fingerprint(self.source)
        root = create_backend(self.root_context)
        baseline = self.call(root)
        self.source.rename(self.work / "offline")
        self.assertEqual(fingerprint(self.work / "offline"), before)
        rendezvous = threading.Barrier(2)
        copy_snapshot = source_git.import_snapshot

        def concurrent_pack(repo, parent, info):
            if info["repo_id"] == "vllm":
                rendezvous.wait(timeout=20)
            copy_snapshot(repo, parent, info)

        def branch(name, value):
            backend = self.child(root, baseline, name)
            initial = self.call(backend)
            self.assertEqual(initial["repos"], baseline["repos"])
            self.assertEqual(initial["parent_revision_id"], baseline["revision_id"])
            applied = self.call(backend, "source_apply",
                                **apply_args(initial, "same-request", diff=change(new=f"print({value})")))
            return backend, initial, applied

        with patch.object(source_git, "import_snapshot", concurrent_pack):
            with ThreadPoolExecutor(max_workers=2) as pool:
                a_job, b_job = pool.submit(branch, "A", 1), pool.submit(branch, "B", 2)
                a, a0, a_result = a_job.result(timeout=45)
                b, b0, b_result = b_job.result(timeout=45)
        self.assertEqual(len({row["revision_id"] for row in (baseline, a0, b0)}), 3)
        self.assertEqual(self.run_fixture(a, a_result), "1")
        self.assertEqual(self.run_fixture(b, b_result), "2")
        self.assertEqual(self.run_fixture(root, baseline), "0")
        with ThreadPoolExecutor(max_workers=2) as pool:
            undo = pool.submit(self.call, b, "source_rollback", **rollback_args(b_result, b0))
            a1 = self.child(a, a_result, "A1", parent_id="A")
            a10 = self.call(a1)
            reverted = undo.result(timeout=30)
        self.assertEqual(a10["repos"], a_result["repos"])
        self.assertEqual(self.run_fixture(a1, a10), "1")
        a1_result = self.call(a1, "source_apply", **apply_args(
            a10, diff=change(old="print(1)", new="print(11)")))
        self.assertEqual(self.run_fixture(a1, a1_result), "11")
        self.assertEqual(self.run_fixture(b, reverted), "0")
        self.assertEqual(self.run_fixture(b, b_result), "2")
        self.assertEqual(self.call(a), a_result)
        self.assertEqual(self.call(root), baseline)
        for backend, record, previous in [(a, a_result, a0), (b, reverted, b_result),
                                          (a1, a1_result, a_result)]:
            private = backend.store.repo("vllm")
            self.assertFalse((private / "objects/info/alternates").exists())
            self.assertEqual(git(private, "rev-parse", repos(record)["vllm"]["commit"] + "^"),
                             repos(previous)["vllm"]["commit"])
        script = """
import json, sys
from agent_framework.source_revisions import create_backend, derive_backend
ctx, nodes = json.load(sys.stdin)
backends = {"root": create_backend(ctx)}
for context, parent, receipt in nodes:
    child = derive_backend(context, parent=backends[parent], parent_node_id=parent,
                           parent_revision_id=receipt["revision_id"], parent_snapshot=receipt)
    backends[context["node_id"]] = child
def inspect(backend):
    current = backend.call("source_status", {})["data"]["revision_id"]
    backend.resolve_revision(current)
    return [backend.baseline_revision_id, current]
print(json.dumps({name: inspect(backend) for name, backend in backends.items()}))
"""
        nodes = [(self.context("A"), "root", baseline), (self.context("B"), "root", baseline),
                 (self.context("A1"), "A", a_result)]
        result = subprocess.check_output([sys.executable, "-B", "-c", script], env=ENV, text=True,
                                         input=json.dumps([self.root_context, nodes]), timeout=40)
        self.assertEqual(json.loads(result), {
            name: [initial["revision_id"], current["revision_id"]]
            for name, initial, current in [("root", baseline, baseline), ("A", a0, a_result),
                                           ("B", b0, reverted), ("A1", a10, a1_result)]})

    def test_locked_historical_parent_with_submodule_and_wrong_evidence(self):
        module = self.source / "vendor/lib"
        fixture(module, {"module.py": "pinned\n"})
        self.root_context["repos"]["vllm"]["commit"] = gitlink(self.source, "vendor/lib")
        root = create_backend(self.root_context)
        first = self.call(root)
        archived = self.call(root, "source_apply", **apply_args(first))
        latest = self.call(root, "source_rollback", **rollback_args(archived, first))
        with self.assertRaises(SourceError) as caught:
            derive_backend(self.context("A"), parent=root, parent_node_id="root",
                           parent_revision_id=latest["revision_id"], parent_snapshot=archived)
        self.assertEqual(caught.exception.code, "stale_revision")
        for field in ("tree", "commit", "repo_id"):
            bad = deepcopy(archived)
            bad["repos"][0][field] = "f" * 40
            with self.assertRaises(SourceError) as caught:
                self.child(root, bad, "A")
            self.assertEqual(caught.exception.code, "invalid_evidence")
        self.assertFalse((self.work / "nodes/A").exists())
        child = self.child(root, archived, "A")
        initial = self.call(child)
        self.assertEqual(initial["repos"], archived["repos"])
        self.assertEqual(self.run_fixture(child, initial), "1")
        parent_repo = root.resolve_revision(archived["revision_id"])["repos"][0]
        child_repo = child.resolve_revision(initial["revision_id"])["repos"][0]
        self.assertEqual(child_repo["submodules"], parent_repo["submodules"])
        self.assertNotEqual(child_repo["path"], parent_repo["path"])
        leaf = Path(child_repo["path"]) / "vendor/lib/module.py"
        self.assertFalse(leaf.samefile(Path(parent_repo["path"]) / "vendor/lib/module.py"))
        leaf.chmod(0o600)
        leaf.write_text("forged\n")
        leaf.chmod(0o444)
        with self.assertRaises(SourceError):
            child.resolve_revision(initial["revision_id"])
        root.resolve_revision(archived["revision_id"])
        self.assertEqual(self.call(root), latest)

    def test_duplicate_node_reopens_without_rebinding_or_overwriting(self):
        root = create_backend(self.root_context)
        first = self.call(root)
        with ThreadPoolExecutor(max_workers=2) as pool:
            one, two = list(pool.map(lambda _: self.child(root, first, "A"), range(2)))
        self.assertEqual(one.baseline_revision_id, two.baseline_revision_id)
        initial = self.call(one)
        applied = self.call(one, "source_apply", **apply_args(initial))
        self.assertEqual(self.call(two), applied)
        newer = self.call(root, "source_apply", **apply_args(first))
        with self.assertRaises(SourceError):
            self.child(root, newer, "A")
        with self.assertRaises(SourceError):
            self.child(root, first, "A", attempt_id="other")
        self.assertEqual(self.call(self.child(root, first, "A")), applied)
        self.assertEqual(one.call("source_rollback", rollback_args(applied, first))["error"]["code"],
                         "unknown_revision")
        self.assertEqual(self.call(one), applied)

    def test_colon_in_host_node_id_does_not_split_git_alternates(self):
        root = create_backend(self.root_context)
        a = self.child(root, self.call(root), "node:A")
        a1 = self.child(a, self.call(a), "node:A1", parent_id="node:A")
        self.assertEqual(self.call(a1)["repos"], self.call(root)["repos"])

    def test_parent_scope_and_path_guards(self):
        root = create_backend(self.root_context)
        first = self.call(root)
        link = self.work / "nodes/link"
        link.symlink_to(self.work / "nodes/root")
        broader = deepcopy(self.root_context["repos"])
        del broader["vllm"]["source_roots"]
        for args in ({"parent_id": "sibling"}, {"task_id": "other"}, {"tree_id": "other"},
                     {"state_dir": str(self.work / "elsewhere/A")}, {"repos": broader},
                     {"state_dir": str(link)}, {"state_dir": str(self.work / "nodes/root")}):
            with self.subTest(fields=list(args)), self.assertRaises(SourceError):
                self.child(root, first, "A", **args)
        with self.assertRaises(SourceError):
            self.child(root, first, "../invalid")
        with self.assertRaises(SourceError):
            self.child(root, first, "root")
        child = self.child(root, first, "A")
        denied = child.call("source_apply", apply_args(self.call(child), diff=change("other.py")))
        self.assertEqual(denied["error"]["code"], "path_denied")
        self.assertFalse(child.call("derive_backend", {})["ok"])
        self.assertFalse(child.call("source_status", {"node_id": "root"})["ok"])
        with self.assertRaises(SourceError):
            self.child(root, self.call(child), "B")
        self.assertEqual(self.call(root), first)
