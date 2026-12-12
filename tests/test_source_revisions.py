"""Exercise real local Git stores, without any real framework or site."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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

from agent_framework.source_revisions import SourceError, create_backend
from agent_framework.source_revisions import checkout, git as plumbing, store


ENV = {"PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
       "GIT_AUTHOR_NAME": "Fixture", "GIT_COMMITTER_NAME": "Fixture",
       "GIT_AUTHOR_EMAIL": "a@localhost", "GIT_COMMITTER_EMAIL": "a@localhost"}


def git(root, *args):
    return subprocess.check_output(["git", *args], env=ENV, cwd=root,
                                   stderr=subprocess.PIPE, text=True).strip()


def fixture(root, files, fmt="sha1"):
    root.mkdir(parents=True)
    git(root, "init", "-q", "--template=", "--object-format=" + fmt)
    for path, content in files.items():
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content if isinstance(content, bytes) else content.encode())
    return pin(root)


def pin(root):
    git(root, "add", "--all")
    git(root, "commit", "-qm", "fixture")
    return {"path": str(root), "commit": git(root, "rev-parse", "HEAD")}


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
        git(self.origin, "update-index", "--add", "--cacheinfo", f"160000,{pin0['commit']},vendor/lib")
        git(self.origin, "commit", "-qm", "pinned gitlink")
        self.spec["commit"] = git(self.origin, "rev-parse", "HEAD")
        (module / "module.py").write_text("later\n")
        pin(module)
        before = fingerprint(self.origin)
        base = self.start()
        self.assertEqual(base["repos"][0]["submodules"], [
            {"path": "vendor/lib", "commit": pin0["commit"],
             "tree": git(module, "rev-parse", pin0["commit"] + "^{tree}")}])
        self.assertEqual(before, fingerprint(self.origin))
        self.origin.rename(self.root / "offline")
        self.assertEqual(self.start(), base)
        first = self.call("source_apply", **apply_args(base))
        self.assertEqual((self.resolve(first) / "vendor/lib/module.py").read_text(), "original\n")
        self.fail("source_read", repo_id="vllm", revision_id=base["revision_id"],
                  path="vendor/lib/module.py")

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
