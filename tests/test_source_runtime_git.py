"""Portable local Git checks. Simulated responses never replace the positive tests."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.source_runtime import Project, create_backend, snapshot
from test_source_runtime import build_verify, commit, context, fixture, git, process


class RuntimeGitTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.repo = self.tmp / "repo"

    def test_real_default_init_is_sha1_and_isolated(self):
        run = subprocess.run
        commands = []

        def audit(argv, **kw):
            commands.append(argv)
            self.assertFalse(any(arg.startswith(("--object-format", "--path-format",
                                                 "--show-object-format")) for arg in argv))
            env = kw["env"]
            self.assertNotIn("GIT_DIR", env)
            self.assertNotIn("GIT_CONFIG_COUNT", env)
            self.assertNotIn("SSH_AUTH_SOCK", env)
            self.assertEqual(env["HOME"], os.devnull)
            self.assertEqual(env["XDG_CONFIG_HOME"], os.devnull)
            self.assertEqual(env["GIT_CONFIG_NOSYSTEM"], "1")
            self.assertEqual(env["GIT_ALLOW_PROTOCOL"], "" if "--no-replace-objects" in argv else "file")
            return run(argv, **kw)

        poison = {"GIT_DIR": str(self.tmp / "foreign"), "GIT_CONFIG_COUNT": "invalid",
                  "SSH_AUTH_SOCK": "fixture", "HOME": str(self.tmp / "unused")}
        with patch.dict(os.environ, poison), patch("subprocess.run", side_effect=audit):
            fixture(self.repo)
            info = commit(self.repo, self.tmp / "copy")
            self.assertEqual(len(info["commit"]), 40)
            self.assertEqual(snapshot._commit_tree(self.repo, info["commit"]), info["tree"])
        self.assertTrue(any("init" in cmd for cmd in commands))
        self.assertTrue(any("cat-file" in cmd for cmd in commands))

    def test_simulated_successful_unknown_option_echo_or_foreign_path(self):
        owner = os.fsencode(self.repo) + b"\n"
        for raw in (b"--path-format=absolute\n" + owner, b"--show-toplevel\n",
                    os.fsencode(self.tmp) + b"\n", owner + b"unexpected\n"):
            with self.subTest(raw=raw), patch.object(snapshot, "_git", return_value=raw) as invoked:
                with self.assertRaisesRegex(ValueError, "checkout root"):
                    snapshot._commit_tree(self.repo, "a" * 40)
                invoked.assert_called_once_with(self.repo, "rev-parse", "--show-toplevel")
        with patch("subprocess.check_output", return_value=b"--unknown\n" + b"a" * 40 + b"\n"):
            with self.assertRaisesRegex(AssertionError, "full Git object ID"):
                git(self.repo, "rev-parse", "HEAD")

    def test_simulated_unsupported_sha256_never_retries_sha1(self):
        # Rejected init on older Git, silent SHA-1 fallback, and a misleading success.
        sha1 = hashlib.sha1(b"blob 0\0").hexdigest().encode() + b"\n"
        for responses in ([subprocess.CalledProcessError(129, "git")], [b"", sha1],
                          [b"", b"--show-object-format\nsha256\n"]):
            with self.subTest(responses=responses), patch.object(
                    snapshot, "_git", side_effect=responses) as invoked:
                with self.assertRaisesRegex(ValueError, "SHA-256 unavailable|format mismatch"):
                    snapshot._check_export_sha256(self.tmp)
                self.assertEqual(invoked.call_count, len(responses))
                self.assertIn("--object-format=sha256", invoked.call_args_list[0].args)
                self.assertEqual(list(self.tmp.iterdir()), [])

    def test_real_sha1_checkout_refuses_sha256_identity(self):
        fixture(self.repo)
        with self.assertRaisesRegex(ValueError, "format mismatch"):
            snapshot._commit_tree(self.repo, "a" * 64)

    def test_real_sha256_gitlink_checkout_and_export(self):
        try:
            fixture(self.repo, sha256=True)
        except subprocess.CalledProcessError as exc:
            if exc.returncode != 129:
                raise
            self.skipTest("Git rejects SHA-256 initialization")
        expected = hashlib.sha256(b"blob 0\0").hexdigest()
        self.assertEqual(git(self.repo, "hash-object", "--stdin"), expected)
        leaf = self.repo / "vendor"
        fixture(leaf, "leaf", sha256=True)
        child = commit(leaf, self.tmp / "child")
        git(self.repo, "update-index", "--add", "--cacheinfo", "160000", child["commit"], "vendor")
        item = commit(self.repo, self.tmp / "checkout")
        item["submodules"] = [{"path": "vendor", "commit": child["commit"], "tree": child["tree"]}]
        for info in (child, item):
            for field in ("commit", "tree"):
                self.assertEqual(len(info[field]), 64)

        exported = self.tmp / "export"
        shutil.copytree(self.repo, exported, ignore=shutil.ignore_patterns(".git"))
        docs = {"checkout": [item], "export": [{**item, "path": str(exported)}]}
        ctx = context(self.tmp, docs, {"tiny": Project("tiny", "1.0")})
        policy = replace(ctx["runtime"]["policy"], exported_trees={item["commit"]: item["tree"]})
        ctx["runtime"]["policy"] = policy
        first = snapshot.snapshot(ctx["resolve_revision"], "checkout", policy, self.tmp / "runtime")
        backend = create_backend(ctx)
        data = build_verify(backend, "export")
        self.assertEqual(first, backend.inspect("export", data["build_id"])["repos"])
        with process(backend, data) as job:
            self.assertEqual(job.run(), 1)
        item["submodules"][0]["commit"] = child["commit"][:40]
        with self.assertRaisesRegex(ValueError, "invalid submodule object"):
            snapshot.snapshot(ctx["resolve_revision"], "checkout", policy, self.tmp / "runtime")
