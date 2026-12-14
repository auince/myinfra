"""Real local Git clones with one or three overlays. No model or launcher is executed."""

import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from agent_framework.pilots.kernel_loop import bundle_site, materialize, runner
from agent_framework.pilots.kernel_loop.observe import save, sha

FILES = ("vllm/v1/demo.py", "vllm/v1/other.py", "vllm/compilation/util.py")
UNTOUCHED = "vllm/v1/ignore.py"


def git(*args):
    return subprocess.check_output(
        (
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@localhost",
            "-c",
            "core.hooksPath=/dev/null",
            *args[1:],
        ),
        text=True,
        env={"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"},
    ).strip()


class SparseCheckout(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(redirect_stdout(StringIO()))
        self.site = self.root / "site"
        self.site.mkdir()
        self.source = self.root / "source"
        self.index = {}
        for name in (*FILES, UNTOUCHED, "README"):
            target = self.source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("def demo(x):\n    return x\n")
            self.index[name] = sha(target)
        self.git = lambda *args: git("git", "-C", str(self.source), *args)
        self.git("init", "-q")
        self.git("add", ".")
        self.git("commit", "-qm", "fixture")
        self.base = self.git("rev-parse", "HEAD")

    def test_sparse_build_same_git_tree_patch_and_hashes_as_full_clone(self):
        for count in (1, 3):
            work = self.root / f"C10000{count}"
            request = work / "round1-call1"
            request.mkdir(parents=True)
            names = FILES[:count]
            changes = [
                {"file": name, "edits": [{"old": "return x", "new": "return x + 1"}]}
                for name in names
            ]
            edits = changes[0] if count == 1 else {"changes": changes}
            proposal = {"action": "edit", "diagnosis": "fixture", "rationale": "fixture", **edits}
            raw = request / "proposal.json"
            save(raw, {"text": json.dumps(proposal), "response": "fixture", "model": "fixture"})
            save(
                work / "decision1.json",
                {"request": request.name, "response_sha256": sha(raw), "decision": proposal},
            )
            key, repo, meta = runner.prepare(
                self.site,
                self.source,
                work,
                1,
                None,
                [],
                index=self.index,
                max_files=count,
            )
            record = json.loads((work / "journal.jsonl").read_bytes())
            self.assertEqual(record["checkout_files"], count)
            self.assertGreaterEqual(record["prepare_ns"], record["checkout_ns"])
            self.assertGreater(record["checkout_ns"], 0)
            self.assertEqual(
                {p.relative_to(repo).as_posix() for p in (repo / "vllm").rglob("*.py")}, set(names)
            )
            self.assertFalse((repo / "README").exists())
            self.assertFalse((repo / ".git/objects/info/alternates").exists())
            obj = Path(".git/objects") / self.base[:2] / self.base[2:]
            self.assertFalse((repo / obj).samefile(self.source / obj))
            self.assertEqual(
                git("git", "-C", str(repo), "show", "HEAD:" + UNTOUCHED),
                (self.source / UNTOUCHED).read_text().strip(),
            )

            full, output = self.root / f"full{count}", self.root / f"build{count}"
            self.git("clone", "-q", "--local", "--no-hardlinks", ".", str(full))
            ordinary = (
                materialize.materialize(full, changes[0], output)
                if count == 1
                else materialize.materialize_many(full, changes, output, index=self.index)
            )
            for field in (
                "base",
                "patch_sha256",
                "source_sha256",
                "base_sha256",
                "compiled_sha256",
            ):
                self.assertEqual(meta[field], ordinary[field])
            self.assertEqual(
                git("git", "-C", str(repo), "rev-parse", "HEAD^{tree}"),
                git("git", "-C", str(full), "rev-parse", "HEAD^{tree}"),
            )
            self.assertEqual(git("git", "-C", str(repo), "status", "--porcelain"), "")
            self.assertEqual(meta["commit"], git("git", "-C", str(repo), "rev-parse", "HEAD"))
            self.assertEqual(
                (self.site / ("build-" + key) / "candidate.patch").read_bytes(),
                (output / "candidate.patch").read_bytes(),
            )
            desc = self.root / f"desc{count}.json"
            save(desc, {"packages": {"vllm": {"files": self.index}}})
            files, overlays = bundle_site._overlay(
                self.site,
                repo,
                self.source,
                self.source,
                desc,
                self.base,
                meta["commit"],
                git,
            )
            self.assertEqual(files, sorted(names))
            self.assertEqual(overlays[::3], ["--ro-bind"] * count)
            self.assertEqual(self.git("status", "--porcelain"), "")

    def test_patterns_cannot_expand_scope_or_touch_existing_destination(self):
        dest = self.root / "worker"
        for path in ("vllm/v1/*.py", "vllm/v1/file.py\n/*", "../vllm/demo.py", "vllm/test/demo.py"):
            with self.assertRaises(ValueError):
                runner._checkout(self.source, dest, {"file": path})
            self.assertFalse(dest.exists())
        dest.mkdir()
        with self.assertRaises(ValueError):
            runner._checkout(self.source, dest, {"file": FILES[0]})
        self.assertEqual(list(dest.iterdir()), [])
