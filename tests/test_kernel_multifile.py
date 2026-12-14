"""Atomic multi-file staging and opt-in agent protocol on synthetic, CPU-only clones."""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import materialize, observe, planner

A, B, C = ("vllm/" + name + "/example.py" for name in ("first", "second", "third"))
BASE = "def example(x):\n    return x\n"


def change(name, replacement="return x + 1"):
    return {"file": name, "edits": [{"old": "return x", "new": replacement}]}


def reply(action, **kwargs):
    return {"diagnosis": "fixture", "rationale": "test", "action": action, **kwargs}


class Site(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = self.root / "source"
        self.index = {}
        for name in (A, B, C):
            path = self.source / name
            path.parent.mkdir(parents=True)
            path.write_text(BASE)
            self.index[name] = observe.sha(path)
        self.enterContext(redirect_stdout(StringIO()))


class Bundle(Site):
    def git(self, *args, root=None):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@localhost",
                "-c",
                "commit.gpgSign=false",
                "-c",
                "core.hooksPath=/dev/null",
                *args,
            ],
            cwd=root or self.repo,
            text=True,
        ).strip()

    def setUp(self):
        super().setUp()
        self.repo = self.root / "clone"
        self.out = self.root / "output"
        self.git("init", "-q", root=self.source)
        self.git("add", "vllm", root=self.source)
        self.git("commit", "-qm", "base", root=self.source)
        self.clone()
        self.base = self.git("rev-parse", "HEAD")
        self.branch = self.git("branch", "--show-current")

    def clone(self):
        self.git(
            "clone",
            "-q",
            "--local",
            "--no-hardlinks",
            str(self.source),
            str(self.repo),
            root=self.root,
        )

    def build(self, changes, *, index=None):
        return materialize.materialize_many(
            self.repo, changes, self.out, index=self.index if index is None else index
        )

    def unchanged(self):
        self.assertEqual(self.git("rev-parse", "HEAD"), self.base)
        self.assertEqual(self.git("branch", "--show-current"), self.branch)
        self.assertFalse(self.git("branch", "--list", "codex/materialize-*"))
        self.assertFalse(self.git("status", "--porcelain"))
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".candidate-*")))

    def test_three_inputs_one_commit_and_each_proof_bound_to_its_path(self):
        request = [change(C), change(A), change(B, "return x + 2")]
        meta = self.build(request)
        self.assertEqual(meta, json.loads((self.out / "build.json").read_bytes()))
        self.assertNotIn("file", meta)
        self.assertFalse((self.out / "edited.py").exists())
        self.assertEqual(meta["base"], self.base)
        self.assertEqual(meta["commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(self.git("rev-parse", "HEAD^"), self.base)
        self.assertEqual(self.git("diff", "--name-only", self.base).splitlines(), [A, B, C])
        self.assertFalse(self.git("status", "--porcelain"))
        self.assertEqual([row["file"] for row in meta["files"]], [A, B, C])
        self.assertEqual(observe.sha(self.out / "candidate.patch"), meta["patch_sha256"])
        for row in meta["files"]:
            name = row["file"]
            self.assertEqual(self.index[name], row["base_sha256"])
            self.assertEqual(observe.sha(self.repo / name), row["source_sha256"])
            self.assertEqual(observe.sha(self.out / "edited" / name), row["source_sha256"])
            self.assertEqual(
                observe.sha(self.out / "compiled" / (name + "c")), row["compiled_sha256"]
            )
            self.assertEqual((self.source / name).read_text(), BASE)
        for key in ("base_sha256", "source_sha256", "compiled_sha256"):
            mapping = {r["file"]: r[key] for r in meta["files"]}
            canonical = json.dumps(mapping, sort_keys=True, separators=(",", ":")).encode()
            self.assertEqual(meta[key], hashlib.sha256(canonical).hexdigest())
            self.assertEqual(meta[key], materialize.bundle_sha256(meta["files"][::-1], key))
        self.assertEqual(self.git("rev-parse", "HEAD", root=self.source), self.base)
        self.assertFalse(self.git("status", "--porcelain", root=self.source))

    def test_identical_blobs_at_different_paths_are_distinct_bundles(self):
        first = self.build([change(B), change(A)])
        self.repo = self.root / "another"
        self.out = self.root / "other"
        self.clone()
        second = self.build([change(A), change(C)])
        self.assertNotEqual(first["source_sha256"], second["source_sha256"])
        row = first["files"][0]
        for bad in ([row], [row, row], [row, {**row, "file": C, "source_sha256": "short"}]):
            with self.assertRaises(ValueError):
                materialize.bundle_sha256(bad, "source_sha256")

    def test_reject_extra_keys_duplicates_protected_or_unattested_sources(self):
        for changes in (
            [],
            [change(A)],
            [change(A)] * 4,
            [change(A), change(A)],
            [change(A), change(B), change(C), change("vllm/d.py")],
            [change(A), change("vllm/../outside.py")],
            [change(A), change("vllm/judge.py")],
            [change(A), {**change(B), "extra": 1}],
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.build(changes)
        for index in ({A: self.index[A]}, {**self.index, B: "0" * 64}, {}):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.build([change(A), change(B)], index=index)
        self.unchanged()

    def test_every_part_checked_before_publish(self):
        for replacement in (
            "import os",
            "return open('x')",
            "return x.",
            "return x\nreturn 1",
            "from torch.utils.cpp_extension import load_inline\n    return load_inline('x','','#include <fstream>')",
        ):
            with (
                self.subTest(replacement=replacement),
                self.assertRaises((ValueError, SyntaxError)),
            ):
                self.build([change(A), change(B), change(C, replacement)])
        with self.assertRaisesRegex(ValueError, "anchor"):
            self.build([change(A), {"file": B, "edits": [{"old": "missing", "new": "new"}]}])
        self.unchanged()

    def test_hardlink_second_source_and_overlapping_destination_rejected(self):
        link = self.root / "other.py"
        os.link(self.repo / B, link)
        with self.assertRaisesRegex(ValueError, "unsupported source"):
            self.build([change(A), change(B)])
        self.unchanged()
        link.unlink()
        self.out = self.repo / "results"
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.build([change(A), change(B)])
        self.unchanged()

    def test_failed_publish_restores_original_branch_and_detached_head(self):
        for detached in (False, True):
            if detached:
                self.git("switch", "--detach", "-q", self.base)
                self.branch = ""
            with (
                self.subTest(detached=detached),
                patch.object(Path, "replace", side_effect=OSError("failed publish")),
                self.assertRaisesRegex(OSError, "failed publish"),
            ):
                self.build([change(A), change(B)])
            self.unchanged()


class Agent(Site):
    def setUp(self):
        super().setUp()
        self.read = reply("read", files=[A, B, C])
        self.joint = reply("edit", changes=[change(A), change(B)])
        self.prompts = []

    def plan(self, *replies, **kwargs):
        def ask(prompt, req):
            response = json.dumps(replies[len(self.prompts)])
            self.prompts.append(prompt)
            observe.save(req / "proposal.json", {"text": response})
            return response

        return planner.propose(
            self.root,
            self.source,
            self.index,
            {},
            {"kernels": []},
            [],
            1,
            ask,
            staged=True,
            adaptive=True,
            **kwargs,
        )

    def test_default_single_file_preserved_and_replay_requires_explicit_opt_in(self):
        raw = json.dumps(self.joint)
        with self.assertRaises(ValueError):
            planner.decode(raw)
        self.assertEqual(planner.decode(raw, max_files=2), self.joint)
        single = reply("edit", **change(A))
        decision, req = self.plan(self.read, self.joint, single)
        self.assertEqual(decision, single)
        self.assertEqual(req.name, "round1-call3")
        self.assertNotIn('"changes"', self.prompts[1])
        self.assertIn("One tracked Python file.", self.prompts[1])

    def test_refuse_mixed_protocol_duplicate_and_over_cap(self):
        for decision in (
            dict(self.joint, **change(A)),
            dict(self.joint, changes=[change(A)]),
            dict(self.joint, changes=[change(A), change(B), change(C)]),
            dict(self.joint, changes=[change(A), change(A)]),
            dict(self.joint, action="read"),
        ):
            with self.assertRaises(ValueError):
                planner.decode(json.dumps(decision), max_files=2)
        duplicate = json.dumps(self.joint).replace('"changes":', '"changes": [], "changes":')
        with self.assertRaises(ValueError):
            planner.decode(duplicate, max_files=2)
        for limit in (True, 0, 4, 2.0):
            with self.assertRaises(ValueError):
                self.plan(self.read, self.joint, max_files=limit)
        self.assertEqual(self.prompts, [])

    def test_only_latest_read_can_authorize_joint_edit(self):
        first = reply("read", files=[A])
        decision, req = self.plan(first, self.joint, self.read, self.joint, max_files=2)
        self.assertEqual(decision, self.joint)
        self.assertEqual(req.name, "round1-call4")
        self.assertIn("read a catalog file before editing", self.prompts[2])
        self.assertIn('"changes"', self.prompts[3])
        self.assertNotIn("One tracked Python file.", self.prompts[3])

    def test_repair_diagnostic_from_second_file_is_redacted(self):
        bad = reply("edit", changes=[change(A), change(B, "import os # PRIVATE_CANARY")])
        decision, req = self.plan(self.read, bad, self.joint, max_files=3)
        self.assertEqual(decision, self.joint)
        self.assertEqual(req.name, "round1-call3")
        state = json.loads(self.prompts[-1].splitlines()[-1])
        self.assertEqual(state["error"], "unsupported import")
        self.assertEqual(state["source"][A], BASE)
        self.assertNotIn(
            "PRIVATE_CANARY", "".join(self.prompts) + (self.root / "journal.jsonl").read_text()
        )
