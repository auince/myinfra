"""Verify real Git rollback identity and the separation of cold/warm site state."""

import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import fastsite


class Restore(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.root / "vllm"
        self.pkg = self.root / "env"
        self.name = "vllm/v1/worker/entry.py"
        for folder in (self.src, self.pkg):
            p = folder / self.name
            p.parent.mkdir(parents=True)
            p.write_text("x = 'original'\n")
        for args in (["init", "-q"], ["add", self.name], ["commit", "-q", "-m", "original"]):
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=test",
                    "-c",
                    "user.email=test@example.org",
                    "-c",
                    "commit.gpgSign=false",
                    "-c",
                    "core.hooksPath=/dev/null",
                    *args,
                ],
                cwd=self.src,
                check=True,
            )
        self.base = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=self.src, text=True
        ).strip()
        self.build = self.root / "build-c600012r1" / "build.json"
        self.build.parent.mkdir()
        self.info = dict(
            base=self.base,
            file=self.name,
            base_sha256=fastsite.sha(self.src / self.name),
            source_sha256=hashlib.sha256(b"different").hexdigest(),
        )
        self.build.write_text(json.dumps(self.info))
        self.task = "URC600012R1"

    def check(self, stock=True):
        fastsite._restore_guard(self.root, self.task, self.src, self.pkg, self.base, stock)

    def test_git_blob_is_read_only_and_receipt_cannot_be_reused(self):
        self.check()
        rec = json.loads((self.root / (self.task + ".restore.json")).read_text())
        self.assertEqual(rec["sha256"], self.info["base_sha256"])
        self.assertEqual(rec["base"], self.base)
        self.assertIs(rec["overlay"], False)
        with self.assertRaises(FileExistsError):
            self.check()
        self.assertEqual(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=self.src), b""
        )

    def test_reject_overlay_and_bad_paths_and_wrong_base(self):
        with self.assertRaises(ValueError):
            self.check(False)
        for bad in [
            dict(file="vllm/../wrong.py"),
            dict(base="a" * 40),
            dict(source_sha256=self.info["base_sha256"]),
        ]:
            self.build.write_text(json.dumps({**self.info, **bad}))
            with self.assertRaises(ValueError):
                self.check()
        self.assertFalse((self.root / (self.task + ".restore.json")).exists())

    def test_changed_installed_source_even_if_metadata_matches(self):
        for path in [self.pkg / self.name, self.src / self.name]:
            saved = path.read_bytes()
            path.write_text("x = 'modified'\n")
            with self.assertRaises(ValueError):
                self.check()
            path.write_bytes(saved)
        for folder in (self.pkg, self.src):
            (folder / self.name).write_text("changed")
        self.info["base_sha256"] = fastsite.sha(self.pkg / self.name)
        self.build.write_text(json.dumps(self.info))
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self.check()

    def test_rendered_guard_is_self_contained_and_pins_verified(self):
        text = "print('framework',sha,flush=True)"
        pins = {self.name: fastsite.sha(self.src / self.name)}
        rendered = fastsite.guarded_launcher(text, pins)
        env = dict(
            root=self.src,
            vsrc=self.src,
            pkg=self.pkg,
            task="UBF2",
            sha=self.base,
            overlays=[],
            sys=__import__("sys"),
        )
        exec(rendered, env)
        (self.src / self.name).write_text("changed")
        with self.assertRaisesRegex(ValueError, "launcher input changed"):
            exec(rendered, env)


class Install(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.site = self.root / "cold"
        self.dest = self.root / "warm"
        for name in ("src", "scratch", "bin", "F1"):
            (self.site / name).mkdir(parents=True)
        for name in fastsite._CONTROLS + fastsite._SUPPORT:
            (self.site / "bin" / name).write_bytes(b"ok")
        for name in (
            "checked.json",
            "judge.py",
            "extract.py",
            "src/fixture.py",
            "scratch/old",
            "bin/permit",
            "bin/secret",
            "PAUSED.json",
        ):
            (self.site / name).write_bytes(b"ok")
        (self.site / "bin/run.py").write_text("print('framework',sha,flush=True)")
        self.pins = {
            str(f.relative_to(self.site)): fastsite.sha(f)
            for f in self.site.rglob("*")
            if f.is_file()
        }
        (self.site / "F1/observation.json").write_text(
            json.dumps(dict(baseline="UBF1", inputs=self.pins))
        )
        self.digest = self.pins["judge.py"]

    def install(self):
        with (
            patch.object(fastsite, "EXTRACT_SHA256", self.digest),
            patch.object(fastsite, "JUDGE_SHA256", self.digest),
            patch(
                "agent_framework.pilots.kernel_loop.coldstart.render",
                side_effect=lambda text, *args: text,
            ),
        ):
            fastsite.install(self.site, self.dest, self.root / "cache", "b" * 64)

    def test_copy_immutable_support_only(self):
        self.install()
        self.assertEqual([p.name for p in (self.dest / "scratch").iterdir()], [])
        self.assertIn("_restore_guard", (self.dest / "bin/run.py").read_text())
        for name in ("bin/secret", "bin/permit", "PAUSED.json", "F1"):
            self.assertFalse((self.dest / name).exists())
        self.assertEqual(self.pins["bin/run.py"], fastsite.sha(self.site / "bin/run.py"))
        with self.assertRaises(ValueError):
            self.install()

    def test_drift_or_link_aborts_without_publishing(self):
        path = self.site / "bin/trial.py"
        path.write_text("changed")
        with self.assertRaises(ValueError):
            self.install()
        path.write_text("ok")
        (self.site / "src/linked").symlink_to(path)
        with self.assertRaises(ValueError):
            self.install()
        self.assertFalse(self.dest.exists())
