"""Read-only resources are scoped to the declared task and current stage."""

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.pilots.adapters.base import DriverAdapter, Workload
from agent_framework.pilots.adapters.whisper_asr import WhisperAdapter, WhisperWorkloadSpec


class WorkerInputs(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.source = self.root / "source"
        self.manifest = self.root / "index" / "manifest.jsonl"
        self.model = self.root / "weights" / "checkpoint"
        self.local = self.manifest.parent / "nested" / "local.wav"
        self.external = self.root / "corpus" / "other.wav"
        self.source.mkdir()
        for path in (self.local, self.external, self.model):
            path.parent.mkdir(parents=True)
            path.touch()
        self.adapter = WhisperAdapter()
        self.spec = WhisperWorkloadSpec(self.source, self.manifest, self.model, devices=())

    def write_manifest(self, *paths):
        self.manifest.write_text("".join(
            json.dumps(dict(id=str(i), path=str(p), text="hello")) + "\n"
            for i, p in enumerate(paths)
        ))

    def test_per_stage_mounts_are_files_and_never_their_parents(self):
        self.write_manifest("nested/local.wav", self.external)
        spec = replace(self.spec, resource_roots=[str(self.external.parent)])
        self.assertEqual(spec.resource_roots, (self.external.parent,))
        commands = []

        def observe(cmd, *, cwd, **kwargs):
            commands.append(cmd)
            (cwd / "metrics.json").write_text("{}")

        with patch("subprocess.run", observe):
            for stage in (spec, spec.confirmation()):
                self.adapter.run_arm(stage, self.root / str(stage.stage), None, bwrap=True)
        for n, cmd in enumerate(commands, start=1):
            bindings = {Path(cmd[i+2]): Path(cmd[i+1]) for i, arg in enumerate(cmd) if arg == "--ro-bind"}
            mounted = {path for path in bindings if path.is_relative_to(self.root)}
            expected = {self.source, self.manifest, self.model, self.local}
            if n == 2:
                expected.add(self.external)
            self.assertEqual(mounted, expected)
            self.assertEqual({bindings[p] for p in mounted}, expected)
        # Other workloads never inherit a mount just by declaring permission.
        regular = Workload(self.source, self.manifest, self.model, resource_roots=[self.external.parent])
        self.assertEqual(DriverAdapter().readonly_inputs(regular), (self.manifest, self.model))

    def test_rejects_escapes_before_launch_even_if_the_manifest_changes(self):
        self.write_manifest("nested/local.wav")
        self.adapter.readonly_inputs(self.spec)
        link = self.local.with_name("link")
        link.symlink_to(self.external)
        for bad in ("../corpus/other.wav", self.external, link, self.local.parent, "missing"):
            with self.subTest(path=bad), patch("subprocess.run") as launch:
                self.write_manifest(bad)
                with self.assertRaises(ValueError):
                    self.adapter.run_arm(self.spec, self.root / "arm", None, bwrap=True)
                launch.assert_not_called()
        # A declared root doesn't authorize its parent or a link pointing outside it.
        spec = replace(self.spec, resource_roots=[self.external.parent])
        self.assertEqual(spec.resource_file(str(link)), link)
        external_link = self.external.with_name("link")
        external_link.symlink_to(self.model)
        with self.assertRaises(ValueError):
            spec.resource_file(str(external_link))

    def test_resource_boundaries_require_narrow_directories(self):
        for invalid in (str(self.external.parent), ["."], [self.external], ["/"], [self.root / "missing"]):
            with self.subTest(roots=invalid), self.assertRaises(ValueError):
                replace(self.spec, resource_roots=invalid)
        with patch.dict(os.environ, HOME=str(self.manifest.parent)):
            with self.assertRaises(ValueError):
                self.spec.resource_file("nested/local.wav")
            spec = replace(self.spec, resource_roots=[self.local.parent])
            self.assertEqual(spec.resource_file("nested/local.wav"), self.local)

    def test_manifest_cannot_count_one_file_twice(self):
        alias = self.local.with_name("duplicate.wav")
        alias.hardlink_to(self.local)
        self.write_manifest(self.local, alias)
        with self.assertRaisesRegex(ValueError, "unique clips"):
            self.adapter.readonly_inputs(self.spec.confirmation())
