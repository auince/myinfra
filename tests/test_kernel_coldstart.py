"""Exercise isolated, checked-hash imports using synthetic files only."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import coldstart as cold


class ColdStart(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        self.site = self.tmp / "site"
        self.cache = self.tmp / "cache"
        self.ve = self.tmp / "venv"
        (self.ve / "bin").mkdir(parents=True)
        (self.ve / "bin/python").symlink_to(sys.executable)
        self.pkg = self.ve / "lib/site-packages"
        self.desc = self.tmp / "description.json"
        self.trial = self.site / "scratch/UBF1"
        self.metadata = self.trial / "vllm/modelinfos" / cold._INFO
        self.deploy = "a" * 40
        self.worker = "vllm/v1/worker/example.py"
        self.other = "vllm/static_demo.py"
        modules = (cold._REGISTRY, cold._QWEN, self.worker, self.other, "vllm/compilation/main.py")
        for key in modules:
            path = self.pkg / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("value = 1\n")
        hashes = {k: cold._sha(self.pkg / k) for k in modules}
        self.desc.write_text(
            json.dumps(dict(packages=dict(vllm=dict(commit=self.deploy, files=hashes))))
        )
        self.metadata.parent.mkdir(parents=True)
        md5 = hashlib.md5(b"qwen3.py\0value = 1\n\0", usedforsecurity=False).hexdigest()
        self.metadata.write_text(
            json.dumps(dict(hash=md5, modelinfo=dict(architecture="Qwen3ForCausalLM")))
        )
        (self.trial / "run-context.json").write_text(
            json.dumps(dict(attempt_id="UBF1", framework_commit=self.deploy))
        )
        (self.trial / "clean").write_text('{"code":0}')
        (self.site / "checked.json").write_text(self.desc.read_text())
        (self.site / "bin").mkdir()
        self.launch = f"""import json,os,sys
from pathlib import Path
ve={str(self.ve)!r}
pkg=Path({str(self.pkg)!r})
desc=Path({str(self.desc)!r})
if True:
    args+=overlays
"""
        (self.site / "bin/run.py").write_text(self.launch)
        self.std = self.tmp / "python"
        self.std.mkdir()
        self.work = self.tmp / "work"
        self.work.mkdir()

    def build(self, workers=1, **kwargs):
        with patch.object(cold.sys, "base_prefix", str(self.std)):
            return cold.make_cache(self.site, self.cache, workers=workers, **kwargs)

    def attach(self, pin, changed=None):
        script = cold.render(self.launch, self.cache, pin)
        scope = dict(
            root=self.site,
            work=self.work,
            args=[],
            env={},
            overlays=["overlay"] if changed else [],
            diff=changed,
        )
        with redirect_stdout(StringIO()):
            exec(script, scope)
        return scope

    def test_frozen_bytecode_excludes_editable_sources_and_masks_stale_python(self):
        pin = self.build()
        script = self.attach(pin, self.worker)
        self.assertEqual(
            script["args"], ["overlay", "--ro-bind", str(self.cache / "pyc"), "/myinfra-ro-pyc"]
        )
        self.assertEqual(script["env"]["PYTHONPYCACHEPREFIX"], "/myinfra-ro-pyc")
        paths = list((self.cache / "pyc").rglob("*.pyc"))
        self.assertEqual(len(paths), 1)
        self.assertIn("static_demo.", paths[0].name)
        self.assertEqual(paths[0].read_bytes()[4:8], b"\x03\0\0\0")
        source = self.pkg / self.other

        def invoke():
            return subprocess.check_output(
                [
                    sys.executable,
                    "-IBS",
                    "-X",
                    f"pycache_prefix={self.cache / 'pyc'}",
                    "-c",
                    "import sys;sys.path.insert(0,sys.argv[1]);import static_demo as m; print(m.value, m.__cached__)",
                    str(source.parent),
                ],
                text=True,
            ).strip()

        self.assertEqual(invoke(), f"1 {paths[0]}")
        saved = source.stat()
        source.write_text("value = 2\n")
        os.utime(source, ns=(saved.st_atime_ns, saved.st_mtime_ns))
        self.assertEqual(invoke(), f"2 {paths[0]}")
        self.assertEqual(cold._sha(self.cache / "manifest.json"), pin)
        with self.assertRaisesRegex(ValueError, "candidate"):
            self.attach(pin, self.other)

    def test_optional_newer_syntax_keeps_native_import_behavior_in_pool(self):
        bad = self.pkg / "triton/py312_intrinsics.py"
        bad.parent.mkdir()
        bad.write_text("def unsupported[(): pass\n")
        pin = self.build(workers=2)
        manifest = json.loads((self.cache / "manifest.json").read_text())
        self.assertEqual(manifest["count"], 1)
        self.assertEqual(manifest["skipped"], 1)
        self.assertFalse(list((self.cache / "pyc").rglob("py312_intrinsics*.pyc")))
        self.attach(pin)

    def test_model_metadata_private_to_each_attempt(self):
        pin = self.build()
        for i, changed in enumerate([None, self.worker, cold._QWEN, "vllm/compilation/main.py"]):
            self.work = self.tmp / str(i)
            self.work.mkdir()
            self.attach(pin, changed)
            path = self.work / "vllm/modelinfos" / cold._INFO
            if i < 2:
                self.assertEqual(
                    json.loads(path.read_text()), json.loads(self.metadata.read_text())
                )
                path.write_text("private mutation")
            else:
                self.assertFalse(path.exists())

    def test_cache_tampering_and_environment_drift_fail_closed(self):
        pin = self.build()
        for path in [
            self.cache / "manifest.json",
            next((self.cache / "pyc").rglob("*.pyc")),
            self.pkg / cold._REGISTRY,
            self.site / "checked.json",
            self.desc,
        ]:
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.assertRaises(ValueError):
                self.attach(pin)
            path.write_bytes(original)
        extra = self.cache / "pyc" / "external"
        extra.symlink_to(self.tmp, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "linked"):
            self.attach(pin)

    def test_reject_non_baseline_bad_metadata_and_unverified_source(self):
        with self.assertRaises(ValueError):
            self.build(baseline="UCC100001R1")
        original = self.metadata.read_text()
        self.metadata.write_text(original.replace("Qwen3", "other"))
        with self.assertRaises(ValueError):
            self.build()
        self.metadata.write_text(original)
        (self.pkg / self.other).write_text("value=7")
        with self.assertRaisesRegex(ValueError, "changed deployed source"):
            self.build()
        self.assertFalse(self.cache.exists())

    def test_no_cache_from_linked_or_unknown_launcher(self):
        real = self.metadata.rename(self.tmp / "moved")
        self.metadata.symlink_to(real)
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.build()
        with self.assertRaisesRegex(ValueError, "launcher"):
            cold.render(self.launch.replace("args+=overlays", "pass"), self.cache, "0" * 64)
