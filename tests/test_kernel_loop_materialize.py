"""CPU-only tests. No candidate module, model runtime or CUDA driver is imported."""

import hashlib
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent_framework.pilots.kernel_loop.materialize import materialize

NAME = "vllm/pkg/model.py"
BASE = "import os\n\ndef apply(x):\n    return x\n"


def sha(data):
    return hashlib.sha256(data).hexdigest()


class MaterializeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.repo = root / "clone"
        self.out = root / "results"
        self.file = self.repo / NAME
        self.file.parent.mkdir(parents=True)
        self.file.write_text(BASE)
        self.git("init", "-q")
        self.git("add", NAME)
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD").decode().strip()

    def git(self, *args):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=test@example.invalid",
                "-c",
                "commit.gpgsign=false",
                *args,
            ],
            cwd=self.repo,
        )

    def run_edit(self, new, old="return x"):
        return materialize(self.repo, dict(file=NAME, edits=[dict(old=old, new=new)]), self.out)

    def assert_unchanged(self):
        self.assertEqual(self.base, self.git("rev-parse", "HEAD").decode().strip())
        self.assertEqual(self.file.read_text(), BASE)
        self.assertFalse(self.out.exists())

    def test_commit_evidence_exact_and_clean(self):
        self.out.mkdir()
        meta = materialize(
            self.repo,
            {
                "file": NAME,
                "edits": [
                    {"old": "return x", "new": "return y + 1"},
                    {"old": "apply(x)", "new": "apply(y)"},
                ],
            },
            self.out,
        )
        self.assertEqual(
            set(meta),
            {
                "base",
                "commit",
                "file",
                "base_sha256",
                "source_sha256",
                "patch_sha256",
                "compiled_sha256",
            },
        )
        self.assertEqual(self.git("status", "--porcelain"), b"")
        self.assertEqual(self.git("rev-parse", "HEAD^").strip().decode(), self.base)
        self.assertEqual(meta["commit"], self.git("rev-parse", "HEAD").strip().decode())
        self.assertEqual(self.git("diff", "--name-only", self.base), NAME.encode() + b"\n")
        self.assertEqual(meta, json.loads((self.out / "build.json").read_text()))
        self.assertEqual(meta["base_sha256"], sha(BASE.encode()))
        self.assertEqual((self.out / "edited.py").read_bytes(), self.file.read_bytes())
        self.assertEqual(meta["source_sha256"], sha(self.file.read_bytes()))
        self.assertEqual(meta["compiled_sha256"], sha((self.out / "module.pyc").read_bytes()))
        self.assertEqual(meta["patch_sha256"], sha(self.git("diff", self.base, "HEAD", "--", NAME)))
        self.assertTrue(self.git("branch", "--show-current").startswith(b"codex/materialize-"))

    def test_exact_keys_and_anchor_rejections(self):
        good = dict(old="return x", new="return 2")
        for edits in (
            [],
            [good, good],
            [dict(old="x", new="y")],
            [dict(old="return x", new="")],
            [dict(old="missing", new="yes")],
            [dict(old="apply(x)", new="apply(x)")],
            [dict(old="", new="foo")],
            [good, dict(old="return", new="pass")],
            [dict(good, option="untrusted")],
        ):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                materialize(self.repo, dict(file=NAME, edits=edits), self.out)
        with self.assertRaises(ValueError):
            materialize(self.repo, dict(file=NAME, edits=[good], judge="change"), self.out)
        self.assert_unchanged()

    def test_paths_and_aliases(self):
        for path in (
            "vllm/../tests/test.py",
            "/absolute.py",
            "vllm//a.py",
            "vllm/a.py\n",
            "vllm/./b.py",
            "vllm/../../.git/config",
            "vllm/judge.py",
            "tests/ok.py",
            "vllm/evil;touch.py",
            "vllm/a.py/../../bad",
            "vllm/foo\\bar.py",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                materialize(self.repo, dict(file=path, edits=[]), self.out)
        other = self.repo.parent / "outside.py"
        self.file.rename(other)
        self.file.symlink_to(other)
        with self.assertRaises(ValueError):
            self.run_edit("return 2")
        self.file.unlink()
        os.link(other, self.file)
        with self.assertRaises(ValueError):
            self.run_edit("return 2")
        self.assertEqual(other.read_text(), BASE)
        self.assert_unchanged()

    def test_parent_symlink_and_output_overlap(self):
        original = self.file.parent
        moved = self.repo.parent / "outside"
        original.rename(moved)
        original.symlink_to(moved)
        with self.assertRaises(ValueError):
            self.run_edit("return 2")
        original.unlink()
        moved.rename(original)
        self.out = self.repo / "out"
        with self.assertRaises(ValueError):
            self.run_edit("return 2")
        self.assert_unchanged()

    def test_unsafe_or_invalid_python(self):
        for code in (
            "import subprocess",
            "os.system('hello')",
            "return eval('x')",
            "from torch import os as hidden",
            "return x.__class__",
            "return getattr(x, 'f')()",
            "return open('credentials')",
            "import agent_framework",
            "return judge_override.verdict",
            "return torch.ops.load_library('outside')",
            "return x.",
        ):
            with self.subTest(code=code), self.assertRaises((ValueError, SyntaxError)):
                self.run_edit(code)
        self.assert_unchanged()

    def test_occupied_output_and_parent_links(self):
        self.out.mkdir()
        receipt = self.out / "prior.json"
        receipt.write_text("preserve")
        with self.assertRaises(ValueError):
            self.run_edit("return 2")
        self.assertEqual(receipt.read_text(), "preserve")
        alias = self.out.parent / "alias"
        alias.symlink_to(self.out)
        self.out = alias / "target"
        with self.assertRaises(ValueError):
            self.run_edit("return 2")
        self.assert_unchanged()

    def test_checkout_filter_is_refused(self):
        self.git("config", "filter.danger.smudge", "false")
        with self.assertRaisesRegex(ValueError, "unsafe clone config"):
            self.run_edit("return 2")
        self.assert_unchanged()

    def test_edit_cannot_retarget_trusted_call(self):
        self.file.write_text("import os as helper\nhelper.system('fixture')\n")
        self.git("add", NAME)
        self.git("commit", "-qm", "trusted baseline")
        with self.assertRaisesRegex(ValueError, "unsafe call target"):
            self.run_edit("'different'", "'fixture'")
        self.assertFalse(self.out.exists())

    def test_dirty_source(self):
        (self.repo / "other").write_text("untouched")
        with self.assertRaises(ValueError):
            self.run_edit("return 1")
        self.assert_unchanged()

    def test_hooks_disabled(self):
        hook = self.repo / ".git/hooks/post-checkout"
        flag = self.repo.parent / "hook-ran"
        hook.write_text("#!/bin/sh\ntouch '" + str(flag) + "'\n")
        hook.chmod(0o700)
        self.run_edit("return x + 1")
        self.assertFalse(flag.exists())

    def test_triton_syntax_never_executes_candidate(self):
        self.run_edit(
            "import triton\nimport triton.language as tl\n"
            "@triton.jit\ndef fixture(x, SIZE: tl.constexpr):\n    pass",
            "import os",
        )
        self.assertTrue((self.out / "module.pyc").exists())

    def test_triton_load_only_with_verified_imports(self):
        self.run_edit(
            "import triton\nimport triton.language as tl\n"
            "@triton.jit\ndef fixture(x):\n    a = tl.load(x)\n    b = triton.language.load(x)",
            "import os",
        )
        self.assertTrue((self.out / "module.pyc").exists())

    def test_vllm_triton_alias(self):
        self.run_edit(
            "from vllm.triton_utils import triton, tl\n"
            "@triton.jit\ndef fixture(x):\n    a = tl.load(x)",
            "import os",
        )
        self.assertTrue((self.out / "module.pyc").exists())

    def test_other_loads_and_shadowed_names_are_refused(self):
        for code in (
            "import torch\ntorch.load('file')",
            "import torch as tl\ntl.load('bad')",
            "import triton.language as tl\ntl = torch\ntl.load('bad')",
            "import triton.language as tl\ndef f(tl): return tl.load(1)",
            "import triton.language as tl\nf = tl.load\nf(1)",
            "from torch import load as tl_load\ntl_load(1)",
            "import triton\ntriton.language = torch\ntriton.language.load(1)",
        ):
            with self.subTest(code=code), self.assertRaises(ValueError):
                self.run_edit(code, "import os")
        self.assert_unchanged()

    def test_rebinding_existing_load_is_rejected(self):
        self.file.write_text("import triton.language as tl\ndef stage(x): return tl.load(x)\n")
        self.git("add", NAME)
        self.git("commit", "-qm", "trusted baseline")
        with self.assertRaises(ValueError):
            self.run_edit("torch", "triton.language")
        self.assertFalse(self.out.exists())

    def test_static_inline_call(self):
        self.run_edit(
            "from torch.utils.cpp_extension import load_inline\n"
            "SRC = '#include <cuda_runtime.h>\\n__global__ void fixture() {}'\n"
            "MOD = load_inline(name='local_fixture', cpp_sources='', cuda_sources=SRC, "
            "functions=['fixture'], extra_cuda_cflags=['-O3'])",
            "import os",
        )
        self.assertTrue((self.out / "module.pyc").exists())

    def test_injection_through_inline_rejected(self):
        for option in (
            "cuda_sources=dynamic()",
            "cuda_sources='system(0);'",
            "cuda_sources='#include <unistd.h>'",
            "cuda_sources='void x();', build_directory='/bad'",
            "cuda_sources='void x();', extra_cflags=['-include /bad']",
            "cuda_sources='void x();', functions=['bad); injected();']",
        ):
            with self.subTest(option=option), self.assertRaises(ValueError):
                self.run_edit(
                    "return torch.utils.cpp_extension.load_inline('unit',''," + option + ")"
                )
        with self.assertRaises(ValueError):
            self.run_edit("f = torch.utils.cpp_extension.load_inline\n    return f(x)")
        self.assert_unchanged()
