"""Regression tests for AST guard ergonomics and matching security boundaries."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from agent_framework.pilots.kernel_loop.materialize import _guard, explain_preflight
from agent_framework.pilots.source_overlay import _interface_preserved, apply_overlay, validate_new_files
from myinfra_native import validate_cpp_source, validate_rust_source


class NativeCommentScannerTests(unittest.TestCase):
    def test_comments_do_not_trigger_native_danger(self):
        cpp = """
        // read input and write output, open nothing, remove scratch
        /* fork/exec/system mentioned only in block comment */
        extern "C" void saxpy(const float* x, float* y, int n) {
            for (int i = 0; i < n; ++i) {
                y[i] += x[i];
            }
        }
        """
        validate_cpp_source(cpp)
        rust = """
        // std::fs::read and process::exit mentioned only in comment
        /* tcp net io comment */
        pub extern "C" fn twice(x: f32) -> f32 { x * 2.0 }
        """
        validate_rust_source(rust)

    def test_real_dangerous_native_calls_still_rejected(self):
        for bad in (
            'extern "C" void f() { system("id"); }',
            'extern "C" void f() { /* ok */ fopen("x", "r"); }',
            'extern "C" void f() { int a = 1; // comment\n  dlopen("x", 0); }',
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_cpp_source(bad)
        with self.assertRaises(ValueError):
            validate_rust_source("/* comment */ std::process::exit(1);")
        with self.assertRaises(ValueError):
            validate_rust_source("// only a comment\n")


class AstGuardErgonomicsTests(unittest.TestCase):
    def test_future_annotations_allowed_other_future_or_dunder_blocked(self):
        _guard("", "from __future__ import annotations\ndef f(x: int) -> int: return x\n")
        for bad in (
            "from __future__ import annotations as ann\n",
            "from __future__ import division\n",
            "from __builtins__ import eval\n",
            "from .__future__ import annotations\n",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _guard("", bad, allow_runtime_tuning=True, allowed_package="pkg", source_rel_path="pkg/m.py")

    def test_fusion_and_modules_utils_imports(self):
        _guard("", "from torch.nn.utils.fusion import fuse_conv_bn_eval\nimport torch.nn.modules.utils\n",
               allow_runtime_tuning=True)
        with self.assertRaises(ValueError):
            _guard("", "from torch.nn.utils.fusion import fuse_conv_bn_eval\n")

    def test_loader_signature_in_error_and_defensive_none_fallback(self):
        code = (
            "try:\n"
            "    from myinfra_native import load_cpp_ext\n"
            "except ImportError:\n"
            "    load_cpp_ext = None\n"
            "if load_cpp_ext is not None:\n"
            "    ext = load_cpp_ext('k', cpp_sources='extern \"C\" void f() {}')\n"
            "if not load_cpp_ext:\n"
            "    pass\n"
        )
        _guard("", code, allow_runtime_tuning=True)
        for bad in (
            "from myinfra_native import load_cpp_ext\nalias = load_cpp_ext\n",
            "import myinfra_native as n\nother = n.load_cpp_ext\n",
            "from myinfra_native import load_cpp_ext\nfoo(load_cpp_ext)\n",
            "from myinfra_native import load_cpp_ext\nload_cpp_ext = helper\n",
        ):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "indirect inline loader"):
                _guard("", bad, allow_runtime_tuning=True)
        with self.assertRaisesRegex(ValueError, r"cpp_sources"):
            _guard("", "from myinfra_native import load_cpp_ext\nload_cpp_ext('k', source='int x;')\n",
                   allow_runtime_tuning=True)
        with self.assertRaisesRegex(ValueError, r"load_cpp_ext\(name, \*, cpp_sources"):
            _guard("", "from myinfra_native import load_cpp_ext\nload_cpp_ext('k', 'int x;')\n",
                   allow_runtime_tuning=True)

    def test_hasattr_and_constant_getattr(self):
        good = (
            "import torch\n"
            "_ATTR = 'fast_path'\n"
            "def f(x):\n"
            "    a = hasattr(torch.cuda, 'CUDAGraph')\n"
            "    b = hasattr(torch, '_foreach_mul_')\n"
            "    c = hasattr(x, _ATTR)\n"
            "    d = getattr(x, _ATTR, None)\n"
            "    return a, b, c, d\n"
        )
        _guard("", good, allow_runtime_tuning=True)
        for bad in (
            "def f(x, name): return hasattr(x, name)\n",
            "def f(x): return hasattr(x, '__globals__')\n",
            "def f(): return hasattr(builtins, 'open')\n",
            "def f(x): return hasattr(x, 'eval')\n",
            "import torch\n_A = '_foreach_add_'\ndef f(): return getattr(torch, _A)\n",
            "def f(x, name): return getattr(x, name, None)\n",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _guard("", bad, allow_runtime_tuning=True)

    def test_safe_data_attributes_and_pil_zero_arg_load(self):
        good = (
            "from PIL import Image\n"
            "def f(self, img):\n"
            "    img.load()\n"
            "    if self.args.save:\n"
            "        return self.state.profile\n"
            "    return None\n"
        )
        _guard("", good, allow_runtime_tuning=True)
        for bad in (
            "import torch\nfn = torch.save\n",
            "def f(self): return self.args.save()\n",
            "def f(img): return img.load()\n",  # PIL not imported
            "from PIL import Image\ndef f(img): return img.load(1)\n",
            "from PIL import Image\nimport torch\ndef f(p): return torch.load(p)\n",
            "from PIL import Image\ndef f(img): fn = img.load\n",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _guard("", bad, allow_runtime_tuning=True)

    def test_foreach_feature_probe_non_capturing(self):
        _guard("", "import torch\ntry:\n    torch._foreach_mul_\nexcept AttributeError:\n    pass\n",
               allow_runtime_tuning=True)
        _guard("", "import torch\nok = torch._foreach_add_ is not None\n", allow_runtime_tuning=True)
        for bad in (
            "import torch\nfn = torch._foreach_add_\n",
            "import torch\nfn = torch.nn._foreach_add_\n",
            "import torch\ngetattr(torch, '_foreach_add_')\n",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _guard("", bad, allow_runtime_tuning=True)

    def test_baseline_flag_params_and_baseline_time_calls(self):
        before = (
            "import time\n"
            "def run(self, x, profile=False):\n"
            "    t0 = time.time()\n"
            "    if profile:\n"
            "        return x\n"
            "    return x\n"
            "def other(x):\n"
            "    return x\n"
        )
        after = before.replace(
            "return x\n    return x",
            "return x\n    if not profile:\n        t1 = time.time()\n    return x",
        )
        _guard(before, after, allow_runtime_tuning=True)
        # New time.time() in a different function without baseline timing is rejected.
        with self.assertRaises(ValueError):
            _guard(before, before.replace("def other(x):\n    return x", "def other(x):\n    return time.time()"),
                   allow_runtime_tuning=True)
        # Calling or attribute-accessing a flag parameter is rejected.
        with self.assertRaises(ValueError):
            _guard(before, before.replace("if profile:", "if profile():"), allow_runtime_tuning=True)
        with self.assertRaises(ValueError):
            _guard(before, before.replace("if profile:", "if profile.run:"), allow_runtime_tuning=True)
        # time.sleep is never allowed.
        with self.assertRaises(ValueError):
            _guard(before, before + "\nimport time\ntime.sleep(0)\n", allow_runtime_tuning=True)

    def test_dunder_name_all_and_safe_global(self):
        good = (
            "__all__ = ['fast_fn']\n"
            "_CACHE = None\n"
            "def fast_fn(m):\n"
            "    global _CACHE\n"
            "    if _CACHE is None:\n"
            "        _CACHE = (type(m).__name__, __name__)\n"
            "    return _CACHE\n"
        )
        _guard("", good, allow_runtime_tuning=True)
        for bad in (
            "def f(m): return m.__dict__\n",
            "def f(m): return m.__class__\n",
            "def f(m): return m.__name__()\n",
            "__all__ = ['__bad__']\n",
            "def f():\n    global os\n",
            "def f():\n    global eval\n",
            "def f():\n    global __builtins__\n",
            "from myinfra_native import load_cpp_ext\ndef f():\n    global load_cpp_ext\n",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _guard("", bad, allow_runtime_tuning=True)
        with self.assertRaises(ValueError):
            _guard("", "_C = None\ndef f():\n    global _C\n", allow_runtime_tuning=False)

    def test_kernel_init_normalization_and_diagnostics(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            repo = root / "repo"
            (repo / "pkg").mkdir(parents=True)
            (repo / "pkg/__init__.py").touch()
            (repo / "pkg/model.py").write_text("class M:\n    def forward(self, x):\n        return x\n")
            overlay = root / "out"
            proposal = dict(
                name="fuse",
                file_edits={"pkg/model.py": [dict(old="return x", new="return x")]},  # unused placeholder
                new_files={
                    "pkg/_myinfra_kernels/__init__.py": "# myinfra kernels\n",
                    "pkg/_myinfra_kernels/k.py": "def op(x): return x\n",
                },
            )
            proposal["file_edits"]["pkg/model.py"] = [
                dict(old="return x", new="from ._myinfra_kernels.k import op\n        return op(x)")
            ]
            apply_overlay(repo, proposal, overlay, ["pkg/model.py"], package_name="pkg", allow_package_edits=True)
            self.assertTrue((overlay / "pkg/_myinfra_kernels/k.py").is_file())
            self.assertEqual((overlay / "pkg/_myinfra_kernels/__init__.py").read_text(), "")
            # Non-trivial __init__.py must still fail with clear message.
            with self.assertRaisesRegex(ValueError, "auto-generated"):
                validate_new_files(
                    {"pkg/_myinfra_kernels/__init__.py": "x = 1\n"}, {}, repo, package_name="pkg"
                )
            # Standalone .cu file must give actionable message.
            with self.assertRaisesRegex(ValueError, r"standalone native file.*load_cpp_ext"):
                validate_new_files(
                    {"pkg/_myinfra_kernels/fused.cu": "__global__ void k() {}"}, {}, repo, package_name="pkg"
                )
            # Kernel guard failure uses explain_guard_error guidance.
            with self.assertRaisesRegex(ValueError, r"pkg/_myinfra_kernels/bad\.py:.*manual_seed.*:"):
                apply_overlay(
                    repo,
                    dict(name="bad", new_files={"pkg/_myinfra_kernels/bad.py": "import torch\ntorch.manual_seed(1)\n"}),
                    root / "bad_out", ["pkg/model.py"], package_name="pkg", allow_package_edits=True,
                )

    def test_train_mode_override_on_existing_class(self):
        before = "class Block:\n    def forward(self, x):\n        return x\n"
        after = before + "    def train(self, mode=True):\n        return self\n"
        self.assertTrue(_interface_preserved(before, after))
        self.assertFalse(_interface_preserved(before, before + "    def train(self, mode=False):\n        return self\n"))
        self.assertFalse(_interface_preserved(before, before + "    def train(self, mode=True, extra=1):\n        return self\n"))
        self.assertFalse(_interface_preserved(before, before + "    def other(self, mode=True):\n        return self\n"))


if __name__ == "__main__":
    unittest.main()
