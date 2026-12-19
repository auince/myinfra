"""Static preflight checks for tensor method receivers. No candidate is executed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_framework.pilots.kernel_loop.materialize import _guard
from agent_framework.pilots.source_overlay import apply_overlay


class TensorParameterGuardTests(unittest.TestCase):
    def test_compile_requires_unambiguous_torch_receiver(self):
        for tuning in (False, True):
            for source in ("import torch\ndef f(x): return torch.compile(x)\n",
                           "import torch as t\ndef f(x): return t.compile(x)\n"):
                with self.subTest(tuning=tuning, source=source):
                    _guard("", source, allow_runtime_tuning=tuning)
            for source in ("def f(x): return compile(x)\n",
                           "def f(x): return builtins.compile(x)\n",
                           "import torch\ndef f(torch, x): return torch.compile(x)\n",
                           "import torch\ndef f(x):\n    torch = x\n    return torch.compile(x)\n",
                           "import torch\ndef f(x): return torch.compile\n",
                           "def f(x): return eval(x)\n",
                           "def f(x): return exec(x)\n",
                           "def f(x): return __import__(x)\n",
                           "def f(x): return x.__dict__\n"):
                with self.subTest(tuning=tuning, source=source), self.assertRaises(ValueError):
                    _guard("", source, allow_runtime_tuning=tuning)
            before = "import torch\ndef f(x): return torch.compile(x)\n"
            with self.assertRaises(ValueError):
                _guard(before, before.replace("f(x)", "f(torch, x)"), allow_runtime_tuning=tuning)

    def test_shape_edit_is_invariant_under_parameter_renaming(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            repo = root / "repo"
            target = "transformers/ops.py"
            (repo / "transformers").mkdir(parents=True)
            (repo / "transformers/__init__.py").touch()
            change = dict(name="shape", file_edits={
                target: [dict(old="reshape(-1)", new="flatten()")]})
            for name in ("x", "input", "request", "requests", "signal", "time",
                         "profile", "timer", "save", "remove"):
                with self.subTest(name=name):
                    before = f"def transform({name}):\n    return {name}.reshape(-1)\n"
                    (repo / target).write_text(before)
                    apply_overlay(repo, change, root / name, [target])
                    self.assertEqual((root / name / target).read_text(),
                                     before.replace("reshape(-1)", "flatten()"))

    def test_optional_triton_import_allows_only_literal_none_fallback(self):
        imports = "try:\n    import triton\n    import triton.language as tl\nexcept ImportError:\n    triton = None\n"
        for fallback in ("tl = None", "tl: object = None", "other = tl = None"):
            before = imports + f"    {fallback}\n"
            with self.subTest(fallback=fallback):
                _guard(before, before + "x = tl.load(ptr)\n")

        for fallback in ("import json as tl", "tl = helper()", "tl: object = helper()", "tl = other",
                         "tl, other = (None, None)"):
            before = f"try:\n    import triton.language as tl\nexcept ImportError:\n    {fallback}\n"
            with self.subTest(fallback=fallback), self.assertRaises(ValueError):
                _guard(before, before + "x = tl.load(ptr)\n")

    def test_scope_and_method_chain(self):
        before = ("import time\nimport requests as client\n"
                  "async def f(time, /, *, client):\n    return time.reshape(-1)\n")
        after = before.replace("time.reshape(-1)", "time.transpose(0, 1).contiguous() + client.sum()")
        _guard(before, after)
        _guard(before, after, allow_runtime_tuning=True)
        # The global binding has no authority from this local use.
        with self.assertRaises(ValueError):
            _guard(before, after + "y = client.flatten()\n")

    def test_no_authority_for_other_calls_or_references(self):
        before = "def transform(request):\n    return request.reshape(-1)\n"
        for expr in ("request()", "request.get()", "request.save()", "request.flatten().get()",
                     "request.data.flatten()", "request.flatten", "request[0].flatten()",
                     "request.flatten() + request()", "request.sum(request)", "request.sum(open())"):
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                _guard(before, before.replace("request.reshape(-1)", expr))

    def test_ambiguous_receiver_or_binding_change(self):
        for text in (
            "def f(time=other): return time.flatten()",
            "def f(*time): return time.flatten()",
            "def f(**time): return time.flatten()",
            "def f(time, x):\n    if x: time = x\n    return time.flatten()",
            "def f(time): return [time.flatten() for time in xs]",
            "def f(): return time.flatten()",
            "def f():\n    import time\n    return time.flatten()",
            "def f(time):\n    import math as time\n    return time.flatten()",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                _guard("", text)
        # The call AST itself is unchanged. Losing the original binding must
        # invalidate the permission even if a prior wave already saw the call.
        before = "import time\ndef f(time): return time.flatten()"
        for change in ("f(x)", "f(time=other)"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                _guard(before, before.replace("f(time)", change))
        baseline = "import time\ndef f(x): return time.flatten()"
        _guard(baseline, baseline + "\ny = 1")


if __name__ == "__main__":
    unittest.main()
