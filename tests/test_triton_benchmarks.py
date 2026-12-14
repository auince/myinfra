import ast
import hashlib
import unittest
from pathlib import Path

from agent_framework.pilots.kernel_loop import roles
from agent_framework.pilots.kernel_loop.kernel_preflight import KernelCase, PreflightSpec
from agent_framework.pilots.kernel_loop.triton_benchmarks import (
    list_specs,
    rmsnorm_spec,
    silu_mul_spec,
)


class TritonBenchmarkTests(unittest.TestCase):
    def test_optimizer_skill_pin_matches_and_contains_l46_triton_guidance(self):
        skill = Path(roles.__file__).parent / "skills/optimizer/SKILL.md"
        data = skill.read_bytes()
        self.assertEqual(roles.skill_sha256("optimizer"), hashlib.sha256(data).hexdigest())
        text = data.decode("utf-8")
        self.assertIn("## L4–L6 算子融合与 Triton/CUDA 编写规范", text)
        self.assertIn("@triton.jit", text)
        self.assertIn("load_inline", text)

    def test_spec_builders_produce_valid_preflight_specs(self):
        self.assertEqual(list_specs(), ("silu_mul", "rmsnorm"))
        for name, build in zip(list_specs(), (silu_mul_spec, rmsnorm_spec), strict=True):
            for triton in (False, True):
                with self.subTest(name=name, triton=triton):
                    spec = build(use_triton=triton)
                    self.assertIsInstance(spec, PreflightSpec)
                    self.assertEqual(spec.fn_name, name)
                    self.assertEqual(spec.device, "auto")
                    self.assertTrue(spec.cases)
                    for case in spec.cases:
                        self.assertIsInstance(case, KernelCase)
                        compile(case.inputs_expr, case.name, "eval")
                    for code in (spec.reference_code, spec.candidate_code):
                        compile(code, name, "exec")
                        functions = [
                            node.name for node in ast.parse(code).body
                            if isinstance(node, ast.FunctionDef)
                        ]
                        self.assertIn(name, functions)

    def test_triton_specs_pass_autogate_syntax_check(self):
        for build in (silu_mul_spec, rmsnorm_spec):
            with self.subTest(builder=build.__name__):
                code = build(use_triton=True).candidate_code
                self.assertIn("@triton.jit", code)
                tree = ast.parse(code)
                self.assertTrue(any(
                    ast.unparse(decorator) == "triton.jit"
                    for node in tree.body if isinstance(node, ast.FunctionDef)
                    for decorator in node.decorator_list
                ))
                for node in ast.walk(tree):
                    self.assertNotIsInstance(node, (ast.AsyncFunctionDef, ast.Yield, ast.YieldFrom))
