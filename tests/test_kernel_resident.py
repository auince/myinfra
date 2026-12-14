"""Check original-source indexing without executing proposed code or using a GPU."""

import ast
import os
import threading
import unittest
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import test_kernel_loop_materialize as git_fixture

from agent_framework.pilots.kernel_loop import materialize, planner, resident

CODE = """import triton.language as tl

def run(x):
    a = tl.load(x)
    return a + a

async def duplicate(y):
    return y + y
"""


def original_index(text):
    """The previously inline, uncached operations in materialize._guard."""
    tree = ast.parse(text)
    seen = Counter(
        ast.dump(n) for n in ast.walk(tree) if isinstance(n, (ast.stmt, ast.expr, ast.alias))
    )
    names = {
        n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return seen, names, materialize._triton_paths(tree)


class ResidentTests(unittest.TestCase):
    def setUp(self):
        self.index = resident.BaselineIndex(materialize._triton_paths)
        self.enterContext(patch.object(materialize, "_baseline", self.index))

    def test_counts_are_private_and_names_and_aliases_immutable(self):
        expected = original_index(CODE)
        counts, names, paths = self.index(CODE)
        self.assertEqual((counts, names, paths), expected)
        self.assertEqual(names, {"run", "duplicate"})
        self.assertEqual(paths, {"tl"})
        self.assertIsInstance(names, frozenset)
        self.assertIsInstance(paths, frozenset)
        self.assertGreater(max(counts.values()), 1)
        counts.clear()
        other = self.index(CODE)
        self.assertEqual(other, expected)
        other[0]["unknown"] = 100
        self.assertEqual(self.index(CODE), expected)

    def test_cold_and_warm_decisions_match_original_guard(self):
        def decide(old, new):
            try:
                materialize._guard(old, new)
            except (ValueError, SyntaxError) as exc:
                return type(exc), str(exc)
            return None

        for old, new in (
            (CODE, CODE.replace("return a + a", "return a * 2")),
            (CODE, CODE.replace("tl.load(x)", "tl.load(x + 1)")),
            (CODE, CODE.replace("import triton.language as tl", "import torch as tl")),
            (CODE, CODE.replace("def run", "def __unknown__")),
            (CODE, CODE.replace("return y + y", "return open(y)")),
            (CODE, CODE.replace("return a + a", "return a.")),
            ("import os\nx=0\n", "import os\nimport os\nx=0\n"),
            ("import os as mod\nx=0\n", "import os as mod\nx=mod.getenv('TEST')\n"),
            ("def __call__(x):\n    return x\n", "def __call__(x):\n    return x+1\n"),
        ):
            with self.subTest(change=new):
                with patch.object(materialize, "_baseline", original_index):
                    reference = decide(old, new)
                self.assertEqual(decide(old, new), reference)
                self.assertEqual(decide(old, new), reference)

    def test_concurrent_equal_text_builds_once_and_returns_fresh_counts(self):
        start = threading.Barrier(8)

        def call(_):
            start.wait(5)
            return self.index(CODE.encode().decode())

        with (
            patch.object(resident, "_scan", wraps=resident._scan) as scan,
            ThreadPoolExecutor(max_workers=8) as pool,
        ):
            result = list(pool.map(call, range(8)))
            scan.assert_called_once()
        self.assertEqual(len({id(row[0]) for row in result}), 8)
        self.assertTrue(all(row == original_index(CODE) for row in result))

    def test_text_identity_lru_bounds_and_eviction(self):
        source = ["x = 1\n", "x = 2\n", "x = 3\n"]
        index = resident.BaselineIndex(materialize._triton_paths, entries=2)
        for key in (0, 1, 0, 2):
            self.assertEqual(index(source[key]), original_index(source[key]))
        self.assertEqual(list(index._records), [source[0], source[2]])
        self.index(source[0])
        cap = self.index._used
        limited = resident.BaselineIndex(materialize._triton_paths, capacity=cap)
        for text in source:
            self.assertEqual(limited(text), original_index(text))
            self.assertLessEqual(limited._used, cap)
            self.assertEqual(list(limited._records), [text])
        # Large entries bypass storage without evicting a useful existing entry.
        for large in (CODE, "#" * 180_001):
            self.assertEqual(limited(large), original_index(large))
        self.assertEqual(list(limited._records), [source[-1]])
        for kw in (
            {"entries": 33},
            {"entries": True},
            {"capacity": 0},
            {"capacity": (32 << 20) + 1},
        ):
            with self.assertRaises(ValueError):
                resident.BaselineIndex(materialize._triton_paths, **kw)

    def test_parse_failures_are_not_retained(self):
        with patch.object(resident, "_scan", wraps=resident._scan) as scan:
            for _ in range(2):
                with self.assertRaises(SyntaxError):
                    self.index("def broken():\n")
            self.assertEqual(scan.call_count, 2)
        self.assertEqual(self.index._used, 0)
        self.assertFalse(self.index._records)

    def repo(self):
        case = git_fixture.MaterializeTests()
        self.addCleanup(case.doCleanups)
        case.setUp()
        return case

    def test_planner_and_isolated_build_reparse_the_candidate_each_time(self):
        case = self.repo()
        before = git_fixture.BASE
        changed = before.replace("return x", "return x + 1")
        with patch.object(ast, "parse", wraps=ast.parse) as parse:
            self.assertIsNone(
                planner._preflight(before, [{"old": "return x", "new": "return x + 1"}])
            )
            meta = case.run_edit("return x + 1")
        parsed = [args.args[0] for args in parse.call_args_list]
        self.assertEqual(parsed.count(before), 1)
        self.assertEqual(parsed.count(changed), 2)
        self.assertEqual(list(self.index._records), [before])
        self.assertEqual(meta["base"], case.base)
        self.assertEqual(meta["source_sha256"], git_fixture.sha(changed.encode()))

    def test_warm_index_never_authorizes_an_unsafe_edit_or_a_changed_checkout(self):
        case = self.repo()
        self.index(git_fixture.BASE)
        with self.assertRaises(ValueError):
            case.run_edit("return open(x)")
        case.assert_unchanged()

        path = case.file
        stat = path.stat()
        path.write_text(git_fixture.BASE.replace("return x", "return y"))
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        pins = {git_fixture.NAME: git_fixture.sha(git_fixture.BASE.encode())}
        with self.assertRaisesRegex(ValueError, "source drift"):
            planner.fetch(case.repo, pins, [git_fixture.NAME])
        with self.assertRaisesRegex(ValueError, "dirty clone|source differs from base"):
            case.run_edit("return x + 1")
        self.assertFalse(case.out.exists())
        self.assertEqual(case.git("rev-parse", "HEAD").decode().strip(), case.base)


if __name__ == "__main__":
    unittest.main()
