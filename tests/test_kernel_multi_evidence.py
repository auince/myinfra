"""Read-only candidate checks. Nothing in the source or ELF fixtures is run."""

import copy
import gzip
import json
import py_compile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import evidence
from agent_framework.pilots.kernel_loop.materialize import bundle_sha256
from agent_framework.pilots.kernel_loop.multi_evidence import entries
from agent_framework.pilots.kernel_loop.observe import sha
from agent_framework.pilots.kernel_loop.profile import rank

LABEL = "c900001r1"
TASK = "UC" + LABEL.upper()
A, B = "vllm/v1/core/a.py", "vllm/v1/core/b.py"
MOVED = "@triton.jit\ndef moved(): pass\n"
NEW = """from triton import jit as compile_device
@compile_device(debug=False)
def fresh(): pass
raise AssertionError("do not import")
"""
EXT = """from torch.utils.cpp_extension import load_inline as builder
name='local_extension'
code='''// __global__ void nope() {}
__global__ void __launch_bounds__(256) separate() {}
'''
obj=builder(name=name,cpp_sources='',cuda_sources=code)
"""
KEYS = ("base_sha256", "source_sha256", "compiled_sha256")


class MultiEvidence(unittest.TestCase):
    def setUp(self):
        home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.source = home / "vllm"
        self.site = home / "artifacts" / "site"
        self.scratch = self.site / "scratch" / TASK
        self.scratch.mkdir(parents=True)
        self.build = self.site / ("build-" + LABEL)
        self.checkout = self.site / ("checkout-" + LABEL)
        self.rows = []
        for name, before, after in ((A, MOVED, NEW), (B, "x=2", MOVED + EXT)):
            original = self.source / name
            edited = self.build / "edited" / name
            compiled = self.build / "compiled" / (name + "c")
            candidate = self.checkout / name
            for path in (original, edited, compiled, candidate):
                path.parent.mkdir(parents=True, exist_ok=True)
            original.write_text(before)
            candidate.write_text(after)
            edited.write_text(after)
            py_compile.compile(
                str(edited),
                cfile=str(compiled),
                dfile=name,
                doraise=True,
                invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
            )
            self.rows.append(
                {
                    "file": name,
                    "base_sha256": sha(original),
                    "source_sha256": sha(edited),
                    "compiled_sha256": sha(compiled),
                }
            )
        self.meta = {k: bundle_sha256(self.rows, k) for k in KEYS}
        self.meta["files"] = self.rows
        self.write(self.meta)

    def write(self, meta):
        (self.build / "build.json").write_text(json.dumps(meta))

    def check(self, meta):
        return entries(self.build, meta, self.source, checkout=self.checkout)

    def test_legacy_source_only_receipt(self):
        meta = {k: v for k, v in self.rows[0].items() if k != "compiled_sha256"}
        (self.build / "edited.py").write_text(NEW)
        self.write(meta)
        self.assertEqual(self.check(meta), [(meta, self.source / A, self.build / "edited.py")])
        self.assertEqual(
            evidence.artifacts(self.site, TASK, LABEL), {"new_symbols": ["fresh"], "compiled": []}
        )

    def test_sorted_identity_all_components_and_cross_manifest(self):
        self.assertEqual([r[0] for r in self.check(self.meta)], self.rows)
        for key in KEYS:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check({**self.meta, key: "0" * 64})
        for update in (
            {"file": A},
            {"files": self.rows[::-1]},
            {"files": self.rows[:1]},
            {"files": self.rows[:1] * 2},
        ):
            with self.subTest(update=tuple(update)), self.assertRaises(ValueError):
                self.check({**self.meta, **update})
        untrusted = copy.deepcopy(self.meta)
        untrusted["files"][0]["file"] = "../outside"
        with self.assertRaises(ValueError):
            self.check(untrusted)
        for path in (
            self.source / B,
            self.checkout / B,
            self.build / "edited" / B,
            self.build / "compiled" / (B + "c"),
        ):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                self.check(self.meta)
            path.write_bytes(original)

    def test_aliases_extra_files_and_cross_wired_checked_hash(self):
        extra = self.build / "edited" / "extra.py"
        extra.touch()
        with self.assertRaises(ValueError):
            self.check(self.meta)
        extra.unlink()
        part = self.build / "edited" / A
        part.unlink()
        part.symlink_to(self.checkout / A)
        with self.assertRaises(ValueError):
            self.check(self.meta)
        part.unlink()
        part.write_text(NEW)
        wrong = self.build / "compiled" / (A + "c")
        wrong.write_bytes((self.build / "compiled" / (B + "c")).read_bytes())
        self.rows[0]["compiled_sha256"] = sha(wrong)
        self.meta["compiled_sha256"] = bundle_sha256(self.rows, "compiled_sha256")
        with self.assertRaises(ValueError):
            self.check(self.meta)

    def test_artifacts_never_infer_launch_or_report_moved_kernel_as_new(self):
        cubin = self.scratch / "fresh.cubin"
        cubin.write_bytes(b"fixture")
        so = self.scratch / "local_extension_v1.so"
        so.write_bytes(b"\x7fELFfixture")
        (self.scratch / "unrelated.so").write_bytes(so.read_bytes())
        (self.scratch / "moved.cubin").write_bytes(b"old")
        (self.scratch / "separate.cubin").symlink_to(cubin)
        with (
            patch("subprocess.Popen", side_effect=AssertionError),
            patch("ctypes.CDLL", side_effect=AssertionError),
        ):
            found = evidence.artifacts(self.site, TASK, LABEL)
        self.assertEqual(found["new_symbols"], ["fresh", "separate"])
        self.assertEqual(found["compiled"], [{"symbol": "fresh", "sha256": sha(cubin)}])
        self.assertEqual(
            found["native_objects"], [{"module": "local_extension", "sha256": sha(so)}]
        )
        self.assertEqual(found["bundle"], {k: self.meta[k] for k in KEYS})
        self.assertNotIn("kernel_invocations", found)

    def test_independent_trace_must_reconstruct_same_profile(self):
        target = self.site / "scratch" / ("UPROF" + LABEL.upper()) / "prof/trace.pt.trace.json.gz"
        target.parent.mkdir(parents=True)
        events = [
            {"ph": "X", "cat": "kernel", "name": name, "dur": 1.5, "args": {}}
            for name in ("fresh", "fresh_v2", "void data::separate<float>()", "fresh", "moved")
        ]
        with gzip.open(target, "wt") as out:
            json.dump({"traceEvents": events}, out)
        profile = json.loads(json.dumps(rank(target)))
        res = evidence.artifacts(self.site, TASK, LABEL, profile=profile)
        self.assertEqual(res["kernel_invocations"], {"fresh": 2, "separate": 1})
        self.assertEqual(res["trace_sha256"], sha(target))
        profile["kernels"][0]["n"] += 1
        with self.assertRaises(ValueError):
            evidence.artifacts(self.site, TASK, LABEL, profile=profile)
        with self.assertRaises(ValueError):
            evidence.artifacts(self.site, "UCF1R1", LABEL)

    def test_nsys_top_is_only_a_name_match(self):
        profile = {
            "source": "nsys",
            "top_kernels": [{"name": "fresh", "n": 5}, {"name": "redacted", "n": 2}],
        }
        self.assertEqual(
            evidence.matches(["fresh", "redacted", "other"], profile),
            {"fresh": 5, "redacted": 0, "other": 0},
        )
        profile["top_kernels"][0]["n"] = True
        with self.assertRaises(ValueError):
            evidence.matches(["fresh"], profile)
