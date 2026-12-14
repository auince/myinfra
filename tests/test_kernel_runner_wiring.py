"""CPU-only integration checks for optional runner helpers."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import test_kernel_sparse_checkout as sparse
from agent_framework.pilots.kernel_loop import runner
from agent_framework.pilots.kernel_loop.artifact_cache import ContentAddressedBuildCache
from agent_framework.pilots.kernel_loop.kernel_preflight import KernelCase, PreflightSpec
from agent_framework.pilots.kernel_loop.observe import save, sha


def events(work, name):
    rows = map(json.loads, (work / "journal.jsonl").read_text().splitlines())
    return [row for row in rows if row["event"] == name]


class BuildCacheTests(unittest.TestCase):
    def setUp(self):
        self.fixture = sparse.SparseCheckout()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.cache = ContentAddressedBuildCache(self.fixture.root / "cache")

    def prepare(self, turn, version="3.1"):
        work = self.fixture.root / f"C10000{turn}"
        request = work / f"round{turn}-call1"
        request.mkdir(parents=True)
        decision = dict(
            action="edit", diagnosis="fixture", rationale="fixture", file=sparse.FILES[0],
            edits=[{"old": "return x", "new": "return x + 1"}],
        )
        raw = request / "proposal.json"
        save(raw, dict(text=json.dumps(decision), response=str(turn), model="fixture"))
        save(work / f"decision{turn}.json", dict(
            request=request.name, response_sha256=sha(raw), decision=decision,
        ))
        label, repo, meta = runner.prepare_with_cache(
            self.fixture.site, self.fixture.source, work, turn, None, [],
            build_cache=self.cache, toolchain={"triton": version},
        )
        build = self.fixture.site / ("build-" + label)
        self.assertEqual(json.loads((build / "build.json").read_text()), meta)
        self.assertEqual(meta["response"], str(turn))
        self.assertEqual(sparse.git("git", "-C", str(repo), "rev-parse", "HEAD"), meta["commit"])
        self.assertIn("return x + 1", (repo / sparse.FILES[0]).read_text())
        self.assertEqual(sha(build / "module.pyc"), meta["compiled_sha256"])
        record, = events(work, "build.cache")
        self.assertEqual(record["label"], label)
        self.assertEqual(record["hit"], meta["cache_hit"])
        return meta["cache_hit"], record["key"]

    def test_prepare_with_cache_miss_then_hit(self):
        miss, key = self.prepare(1)
        self.assertIs(miss, False)
        with patch.object(runner, "materialize", side_effect=AssertionError("rebuilt")):
            self.assertEqual(self.prepare(2), (True, key))
        self.assertEqual(self.cache.stats()["hits"], 1)

    def test_prepare_with_cache_toolchain_change_misses(self):
        _, key = self.prepare(1)
        hit, changed = self.prepare(2, "3.2")
        self.assertIs(hit, False)
        self.assertNotEqual(key, changed)


class PreflightTests(unittest.TestCase):
    def gate(self, label, candidate, reference):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        spec = PreflightSpec(
            f"def kernel(x): return {candidate}", f"def kernel(x): return {reference}",
            "kernel", [KernelCase("scalar", [2])], device="cpu", warmup=1, repeats=3,
        )
        result = runner.gate_with_preflight(work, label, spec)
        report = work / f"preflight-{label}.json"
        self.assertEqual(json.loads(report.read_text()), asdict(result))
        record, = events(work, "preflight.done")
        self.assertEqual(record["label"], label)
        for field in ("status", "decision", "speedup", "max_abs_err"):
            self.assertEqual(record[field], getattr(result, field))
        self.assertEqual(result.status, label)
        return result.decision

    def test_gate_with_preflight_promotes_valid_fast_kernel(self):
        self.assertEqual(self.gate("PASS", "x * 10000", "sum([x] * 10000)"), "PROMOTE_TO_E2E")

    def test_gate_with_preflight_blocks_broken_or_slow_kernel(self):
        self.assertEqual(self.gate("NUMERIC_FAIL", "x + 1", "x"), "REJECT_PREFLIGHT")
        self.assertEqual(self.gate("SLOW", "sum([x] * 10000)", "x * 10000"), "REJECT_PREFLIGHT")
