"""Aggregate closed council evidence without launching candidates or reading model output."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_kernel_layers
import test_kernel_recall

from agent_framework.pilots.kernel_loop import coverage
from agent_framework.pilots.kernel_loop.coordinator import Ledger
from agent_framework.pilots.kernel_loop.layers import LAYERS, annotate
from agent_framework.pilots.kernel_loop.observe import save, sha


class Coverage(unittest.TestCase):
    def fixture(self, cls):
        target = cls()
        self.addCleanup(target.doCleanups)
        target.setUp()
        return target

    def sealed(self, *, layered=True, fast_reject=False):
        f = self.fixture(test_kernel_recall.Recall)
        # test.py is reserved and cannot be accepted as a materialized source.
        original = f.root / "vllm" / f.name
        f.name = "vllm/v1/worker/fixture.py"
        f.index = {f.name: sha(original)}
        original.rename(f.root / "vllm" / f.name)
        f.seal(layered=layered, fast_reject=fast_reject)
        self.enterContext(patch.object(coverage, "catalog", return_value=f.index))
        test_kernel_recall.change(
            f.work / "outcome.json", artifacts={"new_symbols": [], "compiled": []}
        )
        return f

    def test_ledger_only_excludes_history_and_labels_claims(self):
        f = self.sealed()
        output = coverage.report(f.folder)
        f.replay.assert_not_called()
        self.assertEqual(output["evidence"], "ledger_observations_only")
        self.assertIsNone(output["site_replay"])
        self.assertFalse(output["acceptance_eligible"])
        self.assertEqual(output["assignments"]["nodes"], 2)
        self.assertEqual(output["assignments"]["fork_points"], 1)
        self.assertEqual(output["reviewed"]["nodes"], 1)
        self.assertEqual(output["reviewed"]["fork_points"], 0)
        self.assertEqual(output["layers"]["logic"]["passed"], 0)

    def test_verified_rollback_is_not_a_winning_candidate(self):
        f = self.sealed()
        before = sha(f.folder / "tree.db")
        output = coverage.report(f.folder, list(reversed(f.sites)))
        f.replay.assert_called_once_with(f.other.root, f.key)
        self.assertEqual(before, sha(f.folder / "tree.db"))
        self.assertEqual(output["evidence"], "site_replay")
        self.assertEqual(output["layers"]["logic"]["passed"], 0)
        self.assertEqual(output["site_replay"]["paired_rollbacks"], 1)
        objects = output["site_replay"]["objects_and_traces"]
        self.assertTrue(all(type(v) is int and v == 0 for v in objects.values()))
        for field in (f.name, f.key, "CANARY", str(f.root), f.site.device, f.other.device):
            self.assertNotIn(field, json.dumps(output))

    def test_fast_reject_is_assigned_but_needs_no_verdict_patch_or_rollback(self):
        f = self.sealed(fast_reject=True)
        for sites in ((), f.sites):
            with self.subTest(site_replay=bool(sites)):
                output = coverage.report(f.folder, sites)
                self.assertEqual(output["assignments"]["nodes"], 2)
                self.assertEqual(output["reviewed"]["nodes"], 1)
                self.assertEqual(output["layers"]["logic"]["assigned"], 2)
                self.assertEqual(output["layers"]["logic"]["reviewed"], 1)
                if sites:
                    self.assertEqual(output["site_replay"]["paired_rollbacks"], 1)
        f.replay.assert_called_once_with(f.other.root, f.key)

    def test_flat_run_does_not_count_as_six_layers(self):
        f = self.sealed(layered=False)
        output = coverage.report(f.folder, f.sites)
        self.assertEqual(output["layers_with_assignments"], 0)
        self.assertEqual(output["layers_with_reviews"], 0)
        self.assertEqual(output["layers"]["flat"]["reviewed"], 1)

    def test_site_errors_do_not_fall_back_to_ledger_or_leak_contents(self):
        f = self.sealed()
        for name, change in [
            (f.work / "outcome.json", {"artifacts": {"compiled": ["CANARY"]}}),
            (f.work / "outcome.json", {"kernel_probe": {"state": "observed"}}),
            (f.proof / "b2.json", {"loaded_sha256": "CANARY"}),
            (f.folder / "summary.json", {"used": 1}),
        ]:
            with self.subTest(name=name, changed=list(change)):
                original = name.read_bytes()
                test_kernel_recall.change(name, **change)
                with self.assertRaisesRegex(ValueError, "^unavailable coverage evidence$"):
                    coverage.report(f.folder, f.sites)
                name.write_bytes(original)
        with self.assertRaises(ValueError):
            coverage.report(f.folder, [f.site])

    def test_changes_during_replay_are_rejected(self):
        f = self.sealed()

        def changed(root, key):
            test_kernel_recall.change(f.work / "outcome.json", recovery={"invalid": True})
            return json.loads((root / ("proof-" + key) / "verdict.json").read_bytes())

        f.replay.side_effect = changed
        with self.assertRaises(ValueError):
            coverage.report(f.folder, f.sites)

    def test_unsealed_journal_not_counted(self):
        f = self.sealed()
        (f.folder / "journal.jsonl").unlink()
        with self.assertRaises(ValueError):
            coverage.report(f.folder)

    def test_six_layers_are_independent_of_scope_advancement(self):
        for scope in (True, False):
            f = self.fixture(test_kernel_layers.LayeredCouncil)
            if scope:
                f.index.clear()
            f.exercise()
            output = coverage.report(f.dest)
            self.assertEqual(set(output["layers"]), {l.key for l in LAYERS})
            self.assertEqual(output["layers_with_reviews"], 0 if scope else 6)
            self.assertEqual(output["layers_with_assignments"], 0 if scope else 6)
            self.assertEqual(sum(r["passed"] for r in output["layers"].values()), 0 if scope else 3)
            self.assertIsNone(output["site_replay"])

    def test_two_parents_multi_file_children_and_failed_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve() / "C7"
            root.mkdir()
            with Ledger(root / "tree.db", "C7", limits={"calls": 20 + len(LAYERS)}) as db:
                shared = {"optimizer": "worker", "principle": "test", "summary": "test"}
                db.add("root", parents=[], files=[], **shared)
                db.finish("root", status="BASELINE", metrics={"tps": 100})
                parents = ["root"]
                order = {
                    "action": "brainstorm",
                    "count": 2,
                    "instructions": "test",
                    "reason": "test",
                }
                keys = [f"c7{i:05d}r1" for i in range(1, 5)]
                db.decide("d1-1", dict(order, parents=parents))
                for i, key in enumerate(keys):
                    if i == 2:
                        parents = keys[:2]
                        db.decide("d2-1", dict(order, action="merge", parents=parents))
                    files = ["a.py"] if i < 2 else ["a.py", "b.py", "c.py"]
                    db.add(key, parents=parents, files=files, **shared)
                    if i == 3:
                        db.finish(key, status="BUILD_REJECT", reasons=["test"], metrics={})
                    else:
                        db.finish(
                            key,
                            status="REJECT",
                            reasons=["threshold"],
                            metrics={
                                "baseline_tps": 100,
                                "candidate_tps": 101,
                                "speedup": 1.01,
                                "threshold": 1.02,
                            },
                            review={
                                "status": "REJECT",
                                "replayed": True,
                                "verdict_sha256": str(i) * 64,
                            },
                        )
                snapshot = annotate(db.snapshot())
            save(
                root / "summary.json",
                dict(snapshot, used=4, termination="budget", scheduling={"max_files": 3}),
            )
            save(
                root / "journal.jsonl",
                {"event": "director.finished", "jobs": 4, "reason": "budget"},
            )
            output = coverage.report(root)
            assigned, reviewed = output["assignments"], output["reviewed"]
            self.assertEqual(assigned["fork_points"], 3)
            self.assertEqual(reviewed["fork_points"], 1)
            self.assertEqual(reviewed["distinct_non_root_parents"], 2)
            for key in ("merges", "local_parent_merges", "multi_file", "multi_file_merges"):
                self.assertEqual(assigned[key], 2)
                self.assertEqual(reviewed[key], 1)

    def test_external_parent_not_credited_as_locally_bound_merge(self):
        result = coverage._branches([{"parents": ["a", "b"], "files": ["test"]}], {"b"})
        self.assertEqual(result["merges"], 1)
        self.assertEqual(result["local_parent_merges"], 0)
        self.assertEqual(result["imported_parent_children"], 1)


class Objects(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name).resolve()
        self.objects = {
            "new_symbols": ["first", "second"],
            "compiled": [{"symbol": "first", "sha256": "f" * 64}],
            "native_objects": [{"module": "second", "sha256": "e" * 64}],
        }
        self.enterContext(patch.object(coverage, "artifacts", return_value=self.objects))

    def aggregate(self, probe=None):
        row = {"artifacts": self.objects}
        if probe is not None:
            row["kernel_probe"] = probe
        return coverage._objects(self.work, self.work, "c100001r1", row)

    def test_missing_and_failed_probe_are_not_hits(self):
        for probe, reason in (
            (None, "trace_missing"),
            ({"state": "unverified"}, "trace_unverified"),
        ):
            result = self.aggregate(probe)
            self.assertEqual(result[reason], 1)
            self.assertEqual(result["trace_hit"], 0)
            self.assertEqual(result["native_module"], 1)
            self.assertEqual(result["cubin"], 1)
            self.assertEqual(result["cubin_and_same_symbol_hit"], 0)

    def test_same_symbol_required_and_no_double_counting(self):
        path = self.work / "kernel-attestation.json"
        for a, b in [(0, 0), (0, 5), (1, 5)]:
            counts = {
                hashlib.sha256(k.encode()).hexdigest(): n
                for k, n in zip(("first", "second"), (a, b))
            }
            save(
                path,
                {
                    "counts": counts,
                    "artifacts_sha256": coverage._digest(self.objects),
                    "trace_sha256": "d" * 64,
                },
            )
            probe = {
                "state": "observed" if a or b else "unmatched",
                "matched": int(a > 0) + int(b > 0),
                "receipt_sha256": sha(path),
                "trace_sha256": "d" * 64,
                "symbols": 2,
                "invocations": a + b,
            }
            result = self.aggregate(probe)
            self.assertEqual(result["trace_hit"], int(a + b > 0))
            self.assertEqual(result["trace_miss"], int(a + b == 0))
            self.assertEqual(result["cubin_and_same_symbol_hit"], int(a > 0))
            with self.assertRaises(ValueError):
                self.aggregate(dict(probe, invocations=True))
            path.write_text("{}")
            with self.assertRaises(ValueError):
                self.aggregate(probe)
            path.unlink()
