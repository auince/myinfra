"""No hardware. Independent trial receipts and a separately leased Kineto capture."""

import gzip
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import test_kernel_multi_evidence as fixture

from agent_framework.pilots.kernel_loop import attest, audit
from agent_framework.pilots.kernel_loop.observe import (
    SiteUnsafe,
    TrialFailed,
    save,
    sha,
)

LABEL = fixture.LABEL
TASK = "UPROF" + LABEL.upper()
DEVICE = "GPU-01234567-89ab-cdef-0123-456789abcdef"


class NodeAttestation(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.MultiEvidence()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.root = self.fixture.site
        self.repo = self.fixture.checkout
        self.build = self.fixture.build
        self.work = self.root.parents[1] / "C9/C900001"
        self.work.mkdir(parents=True)
        self.proof = self.root / ("proof-" + LABEL)
        self.proof.mkdir()
        self.receipt = self.work / "kernel-attestation.json"
        self.capture = self.root / "scratch" / TASK
        self.enterContext(redirect_stdout(StringIO()))
        self.checker = self.enterContext(
            patch.object(attest, "_check_source", return_value={"launcher": "pin"})
        )
        save(
            self.work.parent / "sites.json",
            [{"device": DEVICE, "baseline": "UBF4", "observation": "F4"}],
        )
        (self.work / "attempt1").write_text("UBF4")
        (self.build / "candidate.patch").write_bytes(b"diff")
        (self.root / (LABEL + ".json")).write_text("{}")
        self.meta = dict(
            self.fixture.meta,
            base="a" * 40,
            commit="b" * 40,
            patch_sha256=sha(self.build / "candidate.patch"),
            response_sha256=sha(self.root / (LABEL + ".json")),
        )
        self.fixture.write(self.meta)
        tasks = ["UBF4", "UC" + LABEL.upper(), "UR" + LABEL.upper()]
        save(self.work / "journal.jsonl", {"event": "verifier.start", "ids": tasks})
        with (self.work / "journal.jsonl").open("a") as log:
            log.write("\n")
        self.rollback = tasks[2]
        plan = {
            "gpu_uuid": DEVICE,
            "workload_sha256": "work",
            "judge_sha256": attest.JUDGE_SHA256,
            "base_sha256": self.meta["base_sha256"],
            "candidate_sha256": self.meta["source_sha256"],
            "bundle": {"tasks": tasks},
        }
        save(self.proof / "plan.json", plan)
        for i, (role, task) in enumerate(zip(("b1", "c", "b2"), tasks, strict=True)):
            commit = self.meta["commit" if role == "c" else "base"]
            digest = self.meta["source_sha256" if role == "c" else "base_sha256"]
            directory = self.record(task, 100 + i * 50, commit)
            save(
                self.proof / (role + ".json"),
                {
                    "run_id": task,
                    "gpu_uuid": DEVICE,
                    "commit": commit,
                    "raw_sha256": {p.name: sha(p) for p in directory.glob("*.json")},
                    "workload_sha256": "work",
                    "source_sha256": digest,
                    "loaded_sha256": digest,
                },
            )
        self.verdict = {
            "judge_sha256": attest.JUDGE_SHA256,
            "status": "REJECT",
            "speedup": 1.001,
            "candidate_tps": 100.1,
            "baseline_tps": 100,
            "threshold": 1.02,
            "evidence_sha256": {p.stem: sha(p) for p in self.proof.glob("*.json")},
        }
        self.replay = self.enterContext(patch.object(attest, "replay", return_value=self.verdict))
        self.kernels = ["fresh", "fresh_shadow", "void ns::separate<int>()", "fresh"]

    def record(self, task, start, commit):
        directory = self.root / "scratch" / task
        directory.mkdir(parents=True, exist_ok=True)
        (self.root / (task + ".control")).write_text(
            f"{DEVICE[:12]} acquired MiB 14\n{DEVICE[:12]} released\n"
        )
        (directory / "lease").write_text(str(start))
        save(directory / "clean", {"code": 0, "time_ns": start + 20, "start": 14, "post": 14})
        save(
            directory / "run-context.json",
            {
                "attempt_id": task,
                "run_id": task,
                "target": "vLLM",
                "workload_sha256": "work",
                "framework_commit": commit,
            },
        )
        return directory

    def probe(self, root, task, repo):
        self.assertEqual((root, task, repo), (self.root, TASK, self.repo))
        self.assertTrue(self.replay.called)
        path = self.record(task, 300, self.meta["commit"])
        save(
            path / "process-begin.json",
            {"processes": [{"role": "engine", "pid": 77, "instance": "i"}]},
        )
        rows = {
            r["file"][:-3].replace("/", "."): {
                "path": "/private/" + r["file"],
                "sha256": r["source_sha256"],
            }
            for r in self.meta.get("files", [self.meta])
        }
        save(path / "modules-77.json", {"instance": "i", "modules": rows})
        (path / "prof").mkdir()
        events = [
            {"name": k, "cat": "kernel", "ph": "X", "args": {}, "dur": 0.3} for k in self.kernels
        ]
        with gzip.open(path / "prof/trace.pt.trace.json.gz", "wt") as out:
            json.dump({"traceEvents": events}, out)

    def check(self, run=None):
        return attest.attest_node(self.root, self.work, LABEL, run=run)

    def test_separate_measured_lease_read_only_replay_and_private_receipt(self):
        def snapshot():
            return {p: sha(p) for p in self.root.parents[1].rglob("*") if p.is_file()}

        before = snapshot()
        result = self.check(self.probe)
        self.assertEqual(result["state"], "observed")
        self.assertEqual((result["symbols"], result["matched"], result["invocations"]), (2, 2, 3))
        for p, digest in before.items():
            if p != self.work / "journal.jsonl":
                self.assertEqual(sha(p), digest)
        for text in (json.dumps(result), self.receipt.read_text()):
            for s in ("fresh", "separate", "/private/", DEVICE, LABEL):
                self.assertNotIn(s, text)
        archived = snapshot()
        self.assertEqual(self.check(), result)
        self.assertEqual(self.check(Mock(side_effect=AssertionError)), result)
        self.assertEqual(archived, snapshot())
        (self.capture / "modules-77.json").write_text("{}")
        with self.assertRaises(ValueError):
            self.check()

    def test_single_file_receipt_reuses_the_same_isolation_checks(self):
        first = self.meta["files"][0]
        self.meta.pop("files")
        self.meta.update(first)
        self.fixture.write(self.meta)
        for name, src in (
            ("edited.py", self.build / "edited" / fixture.A),
            ("module.pyc", self.build / "compiled" / (fixture.A + "c")),
        ):
            (self.build / name).write_bytes(src.read_bytes())
        for key in ("plan", "b1", "c", "b2"):
            path = self.proof / (key + ".json")
            row = json.loads(path.read_bytes())
            if key == "plan":
                row.pop("bundle")
                row.update(
                    base_sha256=first["base_sha256"], candidate_sha256=first["source_sha256"]
                )
            else:
                digest = first["source_sha256" if key == "c" else "base_sha256"]
                row.update(loaded_sha256=digest, source_sha256=digest)
            path.write_text(json.dumps(row))
            self.verdict["evidence_sha256"][key] = sha(path)
        result = self.check(self.probe)
        self.assertEqual((result["symbols"], result["invocations"]), (1, 2))
        self.assertEqual(result, self.check())

    def test_unmatched_does_not_claim_any_invocation(self):
        self.kernels = ["fresh_shadow", "notseparate"]
        found = self.check(self.probe)
        self.assertEqual(found["state"], "unmatched")
        self.assertEqual(found["invocations"], 0)
        self.receipt.write_text("{}")
        with self.assertRaises(ValueError):
            self.check()

    def test_no_symbol_or_no_verdict_never_occupies_site(self):
        run = Mock()
        with patch.object(attest, "artifacts", return_value={"new_symbols": []}):
            self.assertEqual(self.check(run), {"state": "no_new_symbols"})
        with self.assertRaises(ValueError):
            self.check()
        self.verdict["status"] = "INVALID"
        with self.assertRaises(ValueError):
            self.check(run)
        self.verdict["status"] = "REJECT"
        (self.repo / fixture.A).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.check(run)
        run.assert_not_called()

    def test_nonexclusive_lease_and_timing_mutation_rejected(self):
        def overlap(*args):
            self.probe(*args)
            (self.capture / "lease").write_text("210")

        with self.assertRaises(ValueError):
            self.check(overlap)
        self.assertFalse(self.receipt.exists())
        probe = Mock()
        with self.assertRaises(ValueError):
            self.check(probe)
        probe.assert_not_called()

    def test_mutated_rollback_after_probe_fails_closed(self):
        def drift(*args):
            self.probe(*args)
            (self.root / "scratch" / self.rollback / "run-context.json").write_text("{}")

        with self.assertRaises(ValueError):
            self.check(drift)
        self.assertFalse(self.receipt.exists())

    def test_prior_mutation_prevents_capture(self):
        (self.root / "scratch" / "UBF4" / "run-context.json").write_text("{}")
        probe = Mock()
        with self.assertRaises(ValueError):
            self.check(probe)
        probe.assert_not_called()

    def test_wrong_identity_before_first_receipt(self):
        def wrong(*args):
            self.probe(*args)
            path = self.capture / "modules-77.json"
            data = json.loads(path.read_bytes())
            del data["modules"]["vllm.v1.core.b"]
            path.write_text(json.dumps(data))

        with self.assertRaises(ValueError):
            self.check(wrong)
        self.assertFalse(self.receipt.exists())

    def test_uncertain_cleanup_propagates_without_disclosure(self):
        run = Mock(side_effect=SiteUnsafe("SECRET"))
        with self.assertRaises(SiteUnsafe) as err:
            self.check(run)
        self.assertNotIn("SECRET", str(err.exception))
        self.assertFalse(self.receipt.exists())

    def test_failed_profile_not_retried(self):
        run = Mock(side_effect=TrialFailed("SECRET"))
        with self.assertRaises(TrialFailed):
            self.check(run)
        with self.assertRaises(ValueError):
            self.check(run)
        run.assert_called_once()

    def test_validate_saved_checks_every_bundle_part(self):
        row = dict(
            self.verdict,
            label=LABEL,
            turn=1,
            launched=True,
            passed=False,
            control=self.rollback,
            source_sha256=self.meta["source_sha256"],
        )
        with patch.object(audit, "replay", return_value=self.verdict):
            actual = audit.validate_saved(self.root, self.work, row, 1, "UBF4", DEVICE)
            self.assertEqual(actual, self.verdict)
            (self.build / "edited" / fixture.B).write_text("x=99")
            with self.assertRaises(ValueError):
                audit.validate_saved(self.root, self.work, row, 1, "UBF4", DEVICE)
