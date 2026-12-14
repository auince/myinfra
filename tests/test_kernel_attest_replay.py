"""Synthetic leases, process snapshots, sealed artifacts and gzipped Kineto events."""

import gzip
import hashlib
import json
import unittest
from unittest.mock import patch

import test_kernel_attest_node as fixture

from agent_framework.pilots.kernel_loop import attest, coverage
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import save, sha
from agent_framework.pilots.kernel_loop.verifier import _digest


def _load(path):
    return json.loads(path.read_bytes())


def _put(path, data):
    path.write_text(json.dumps(data))


class Replay(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.NodeAttestation()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.journal = f.work / "journal.jsonl"
        first = _load(self.journal)
        self.journal.write_text(json.dumps(dict(first, ts_ns=1)) + "\n")
        self.outcome = f.work / "outcome.json"
        self.trace = f.capture / "prof/trace.pt.trace.json.gz"
        self.pid = 77
        self.instance = "probe-instance"
        self.trace_pid = 77
        for i, (role, task) in enumerate(zip(("b1", "c", "b2"), first["ids"], strict=True)):
            pid = 50 + i
            folder = f.root / "scratch" / task
            self.process(folder, pid, task)
            proof = f.proof / (role + ".json")
            _put(
                proof,
                dict(
                    _load(proof),
                    pid=pid,
                    instance=task,
                    raw_sha256={p.name: sha(p) for p in folder.glob("*.json")},
                ),
            )
            f.verdict["evidence_sha256"][role] = sha(proof)

    def process(self, folder, pid, instance):
        ctx = _load(folder / "run-context.json")
        cmd = ["private-launch"]
        save(folder / "command.json", cmd)
        ctx.update(clock="time.monotonic_ns", unit="ns", deployment_sha256=_digest({"argv": cmd}))
        _put(folder / "run-context.json", ctx)
        lease = int((folder / "lease").read_text())
        role = {
            "pid": pid,
            "instance": instance,
            "role": "engine",
            "loaded": {"vllm_sha": ctx["framework_commit"]},
        }
        for phase, t in (("begin", 1), ("end", 16)):
            _put(
                folder / ("process-" + phase + ".json"),
                dict(
                    ctx,
                    before_ns=lease + t,
                    after_ns=lease + t + 1,
                    processes=[role],
                    unobserved=[],
                ),
            )

    def generate(self, root, task, repo):
        self.f.probe(root, task, repo)
        self.process(self.f.capture, self.pid, self.instance)
        listing = self.f.capture / "modules-77.json"
        loaded = _load(listing)
        listing.unlink()
        save(self.f.capture / f"modules-{self.pid}.json", dict(loaded, instance=self.instance))
        with gzip.open(self.trace) as source:
            doc = json.load(source)
        for event in doc["traceEvents"]:
            event["pid"] = 0
        doc["traceEvents"].append({"name": "process_name", "ph": "M", "pid": self.trace_pid})
        with gzip.open(self.trace, "wt") as stream:
            json.dump(doc, stream)

    def seal(self):
        f = self.f
        probe = f.check(self.generate)
        objects = attest.artifacts(f.root, "UC" + fixture.LABEL.upper(), fixture.LABEL)
        save(
            self.outcome,
            dict(
                f.verdict,
                kernel_probe=probe,
                artifacts=objects,
                label=fixture.LABEL,
                formal=False,
                acceptance_eligible=False,
                launched=True,
                source_sha256=f.meta["source_sha256"],
            ),
        )
        return probe

    def replay(self):
        return attest.replay_node(self.f.root, self.f.work, fixture.LABEL)

    def council(self):
        n = {"node_id": fixture.LABEL, "status": "REJECT"}
        site = Site(self.f.root, fixture.DEVICE, "F4", "UBF4")
        with (
            patch.object(coverage, "_index", return_value={}),
            patch.object(
                coverage, "read_council", return_value=({"nodes": [n]}, {fixture.LABEL: {}})
            ),
        ):
            return coverage._replay(self.f.work.parent, [site], [n], [n])

    def test_direct_replay_does_not_launch_or_write(self):
        expected = self.seal()
        f = self.f
        f.replay.reset_mock()

        def snapshot():
            return {p: sha(p) for p in f.root.parents[1].rglob("*") if p.is_file()}

        before = snapshot()
        with (
            patch.object(attest, "launch", side_effect=AssertionError),
            patch.object(attest, "event", side_effect=AssertionError),
        ):
            result = self.replay()
        f.replay.assert_called_once_with(f.root, fixture.LABEL)
        self.assertEqual(result, expected)
        self.assertEqual(result["invocations"], 3)
        self.assertEqual(snapshot(), before)
        for key in (fixture.LABEL, fixture.DEVICE, "fresh", "private-launch"):
            self.assertNotIn(key, json.dumps(result))
        report = self.council()
        self.assertEqual(report["kernel_replay"], "replayed")
        self.assertEqual(report["objects_and_traces"]["trace_hit"], 1)

    def test_exact_names_avoid_false_positive_at_display_cutoff(self):
        self.f.kernels = ["q" * 144 + " fresh_suffix", "q" * 200 + " separate()"]
        probe = self.seal()
        self.assertEqual(self.replay(), probe)
        self.assertEqual((probe["symbols"], probe["matched"], probe["invocations"]), (2, 1, 1))
        counts = _load(self.f.receipt)["counts"]

        self.assertEqual(counts[hashlib.sha256(b"fresh").hexdigest()], 0)

    def test_valid_recording_with_no_hits_remains_unmatched(self):
        self.f.kernels = ["fresh_suffix"]
        self.seal()
        self.assertEqual(self.replay()["state"], "unmatched")
        report = self.council()
        self.assertEqual(report["objects_and_traces"]["trace_hit"], 0)
        self.assertEqual(report["objects_and_traces"]["trace_miss"], 1)

    def test_measured_engine_pid_cannot_reappear_in_trace(self):
        self.pid = self.trace_pid = 51
        self.seal()
        with self.assertRaisesRegex(ValueError, "^invalid kernel replay$"):
            self.replay()

    def test_measured_instance_cannot_be_reused_with_new_pid(self):
        self.instance = self.f.rollback
        self.seal()
        with self.assertRaises(ValueError):
            self.replay()

    def test_different_end_engine_and_mismatched_commit_or_context(self):
        self.seal()
        path = self.f.capture / "process-end.json"
        original = path.read_bytes()
        for kind in ("engine", "commit", "clock", "deployment"):
            with self.subTest(change=kind):
                record = json.loads(original)
                if kind == "engine":
                    record["processes"][0]["instance"] = "replacement"
                elif kind == "commit":
                    record["processes"][0]["loaded"]["vllm_sha"] = self.f.meta["base"]
                elif kind == "clock":
                    record["before_ns"] = 301
                else:
                    record["deployment_sha256"] = "changed"
                _put(path, record)
                with self.assertRaises(ValueError):
                    attest.kernel_capture._engine(
                        self.f.root, fixture.TASK, fixture.DEVICE, self.f.meta["commit"]
                    )

    def test_matching_gpu_name_without_matching_host_process_fails(self):
        self.trace_pid = 9999
        self.seal()
        with self.assertRaises(ValueError):
            self.replay()
        with self.assertRaises(ValueError):
            self.council()

    def test_rehashing_a_forged_receipt_does_not_replace_original_trace(self):
        self.seal()
        snapshots = {
            path: path.read_bytes()
            for path in (self.f.receipt, self.outcome, self.journal, self.trace)
        }
        for attack in ("version", "counts", "trace"):
            with self.subTest(attack=attack):
                for path, original in snapshots.items():
                    path.write_bytes(original)
                receipt = _load(self.f.receipt)
                row = _load(self.outcome)
                if attack == "version":
                    receipt["version"] = True
                elif attack == "counts":
                    receipt["counts"] = {k: 900 for k in receipt["counts"]}
                    row["kernel_probe"]["invocations"] = 1800
                else:
                    with gzip.open(self.trace, "wt") as stream:
                        json.dump(
                            {
                                "traceEvents": [
                                    {
                                        "cat": "kernel",
                                        "ph": "X",
                                        "name": "fresh_suffix",
                                        "pid": 0,
                                        "dur": 1,
                                    },
                                    {"name": "process_name", "ph": "M", "pid": self.pid},
                                ]
                            },
                            stream,
                        )
                    row["kernel_probe"]["trace_sha256"] = receipt["trace_sha256"] = sha(self.trace)
                _put(self.f.receipt, receipt)
                row["kernel_probe"]["receipt_sha256"] = sha(self.f.receipt)
                _put(self.outcome, row)
                lines = list(map(json.loads, self.journal.read_text().splitlines()))
                lines[-1]["receipt"] = sha(self.f.receipt)
                self.journal.write_text("".join(json.dumps(r) + "\n" for r in lines))
                with self.assertRaises(ValueError):
                    self.replay()

    def test_no_probe_no_replay_and_orphan_receipt_rejected(self):
        self.seal()
        row = _load(self.outcome)
        del row["kernel_probe"]
        _put(self.outcome, row)
        with self.assertRaises(ValueError):
            self.replay()
        with self.assertRaises(ValueError):
            self.council()
        self.f.receipt.unlink()
        report = self.council()
        self.assertEqual(report["kernel_replay"], "incomplete")
        self.assertEqual(report["objects_and_traces"]["trace_missing"], 1)
        self.assertEqual(report["objects_and_traces"]["trace"], 0)

    def test_missing_or_changed_files_not_recovered_by_execution(self):
        self.seal()
        f = self.f
        for path in [
            f.receipt,
            self.trace,
            self.journal,
            self.outcome,
            f.capture / "process-end.json",
            f.capture / "modules-77.json",
            f.capture / "clean",
            f.proof / "b2.json",
        ]:
            with self.subTest(file=path.name):
                original = path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(ValueError, "^invalid kernel replay$"):
                    self.replay()
                self.assertFalse(path.exists())
                path.write_bytes(original)
        f.verdict["status"] = "PASS"
        with self.assertRaises(ValueError):
            self.replay()

    def test_duplicate_or_missing_closure_marker_fails(self):
        self.seal()
        lines = self.journal.read_text().splitlines(keepends=True)
        for order in (lines[:-1], lines + [lines[-1]], list(reversed(lines))):
            self.journal.write_text("".join(order))
            with self.assertRaises(ValueError):
                self.replay()
