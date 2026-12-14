"""Run adaptive dispatch, role projection and replay without live GPUs or API calls."""

import json
import sqlite3
import tempfile
import threading
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import council, nsys_summary, recall
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import save, sha
from agent_framework.pilots.kernel_loop.planner import load


class AdaptiveCouncil(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(tmp).resolve()
        self.path = self.root / "C8"
        root = self.root / "sites" / "one"
        self.site = Site(root, "HOST_DEVICE_CANARY", "F1", "")
        self.file = "vllm/v1/worker/demo.py"
        src = self.root / "vllm" / self.file
        src.parent.mkdir(parents=True)
        src.write_text("def score():\n    return 0\n")
        self.index = {self.file: sha(src)}
        obs = root / "F1"
        obs.mkdir(parents=True)
        (root / "judge.py").write_text("never executed")
        save(obs / "profile.json", {"kernels": [], "pct": {}})
        save(
            obs / "observation.json",
            {
                "inputs": {"judge.py": sha(root / "judge.py")},
                "baseline": "UBF1",
                "profile_sha256": sha(obs / "profile.json"),
            },
        )
        scratch = root / "scratch" / "UBF1"
        scratch.mkdir(parents=True)
        save(
            scratch / "run-context.json",
            {
                "attempt_id": "UBF1",
                "target": "fixture",
                "framework_commit": "stock",
                "workload_sha256": "work",
            },
        )
        db = self.root / "test.sqlite"
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, shortName)")
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(0, 2000, 'demoKernel')")
        self.trace = nsys_summary.summarize(db)
        self.capture = self.enterContext(patch.object(council.nsys_probe, "capture"))
        self.read = self.enterContext(
            patch.object(
                council.nsys_probe,
                "read",
                return_value=dict(self.trace, private="HOST_ONLY_CANARY"),
            )
        )
        self.stats = self.enterContext(patch.object(council, "ResourceMonitor"))
        self.stats.return_value.__enter__.return_value.snapshot.side_effect = self.snapshot
        for module in (council, recall):
            self.enterContext(
                patch.object(module, "inspect_baseline", return_value={"status": "READY", "tps": 1})
            )
        self.enterContext(patch.object(council, "catalog", return_value=self.index))
        self.enterContext(patch.object(council, "complete", side_effect=self.complete))
        self.enterContext(
            patch.object(council, "prebuild", side_effect=lambda job, *_: (*job, None))
        )
        self.enterContext(patch.object(council, "evaluate", side_effect=self.evaluate))
        self.directors = {}
        self.workers = []
        self.queued = threading.Event()
        self.extra = threading.Event()
        self.measured = False
        self.failed = set()
        self.finished = 0

    def snapshot(self):
        # After the first device receipt the monitor has enough samples.
        if self.finished == 0:
            return {
                "ready": False,
                "window_s": 60,
                "interval_s": 1,
                "sites": [
                    {"site": 0, "state": "unavailable", "age_s": None, "samples": 0, "missed": 1}
                ],
            }
        return {
            "ready": True,
            "window_s": 60,
            "interval_s": 1,
            "sites": [
                {
                    "site": 0,
                    "state": "ready",
                    "age_s": 0,
                    "samples": 3,
                    "missed": 0,
                    "gpu_pct": {"now": 20, "avg": 20, "p90": 20},
                    "used_mib": {"now": 500, "avg": 500, "p90": 500},
                    "total_mib": 1000,
                    "mem_active_pct": None,
                    "power_w": None,
                    "temp_c": None,
                    "sm_mhz": None,
                    "idle_pct": 0,
                    "busy_pct": 0,
                }
            ],
        }

    def complete(self, config, prompt, out):
        for private in (self.site.device, "HOST_ONLY_CANARY"):
            self.assertNotIn(private, prompt)
        role_data = prompt.partition("skill_sha256=")[2]
        payload = json.loads(next(line for line in role_data.splitlines() if line.startswith("{")))
        if self.failed.intersection((out.name, out.parent.name)):
            if out.name == "director1-extra":
                self.extra.set()
            raise council.TransportError("HOST_ONLY_CANARY")
        if out.name.startswith("director"):
            self.directors[out.name] = payload
            if "consultation" in payload:
                self.extra.set()
            reply = {
                "action": "brainstorm",
                "parents": ["root"],
                "count": payload["slots"],
                "instructions": "group " + out.name,
                "reason": "fixture",
            }
            if self.measured and out.name == "director2":
                # Only after the first wave seals do its new parents become eligible.
                reply.update(action="continue", parents=payload["stage"]["measured"][:1])
        else:
            self.workers.append(payload)
            if out.name == "round1-call1":
                reply = {"action": "read", "files": [self.file]}
            else:
                reply = {
                    "action": "edit",
                    "file": self.file,
                    "edits": [{"old": "return 0", "new": "return 1"}],
                }
            reply.update(diagnosis="fixture", rationale="unit test")
        text = json.dumps(reply)
        save(out / "proposal.json", {"text": text})
        return text

    def evaluate(self, site, item):
        key, work, decision, _ = item
        self.assertEqual(decision["action"], "edit")
        if self.measured:
            if self.finished == 0:
                self.assertTrue(self.queued.wait(8))
            if self.finished == 1:
                self.assertTrue(self.extra.wait(8))
            proof = site.root / ("proof-" + key)
            proof.mkdir()
            row = {
                "status": "REJECT",
                "label": key,
                "reasons": ["insufficient_speedup"],
                "baseline_tps": 1,
                "candidate_tps": 1,
                "speedup": 1,
                "threshold": 1.02,
            }
            save(proof / "verdict.json", row)
        else:
            row = {"status": "INVALID", "reasons": ["site_trial_failed"]}
        self.finished += 1
        return key, work, decision, site.root, row

    def exercise(self, *, nsys="N1", adaptive=False, memory=False):
        with redirect_stdout(StringIO()):
            council.run(
                self.path,
                [self.site],
                self.root / "cfg",
                [],
                2,
                7,
                reserve=1,
                lookahead=2,
                memory=memory,
                nsys=nsys,
                adaptive=adaptive,
            )
        return load(self.path / "summary.json")

    def replay(self):
        return recall.read_council(self.path, [self.site], self.index)

    def test_nsight_evidence_reaches_both_roles_and_invalid_runs_cannot_refill(self):
        result = self.exercise()
        self.capture.assert_called_once_with(self.site.root, "N1", "F1")
        self.stats.assert_called_once_with([self.site.device])
        self.assertEqual(result["used"], 7)
        self.assertEqual(result["termination"], "budget")
        self.assertEqual([s["slots"] for s in self.directors.values()], [3, 2, 2])
        self.assertEqual(self.directors["director1"]["pacing"]["held"], 3)
        self.assertEqual(self.directors["director2"]["pacing"]["hardware_state"], "light")
        for data in self.directors.values():
            self.assertIn("hardware", data)
            self.assertNotIn("consultation", data)
            self.assertEqual(data["nsight"], [self.trace])
        self.assertEqual(len(self.workers), 14)
        for data in self.workers:
            self.assertEqual(data["nsight"], [self.trace])
            self.assertFalse({"hardware", "nodes", "pacing"}.intersection(data))
        self.assertEqual(self.replay()[0]["used"], 7)
        self.stats.assert_called_once()
        self.read.assert_called_with(self.site.root, "N1", "F1", self.site.device)
        for folder, field in (
            ("director1", "snapshot.json"),
            ("C800001", "lineage.json"),
            ("", "nsight.json"),
        ):
            with self.subTest(folder=folder):
                file = self.path / folder / field
                raw = file.read_bytes()
                data = load(file)
                evidence = data.get("brief", data).get("nsight", data.get("sites"))
                evidence[0]["num_kernels"] += 1
                file.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    self.replay()
                file.write_bytes(raw)
        self.assertEqual(self.replay()[0]["used"], 7)
        self.read.return_value = dict(self.trace, num_kernels=42)
        with self.assertRaises(ValueError):
            self.replay()

    def test_no_model_calls_or_fallback_if_requested_trace_is_incomplete(self):
        self.read.return_value = {"source": "nsys"}
        with self.assertRaises(ValueError):
            self.exercise()
        self.assertFalse(self.directors or self.workers)
        self.stats.assert_not_called()

    def measured_run(self):
        self.measured = True
        queued = set()
        original = council.event

        def event(folder, name, **fields):
            original(folder, name, **fields)
            if name == "queued":
                queued.add(fields["node"])
                if len(queued) == 3:
                    self.queued.set()

        def verdict(root, key):
            return load(root / ("proof-" + key) / "verdict.json")

        # Isolate physical evidence only. The journal, ledger, role validation,
        # worker handoffs, resource decisions and prefix reconstruction are real.
        with (
            patch.object(council, "event", side_effect=event),
            patch.object(council, "replay", side_effect=verdict),
            patch.object(council, "patch_record", return_value={"sha256": "d" * 64}),
        ):
            return self.exercise(nsys=None, adaptive=True)

    def test_rolling_recomputes_new_caps_against_verified_prefix(self):
        result = self.measured_run()
        self.capture.assert_not_called()
        self.read.assert_not_called()
        self.assertEqual(result["used"], 7)
        self.assertEqual(self.finished, 7)
        self.assertEqual(result["costs"]["calls"], 18)
        self.assertEqual(self.directors["director1"]["pacing"]["hardware_state"], "unknown")
        extra = self.directors["director1-extra"]
        self.assertEqual(extra["queue"]["target"], 1)
        self.assertEqual(extra["pacing"]["hardware_state"], "light")
        self.assertEqual(extra["pacing"]["valid"], 1)
        self.assertEqual(extra["pacing"]["queued"], 2)
        self.assertEqual(extra["progress"][0]["REJECT"], 1)
        self.assertEqual(self.directors["director2"]["remaining"], 3)
        self.assertFalse(extra["stage"]["measured"])
        measured = self.directors["director2"]["stage"]["measured"]
        self.assertEqual(len(measured), 4)
        self.assertTrue(any(w["parents"] == measured[:1] for w in self.workers))
        self.assertFalse(any("nsight" in p for p in self.workers))
        self.assertIsNone(recall._guidance(self.path, [self.site]))
        data, own = recall._sealed(self.path)
        self.assertIn("d1-x1", recall._orders(self.path, data, own, self.index))

        # Both the sealed completion prefix and the snapshot digest independently
        # reject the discrepancy.
        file = self.path / "director1-extra" / "snapshot.json"
        snapshot = load(file)
        snapshot["pacing"]["valid"] = 0
        file.write_text(json.dumps(snapshot))
        with self.assertRaises(ValueError):
            recall._orders(self.path, data, own, self.index)
        with self.assertRaises(ValueError):
            recall._guidance(self.path, [self.site])

    def test_failed_worker_never_counts_as_a_device_receipt(self):
        self.failed.add("C800001")
        result = self.measured_run()
        self.assertEqual(self.finished, 6)
        self.assertEqual(result["costs"]["calls"], 17)
        extra = self.directors["director1-extra"]["pacing"]
        self.assertEqual(extra["completed"], 2)
        self.assertEqual(extra["device_results"], 1)
        self.assertEqual(extra["valid"], 1)
        data, own = recall._sealed(self.path)
        self.assertIn("d1-x1", recall._orders(self.path, data, own, self.index))
        self.assertEqual(
            load(self.path / "C800001" / "outcome.json")["reasons"], ["provider_request_failed"]
        )

    def test_failed_supplement_is_recorded_without_an_approval_or_retry(self):
        self.failed.add("director1-extra")
        result = self.measured_run()
        self.assertEqual(result["termination"], "budget")
        self.assertEqual(result["used"], 7)
        self.assertEqual(self.finished, 7)
        self.assertEqual(self.directors["director2"]["remaining"], 4)
        self.assertEqual(result["costs"]["calls"], 18)
        self.assertIn("director1-extra", result["guidance"]["snapshots"])
        self.assertIsNone(recall._guidance(self.path, [self.site]))
        data, own = recall._sealed(self.path)
        self.assertNotIn("d1-x1", recall._orders(self.path, data, own, self.index))
        journal = (self.path / "journal.jsonl").read_text()
        self.assertEqual(journal.count("supplement.skipped"), 1)
        self.assertNotIn("HOST_ONLY_CANARY", journal)

    def test_cannot_drop_bindings_or_replace_both_sample_and_summary_hash(self):
        # This mode has no Nsight evidence to incidentally prevent a downgrade.
        summary = self.exercise(nsys=None, adaptive=True)
        self.assertEqual(self.replay()[0]["used"], 7)
        file = self.path / "summary.json"
        legacy = dict(summary)
        del legacy["guidance"]
        file.write_text(json.dumps(legacy))
        with self.assertRaises(ValueError):
            self.replay()

        path = self.path / "director2" / "snapshot.json"
        snapshot = load(path)
        snapshot["hardware"]["sites"][0]["gpu_pct"]["avg"] = 25
        path.write_text(json.dumps(snapshot))
        # Remain in the same pressure band. Only the original journal exposes this.
        summary["guidance"]["snapshots"]["director2"] = sha(path)
        file.write_text(json.dumps(summary))
        with self.assertRaises(ValueError):
            self.replay()

    def test_uninstrumented_archive_can_still_be_read_without_sampling(self):
        summary = self.exercise(nsys=None)
        self.assertNotIn("guidance", summary)
        self.assertFalse(any("pacing" in p for p in self.directors.values()))
        self.assertEqual(self.replay()[0]["used"], 7)
        self.stats.assert_not_called()
        self.read.assert_not_called()

    def test_director_failure_preserves_completed_wave_for_read_only_audit(self):
        self.failed.add("director2")
        with patch.object(council.Library, "publish") as publish:
            result = self.exercise(nsys=None, adaptive=True, memory=True)
        publish.assert_not_called()
        self.assertEqual(result["termination"], "director_failed")
        self.assertEqual(result["used"], 3)
        self.assertEqual(result["costs"]["calls"], 8)
        self.assertEqual(self.finished, 3)
        self.assertEqual(self.replay()[0]["used"], 3)
        journal = (self.path / "journal.jsonl").read_text()
        errors = [
            v for v in map(json.loads, journal.splitlines()) if v["event"] == "director.failed"
        ]
        self.assertEqual([v["reason"] for v in errors], ["TransportError"])
        self.assertNotIn("HOST_ONLY_CANARY", journal)
        self.assertFalse((self.path / "director3").exists())
        # Read-only replay does not grant explicit import into a later run.
        sibling = self.root / "C9"
        sibling.mkdir(mode=0o700)
        inputs = load(self.site.root / "F1" / "observation.json")["inputs"]
        with self.assertRaisesRegex(ValueError, "requested council history"):
            council.Library(sibling, [self.site], inputs, self.index, True, recall=["C8"])
        (self.path / "journal.jsonl").write_text(
            journal.replace("director.failed", "director.request")
        )
        with self.assertRaises(ValueError):
            self.replay()

    def test_initial_capacity_timeout_spends_no_calls_and_reserves_no_work(self):
        with patch.object(
            council, "capacity", side_effect=council.CapacityTimeout("HOST_ONLY_CANARY")
        ):
            result = self.exercise(nsys=None, adaptive=True)
        self.assertEqual(result["termination"], "director_failed")
        self.assertEqual(result["costs"]["calls"], 0)
        self.assertFalse(self.directors or self.workers)
        self.assertEqual(self.replay()[0]["used"], 0)

    def test_malformed_director_reply_is_charged_once_without_reusing_it(self):
        def malformed(_, prompt, out):
            save(out / "proposal.json", {"text": "[]"})  # Not valid for an opening request.
            return "[]"

        with patch.object(council, "complete", side_effect=malformed) as transport:
            result = self.exercise(nsys=None, adaptive=True)
        transport.assert_called_once()
        self.assertEqual(result["termination"], "director_failed")
        self.assertEqual(result["costs"]["calls"], 1)
        self.assertEqual(self.replay()[0]["used"], 0)
