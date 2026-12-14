"""CPU-only adapter tests using synthetic streams and two pinned checker doubles.

The doubles exercise the subprocess protocol. They do not benchmark a model or
test the independent judge's scoring policy.
"""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import verifier

PRIVATE = "fixture-only-private-value"
DEVICE = "GPU-00000000-0000-0000-0000-000000000000"
TASKS = {"b1": "First", "c": "Candidate", "b2": "Last"}


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def put(path, value):
    path.write_bytes(encoded(value))


def write_trial(root, task, start, scale):
    directory = root / "scratch" / task
    directory.mkdir(parents=True)
    (root / (task + ".control")).write_text(PRIVATE)
    command = [PRIVATE, task]
    context = dict(
        attempt_id=task,
        run_id="run-" + task,
        clock="time.monotonic_ns",
        unit="ns",
        deployment_sha256=sha(encoded({"argv": command})),
    )
    begin = dict(after_ns=start, unobserved=0)
    end = dict(before_ns=start + 5_000_000_000, unobserved=0)
    put(directory / "clean", dict(code=0, start=0, post=0))
    put(directory / "run-context.json", context)
    put(directory / "command.json", command)
    put(directory / "process-begin.json", begin)
    put(directory / "process-end.json", end)
    windows = [dict(warmup=True)]
    # Unequal window lengths distinguish mean window rate from total tokens/time.
    for index, duration in enumerate((1_000_000_000, 500_000_000)):
        left = start + index * 2_000_000_000
        right = left + duration // scale
        ids = [[17, 21, 32], [5, 6, 7]]
        requests = []
        for ordinal, tokens in enumerate(ids):
            first_ms = 10 + index * 20 + ordinal * 10
            events = [
                dict(count=1, at_ns=left + (first_ms + offset) * 1_000_000) for offset in (0, 2, 10)
            ]
            requests.append(
                dict(
                    ordinal=ordinal,
                    status="successful",
                    arrival_ns=left,
                    sent_ns=left + 1,
                    end_ns=events[-1]["at_ns"] + 1_000_000,
                    events=events,
                    completion_tokens=len(tokens),
                    output_sha256=sha(encoded({"token_ids": tokens})),
                )
            )
        seconds = (right - left) / 1e9
        metrics = dict(
            offered_requests=2,
            successful_requests=2,
            failed_requests=0,
            timed_out_requests=0,
            cancelled_requests=0,
            zero_token_requests=0,
            unknown_token_requests=0,
            empty_stream_requests=0,
            coalesced_requests=0,
            output_tokens=6,
            window_s=seconds,
            output_tok_s=6 / seconds,
        )
        window = dict(
            warmup=False,
            start_ns=left,
            end_ns=right,
            run_id=context["run_id"],
            workload_sha256="d" * 64,
            concurrency=2,
            metrics=metrics,
            matched=2,
        )
        raw = dict(clock=context["clock"], start_ns=left, end_ns=right, requests=requests)
        engine = [
            dict(request_decode_time_seconds_count=10, request_decode_time_seconds_sum=1),
            dict(
                request_decode_time_seconds_count=12,
                request_decode_time_seconds_sum=1.02 + index * 0.04,
            ),
        ]
        put(
            directory / f"measure{index}.json",
            dict(window, raw=raw, ids=ids, matches=[True, True], engine=engine),
        )
        windows.append(window)
    processes = [
        dict(role=role, observed_both=True) for role in ("engine", "listener", "resource_tracker")
    ]
    put(
        directory / "summary.json",
        dict(
            schema="infer-live-trial/v1",
            trial_only=True,
            formal=False,
            context=context,
            attempt=task,
            run=context["run_id"],
            processes=processes,
            windows=windows,
            begin_sha256=sha(encoded(begin)),
            end_sha256=sha(encoded(end)),
        ),
    )
    return directory


class BaselineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.directory = write_trial(self.root, "First", 1_000_000_000, 1)

    def inspect(self):
        report = verifier.inspect_baseline(self.root, "First")
        self.assertNotIn(PRIVATE, json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertFalse(report["formal"])
        self.assertFalse(report["acceptance_eligible"])
        return report

    def test_all_measured_windows_excluding_warmup(self):
        report = self.inspect()
        expected = dict(
            status="READY",
            windows=2,
            requests=4,
            output_tokens=12,
            measured_seconds=1.5,
            tps=9,
            aggregate_tps=8,
            min_tps=6,
            max_tps=12,
            ttft_p50_ms=20,
            ttft_p95_ms=40,
            tpot_p95_ms=5,
            itl_p95_ms=8,
            request_p99_ms=51,
        )
        self.assertEqual({key: report[key] for key in expected}, expected)
        self.assertAlmostEqual(report["server_mean_ms"]["request_decode_time"], 20)
        self.assertIsNone(report["server_mean_ms"]["request_prefill_time"])
        for key in ("ids", "raw", "events", "command", "run_id"):
            self.assertNotIn(key, report)

    def test_incomplete_counter_coverage_is_unknown(self):
        path = self.directory / "measure1.json"
        row = json.loads(path.read_bytes())
        row["engine"][1]["request_decode_time_seconds_count"] -= 1
        put(path, row)
        self.assertIsNone(self.inspect()["server_mean_ms"]["request_decode_time"])

    def test_second_window_corruption_cannot_be_skipped(self):
        path = self.directory / "measure1.json"
        original = path.read_bytes()
        for field, value, reason in (
            ("matches", [True, False], "request_conservation"),
            ("ids", [[1, 2, 3], [5, 6, 7]], "invalid_response"),
            ("raw.requests.1.events.1.count", 2, "missing_token_timestamps"),
            ("raw.requests.1.events.1.at_ns", 1, "invalid_timestamps"),
            ("raw.start_ns", 1, "clock_mismatch"),
        ):
            with self.subTest(field=field):
                row = json.loads(original)
                entry = row
                *keys, key = field.split(".")
                for part in keys:
                    entry = entry[int(part) if part.isdigit() else part]
                entry[key] = value
                put(path, row)
                report = self.inspect()
                self.assertEqual(report["status"], "INVALID")
                self.assertEqual(report["reasons"], [reason])
        path.unlink()
        self.assertEqual(self.inspect()["reasons"], ["incomplete_windows"])

    def test_malformed_and_linked_records(self):
        path = self.directory / "clean"
        path.write_text('{"code":1,"code":0,"start":0,"post":0}')
        self.assertEqual(self.inspect()["reasons"], ["duplicate_fields"])
        path.write_text('{"code":0,"start":0,"post":0,"other":NaN}')
        self.assertEqual(self.inspect()["status"], "INVALID")
        link_target = path.rename(self.root / "other")
        path.symlink_to(link_target)
        self.assertEqual(self.inspect()["reasons"], ["missing_or_linked_evidence"])

    def test_run_cleanup_and_process_identity(self):
        for filename, value, reason in (
            ("clean", dict(code=1, start=0, post=0), "run_failed"),
            ("clean", dict(code=0, start=0, post=500), "device_not_released"),
            ("command.json", ["different"], "command_mismatch"),
            ("process-begin.json", dict(after_ns=1, unobserved=0), "process_mismatch"),
        ):
            with self.subTest(reason=reason):
                path = self.directory / filename
                original = path.read_bytes()
                put(path, value)
                self.assertEqual(self.inspect()["reasons"], [reason])
                path.write_bytes(original)


# Both children check their process isolation and the exact argument order.
COMMON = """
import json, os, sys
from pathlib import Path
assert sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode
assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
assert "PILOT_PARENT_MARKER" not in os.environ
case = json.loads(Path("case.json").read_text())
proof = Path("proof-test")
"""
EXTRACT = (
    COMMON
    + """
assert sys.argv[1:] == ["test", "First", "Candidate", "Last", case["device"]]
if case.get("failure"):
    raise ValueError(case["failure"])
for key, data in case["records"].items():
    (proof / (key + ".json")).write_text(json.dumps(data, sort_keys=True, separators=(",", ":")))
(proof / "verdict.json").write_text(json.dumps(case["verdict"]))
sys.exit(case["exit"])
"""
)
JUDGE = (
    COMMON
    + """
assert sys.argv[1:] == ["proof-test/" + k + ".json" for k in ("plan", "b1", "c", "b2")]
print(json.dumps(case.get("replay", case["verdict"])))
sys.exit(case["exit"])
"""
)


class VerificationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name).resolve()
        self.root = project / "artifacts" / "trial"
        build = self.root / "build-test"
        build.mkdir(parents=True)
        source = project / "vllm" / "vllm" / "sample.py"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"x = 1")
        (build / "edited.py").write_bytes(b"x = 2")
        (build / "candidate.patch").write_bytes(b"synthetic diff")
        put(self.root / "test.json", {"response": PRIVATE})
        put(
            build / "build.json",
            dict(
                file="vllm/sample.py",
                base_sha256=sha(source.read_bytes()),
                source_sha256=sha((build / "edited.py").read_bytes()),
                patch_sha256=sha((build / "candidate.patch").read_bytes()),
                response_sha256=sha((self.root / "test.json").read_bytes()),
            ),
        )
        (self.root / "bin").mkdir()
        for name in ("requests", "reference", "queue-plan", "holdout"):
            put(self.root / "bin" / (name + ".json"), [])
        (self.root / "extract.py").write_bytes(EXTRACT.encode())
        (self.root / "judge.py").write_bytes(JUDGE.encode())
        pins = patch.multiple(
            verifier, EXTRACT_SHA256=sha(EXTRACT.encode()), JUDGE_SHA256=sha(JUDGE.encode())
        )
        pins.start()
        self.addCleanup(pins.stop)
        self.records = {"plan": {}}
        runs = {}
        for index, (role, task) in enumerate(TASKS.items(), 1):
            scale = 2 if role == "c" else 1
            directory = write_trial(self.root, task, index * 10_000_000_000, scale)
            raw = {p.name: sha(p.read_bytes()) for p in directory.glob("*.json")}
            self.records[role] = dict(run_id="run-" + task, gpu_uuid=DEVICE, raw_sha256=raw)
            runs[role] = dict(
                tps=9 * scale,
                spread=2 / 3,
                ttft_p95_ms=40,
                tpot_p95_ms=5,
                requests=4,
                tokens=12,
                private=PRIVATE,
            )
        self.verdict = dict(
            status="PASS",
            formal=False,
            acceptance_eligible=False,
            reasons=[],
            judge_sha256=sha(JUDGE.encode()),
            holdout_match=True,
            mismatched_requests=0,
            baseline_tps=9,
            candidate_tps=18,
            speedup=2,
            threshold=1.02,
            baseline_drift=0,
            baseline_spread=2 / 3,
            runs=runs,
            private=PRIVATE,
        )

    def verify(self, code=0, tasks=None, **options):
        if tasks is None:
            tasks = TASKS.values()
        hashes = {k: sha(encoded(v)) for k, v in self.records.items()}
        self.verdict.setdefault("evidence_sha256", hashes)
        put(
            self.root / "case.json",
            dict(records=self.records, verdict=self.verdict, device=DEVICE, exit=code, **options),
        )
        with patch.dict(os.environ, PILOT_PARENT_MARKER=PRIVATE):
            report = verifier.verify(self.root, "test", *tasks, DEVICE)
        self.assertNotIn(PRIVATE, json.dumps(report))
        self.assertNotIn(str(self.root), json.dumps(report))
        self.assertFalse(report["formal"])
        self.assertFalse(report["acceptance_eligible"])
        self.assertEqual(report["passed"], report["status"] == "PASS")
        return report

    def test_two_process_pilot_pass_is_redacted_and_single_use(self):
        report = self.verify()
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["speedup"], 2)
        self.assertEqual(report["runs"]["c"]["tps"], 18)
        self.assertEqual(self.verify()["reasons"], ["proof_already_exists"])

    def test_reject_keeps_performance_and_static_reasons(self):
        self.verdict.update(
            status="REJECT",
            holdout_match=False,
            reasons=["holdout token IDs changed " + PRIVATE, PRIVATE],
        )
        report = self.verify(code=1)
        self.assertEqual(report["status"], "REJECT")
        self.assertEqual(report["reasons"], ["holdout_token_mismatch", "evidence_rejected"])
        self.assertEqual(report["candidate_tps"], 18)

    def test_invalid_evidence_has_no_performance(self):
        self.verdict.update(status="INVALID", reasons=["baseline outputs not repeatable"])
        report = self.verify(code=2)
        self.assertEqual(report["status"], "INVALID")
        self.assertEqual(report["reasons"], ["baseline_not_repeatable"])
        self.assertNotIn("runs", report)

    def test_extraction_traceback_redacted(self):
        report = self.verify(failure=PRIVATE)
        self.assertEqual(report["reasons"], ["extraction_failed"])

    def test_known_extraction_error_maps_to_static_reason(self):
        report = self.verify(failure="different launch or inputs")
        self.assertEqual(report["reasons"], ["workload_mismatch"])

    def test_replay_must_agree(self):
        self.assertEqual(
            self.verify(replay={"error": PRIVATE})["reasons"], ["non_reproducible_verdict"]
        )

    def test_exit_code_must_agree(self):
        self.assertEqual(self.verify(code=1)["reasons"], ["untrusted_verdict"])

    def test_cannot_claim_pass_at_threshold(self):
        self.verdict["speedup"] = self.verdict["threshold"]
        self.assertEqual(self.verify()["reasons"], ["incomplete_pass"])

    def test_raw_hashes_bound_to_trial(self):
        self.records["b2"]["raw_sha256"].pop("measure1.json")
        self.assertEqual(self.verify()["reasons"], ["raw_evidence_changed"])

    def test_proof_hashes_bound_to_verdict(self):
        self.verdict["evidence_sha256"] = {}
        self.assertEqual(self.verify()["reasons"], ["evidence_changed"])

    def test_device_bound_to_trial(self):
        self.records["c"]["gpu_uuid"] = PRIVATE
        self.assertEqual(self.verify()["reasons"], ["unbound_run"])

    def test_recomputes_reported_metrics(self):
        self.verdict["runs"]["b1"]["ttft_p95_ms"] += 1
        self.assertEqual(self.verify()["reasons"], ["metric_mismatch"])

    def test_preflight_checks_precede_extraction(self):
        reused = self.verify(tasks=("First", "Candidate", "First"))
        self.assertEqual(reused["reasons"], ["process_reuse"])
        for name, reason in (
            ("judge.py", "frozen_checker_mismatch"),
            ("extract.py", "frozen_checker_mismatch"),
            ("test.json", "model_response_mismatch"),
            ("build-test/edited.py", "candidate_mismatch"),
            ("build-test/candidate.patch", "patch_mismatch"),
        ):
            with self.subTest(name=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_text(PRIVATE)
                self.assertEqual(self.verify()["reasons"], [reason])
                path.write_bytes(original)
        self.assertFalse((self.root / "proof-test").exists())


if __name__ == "__main__":
    unittest.main()
