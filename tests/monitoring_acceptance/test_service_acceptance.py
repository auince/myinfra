"""End-to-end HTTP acceptance tests against local loopback mock or external service."""

from __future__ import annotations

from contextlib import closing
import hashlib
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from typing import Dict

if __package__:
    from .mock_server import MockDataStore, MockMonitoringServer
    from .replay_adapter import adapt_replay_bundle
    from .verify_service import run_http_acceptance
else:
    _DIR = str(Path(__file__).resolve().parent)
    if _DIR not in sys.path:
        sys.path.insert(0, _DIR)
    from mock_server import MockDataStore, MockMonitoringServer
    from replay_adapter import adapt_replay_bundle
    from verify_service import run_http_acceptance


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
API_DIR = Path(__file__).resolve().parents[2] / "agent_framework" / "monitoring"


def _snapshot_fixture_hashes() -> Dict[str, str]:
    digests: Dict[str, str] = {}
    for p in sorted(FIXTURES_DIR.iterdir()):
        if p.is_file():
            digests[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digests


class ServiceAcceptanceTests(unittest.TestCase):
    """Verify full read-only HTTP contract over loopback and zero disk mutation."""

    def test_mock_server_full_acceptance_and_zero_disk_writes(self) -> None:
        before_hashes = _snapshot_fixture_hashes()
        with MockMonitoringServer(host="127.0.0.1", port=0) as srv:
            report = run_http_acceptance(
                srv.base_url,
                mode_label="UNITTEST_SELF_TEST (simulated/replay mock)",
                timeout=5.0,
                allow_missing_410_sample=False,
            )
        after_hashes = _snapshot_fixture_hashes()

        self.assertEqual(before_hashes, after_hashes, "Read-only HTTP sweep modified fixture files")
        self.assertTrue(report["passed"], f"Mock acceptance failures: {report}")
        self.assertEqual(report["summary"], {"pass": 10, "fail": 0, "skip": 0})
        self.assertEqual(report["observed_data_kinds"], ["replay", "simulated"])
        checks_by_name = {c["name"]: c["status"] for c in report["checks"]}
        self.assertEqual(checks_by_name["task_grouped_homepage_and_pagination"], "PASS")
        self.assertEqual(checks_by_name["task_rounds_expansion_and_drilldown"], "PASS")

    @unittest.skipUnless(API_DIR.is_dir(), "Requires the monitoring backend from #33")
    def test_in_tree_backend_and_retained_history_over_http(self) -> None:
        from agent_framework.monitoring import importer
        from agent_framework.monitoring.server import MonitoringHTTPServer

        sample = API_DIR / "examples" / "simulated-v0.jsonl"
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "simulated.sqlite"
            importer.import_jsonl(database, sample, "simulated", "demo-v0")
            for expired in (False, True):
                with self.subTest(expired=expired):
                    if expired:
                        # Simulate retention only on this private fixture before serving.
                        with closing(sqlite3.connect(database)) as connection, connection:
                            deleted = connection.execute(
                                "DELETE FROM events WHERE run_id='R7' AND attempt_id='A2' AND seq<3"
                            )
                            self.assertEqual(deleted.rowcount, 2)
                    before = hashlib.sha256(database.read_bytes()).hexdigest()
                    with MonitoringHTTPServer(database, port=0, as_of="2026-12-12T08:05:12Z") as server:
                        thread = threading.Thread(target=server.serve_forever, args=(0.01,))
                        thread.start()
                        try:
                            report = run_http_acceptance(
                                f"http://127.0.0.1:{server.server_port}",
                                mode_label="IN_TREE_SIMULATED",
                                allow_missing_410_sample=not expired,
                            )
                        finally:
                            server.shutdown()
                            thread.join()
                    self.assertEqual(hashlib.sha256(database.read_bytes()).hexdigest(), before)
                    self.assertEqual(report["observed_data_kinds"], ["simulated"])
                    self.assertEqual(report["summary"],
                                     {"pass": 10 if expired else 9, "fail": 0, "skip": 0 if expired else 1},
                                     report["checks"])
                    checks = {item["name"]: item["status"] for item in report["checks"]}
                    self.assertEqual(checks["expired_cursor_410_recovery"], "PASS" if expired else "SKIP")

    def test_synthetic_adapted_replay_bundle_over_loopback_http(self) -> None:
        synthetic_bundle = {
            "schema_version": "v0",
            "data_kind": "replay",
            "acceptance_eligible": False,
            "runs_list": {
                "schema_version": "v0",
                "data_kind": "replay",
                "items": [
                    {
                        "run_id": "SYN_HTTP_OLDER",
                        "attempt_id": "att-old",
                        "type": "inference",
                        "model": "YOLO26n",
                        "modality": "vision",
                        "mode": "trial_batch",
                        "status": "succeeded",
                        "phase": "bcb_completed",
                        "gpu_ids": ["GPU-00000000-0000-0000-0000-000000000002"],
                        "started_at": "2026-12-10T01:00:00Z",
                        "updated_at": "2026-12-10T01:05:00Z",
                        "finished_at": "2026-12-10T01:05:00Z",
                        "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                        "freshness": "ended",
                        "last_sample_at": "2026-12-10T01:05:00Z",
                        "optimization_result": "failed",
                        "failure_reason": "speedup 0.91 must exceed 1.02",
                    },
                    {
                        "run_id": "SYN_HTTP_NEWER",
                        "attempt_id": "att-new",
                        "type": "inference",
                        "model": "Qwen3-4B",
                        "modality": "text",
                        "mode": "trial_batch",
                        "status": "succeeded",
                        "phase": "holdout_verified",
                        "gpu_ids": [0],
                        "started_at": "2026-12-10T01:10:00Z",
                        "updated_at": "2026-12-10T01:15:00Z",
                        "finished_at": "2026-12-10T01:15:00Z",
                        "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                        "freshness": "ended",
                        "last_sample_at": "2026-12-10T01:15:00Z",
                        "optimization_result": "passed",
                        "failure_reason": None,
                    },
                ],
                "next_cursor": None,
            },
            "run_details": {
                "SYN_HTTP_OLDER": {
                    "schema_version": "v0",
                    "data_kind": "replay",
                    "selected_attempt_id": "att-old",
                    "summary": {
                        "run_id": "SYN_HTTP_OLDER",
                        "attempt_id": "att-old",
                        "type": "inference",
                        "model": "YOLO26n",
                        "modality": "vision",
                        "mode": "trial_batch",
                        "status": "succeeded",
                        "phase": "bcb_completed",
                        "gpu_ids": ["GPU-00000000-0000-0000-0000-000000000002"],
                        "started_at": "2026-12-10T01:00:00Z",
                        "updated_at": "2026-12-10T01:05:00Z",
                        "finished_at": "2026-12-10T01:05:00Z",
                        "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                        "freshness": "ended",
                        "last_sample_at": "2026-12-10T01:05:00Z",
                        "optimization_result": "failed",
                        "failure_reason": "speedup 0.91 must exceed 1.02",
                    },
                    "attempts": [{"attempt_id": "att-old", "status": "succeeded", "last_seq": 2, "resumed_from": None}],
                    "selected": {"attempt_id": "att-old", "last_seq": 2, "resumed_from": None},
                    "final_result": {"optimization_result": "failed", "raw_verdict": "REJECT"},
                },
                "SYN_HTTP_NEWER": {
                    "schema_version": "v0",
                    "data_kind": "replay",
                    "selected_attempt_id": "att-new",
                    "summary": {
                        "run_id": "SYN_HTTP_NEWER",
                        "attempt_id": "att-new",
                        "type": "inference",
                        "model": "Qwen3-4B",
                        "modality": "text",
                        "mode": "trial_batch",
                        "status": "succeeded",
                        "phase": "holdout_verified",
                        "gpu_ids": [0],
                        "started_at": "2026-12-10T01:10:00Z",
                        "updated_at": "2026-12-10T01:15:00Z",
                        "finished_at": "2026-12-10T01:15:00Z",
                        "progress": {"current": 3, "total": 3, "unit": "bcb_legs"},
                        "freshness": "ended",
                        "last_sample_at": "2026-12-10T01:15:00Z",
                        "optimization_result": "passed",
                        "failure_reason": None,
                    },
                    "attempts": [{"attempt_id": "att-new", "status": "succeeded", "last_seq": 2, "resumed_from": None}],
                    "selected": {"attempt_id": "att-new", "last_seq": 2, "resumed_from": None},
                    "final_result": {"optimization_result": "passed", "raw_verdict": "PASS"},
                },
            },
            "attempt_events": {
                "SYN_HTTP_OLDER/att-old": {
                    "schema_version": "v0",
                    "data_kind": "replay",
                    "first_available_seq": 1,
                    "last_seq": 2,
                    "next_after_seq": 2,
                    "has_more": False,
                    "sealed": True,
                    "events": [
                        {
                            "run_id": "SYN_HTTP_OLDER",
                            "attempt_id": "att-old",
                            "seq": 1,
                            "timestamp_utc": "2026-12-10T01:02:00Z",
                            "source": "syn_replay",
                            "kind": "metric",
                            "metric": "batch_latency_ms",
                            "value": 7.1,
                            "unit": "ms",
                            "phase": "bcb_c",
                            "timing_scope": "gpu_forward",
                        },
                        {
                            "run_id": "SYN_HTTP_OLDER",
                            "attempt_id": "att-old",
                            "seq": 2,
                            "timestamp_utc": "2026-12-10T01:05:00Z",
                            "source": "syn_replay",
                            "kind": "status",
                            "status": "succeeded",
                            "phase": "bcb_completed",
                        },
                    ],
                },
                "SYN_HTTP_NEWER/att-new": {
                    "schema_version": "v0",
                    "data_kind": "replay",
                    "first_available_seq": 1,
                    "last_seq": 2,
                    "next_after_seq": 2,
                    "has_more": False,
                    "sealed": True,
                    "events": [
                        {
                            "run_id": "SYN_HTTP_NEWER",
                            "attempt_id": "att-new",
                            "seq": 1,
                            "timestamp_utc": "2026-12-10T01:12:00Z",
                            "source": "syn_replay",
                            "kind": "metric",
                            "metric": "batch_latency_ms",
                            "value": 520.0,
                            "unit": "ms",
                            "phase": "bcb_c",
                            "timing_scope": "offline_batch",
                        },
                        {
                            "run_id": "SYN_HTTP_NEWER",
                            "attempt_id": "att-new",
                            "seq": 2,
                            "timestamp_utc": "2026-12-10T01:15:00Z",
                            "source": "syn_replay",
                            "kind": "status",
                            "status": "succeeded",
                            "phase": "holdout_verified",
                        },
                    ],
                },
            },
        }
        adapted = adapt_replay_bundle(synthetic_bundle)
        store = MockDataStore.from_adapted_replay_bundle(adapted.adapted_bundle)
        with MockMonitoringServer(store, host="127.0.0.1", port=0) as srv:
            report = run_http_acceptance(
                srv.base_url,
                mode_label="SYNTHETIC_REPLAY_HTTP",
                timeout=5.0,
                allow_missing_410_sample=True,
            )
        self.assertTrue(report["passed"], f"Adapted replay HTTP failures: {report}")
        self.assertEqual(report["summary"]["fail"], 0)
        self.assertEqual(report["observed_data_kinds"], ["replay"])

    @unittest.skipUnless(
        os.environ.get("MONITORING_BASE_URL"),
        "Set MONITORING_BASE_URL (e.g. http://127.0.0.1:8000) to verify an external local service.",
    )
    def test_external_local_service(self) -> None:
        base_url = os.environ["MONITORING_BASE_URL"]
        report = run_http_acceptance(
            base_url,
            mode_label="EXTERNAL_LOCAL_SERVICE",
            timeout=5.0,
            allow_missing_410_sample=True,
        )
        self.assertTrue(report["passed"], f"External service acceptance failures: {report}")
