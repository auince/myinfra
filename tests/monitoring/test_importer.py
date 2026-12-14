import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from agent_framework.monitoring import importer, query as read_model, schema, store


AT = "2026-12-12T08:00:00Z"
LATER = "2026-12-12T08:01:00Z"


def header(run="test-run", attempt="old", ordinal=1, **overrides):
    return dict({
        "record": "attempt", "run_id": run, "attempt_id": attempt, "ordinal": ordinal,
        "type": "training", "model": "Unit-demo", "modality": "text", "mode": "training",
        "status": "running", "phase": "train", "updated_at": AT,
        "progress": {"current": 1, "total": None, "unit": "step"},
    }, **overrides)


def event(attempt="old", key="sample", **overrides):
    return dict({
        "record": "event", "run_id": "test-run", "attempt_id": attempt, "source": "trainer",
        "source_event_id": key, "kind": "metric", "metric": "loss", "phase": "train", "unit": "1",
        "timestamp_utc": LATER, "global_step": 1, "value": 0.2,
    }, **overrides)


def envelope(**body):
    return dict(body, data_kind="replay", schema_version="v0")


def package(events=(), *, first=1, last=None, sealed=False, historical=False):
    summary = header(attempt="new", ordinal=2, gpu_ids=[0, "device-private-token"],
                     status="succeeded", failure_reason="optimization threshold")
    selected = {"attempt_id": "old" if historical else "new", "last_seq": 0, "model": "Explicit-demo"}
    result = {
        "optimization_result": "failed", "raw_verdict": "REJECT", "speedup": 0.9,
        "required_speedup": 1.1, "source_ref": "/private/protected/run",
        "evidence_ref": {"uri": "/private/protected/run"}, "note": "private-prompt",
    }
    attempt_rows = [{"attempt_id": "old", "status": "failed"}] if historical else []
    declared_last = (events[-1]["seq"] if events else 0) if last is None else last
    attempt_rows.append({"attempt_id": "new", "status": "succeeded", "last_seq": declared_last})
    if not historical:
        selected["last_seq"] = attempt_rows[-1]["last_seq"]
    page = {}
    if events:
        next_after = events[-1]["seq"]
        last = next_after if last is None else last
        page["test-run/new"] = envelope(events=list(events), first_available_seq=first, last_seq=last,
                                        next_after_seq=next_after, has_more=next_after < last, sealed=sealed)
    return envelope(
        acceptance_eligible=False,
        runs_list=envelope(items=[dict(summary, upstream_meta={"site": "private-site"})], next_cursor=None),
        run_details={"test-run": envelope(summary=summary, attempts=attempt_rows, selected=selected,
                                          selected_attempt_id=selected["attempt_id"], final_result=result)},
        attempt_events=page,
    )


class ImportTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.db = self.root / "monitor.sqlite"
        self.input = self.root / "input"

    def records(self, *values, append=False):
        with self.input.open("a" if append else "w", encoding="utf-8") as handle:
            for value in values:
                handle.write(json.dumps(value) + "\n")

    def apply(self, stream="unit", kind="simulated"):
        return importer.import_jsonl(self.db, self.input, kind, stream)

    def read(self, attempt="old"):
        with store.database(self.db) as (db, _):
            return (read_model.detail(db, "test-run", attempt, LATER),
                    read_model.event_page(db, "test-run", attempt, 0, 100))

    def replay(self, value):
        self.input.write_text(json.dumps(value), encoding="utf-8")
        return importer.import_bundle(self.db, self.input)

    def test_partial_record_resume_offset_and_restart(self):
        self.records(header(), event())
        second = json.dumps(event(key="next", value=0.3)).encode() + b"\n"
        size = self.input.stat().st_size
        with self.input.open("ab") as handle:
            handle.write(second[:35])
        self.assertEqual(self.apply(), {"added_events": 1, "pending_partial_record": True})
        with store.database(self.db) as (db, _):
            self.assertEqual(db.execute("SELECT offset FROM stream_positions").fetchone()[0], size)
        with self.input.open("ab") as handle:
            handle.write(second[35:])
        self.assertEqual(self.apply()["added_events"], 1)
        self.assertEqual(self.apply()["added_events"], 0)
        detail, page = self.read()
        self.assertEqual(detail["selected"]["last_seq"], 2)
        self.assertEqual([e["seq"] for e in page["events"]], [1, 2])

    def test_duplicate_conflict_rolls_back_event_summary_and_checkpoint(self):
        self.records(header(), event())
        self.assertEqual(self.apply()["added_events"], 1)
        prefix = self.input.read_bytes()
        self.records(event(key="new", timestamp_utc="2026-12-12T08:02:00Z"), event(value=0.8), append=True)
        with self.assertRaisesRegex(schema.MonitorError, "event_conflict"):
            self.apply()
        detail, page = self.read()
        self.assertEqual(page["last_seq"], 1)
        self.assertEqual(detail["summary"]["updated_at"], LATER)
        with store.database(self.db) as (db, _):
            self.assertEqual(db.execute("SELECT offset FROM stream_positions").fetchone()[0], len(prefix))
        self.input.write_bytes(prefix)
        self.records(event(key="new"), event(), append=True)
        self.assertEqual(self.apply()["added_events"], 1)

    def test_rotation_and_fallback_key(self):
        source = event()
        del source["source_event_id"]
        self.records(header(), source)
        self.assertEqual(self.apply()["added_events"], 1)
        self.assertEqual(self.apply()["added_events"], 0)
        self.records(source)
        with self.assertRaisesRegex(schema.MonitorError, "stream_prefix_changed"):
            self.apply()
        self.assertEqual(self.apply("unit-next")["added_events"], 1)
        self.assertEqual(self.apply("unit-next")["added_events"], 0)

    def test_ordered_attempts_and_late_same_step_events(self):
        stale = "2026-12-12T08:00:05.010000Z"
        self.records(
            header(), event(),
            event(kind="status", key="exit", status="failed", retryable=True, raw_status="TIMEOUT",
                  failure_reason="timeout"),
            header(attempt="new", ordinal=2, resumed_from={"attempt_id": "old", "global_step": 1}),
            event(key="late-progress", timestamp_utc="2026-12-12T07:00:00Z", kind="progress",
                  progress={"current": 22, "total": None, "unit": "step"}),
            event(key="late-sample", timestamp_utc=stale, phase="eval", value=0.3),
            event(key="late-status", timestamp_utc=stale, kind="status", status="running"),
            event(attempt="new", timestamp_utc=stale, value=0),
        )
        self.assertEqual(self.apply()["added_events"], 6)
        detail, page = self.read()
        self.assertEqual(detail["summary"]["attempt_id"], "new")
        self.assertEqual(detail["selected"]["status"], "failed")
        self.assertEqual(detail["selected"]["raw_status"], "TIMEOUT")
        self.assertEqual(detail["selected"]["progress"]["current"], 1)
        self.assertEqual(detail["selected"]["last_sample_at"], LATER)
        self.assertEqual([item["seq"] for item in page["events"]], [1, 2, 3, 4, 5])
        self.assertEqual(page["events"][3]["timestamp_utc"], stale)
        self.assertEqual(page["events"][3]["global_step"], 1)
        new_detail, new_page = self.read("new")
        self.assertEqual(new_page["events"][0]["value"], 0)
        self.assertEqual(new_detail["selected"]["resumed_from"], {"attempt_id": "old", "global_step": 1})
        self.assertIsNone(new_detail["final_result"])

    def test_result_is_independent_and_can_arrive_after_seal(self):
        self.records(header(status="succeeded"),
                     {"record": "seal", "run_id": "test-run", "attempt_id": "old"})
        self.apply()
        self.assertEqual(self.read()[0]["selected"]["optimization_result"], "unevaluated")
        self.records({"record": "result", "run_id": "test-run", "attempt_id": "old", "authoritative": True,
                      "final_result": {"result_id": "verdict", "optimization_result": "failed",
                                       "raw_verdict": "REJECT"}}, append=True)
        self.apply()
        detail, page = self.read()
        self.assertTrue(page["sealed"])
        self.assertEqual(detail["selected"]["status"], "succeeded")
        self.assertEqual(detail["selected"]["optimization_result"], "failed")
        self.assertIsNone(detail["selected"]["failure_reason"])
        self.records(event(), append=True)
        with self.assertRaisesRegex(schema.MonitorError, "attempt_sealed"):
            self.apply()

    def test_source_modes_are_exclusive_and_live_without_interval_is_unknown(self):
        self.records(header(), event())
        self.assertEqual(self.apply(kind="live")["added_events"], 1)
        self.assertEqual(self.read()[0]["summary"]["freshness"], "unknown")
        with self.assertRaisesRegex(schema.MonitorError, "data_kind_mismatch"):
            self.apply(kind="simulated")
        with self.assertRaisesRegex(schema.MonitorError, "data_kind_mismatch"):
            self.replay(package())

    def test_unrelated_sqlite_database_is_untouched(self):
        with closing(sqlite3.connect(self.db)) as db:
            db.execute("CREATE TABLE unrelated (id INTEGER)")
            db.commit()
        self.records(header())
        original = self.db.read_bytes()
        with self.assertRaisesRegex(schema.MonitorError, "foreign_database"):
            self.apply()
        self.assertEqual(self.db.read_bytes(), original)

    def test_invalid_inputs_and_sensitive_values(self):
        for raw in (b'{"record":1,"record":2}\n', b'{"value":NaN}\n', b"not JSON\n"):
            with self.subTest(raw=raw):
                self.input.write_bytes(raw)
                with self.assertRaisesRegex(schema.MonitorError, "invalid_json"):
                    self.apply()
        for record in (
            event(timestamp_utc="2026-12-12T08:00:00+00:00"),
            event(metric="ttft_ms", unit="ms", timing_scope="offline_batch", value=50),
            event(metric="images_s", unit="images/s"),
            event(metric="training_throughput", unit="token/s"),
            event(source="sk-test-AbCdEfghijklmnop"),
        ):
            with self.subTest(record=record):
                self.records(header(), record)
                with self.assertRaisesRegex(schema.MonitorError, "invalid_input"):
                    self.apply()
        self.records(header(secret="secret-marker"),
                     event(prompt="raw-prompt-marker", stack="/private/raw-stack", value=None),
                     event(kind="status", key="failure", status="failed", raw_status="private-status-marker",
                           failure_reason="/private/machine/path"))
        self.apply()
        detail, page = self.read()
        self.assertEqual(page["events"][0]["missing_reason"], "未报告")
        self.assertEqual(detail["selected"]["failure_reason"], "未报告")
        for private in ("secret-marker", "raw-prompt-marker", "raw-stack", "private-status-marker", "/private/"):
            self.assertNotIn(private, json.dumps([detail, page]))

    def test_replay_supplements_matching_selected_and_sanitizes_exports(self):
        records = [dict(event(attempt="new"), seq=1, raw_data={"prompt": "private-prompt"})]
        self.assertEqual(self.replay(package(records, sealed=True))["added_events"], 1)
        self.assertEqual(self.replay(package(records, sealed=True))["added_events"], 0)
        detail, page = self.read("new")
        self.assertEqual(detail["summary"]["model"], "Unit-demo")
        self.assertEqual(detail["selected"]["model"], "Explicit-demo")
        self.assertEqual(detail["selected"]["type"], "training")
        self.assertEqual(detail["selected"]["gpu_ids"], [0])
        self.assertIsNone(detail["summary"]["failure_reason"])
        self.assertIsNone(detail["selected"]["failure_reason"])
        self.assertIsNone(detail["attempts"][0]["failure_reason"])
        self.assertEqual(detail["summary"]["status"], "succeeded")
        self.assertEqual(detail["summary"]["optimization_result"], "failed")
        self.assertEqual(detail["final_result"]["reason"], "未达到加速门槛")
        self.assertTrue(page["sealed"])
        for private in ("/private/", "private-site", "private-prompt", "device-private-token", "raw_data"):
            self.assertNotIn(private, json.dumps([detail, page]))

    def test_replay_historical_attempt_does_not_inherit_current_data(self):
        self.replay(package(historical=True))
        detail, page = self.read()
        self.assertEqual(detail["summary"]["attempt_id"], "new")
        self.assertEqual(detail["summary"]["status"], "succeeded")
        self.assertEqual(detail["summary"]["optimization_result"], "unevaluated")
        historical = detail["selected"]
        self.assertEqual(historical["status"], "failed")
        self.assertEqual(historical["model"], "Explicit-demo")
        self.assertIsNone(historical["type"])
        self.assertIsNone(historical["updated_at"])
        self.assertIsNone(historical["progress"]["current"])
        self.assertEqual(historical["gpu_ids"], [])
        self.assertEqual(detail["final_result"]["optimization_result"], "failed")
        self.assertEqual(page["last_seq"], 0)
        self.assertIsNone(self.read("new")[0]["final_result"])

    def test_replay_partial_pages_can_append_and_conflicts_are_atomic(self):
        first = dict(event(attempt="new"), seq=1)
        second = dict(event(attempt="new", key="second"), seq=2, value=0.3)
        self.assertEqual(self.replay(package([first], last=2, sealed=True))["added_events"], 1)
        self.assertFalse(self.read("new")[1]["sealed"])
        self.assertEqual(self.replay(package([second], sealed=True))["added_events"], 1)
        self.assertTrue(self.read("new")[1]["sealed"])
        self.assertEqual(self.replay(package([first, second], sealed=True))["added_events"], 0)
        with self.assertRaisesRegex(schema.MonitorError, "event_conflict"):
            self.replay(package([dict(first, value=0.8), second], sealed=True))
        self.assertEqual([item["value"] for item in self.read("new")[1]["events"]], [0.2, 0.3])

    def test_replay_rejects_mismatched_attempt_and_missing_prefix(self):
        with self.assertRaisesRegex(schema.MonitorError, "event_sequence_gap"):
            self.replay(package([dict(event(attempt="new"), seq=2)]))
        with self.assertRaisesRegex(schema.MonitorError, "invalid_input"):
            self.replay(package([dict(event(attempt="unrelated"), seq=1)]))
        with self.assertRaisesRegex(schema.MonitorError, "invalid_input"):
            self.replay(dict(package(), acceptance_eligible=True))

    def test_verdict_aliases_are_idempotent_and_conflicts_leave_result_intact(self):
        value = package()
        result = value["run_details"]["test-run"]["final_result"]
        raw = result.pop("raw_verdict")
        result["verdict"] = raw
        self.replay(value)
        self.assertEqual(self.read("new")[0]["final_result"]["raw_verdict"], "REJECT")
        self.assertNotIn("verdict", self.read("new")[0]["final_result"])
        result["raw_verdict"] = raw
        self.assertEqual(self.replay(value)["added_events"], 0)
        result.pop("verdict")
        self.assertEqual(self.replay(value)["added_events"], 0)
        result["verdict"] = "PASS"
        with self.assertRaisesRegex(schema.MonitorError, "verdict_conflict"):
            self.replay(value)
        self.assertEqual(self.read("new")[0]["final_result"]["raw_verdict"], "REJECT")
        self.assertNotIn("raw_verdict", schema.verdict({"optimization_result": "passed"}))
        self.assertNotIn("raw_verdict", schema.verdict({"optimization_result": "passed", "raw_verdict": "UNAPPROVED"}))

    def test_replay_projects_only_the_corroborated_main_scope(self):
        records = [
            dict(event(attempt="new", key=scope, metric="batch_latency_ms", unit="ms",
                       timing_scope=scope, value=value), seq=seq)
            for seq, scope, value in ((1, "gpu_forward", 3.1), (2, "end_to_end", 19.8))
        ]
        value = package(records, sealed=True)
        detail = value["run_details"]["test-run"]
        detail["final_result"]["speedup"] = 1.23456789123
        item = value["runs_list"]["items"][0]
        item["speedup"] = 999
        item["upstream_meta"] = {"speedup": 1.23456789123, "raw_verdict": "REJECT",
                                 "timing_scope": "gpu_forward", "holdout_timing_scope": "end_to_end",
                                 "holdout_speedup": 7.2, "source_ref": "/private/source-marker"}
        self.assertEqual(self.replay(value)["added_events"], 2)
        self.assertEqual(self.replay(value)["added_events"], 0)
        exported, page = self.read("new")
        self.assertEqual([row["timing_scope"] for row in page["events"]], ["gpu_forward", "end_to_end"])
        self.assertEqual(schema.result_summary(exported["summary"]),
                         {"speedup": 1.23456789123, "timing_scope": "gpu_forward"})
        self.assertEqual(exported["final_result"]["speedup"], 1.23456789123)
        self.assertNotIn("timing_scope", exported["final_result"])
        self.assertNotIn("speedup", exported["selected"])
        self.assertIsNone(exported["summary"]["failure_reason"])
        with store.database(self.db) as (db, meta):
            stored = store.current(db, "test-run")
            entries = read_model.list_runs(db, meta["cursor_key"], {}, "-updated_at", 10, None, LATER, LATER)
            self.assertEqual(entries["items"], [exported["summary"]])
            snapshots = list(store.run_snapshot(db, store.latest_revision(db)))
        for prohibited in ("upstream_meta", "holdout_timing_scope", "holdout_speedup", "source-marker"):
            self.assertNotIn(prohibited, json.dumps([dict(stored), snapshots, exported, entries]))

    def test_replay_leaves_scope_unknown_without_matching_evidence(self):
        matching = {"speedup": 0.9, "raw_verdict": "REJECT", "timing_scope": "gpu_forward"}
        cases = {
            "absent": {},
            "wrong-run": dict(matching, run_id="other"),
            "wrong-attempt": dict(matching, attempt_id="other"),
            "bad-enum": dict(matching, timing_scope="private-marker"),
            "bad-value-type": dict(matching, speedup="0.9"),
            "mismatched-value": dict(matching, speedup=1.9),
            "mismatched-verdict": dict(matching, raw_verdict="PASS"),
            "missing-verdict": {"speedup": 0.9, "timing_scope": "gpu_forward"},
            "mismatched-direct-scope": matching,
        }
        for case, meta in cases.items():
            with self.subTest(case=case):
                self.db = self.root / (case + ".sqlite")
                value = package()
                value["runs_list"]["items"][0]["upstream_meta"] = meta
                if case == "mismatched-direct-scope":
                    value["run_details"]["test-run"]["final_result"]["timing_scope"] = "end_to_end"
                self.replay(value)
                detail, _ = self.read("new")
                self.assertEqual(schema.result_summary(detail["summary"]), {"speedup": 0.9})
                self.assertEqual(detail["final_result"]["raw_verdict"], "REJECT")
                self.assertNotIn("timing_scope", detail["final_result"])

    def test_speedup_defaults_and_mismatched_final_result_identity(self):
        value = package(historical=True)
        value["runs_list"]["items"][0]["upstream_meta"] = {
            "speedup": 0.9, "raw_verdict": "REJECT", "timing_scope": "gpu_forward"
        }
        final = value["run_details"]["test-run"]["final_result"]
        final["attempt_id"] = "new"
        with self.assertRaisesRegex(schema.MonitorError, "result_identity_mismatch"):
            self.replay(value)
        final["attempt_id"] = "old"
        self.replay(value)
        old_detail, _ = self.read()
        self.assertNotIn("speedup", old_detail["summary"])
        self.assertEqual(old_detail["final_result"]["speedup"], 0.9)
        self.assertNotIn("timing_scope", old_detail["final_result"])
        for invalid in (None, 0, -1, True, "2.1", float("inf"), float("nan")):
            with self.subTest(invalid=invalid):
                self.assertEqual(schema.result_summary({"speedup": invalid, "timing_scope": "gpu_forward"}), {})

    def test_replay_scope_enrichment_is_idempotent_and_conflict_is_atomic(self):
        value = package()
        item = value["runs_list"]["items"][0]
        self.replay(value)
        detail, _ = self.read("new")
        self.assertEqual(schema.result_summary(detail["summary"]), {"speedup": 0.9})
        item["upstream_meta"] = {"speedup": 0.9, "raw_verdict": "REJECT", "timing_scope": "gpu_forward"}
        self.assertEqual(self.replay(value)["added_events"], 0)
        expected, _ = self.read("new")
        self.assertEqual(schema.result_summary(expected["summary"]), {"speedup": 0.9, "timing_scope": "gpu_forward"})
        before = self.db.read_bytes()
        item["upstream_meta"]["timing_scope"] = "end_to_end"
        with self.assertRaisesRegex(schema.MonitorError, "timing_scope_conflict"):
            self.replay(value)
        self.assertEqual(self.db.read_bytes(), before)
        item["upstream_meta"]["speedup"] = 8.1
        self.assertEqual(self.replay(value)["added_events"], 0)
        self.assertEqual(self.read("new")[0], expected)

    def test_jsonl_and_replay_share_normalized_events_and_queries(self):
        self.records(
            header(task_id="training-series"),
            event(),
            header(attempt="new", ordinal=2, task_id="training-series"),
            event(attempt="new", kind="resume", key="resume",
                  resumed_from={"attempt_id": "old", "global_step": 1}),
            event(attempt="new", phase="train", value=0, global_step=2),
            event(attempt="new", key="eval", phase="eval", value=0.7, global_step=2),
            header(run="second-run", task_id="training-series"),
            header(run="standalone-run"),
        )
        self.assertEqual(self.apply()["added_events"], 4)
        group = {"group_by": "task"}
        normalized_events, normalized_details = {}, {}
        with store.database(self.db) as (db, meta):
            summaries = read_model.list_runs(db, meta["cursor_key"], {}, "-updated_at", 50, None, LATER, LATER)
            sim_page = read_model.list_runs(db, meta["cursor_key"], {}, "-updated_at", 1, None, LATER, LATER, **group)
            sim_page_2 = read_model.list_runs(
                db, meta["cursor_key"], {}, "-updated_at", 1, sim_page["next_cursor"], LATER, LATER, **group
            )
            self.assertEqual(meta["data_kind"], "simulated")
            for row in summaries["items"]:
                run_id = row["run_id"]
                detail = read_model.detail(db, run_id, None, LATER)
                normalized_details[run_id] = detail
                for trial in detail["attempts"]:
                    attempt_id = trial["attempt_id"]
                    normalized_events[f"{run_id}/{attempt_id}"] = read_model.event_page(db, run_id, attempt_id, 0, 10)
            # The grouping function can consume an in-memory source independently of SQLite.
            snapshots = list(store.run_snapshot(db, store.latest_revision(db)))
            selected = read_model.select_runs(snapshots, {}, "-updated_at", LATER, **group)
            self.assertEqual(selected, sim_page["items"] + sim_page_2["items"])

        rows = [{k: v for k, v in row.items() if k != "task_id" or row["source_task_id"] is not None}
                for row in summaries["items"]]
        details = {}
        for run_id, detail in normalized_details.items():
            summary = detail["summary"]
            if summary["source_task_id"] is None:
                summary = {key: value for key, value in summary.items() if key != "task_id"}
            details[run_id] = envelope(**dict(detail, summary=summary))
        replay = envelope(runs_list=envelope(items=rows), run_details=details,
                          attempt_events={key: envelope(**value) for key, value in normalized_events.items()})
        self.input.write_text(json.dumps(replay), encoding="utf-8")
        archive = self.root / "replay.sqlite"
        self.assertEqual(importer.import_bundle(archive, self.input)["added_events"], 4)
        with store.database(archive) as (db, meta):
            self.assertEqual(meta["data_kind"], "replay")
            self.assertEqual(read_model.list_runs(db, meta["cursor_key"], {}, "-updated_at", 50, None, LATER, LATER),
                             summaries)
            for run_id, detail in normalized_details.items():
                self.assertEqual(read_model.detail(db, run_id, None, LATER), detail)
            for key, expected in normalized_events.items():
                run_id, attempt_id = key.split("/")
                self.assertEqual(read_model.event_page(db, run_id, attempt_id, 0, 10), expected)
            rep_page = read_model.list_runs(db, meta["cursor_key"], {}, "-updated_at", 1, None, LATER, LATER, **group)
            rep_page_2 = read_model.list_runs(
                db, meta["cursor_key"], {}, "-updated_at", 1, rep_page["next_cursor"], LATER, LATER, **group
            )
            self.assertEqual((rep_page["items"], rep_page_2), (sim_page["items"], sim_page_2))
            with self.assertRaisesRegex(schema.MonitorError, "invalid_cursor"):
                read_model.list_runs(db, meta["cursor_key"], {}, "-updated_at", 1, sim_page["next_cursor"],
                                     LATER, LATER, **group)


if __name__ == "__main__":
    unittest.main()
