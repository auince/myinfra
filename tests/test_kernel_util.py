"""Offline, synthetic trace checks. No profiler or accelerator required."""

import contextlib
import gzip
from importlib import import_module
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

kernel = import_module("skills.kernel-utilization-analysis.scripts.kernel_util")


def event(name="K", start=0, duration=2, grid=35, device=0, stream=7, **args):
    return dict(ph="X", cat="kernel", name=name, ts=start, dur=duration,
                args=dict(device=device, stream=stream, grid=grid, **args))


def abc():
    return [event(k, i * 5, d, g, graphId=4, graphNodeId=i % 3 + 1, stage="decode",
                  module="attention", op="project")
            for i, (k, d, g) in enumerate(zip("ABCABC", [2, 3, 5] * 2, [35, 71, 142] * 2))] + [
        event("D", 30, 30, 142, stream=8), event("E", 70, device=1), event("F", 80, device=None)
    ]


class TraceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def trace(self, events):
        path = self.root / "trace.json"
        path.write_text(json.dumps({"traceEvents": events}))
        return path

    def export(self, events):
        path = self.root / "fixture?#1.sqlite"
        with contextlib.closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE StringIds(id INTEGER, value TEXT)")
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,shortName,deviceId,"
                       "streamId,gridX,graphId,graphNodeId,stage,module,op)")
            for i, e in enumerate(events):
                a = e["args"]
                db.execute("INSERT INTO StringIds VALUES (?,?)", (i, e["name"]))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (e["ts"] * 1000, (e["ts"] + e["dur"]) * 1000, i, a["device"],
                            a["stream"], a["grid"], a.get("graphId"), a.get("graphNodeId"),
                            a.get("stage"), a.get("module"), a.get("op")))
        return path

    def test_abc_equivalence_and_boundaries(self):
        trace = self.trace(abc())
        gz = self.root / "trace.json.gz"
        gz.write_bytes(gzip.compress(trace.read_bytes()))
        db = self.export(abc())
        before = db.read_bytes()
        model = self.root / "bytes.json"
        model.write_text('[{"match":"^A$", "bytes":400000}]')
        reports = []
        for path in (trace, gz, db):
            report = kernel.analyze_trace(path, device=0, sm_count=142, peak_bw_gbs=864,
                                          bytes_model_path=model)
            self.assertEqual(report["status"], "diagnostic", report)
            reports.append({k: v for k, v in report.items() if k not in ("trace_path", "format")})
            part = kernel.analyze_trace(path, device=0, stream=7, graph_id=4, graph_node_id=2)
            self.assertEqual(part["summary"]["total_calls"], 2)
            self.assertEqual(part["kernels"][0]["name"], "B")
        self.assertEqual(reports[0], reports[1])
        self.assertEqual(reports[1], reports[2])
        self.assertEqual(db.read_bytes(), before)
        self.assertEqual(list(self.root.glob("*.sqlite-*")), [])
        r = reports[0]
        self.assertEqual(r["window"]["excluded_missing_device"], 1)
        s = r["summary"]
        self.assertEqual((s["total_calls"], s["total_kernel_us"]), (7, 50))
        self.assertEqual(s["cuda_graph"], {"graph_kernel_calls": 6, "distinct_graph_ids": [4],
                                           "distinct_graph_nodes": 3})
        v = r["plateau_veto"]
        self.assertEqual((v["short_time_pct"], v["under_filled_time_pct"]), (20, 8))
        self.assertIs(v["vetoed"], True)
        chain, = r["chains"]
        self.assertEqual((chain["kernels"], chain["occurrences"], chain["pct_total"]),
                         (["A", "B", "C"], 2, 40))
        k = {row["name"]: row for row in r["kernels"]}
        self.assertEqual(k["A"]["sm_coverage"], 0.2465)
        self.assertEqual(k["A"]["estimated_bw_gbs"], 200)
        self.assertIn("estimated_bw_gbs", r["estimates"])
        self.assertNotIn("under-filled", k["B"]["flags"])
        self.assertNotIn("short", k["C"]["flags"])
        self.assertEqual(r["hierarchy"]["missing_calls"], dict(stage=1, module=1, op=1, kernel=0))
        self.assertIn(dict(stage="decode", module="attention", op="project", kernel="B",
                           kernel_us=6), r["hierarchy"]["paths"])

    def test_same_name_different_grids_and_duration_mix(self):
        events = [event(start=0, duration=1), event(start=1, duration=1),
                  event(start=2, duration=98, grid=142)]
        r = kernel.analyze_trace(self.trace(events), sm_count=142)
        self.assertEqual([k["grid"] for k in r["kernels"]], [[142, 1, 1], [35, 1, 1]])
        self.assertEqual(r["kernels"][0]["flags"], [])
        self.assertEqual(r["kernels"][1]["flags"], ["short", "under-filled"])
        v = r["plateau_veto"]
        self.assertEqual((v["short_time_pct"], v["under_filled_time_pct"]), (2, 2))
        self.assertIsNone(v["vetoed"])
        self.assertEqual(v["status"], "unverified")
        events[-1]["args"]["grid"] = 35
        r = kernel.analyze_trace(self.trace(events), sm_count=142)
        self.assertEqual(r["plateau_veto"]["short_time_pct"], 2)
        self.assertEqual(r["plateau_veto"]["under_filled_time_pct"], 100)
        self.assertEqual(r["kernels"][0]["median_us"], 1)

    def test_missing_coverage_and_union(self):
        r = kernel.analyze_trace(self.trace([event(duration=6), event(start=1, duration=9, stream=2)]))
        self.assertEqual(r["summary"]["gpu_busy_us"], 10)
        self.assertEqual(r["summary"]["total_kernel_us"], 15)
        self.assertIsNone(r["plateau_veto"]["under_filled_time_pct"])
        self.assertEqual(r["plateau_veto"]["unknown_coverage_time_pct"], 100)
        self.assertEqual(r["plateau_veto"]["attempt_history"], "unverified")
        r = kernel.analyze_trace(self.trace([event(grid=None), event(start=2)]), sm_count=142)
        self.assertEqual(r["plateau_veto"]["unknown_coverage_time_pct"], 50)
        self.assertEqual(r["plateau_veto"]["under_filled_time_pct"], 50)

    def test_explicit_cpu_link_only(self):
        cpu = dict(ph="X", cat="cpu_op", name="op1",
                   args={"External id": 42, "stage": "forward", "module": "linear"})
        gpu = event(**{"External id": 42})
        r = kernel.analyze_trace(self.trace([gpu, cpu]))
        self.assertEqual(r["hierarchy"]["paths"][0]["op"], "op1")
        r = kernel.analyze_trace(self.trace([gpu, cpu, cpu]))
        self.assertIsNone(r["hierarchy"]["paths"][0]["op"])

    def test_chain_rank_and_display_limits(self):
        events = [event(k, i * 4, 1 if i < 6 else 3, stream=i // 6)
                  for i, k in enumerate("ABCABCXYZXYZ")]
        path = self.trace(events)
        r = kernel.analyze_trace(path, top=1)
        self.assertEqual(len(r["kernels"]), 1)
        self.assertEqual([c["kernels"] for c in r["chains"]], [["X", "Y", "Z"]])
        self.assertEqual(r["plateau_veto"]["top_chains_count"], 2)
        full = kernel.analyze_trace(path, top=1, top_chains=2)
        self.assertEqual(len(full["chains"]), 2)
        self.assertEqual(full["plateau_veto"], r["plateau_veto"])
        self.assertEqual(len(kernel.analyze_trace(path, top=5, top_chains=1)["chains"]), 1)

    def test_filtering_does_not_invent_adjacency(self):
        events = [event(k, i * 3, graphNodeId=1 if k != "X" else 2)
                  for i, k in enumerate("AXBXCAXBXC")]
        self.assertFalse(kernel.analyze_trace(self.trace(events), graph_node_id=1)["chains"])
        events = [event(k, i * 3, stream=i % 2) for i, k in enumerate("ABCABC")]
        self.assertFalse(kernel.analyze_trace(self.trace(events))["chains"])
        path = self.trace(abc())
        r = kernel.analyze_trace(path, device=0, start_ms=0.005, end_ms=0.01)
        self.assertEqual([k["name"] for k in r["kernels"]], ["B"])

    def check_unknown(self, path, reason=None, **kwargs):
        r = kernel.analyze_trace(path, **kwargs)
        self.assertEqual(r["status"], "unverified", r)
        self.assertIsNone(r["plateau_veto"]["vetoed"])
        self.assertTrue(r["reason"])
        if reason:
            self.assertEqual(r["reason"], reason)
        self.assertIn(r["reason"], kernel.format_markdown(r))
        json.dumps(r, allow_nan=False)

    def test_no_evidence_or_invalid_selection(self):
        self.check_unknown(self.root / "absent", "missing_input")
        self.check_unknown(self.trace([]), "no_kernel_events")
        for data in (b"", b"bad", b"\x1f\x8b", b"SQLite format 3\0"):
            path = self.root / "bad"
            path.write_bytes(data)
            self.check_unknown(path)
        for value in (0, -1, float("nan"), float("inf")):
            self.check_unknown(self.trace([event(duration=value)]))
        for loader in (self.trace, self.export):
            path = loader([event(device=None)])
            self.check_unknown(path, "missing_device", device=0)
        path = self.trace(abc())
        self.check_unknown(path, "ambiguous_device")
        self.check_unknown(path, "device_not_found", device=8)
        for fields in (dict(start_ms=5), dict(stream=44), dict(graph_node_id=99)):
            self.check_unknown(path, "no_events_in_selection", device=0, **fields)
        for fields in (dict(end_ms=0), dict(start_ms=1, end_ms=1), dict(start_ms=float("nan"))):
            self.check_unknown(path, "invalid_window", device=0, **fields)

    def test_read_only_failure_never_retries(self):
        db = self.export(abc())
        with patch.object(sqlite3, "connect", side_effect=sqlite3.OperationalError) as connect:
            self.check_unknown(db, "unreadable_sqlite", device=0)
            connect.assert_called_once_with(db.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)

    def test_cli(self):
        output = self.root / "report.json"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            self.assertEqual(kernel.main([str(self.trace([])), "--json", str(output)]), 2)
            self.assertEqual(json.loads(output.read_text())["status"], "unverified")
            self.assertEqual(kernel.main([str(self.trace(abc())), "--device", "0", "--stream", "7",
                                          "--top", "1", "--top-chains", "1", "--json", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text())["summary"]["total_calls"], 6)
        self.assertIn("unverified", stdout.getvalue())
        self.assertNotIn("no untried", stdout.getvalue())

    def test_kernel_adapter(self):
        mapping = {"registered": dict(trace_path=self.trace(abc()), device=0, sm_count=142)}
        backend = kernel.KernelBackend(mapping.get)
        args = dict(evidence_id="registered", request_id="req")
        result = backend.call("kernel_util_analyze", args)
        self.assertTrue(result["ok"])
        self.assertEqual(result["data"]["summary"]["short_time_pct"], 20)
        self.assertTrue(result["data"]["summary"]["plateau_unverified"])
        self.assertNotIn(str(self.root), json.dumps(result, allow_nan=False))
        bad = backend.call("kernel_util_analyze", {**args, "trace_path": "fake"})
        self.assertEqual(bad["error"]["code"], "invalid_arguments")
        self.trace([])
        self.assertEqual(backend.call("kernel_util_analyze", args)["error"]["code"], "invalid_evidence")
        mapping.clear()
        self.assertEqual(backend.call("kernel_util_analyze", args)["error"]["code"], "invalid_evidence")

    def test_chains_keep_grid_identity_and_require_names(self):
        events = [event(k, i * 5, 5, 142 if i < 3 else 150)
                  for i, k in enumerate("ABCABC")]
        self.assertFalse(kernel.analyze_trace(self.trace(events))["chains"])
        events = [event(k, i * 5, 5, 142) for i, k in enumerate("AB AB A")]
        self.assertFalse(kernel.analyze_trace(self.trace(events))["chains"])

    def test_chain_threshold_uses_unrounded_time(self):
        events = [event(k, i * 5, 5, 142) for i, k in enumerate("ABCABC")]
        for duration, veto in ((570.1, None), (570, True)):
            path = self.trace(events + [event("D", 30, duration, 142)])
            report = kernel.analyze_trace(path, sm_count=142)
            self.assertEqual(report["chains"][0]["grids"], [[142, 1, 1]] * 3)
            self.assertIs(report["plateau_veto"]["vetoed"], veto)

    def test_cli_output_aliases_cannot_overwrite_even_a_bad_export(self):
        db = self.export([])
        before = db.read_bytes()
        symlink = self.root / "link"
        symlink.symlink_to(db)
        hardlink = self.root / "hard"
        hardlink.hardlink_to(db)
        for target in (db, symlink, hardlink):
            for flag in ("--json", "--out"):
                with contextlib.redirect_stderr(io.StringIO()) as stderr:
                    self.assertEqual(kernel.main([str(db), flag, str(target)]), 2)
                self.assertIn("Unverified", stderr.getvalue())
                self.assertEqual(db.read_bytes(), before)

    def test_device_metadata_and_explicit_overrides(self):
        path = self.trace([event(grid=71)])
        trace = json.loads(path.read_text())
        trace["deviceProperties"] = [{"id": 0, "name": "L40", "multiProcessorCount": 142}]
        path.write_text(json.dumps(trace))
        inferred = kernel.analyze_trace(path)
        self.assertEqual(inferred["device"]["peak_bw_gbs"], 864)
        self.assertEqual(inferred["kernels"][0]["sm_coverage"], 0.5)
        override = kernel.analyze_trace(path, sm_count=71, peak_bw_gbs=432)
        self.assertEqual(override["device"]["peak_bw_gbs"], 432)
        self.assertEqual(override["kernels"][0]["sm_coverage"], 1)
