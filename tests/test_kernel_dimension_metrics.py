"""Offline arithmetic and evidence-isolation tests. No judge, workload or model invocation."""

import copy
import json
import unittest

from agent_framework.pilots.kernel_loop.dimension_metrics import evaluate
from agent_framework.pilots.kernel_loop.verifier import ROLES, _digest

MS = 1_000_000
PRIVATE = "PRIVATE_FIXTURE_DO_NOT_EXPORT"
DIMS = [{"input_tokens": 32, "text": PRIVATE}, {"input_tokens": 64, "text": "fixture"}]
TOKENS = [list(range(24)), list(range(1, 25))]
FIXTURES = {
    "requests": {"requests": DIMS},
    "reference": {
        str(row["input_tokens"]): _digest({"token_ids": ids})
        for row, ids in zip(DIMS, TOKENS, strict=True)
    },
}


def make_window(start, ms, ttft=20, tpot=2):
    finish = start + ms * MS
    requests = []
    ids = []
    for i in range(64):
        row = DIMS[i % 2]
        arrival = start + (i // 4) * (ms * MS // 16)
        events = [{"at_ns": arrival + (ttft + j * tpot) * MS, "count": 1} for j in range(24)]
        ids.append(TOKENS[i % 2][:])
        requests.append(
            {
                "ordinal": i,
                "status": "successful",
                "finish": "length",
                "request_sha256": _digest(row),
                "prompt_tokens": row["input_tokens"],
                "output_sha256": FIXTURES["reference"][str(row["input_tokens"])],
                "completion_tokens": len(ids[-1]),
                "arrival_ns": arrival,
                "sent_ns": arrival + 1,
                "events": events,
                "end_ns": events[-1]["at_ns"] + 1000,
            }
        )
    return {
        "warmup": False,
        "concurrency": 4,
        "start_ns": start,
        "end_ns": finish,
        "matched": 64,
        "matches": [True] * 64,
        "ids": ids,
        "metrics": {
            "offered_requests": 64,
            "successful_requests": 64,
            "failed_requests": 0,
            "timed_out_requests": 0,
            "cancelled_requests": 0,
            "zero_token_requests": 0,
            "unknown_token_requests": 0,
            "empty_stream_requests": 0,
            "coalesced_requests": 0,
            "output_tokens": 64 * 24,
            "window_s": ms / 1000,
            "output_tok_s": 64 * 24 * 1000 / ms,
        },
        "raw": {
            "clock": "time.monotonic_ns",
            "start_ns": start,
            "end_ns": finish,
            "requests": requests,
        },
    }


def make_runs(durations=(10000, 9500, 10000), latencies=None):
    output = {}
    for i, role in enumerate(ROLES):
        start = (1 + i * 1_000_000) * MS
        latency = (latencies or {}).get(role, (20, 2))
        duration = durations[i]
        windows = [
            make_window(
                start + j * 100000 * MS,
                duration if type(duration) is int else duration[j],
                *latency,
            )
            for j in range(5)
        ]
        output[role] = {
            "windows": windows,
            "start_ns": start,
            "end_ns": windows[-1]["end_ns"] + 1,
            "holdout": [TOKENS[i % 2][:] for i in range(8)],
        }
    return output


class Dimensions(unittest.TestCase):
    def setUp(self):
        self.runs = make_runs()
        self.c = self.runs["c"]
        self.window = self.c["windows"][0]
        self.request = self.window["raw"]["requests"][0]

    def check(self, correctness="PASS", throughput="PASS", latency="PASS", *, fixtures=FIXTURES):
        result = evaluate(self.runs, fixtures)
        self.assertEqual(set(result), {"correctness", "throughput", "latency"})
        self.assertNotIn(PRIVATE, json.dumps(result, allow_nan=False))
        for key, expected in zip(
            ("correctness", "throughput", "latency"),
            (correctness, throughput, latency),
            strict=True,
        ):
            axis = result[key]
            self.assertEqual(axis["status"], expected, (key, axis["reasons"]))
            self.assertEqual(bool(axis["reasons"]), expected != "PASS")
            self.assertEqual(bool(axis["missing_roles"]), expected == "MISSING")
            self.assertLessEqual(set(axis["missing_roles"]), set(ROLES))
        return result

    def test_complete_stream_totals_p95_and_no_mutation(self):
        original = copy.deepcopy(self.runs)
        result = self.check()
        self.assertEqual(original, self.runs)
        self.assertTrue(result["correctness"]["metrics"]["holdout_match"])
        self.assertEqual(result["correctness"]["metrics"]["mismatched_requests"], 0)
        perf = result["throughput"]["metrics"]
        self.assertEqual(perf["baseline_tps"], 153.6)
        self.assertAlmostEqual(perf["speedup"], 10000 / 9500)
        self.assertEqual(perf["threshold"], 1.02)
        candidate = perf["runs"]["c"]
        self.assertEqual(candidate["requests"], 320)
        self.assertEqual(candidate["output_tokens"], 7680)
        self.assertEqual(candidate["measured_seconds"], 47.5)
        latency = result["latency"]["metrics"]
        self.assertEqual(latency["ttft"]["candidate_ms"], 20)
        self.assertEqual(latency["tpot"]["candidate_ms"], 2)
        self.assertEqual(latency["itl"], {"candidate_ms": 2, "baseline_ms": 2})

    def test_coalesced_window_or_missing_timestamps_only_need_latency(self):
        for field, value in (
            ("events", None),
            ("events", []),
            ("events", [{"count": 24, "at_ns": 100}]),
            ("sent_ns", None),
            ("arrival_ns", None),
            ("end_ns", None),
        ):
            with self.subTest(field=field):
                original = self.request[field]
                self.request[field] = value
                result = self.check(latency="MISSING")
                self.assertEqual(result["latency"]["missing_roles"], ["c"])
                self.request[field] = original
        self.window["metrics"]["coalesced_requests"] = 1
        result = self.check(latency="MISSING")
        self.assertNotIn("candidate_ms", result["latency"]["metrics"]["tpot"])

    def test_missing_holdout_and_bad_output_are_orthogonal_to_performance(self):
        self.c["holdout"] = None
        self.check(correctness="MISSING")
        self.window["ids"][0][1] = 99
        self.request["output_sha256"] = _digest({"token_ids": self.window["ids"][0]})
        self.window["matches"][0] = False
        self.window["matched"] = 63
        result = self.check(correctness="REJECT")
        self.assertEqual(result["correctness"]["metrics"]["mismatched_requests"], 1)

    def test_holdout_rejection_and_bad_controls(self):
        self.c["holdout"][0][2] = 99
        self.check(correctness="REJECT")
        self.runs["b2"]["holdout"][1][0] = 99
        self.check(correctness="INVALID")

    def test_missing_measure_does_not_hide_other_failures(self):
        self.c["windows"][2] = None
        result = self.check("MISSING", "MISSING", "MISSING")
        for axis in result.values():
            self.assertEqual(axis["missing_roles"], ["c"])
            self.assertIn("b2", axis["metrics"]["runs"])
        self.c["holdout"][0][0] = 99
        self.check("REJECT", "MISSING", "MISSING")

    def test_rate_or_clock_tampering(self):
        self.window["metrics"]["output_tok_s"] = float("inf")
        self.check(throughput="INVALID")
        self.request["events"][1]["at_ns"] = self.request["sent_ns"] - 100
        self.check(throughput="INVALID", latency="INVALID")
        self.window["raw"]["start_ns"] -= 1
        self.check("INVALID", "INVALID", "INVALID")

    def test_clock_overlap_concurrency_ordinal_status_and_fixture_errors(self):
        for entry, key, val in (
            (self.c, "start_ns", self.runs["b1"]["end_ns"] - 1),
            (self.window, "concurrency", 8),
            (self.request, "ordinal", False),
            (self.request, "request_sha256", PRIVATE),
            (self.request, "completion_tokens", 23),
            (self.request, "prompt_tokens", 64),
            (self.request, "status", "failed"),
            (self.request, "finish", "stop"),
            (self.window["metrics"], "offered_requests", 63),
            (self.window["metrics"], "failed_requests", 1),
            (self.window["raw"]["requests"][4], "arrival_ns", self.request["arrival_ns"]),
        ):
            with self.subTest(key=key):
                old = entry[key]
                entry[key] = val
                self.check("INVALID", "INVALID", "INVALID")
                entry[key] = old

    def test_wrong_output_hash_or_missing_reference_is_local(self):
        self.request["output_sha256"] = PRIVATE
        self.check(correctness="INVALID")
        self.request["output_sha256"] = FIXTURES["reference"]["32"]
        self.check(correctness="MISSING", fixtures={"requests": FIXTURES["requests"]})

    def test_mean_window_rate_and_total_rate_are_separate(self):
        self.runs = make_runs((10000, [9400, 9500, 9500, 9500, 9550], 10000))
        r = self.check()["throughput"]["metrics"]["runs"]["c"]
        self.assertAlmostEqual(r["tps"], sum(r["window_tps"]) / 5)
        self.assertAlmostEqual(r["aggregate_tps"], 7680 / r["measured_seconds"])
        self.assertNotEqual(r["tps"], r["aggregate_tps"])

    def test_speedup_must_strictly_exceed_noise_or_two_percent(self):
        self.runs = make_runs((10200, 10000, 10200))
        self.check(throughput="REJECT")
        self.runs = make_runs((10200, 9999, 10200))
        self.check()
        self.runs = make_runs((10000, 9400, 9500))
        r = self.check(throughput="REJECT")["throughput"]["metrics"]
        self.assertAlmostEqual(r["threshold"], 1 + 2 * r["baseline_drift"])
        self.runs = make_runs((10000, 9400, 8000))
        self.check(throughput="INVALID")
        self.runs = make_runs((10000, [9400, 9400, 7900, 9400, 9400], 10000))
        self.check(throughput="INVALID")

    def test_latency_absolute_and_relative_limits_and_itl_observation(self):
        self.runs = make_runs(latencies={"c": (22, 2)})
        self.check()
        self.runs = make_runs(latencies={"c": (23, 2)})
        self.assertIn("ttft_budget_exceeded", self.check(latency="REJECT")["latency"]["reasons"])
        self.runs = make_runs((50000, 47500, 50000), {r: (260, 65) for r in ROLES})
        self.check()
        self.runs = make_runs((50000, 47500, 50000), {"c": (261, 66)})
        report = self.check(latency="REJECT")["latency"]
        self.assertIn("ttft_absolute_limit", report["reasons"])
        self.assertIn("tpot_absolute_limit", report["reasons"])
        self.runs = make_runs((50000, 47500, 50000), {"b2": (261, 66)})
        self.check(latency="INVALID")

    def test_itl_gaps_do_not_have_an_invented_gate(self):
        for w in self.c["windows"]:
            for request in w["raw"]["requests"]:
                events = request["events"]
                for i, e in enumerate(events):
                    e["at_ns"] = events[0]["at_ns"] + (i // 2 * 4 + (2 if i == 23 else 0)) * MS
        result = self.check()["latency"]["metrics"]
        self.assertEqual(result["itl"]["candidate_ms"], 4)
        self.assertNotIn("limit_ms", result["itl"])

    def test_known_latency_rejection_not_hidden_by_missing_role(self):
        self.runs = make_runs(latencies={"c": (300, 2)})
        self.runs["b1"] = None
        outcome = self.check("MISSING", "MISSING", "REJECT")
        self.assertEqual(outcome["latency"]["metrics"]["ttft"]["candidate_ms"], 300)

    def test_malformed_unknown_fields_never_leave_or_raise(self):
        self.window["ids"][0] = PRIVATE
        self.window["metrics"]["window_s"] = {}
        self.request["events"] = [None]
        self.check("INVALID", "INVALID", "INVALID")
        self.runs["b2"] = PRIVATE
        self.check("INVALID", "INVALID", "INVALID")

    def test_supplement_only_moves_verified_roles_after_originals(self):
        for roles in (("b1",), ("c",), ("b1", "c"), ("c", "b1")):
            with self.subTest(roles=roles):
                runs = make_runs()
                for i, role in enumerate(roles):
                    start = (4 + i) * 1_000_000 * MS
                    windows = [
                        make_window(start + j * 100000 * MS, 9500 if role == "c" else 10000)
                        for j in range(5)
                    ]
                    runs[role].update(
                        windows=windows, start_ns=start, end_ns=windows[-1]["end_ns"] + 1
                    )
                regular = evaluate(runs, FIXTURES)
                self.assertTrue(
                    all(dimension["status"] == "INVALID" for dimension in regular.values())
                )
                replayed = evaluate(runs, FIXTURES, replay_roles=roles)
                self.assertTrue(
                    all(dimension["status"] == "PASS" for dimension in replayed.values())
                )
                runs[roles[0]]["start_ns"] = runs["b2"]["end_ns"] - 1
                overlap = evaluate(runs, FIXTURES, replay_roles=roles)
                self.assertTrue(
                    all(dimension["status"] == "INVALID" for dimension in overlap.values())
                )
        for bad in (("b1", "b1"), ("extra",), True, ([],)):
            result = evaluate(self.runs, FIXTURES, replay_roles=bad)
            self.assertTrue(all(dimension["status"] == "INVALID" for dimension in result.values()))

    def test_partial_role_preserves_only_measured_components(self):
        self.c["windows"][2] = None
        result = self.check("MISSING", "MISSING", "MISSING")
        perf = result["throughput"]["metrics"]
        self.assertEqual(perf["runs"]["c"]["windows"], 4)
        self.assertEqual(perf["runs"]["c"]["output_tokens"], 6144)
        self.assertNotIn("speedup", perf)
        self.assertEqual(result["latency"]["metrics"]["runs"]["c"]["timed_requests"], 256)
        self.assertNotIn("candidate_ms", result["latency"]["metrics"]["itl"])

    def test_one_missing_event_cannot_mask_known_bad_p95_in_same_window(self):
        self.request["events"][0]["at_ns"] = None
        for r in self.window["raw"]["requests"][1:18]:
            for e in r["events"]:
                e["at_ns"] += 280 * MS
            r["end_ns"] += 280 * MS
        result = self.check(latency="REJECT")
        self.assertEqual(result["latency"]["metrics"]["runs"]["c"]["timed_requests"], 319)
        self.assertNotIn("candidate_ms", result["latency"]["metrics"]["ttft"])

    def test_missing_digest_cannot_mask_known_bad_output(self):
        self.window["ids"][0][0] = 200
        del self.request["output_sha256"]
        self.check(correctness="REJECT")

    def test_missing_throughput_counter_is_local(self):
        del self.window["metrics"]["window_s"]
        result = self.check(throughput="MISSING")
        self.assertEqual(result["throughput"]["missing_roles"], ["c"])

    def test_missing_clock_or_aggregate_preserves_full_token_and_latency_evidence(self):
        baseline = self.check()
        for section, key in (
            ("metrics", "window_s"),
            ("metrics", "output_tok_s"),
            ("metrics", "output_tokens"),
            ("metrics", "offered_requests"),
            ("metrics", "successful_requests"),
            ("raw", "clock"),
            ("raw", "start_ns"),
            ("raw", "end_ns"),
            (None, "start_ns"),
            (None, "end_ns"),
            (None, "metrics"),
        ):
            with self.subTest(section=section, key=key):
                obj = self.window[section] if section else self.window
                value = obj.pop(key)
                report = self.check(throughput="MISSING")
                obj[key] = value
                self.assertEqual(report["correctness"], baseline["correctness"])
                self.assertEqual(report["latency"], baseline["latency"])
                self.assertEqual(report["throughput"]["missing_roles"], ["c"])
                metrics = report["throughput"]["metrics"]
                self.assertEqual(metrics["runs"]["c"]["windows"], 4)
                self.assertNotIn("candidate_tps", metrics)
                self.assertNotIn("speedup", metrics)

    def test_no_window_clock_does_not_reconstruct_throughput_or_hide_wrong_answers(self):
        for window in self.c["windows"]:
            for obj in (window, window["raw"]):
                del obj["start_ns"], obj["end_ns"]
            del window["raw"]["clock"]
        self.window["ids"][0][0] = 123
        report = self.check("REJECT", "MISSING")
        self.assertNotIn("c", report["throughput"]["metrics"]["runs"])
        self.assertEqual(report["correctness"]["metrics"]["mismatched_requests"], 1)
        self.assertEqual(report["latency"]["metrics"]["runs"]["c"]["timed_requests"], 320)

    def test_missing_start_does_not_hide_conflicting_end_and_wrong_clock(self):
        del self.window["raw"]["start_ns"]
        self.window["end_ns"] -= 1
        self.check("INVALID", "INVALID", "INVALID")
        self.window["end_ns"] += 1
        self.window["raw"]["clock"] = "wrong"
        self.check("INVALID", "INVALID", "INVALID")

    def test_partial_clock_still_bounds_requests_and_neighboring_windows(self):
        first, second = self.c["windows"][:2]
        for obj in (first, first["raw"]):
            del obj["end_ns"]
        second["start_ns"] = second["raw"]["start_ns"] = self.request["end_ns"] - 1
        self.check("INVALID", "INVALID", "INVALID")
        second["start_ns"] = second["raw"]["start_ns"] = second["raw"]["requests"][0]["arrival_ns"]
        self.request["arrival_ns"] = self.c["start_ns"] - 1
        self.check("INVALID", "INVALID", "INVALID")

    def test_missing_counter_and_clock_preserve_stream_faults(self):
        del self.window["metrics"]["window_s"]
        del self.window["raw"]["start_ns"]
        self.window["metrics"]["coalesced_requests"] = 1
        report = self.check("PASS", "MISSING", "MISSING")
        self.assertEqual(report["latency"]["reasons"], ["missing_token_timestamps"])
        self.request["request_sha256"] = PRIVATE
        self.check("INVALID", "INVALID", "INVALID")

    def test_partial_rate_never_hides_a_contradiction(self):
        del self.window["metrics"]["window_s"]
        self.window["metrics"]["output_tok_s"] = 123
        self.check(throughput="INVALID")
        self.window["metrics"]["window_s"] = 2
        del self.window["end_ns"]
        self.check(throughput="INVALID")
