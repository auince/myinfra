"""C13 arithmetic and withholding behavior, with synthetic learning.report waves."""

import io
import json
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import experience_report, learning
from agent_framework.pilots.kernel_loop.library import digest


def wave(n, mode, valid, passed, hours, calls, epoch=1):
    key = f"C{n}"
    enabled = mode != "disabled"
    history = mode == "replayed"
    samples = [
        {
            "node": f"{key}-{epoch}-{i}",
            "status": "PASS" if i < passed else "REJECT",
            "verdict_sha256": digest([key, epoch, i]),
            "implementation": digest(i),
            "speedup": 1.1 if i < passed else 1.0,
            "threshold": 1.02,
            "repeated_example": history and i == 0,
        }
        for i in range(valid)
    ]
    return {
        "run": key,
        "scope": digest("same environment"),
        "context": digest("same configuration"),
        "layer": "flat",
        "epoch": epoch,
        "mode": mode,
        "sources": ["C3"] if history else [],
        "archive_sha256": {
            f: digest([f, key]) for f in ("summary.json", "tree.db", "journal.jsonl")
        },
        "methods": {"director": [], "optimizer": []} if enabled else {},
        "elapsed_ns": hours * 3600 * 10**9,
        "api": {
            "director_calls": 1,
            "optimizer_calls": calls - 1,
            "optimizer_history_calls": int(history),
        },
        "samples": samples,
    }


def archive(rows):
    by_layer = defaultdict(list)
    for w in rows:
        by_layer[w["scope"], w["layer"]].append(w)
    strata = []
    for key in sorted(by_layer):
        item = learning._stratum(*key, by_layer[key])
        item["options"] = learning.verification_options(item)
        strata.append(item)
    return {"version": 1, "causal": False, "excluded": {}, "waves": rows, "strata": strata}


def matched():
    return [
        wave(1, "disabled", 1, 0, 1, 3),
        wave(2, "disabled", 3, 1, 3, 9),
        wave(3, "cold", 2, 1, 2, 4),
        wave(4, "cold", 3, 1, 2, 5),
        wave(5, "replayed", 2, 1, 1, 3),
        wave(6, "replayed", 4, 2, 1, 5),
    ]


class ExperienceReport(unittest.TestCase):
    def test_learning_report_on_an_empty_or_open_archive_has_no_comparisons(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            site = learning.Site(root, "offline", "F1", "")
            self.assertEqual(experience_report.report(learning.report(root, [site]))["strata"], [])
            (root / "C1").mkdir()
            result = experience_report.report(learning.report(root, [site]))
            self.assertEqual(result["excluded_counts"], {"not_sealed": 1})
            self.assertEqual(result["observed_comparisons"], 0)

    def test_worse_performance_is_retained_and_zero_denominators_are_withheld(self):
        rows = matched()
        rows[-1]["elapsed_ns"] *= 10
        item = experience_report.report(archive(rows))["strata"][0]
        comparison = item["comparisons"]["replayed_minus_disabled"]
        self.assertLess(comparison["difference"]["valid_per_hour"], 0)
        for w in rows[-2:]:
            w["samples"] = [{"status": "BUILD_REJECT"}]
        item = experience_report.report(archive(rows))["strata"][0]
        self.assertIsNone(item["groups"]["replayed"]["calls_per_valid"])
        self.assertIsNone(item["comparisons"]["replayed_minus_disabled"]["difference"])

    def test_rates_pool_exposure_and_drop_whole_runs(self):
        rows = matched()
        rows[-1]["api"]["unconfirmed_calls"] = 1
        rows[-1]["samples"].append({"status": "INVALID"})
        rows[0]["samples"].append({"status": "BUILD_REJECT"})
        result = experience_report.report(archive(rows))
        self.assertFalse(result["causal"])
        self.assertEqual(result["observed_comparisons"], 3)
        item = result["strata"][0]
        group = item["groups"]["replayed"]
        self.assertEqual((group["runs"], group["valid_runs"], group["valid"]), (2, 2, 6))
        self.assertEqual((group["distinct_implementations"], group["repeated_examples"]), (4, 2))
        self.assertEqual((group["calls"], group["unconfirmed_calls"]), (8, 1))
        comp = item["comparisons"]["replayed_minus_disabled"]
        point = comp["difference"]
        self.assertEqual(point["valid_per_hour"], 2)
        self.assertEqual(point["calls_per_valid"], -1.666667)
        self.assertEqual(point["pass_pct"], 25)
        self.assertEqual(point["valid_pct"], 5.714286)
        self.assertEqual(point["build_reject_pct"], -20)
        spread = comp["leave_one_run_out"]
        self.assertEqual(spread["valid_per_hour"], {"min": 1, "max": 3})
        self.assertEqual(spread["pass_pct"], {"min": 16.666667, "max": 50})

    def test_fast_rejects_count_as_assignments_only_and_do_not_qualify_a_run(self):
        rows = matched()
        fast = dict(status="REJECT", fast_rejected=True)
        rows[-1]["samples"].append(fast)
        item = experience_report.report(archive(rows))["strata"][0]
        group = item["groups"]["replayed"]
        self.assertEqual((group["assigned"], group["valid"], group["fast_rejected"]), (7, 6, 1))
        self.assertEqual((group["valid_per_hour"], group["pass_pct"]), (3, 50))
        self.assertEqual(item["groups"]["cold"]["fast_rejected"], 0)
        comparison = item["comparisons"]["replayed_minus_disabled"]
        self.assertEqual(comparison["difference"]["valid_per_hour"], 2)
        self.assertEqual(comparison["leave_one_run_out"]["valid_per_hour"], {"min": 1, "max": 3})

        rows[-1]["samples"] = [fast]
        item = experience_report.report(archive(rows))["strata"][0]
        group = item["groups"]["replayed"]
        self.assertEqual(
            (group["valid_runs"], group["valid_per_hour"], group["calls_per_valid"]), (1, 1, 4)
        )
        self.assertEqual(item["comparisons"]["replayed_minus_disabled"]["state"], "withheld")

    def test_fast_reject_flag_cannot_replace_or_contradict_a_replayed_verdict(self):
        for change in (
            dict(status="PASS", fast_rejected=True),
            dict(status="REJECT", fast_rejected=True, replayed=True),
            dict(status="REJECT", fast_rejected=1),
            dict(status="REJECT", replayed=False),
        ):
            rows = matched()
            rows[-1]["samples"].append(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                experience_report.report(archive(rows))
        rows = matched()
        rows[-1]["samples"][-1]["fast_rejected"] = True
        with self.assertRaises(ValueError):
            experience_report.report(archive(rows))

    def test_empty_waves_and_failed_runs_contribute_time_and_requests(self):
        rows = matched()
        rows += [wave(6, "replayed", 0, 0, 1, 2, epoch=2), wave(7, "replayed", 0, 0, 1, 2)]
        item = experience_report.report(archive(rows))["strata"][0]
        replayed = item["groups"]["replayed"]
        self.assertEqual((replayed["runs"], replayed["waves"], replayed["valid_runs"]), (3, 4, 2))
        self.assertEqual((replayed["valid_per_hour"], replayed["calls_per_valid"]), (1.5, 2))
        comp = item["comparisons"]["replayed_minus_disabled"]
        self.assertEqual(comp["leave_one_run_out"]["valid_per_hour"], {"min": 0, "max": 1})

    def test_missing_controls_and_many_waves_of_one_tree_are_insufficient(self):
        rows = [wave(3, "cold", 4, 2, 2, 8, epoch=i) for i in range(1, 6)] + matched()[-2:]
        result = experience_report.report(archive(rows))
        self.assertEqual(result["observed_comparisons"], 0)
        comp = result["strata"][0]["comparisons"]
        self.assertIn("missing_group", comp["replayed_minus_disabled"]["reasons"])
        self.assertIn("fewer_than_two_valid_runs_per_group", comp["replayed_minus_cold"]["reasons"])
        for row in comp.values():
            self.assertIsNone(row["difference"])
            self.assertIsNone(row["leave_one_run_out"])

    def test_unsealed_or_unverified_runs_cannot_be_silently_dropped(self):
        for reason in ("not_sealed", "unverified_tree", "reused_verdict", "unverified_exposure"):
            data = archive(matched())
            data["excluded"]["C8"] = reason
            result = experience_report.report(data)
            self.assertEqual(result["observed_comparisons"], 0)
            self.assertEqual(result["excluded_counts"], {reason: 1})
            self.assertIsNone(
                result["strata"][0]["comparisons"]["replayed_minus_cold"]["difference"]
            )
        self.assertEqual(experience_report.report(archive([]))["strata"], [])

    def test_incomparable_scope_or_layer_is_never_pooled(self):
        for field in ("scope", "layer"):
            rows = matched()
            for w in rows[:2]:
                w[field] = digest("elsewhere")
            result = experience_report.report(archive(rows))
            self.assertEqual(result["observed_comparisons"], 1)
            self.assertEqual(len(result["strata"]), 2)
            for group in result["strata"]:
                self.assertIsNone(group["comparisons"]["replayed_minus_disabled"]["difference"])

    def test_mixed_configuration_methods_receipts_or_exposure_block_the_pair(self):
        for field, change, reason in (
            ("context", digest("changed"), "different_run_context"),
            (
                "methods",
                {"director": [], "optimizer": [{"skill_id": "other"}]},
                "different_method_selection",
            ),
            (
                "api",
                {
                    "director_calls": 1,
                    "optimizer_calls": 3,
                    "optimizer_history_calls": 1,
                    "legacy_calls": 1,
                },
                "legacy_receipts",
            ),
            (
                "api",
                {"director_calls": 1, "optimizer_calls": 3, "director_history_calls": 1},
                "unconfirmed_worker_exposure",
            ),
        ):
            rows = matched()
            rows[-1][field] = change
            comp = experience_report.report(archive(rows))["strata"][0]["comparisons"]
            self.assertIn(reason, comp["replayed_minus_cold"]["reasons"])
            self.assertIsNone(comp["replayed_minus_cold"]["difference"])
            self.assertEqual(comp["cold_minus_disabled"]["state"], "observed")

    def test_rejects_inconsistent_reports_and_duplicate_verdicts(self):
        for key in ("version", "counts", "verdict", "time", "sources", "archive"):
            data = archive(matched())
            last = data["waves"][-1]
            if key == "version":
                data["version"] = True
            elif key == "counts":
                data["strata"][0]["groups"]["cold"]["passed"] += 1
            elif key == "verdict":
                last["samples"][0]["verdict_sha256"] = last["samples"][1]["verdict_sha256"]
            elif key == "time":
                last["elapsed_ns"] = 0
            elif key == "sources":
                last["sources"] = ["C9"]
            else:
                del last["archive_sha256"]["tree.db"]
            with self.subTest(key=key), self.assertRaises(ValueError):
                experience_report.report(data)

    def test_cli_reads_json_without_opening_the_archive(self):
        data = archive(matched())
        out = io.StringIO()
        with (
            patch("sys.argv", ["experience_report"]),
            patch("sys.stdin", io.StringIO(json.dumps(data))),
            redirect_stdout(out),
            patch.object(learning, "report") as load,
        ):
            experience_report.main()
        load.assert_not_called()
        self.assertEqual(json.loads(out.getvalue()), experience_report.report(data))
