"""Per-round accounting on local, synthetic journals. No model or GPU is used."""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from test_kernel_dimension_report import PRIVATE, A, B, event, outcome, snapshot, task

from agent_framework.pilots.kernel_loop import round_report as rr
from agent_framework.pilots.kernel_loop.dispatch import Site

_NS = 1_000_000_000
_START = 1700000000


def _write(path, value):
    path.write_text(json.dumps(value))


def _sample(second, device, pct):
    t = datetime.fromtimestamp(_START + second).strftime("%Y/%m/%d %H:%M:%S.%f")
    return f"{t},{device},{pct},1024\n"


def _passed(node, before, after):
    return {
        "node_id": node,
        "history": False,
        "status": "PASS",
        "reasons": [],
        "metrics": {
            "baseline_tps": before,
            "candidate_tps": after,
            "speedup": after / before,
            "threshold": 1.01,
        },
        "review": {"status": "PASS", "replayed": True, "verdict_sha256": "1" * 64},
    }


class RoundReport(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / "C7"
        self.root.mkdir()
        self.sites = [Site(self.home / (PRIVATE + dev), dev, "F5", "UBF5") for dev in (A, B)]
        self.csv = self.home / "samples.csv"
        self.prior = {A: "UBF5", B: "UBF5"}
        for site in self.sites:
            task(site.root, site.first, site.device)
        _write(
            self.root / "sites.json",
            [{"device": dev, "baseline": "UBF5", "observation": "F5"} for dev in (A, B)],
        )
        _write(self.root / "summary.json", {"scheduling": {"budget": 9}})
        self.log(0, "director.request")
        self.assess = self.enterContext(
            patch.object(rr.dimension_report, "_assess", return_value=outcome())
        )
        self.enterContext(
            patch("subprocess.Popen", side_effect=AssertionError("unexpected launch"))
        )

    def log(self, second, kind, **fields):
        event(self.root, (_START + second) * _NS, kind, **fields)

    def job(self, number, start, status="REJECT", slot=0, reason=PRIVATE, *, close=True):
        site = self.sites[slot]
        key = f"c7{number:05d}r1"
        path = self.root / key[:-2].upper()
        path.mkdir()
        self.log(start, "reserved", node=key)
        if status != "BUILD_REJECT":
            self.log(start, "device.start", device=site.device, node=key)
            ids = [self.prior[site.device], "UC" + key.upper(), "UR" + key.upper()]
            for off, kind, name in ((1, "candidate.start", ids[1]), (4, "rollback.start", ids[2])):
                task(site.root, name, site.device)
                event(path, (_START + start + off) * _NS, kind, task=name)
            event(path, (_START + start + 8) * _NS, "verifier.start", ids=ids)
            self.prior[site.device] = ids[2]
            if not close:
                return key
            self.log(start + 10, "device.end", device=site.device, node=key)
        if status:
            self.log(start + 11, "node.finished", node=key, status=status)
            _write(path / "outcome.json", {"status": status, "label": key, "reasons": [reason]})
        return key

    def test_incomplete_gpu_work_counts_in_denominator_and_no_api_double_counting(self):
        self.log(2, "api.start", request="director1")
        self.log(3, "api.start", request=PRIVATE)
        self.job(1, 5)
        self.job(2, 5, "INVALID", 1, "request_conservation")
        self.log(10, "api.end", request=PRIVATE)
        self.log(15, "api.end", request="director1")
        self.job(3, 20, None)
        self.job(4, 32, "BUILD_REJECT")
        self.log(3600, "director.finished")
        self.csv.write_text(
            _sample(6, 0, 20) + _sample(7, 0, 60) + _sample(6, 1, 80) + _sample(0, 4, 0)
        )
        before = snapshot(self.home)
        data = rr.report(self.root, self.sites, samples=self.csv)
        self.assertEqual(before, snapshot(self.home))
        self.assertFalse(data["formal"] or data["acceptance_eligible"] or data["provisional"])
        self.assertEqual(data["gain_status"], "no_pass")
        self.assertEqual(
            data["kpi"],
            {
                "elapsed_s": 3600,
                "valid": 1,
                "fast_rejected": 0,
                "valid_per_hour": 1,
                "valid_pct": 33.3333,
                "node_valid_pct": 25,
                "verified_gain": None,
                "baseline_tps": None,
                "candidate_tps": None,
                "jobs": 3,
                "unresolved_jobs": 1,
                "mean_job_s": 10,
                "gpu_mean_pct": 60,
                "api_peak": 2,
                "api_during_jobs_pct": 50,
            },
        )
        self.assertEqual(data["devices"]["invalid"], 1)
        self.assertEqual(data["failure"]["request_conservation"]["affected"], 1)
        self.assertEqual(data["failure"]["codes"]["BUILD_REJECT"], {"unclassified": 1})
        self.assertEqual(data["assessment"]["assessed"], 3)
        self.assertEqual(data["dimensions"]["latency"]["missing"], 3)
        self.assertEqual(data["after_retest"]["replayed"], 0)
        self.assertEqual(data["phases"]["rollback"]["duration_s"]["mean"], 4)
        for secret in (PRIVATE, A, B, "c700001r1", "URC700001R1"):
            self.assertNotIn(secret, json.dumps(data, allow_nan=False))

    def test_gain_requires_replay_and_uses_one_paired_winner(self):
        first = self.job(1, 2, "PASS")
        second = self.job(2, 14, "PASS", 1)
        self.log(35, "director.finished")
        data = rr.report(self.root, self.sites)
        self.assertEqual(data["gain_status"], "unverified")
        self.assertIsNone(data["kpi"]["verified_gain"])
        rows = [_passed(first, 200, 220), _passed(second, 180, 207)]
        with (
            patch.object(rr.coverage, "_index", return_value={}),
            patch.object(
                rr.recall,
                "read_council",
                return_value=({"run_id": "C7", "nodes": rows}, {first: {}, second: {}}),
            ),
        ):
            data = rr.report(self.root, self.sites)
            self.assertEqual(data["gain_status"], "replayed")
            self.assertEqual(data["kpi"]["baseline_tps"], 180)
            self.assertEqual(data["kpi"]["candidate_tps"], 207)
            self.assertEqual(data["kpi"]["verified_gain"], 0.15)
            self.assertFalse(data["acceptance_eligible"])
            rows[1]["history"] = True
            self.assertIsNone(rr.report(self.root, self.sites)["kpi"]["verified_gain"])
            rows[1]["history"] = False
            rows[0]["review"]["replayed"] = False
            self.assertIsNone(rr.report(self.root, self.sites)["kpi"]["verified_gain"])

    def test_fast_reject_counts_as_a_job_without_diluting_replayed_gain(self):
        fast = "c700001r1"
        work = self.root / fast[:-2].upper()
        work.mkdir()
        self.log(1, "reserved", node=fast)
        self.log(2, "device.start", device=A, node=fast)
        self.log(8, "device.end", device=A, node=fast)
        self.log(9, "node.finished", node=fast, status="REJECT")
        _write(work / "outcome.json", dict(status="REJECT", label=fast, fast_rejected=True))
        passed = self.job(2, 16, "PASS", 1)
        self.log(3600, "director.finished")
        skipped = dict(
            node_id=fast,
            status="REJECT",
            history=False,
            review=dict(status="REJECT", fast_rejected=True, replayed=False),
        )
        council = {"run_id": "C7", "nodes": [skipped, _passed(passed, 200, 220)]}
        patches = {passed: {}}
        with (
            patch.object(rr.coverage, "_index", return_value={}),
            patch.object(rr.recall, "read_council", return_value=(council, patches)),
        ):
            data = rr.report(self.root, self.sites)
            kpi = data["kpi"]
            self.assertEqual(data["gain_status"], "replayed")
            self.assertEqual(kpi["verified_gain"], 0.10)
            self.assertEqual((data["nodes"]["valid"], data["nodes"]["fast_rejected"]), (1, 1))
            self.assertEqual((kpi["jobs"], kpi["fast_rejected"], kpi["valid"]), (2, 1, 1))
            self.assertEqual(kpi["valid_per_hour"], 1)
            self.assertEqual((kpi["valid_pct"], kpi["node_valid_pct"]), (50, 50))
            self.assertEqual(kpi["unresolved_jobs"], 0)
            self.assertEqual(data["devices"]["resolved"], 2)
            self.assertEqual(data["devices"]["invalid"], 0)
            self.assertNotIn("unbound_outcomes", data["issues"])
            patches.clear()
            self.assertEqual(rr.report(self.root, self.sites)["gain_status"], "unverified")

    def test_live_job_is_provisional_and_no_replay(self):
        self.job(1, 5, "PASS")
        self.job(2, 20, close=False)
        with patch.object(rr.recall, "read_council", side_effect=AssertionError):
            data = rr.report(self.root, self.sites, now_ns=(_START + 32) * _NS)
        self.assertEqual(data["state"], "unsealed")
        self.assertTrue(data["provisional"])
        self.assertEqual(data["kpi"]["valid_pct"], 50)
        self.assertEqual(data["kpi"]["unresolved_jobs"], 1)
        self.assertIsNone(data["kpi"]["verified_gain"])
        self.assertEqual(data["devices"]["duration_s"]["count"], 1)
        self.assertEqual(data["devices"]["invalid"], 0)

    def test_supplement_cannot_replace_frozen_invalid(self):
        self.job(1, 5, "INVALID")
        self.log(20, "director.finished")
        measured = rr.dimension_report.report(self.root, self.sites)
        after = measured["after_retest"]
        after.update(replayed=1, roles=2)
        after["dimensions"]["latency"].update(missing=0, measured=1, passed=1)
        with patch.object(rr.dimension_report, "report", return_value=measured):
            data = rr.report(self.root, self.sites)
        self.assertEqual(data["dimensions"]["latency"]["missing"], 1)
        self.assertEqual(data["after_retest"]["dimensions"]["latency"]["passed"], 1)
        self.assertEqual(data["kpi"]["valid"], 0)
        self.assertIsNone(data["kpi"]["verified_gain"])

    def test_existing_physical_indices_and_missing_device(self):
        self.job(1, 5)
        self.log(22, "director.finished")
        self.csv.write_text(_sample(6, 3, 30) + _sample(7, 5, 90) + _sample(7, 0, 99))
        data = rr.report(self.root, self.sites[::-1], samples=self.csv, indices=[3, 5])
        self.assertEqual(data["kpi"]["gpu_mean_pct"], 60)
        self.assertEqual(data["phases"]["candidate"]["first_nonzero_s"]["mean"], 1)
        self.csv.write_text(_sample(6, 3, 30))
        data = rr.report(self.root, self.sites, samples=self.csv, indices=[3, 5])
        self.assertIsNone(data["kpi"]["gpu_mean_pct"])
        self.assertEqual(data["devices"]["hardware"]["missing"], 1)
        self.assertIsNone(data["devices"]["hardware"]["sites"][1])
        self.csv.unlink()
        data = rr.report(self.root, self.sites, samples=self.csv)
        self.assertEqual(data["issues"]["samples_unavailable"], 1)
        self.assertEqual(data["kpi"]["mean_job_s"], 10)
        for slots in ([2, 2], [1], [True, 5], [-1, 5]):
            with self.assertRaises(ValueError):
                rr.report(self.root, self.sites, indices=slots)

    def test_broken_intervals_never_increase_valid_count(self):
        self.log(2, "device.end", node="c700001r1", device=A)
        self.log(3, "node.finished", node="c700001r1", status="PASS")
        self.log(4, "device.start", node="c700002r1", device=A)
        self.log(5, "device.end", node="c700002r1", device=B)
        self.log(6, "node.finished", node="c700002r1", status="REJECT")
        self.log(7, "director.finished")
        data = rr.report(self.root, self.sites)
        self.assertEqual(data["kpi"]["jobs"], 2)
        self.assertEqual(data["kpi"]["unresolved_jobs"], 2)
        self.assertEqual(data["kpi"]["valid"], 0)
        self.assertEqual(data["kpi"]["valid_pct"], 0)
        self.assertIsNone(data["kpi"]["verified_gain"])
        self.assertIsNone(data["kpi"]["api_during_jobs_pct"])
