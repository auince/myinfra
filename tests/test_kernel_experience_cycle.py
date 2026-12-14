"""Offline checks for a fixed, bounded verification cohort. No server access."""

import json
import tempfile
import time
import unittest
from contextlib import nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from agent_framework.pilots.kernel_loop import experience_cycle as ec
from agent_framework.pilots.kernel_loop.observe import save


class Cohort(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = base / "study"
        self.cfg = base / "config"
        self.cfg.mkdir()
        self.flag = self.cfg / "api-trace.enabled"
        self.flag.write_text("private-v1")
        self.flag.chmod(0o600)
        self.vault = base / "vault"
        self.site = ec.Site(base / "site", "fixture", "F5", "")
        (self.site.root / "scratch").mkdir(parents=True)
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(
            patch.object(
                ec,
                "recording",
                side_effect=lambda *a: nullcontext(Mock(summary=lambda: dict(samples=1))),
            )
        )
        self.council = self.enterContext(patch.object(ec.council, "run", side_effect=self.tree))
        self.results = []
        self.enterContext(
            patch.object(ec.learning, "report", side_effect=lambda *args: {"waves": self.results})
        )
        self.enterContext(
            patch.object(ec.experience_report, "report", return_value={"observed_comparisons": 2})
        )
        self.fail = None
        self.stop = False
        self.drift = False

    def tree(self, dest, sites, config, histories, width, budget, **opts):
        self.assertTrue((self.root / "cohort-plan.json").is_file())
        self.assertIsNot(sites[0], self.site)
        self.assertEqual(sites[0].first, "")
        sites[0].first = "local"
        self.assertEqual(budget, 4)
        dest.mkdir(mode=0o700)
        save(
            dest / "memory-policy.json",
            dict(
                enabled=opts["memory"],
                recalled=["E101"] if opts["memory"] and not opts["cold_memory"] else [],
            ),
        )
        req = dest / "director1"
        req.mkdir()
        save(req / "request.json", {})
        if self.fail:
            return self.fail
        self.results.append({"run": dest.name})
        if self.drift:
            (self.root / "cohort-plan.json").write_text("{}")
        if self.stop:
            (self.root / "STOP").touch()
        return "budget"

    def run_cycle(self):
        return ec.run(self.root, [self.site], self.cfg, self.vault, prefix="E10", budget=24)

    def test_equal_caps_and_fresh_contexts(self):
        r = self.run_cycle()
        self.assertEqual(r["termination"], "complete")
        self.assertEqual(sum(row["budget"] for row in r["completed"]), 24)
        self.assertEqual(r["observed_comparisons"], 2)
        modes = [(x.kwargs["memory"], x.kwargs["cold_memory"]) for x in self.council.call_args_list]
        for v in [(True, False), (False, False), (True, True)]:
            self.assertEqual(modes.count(v), 2)
        self.assertEqual(len((self.vault / "index.jsonl").read_text().splitlines()), 6)
        self.assertEqual(self.site.first, "")
        self.assertEqual(len(json.loads((self.root / "cohort-plan.json").read_text())["trees"]), 6)

    def test_failure_kept_no_retries(self):
        self.fail = "director_failed"
        r = self.run_cycle()
        self.assertEqual(r["termination"], self.fail)
        self.assertEqual(r["observed_comparisons"], 0)
        self.assertEqual(self.council.call_count, 1)
        self.assertTrue((self.vault / "index.jsonl").exists())

    def test_manual_stop_does_not_hand_out_unused_capacity(self):
        self.stop = True
        r = self.run_cycle()
        self.assertEqual(r["termination"], "operator_or_site_stop")
        self.assertEqual(r["observed_comparisons"], 0)
        self.council.assert_called_once()

    def test_stop_receives_mid_run(self):
        self.root.mkdir()
        dest = self.root / "E101"
        dest.mkdir()
        with ec._stop_bridge(self.root, dest):
            (self.root / "STOP").touch()
            for _ in range(100):
                if (dest / "STOP").exists():
                    break
                time.sleep(0.01)
        self.assertTrue((dest / "STOP").is_file())

    def test_plan_drift_fails_closed(self):
        self.drift = True
        with self.assertRaises(ValueError):
            self.run_cycle()
        self.council.assert_called_once()

    def test_no_untraced_or_conflicting_trial(self):
        conflict = self.site.root / "scratch/UCE10300001R1"
        conflict.mkdir()
        with self.assertRaises(ValueError):
            self.run_cycle()
        conflict.rmdir()
        self.flag.unlink()
        with self.assertRaises(ValueError):
            self.run_cycle()
        self.council.assert_not_called()

    def test_reject_aliases_overcommit_and_bad_budgets(self):
        for inputs in [
            ("E1000", 24, 16, 8),
            ("E1", 23, 16, 8),
            ("E1", 24, 200, 1),
            ("E1", 0, 1, 1),
            ("E1", True, 1, 1),
        ]:
            with self.assertRaises(ValueError):
                ec.schedule(*inputs)
