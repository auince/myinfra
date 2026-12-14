"""Offline control restoration, exclusive device sequencing and receipt replay."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import council, recall
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import SiteUnsafe, save


class Recover(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve()
        self.root = base / "site"
        self.prior = "URC100001R1"
        self.site = Site(self.root, "GPU-12345678-abcd", "F1", self.prior)
        self.key = "c100002r1"
        self.work = base / "C1" / "C100002"
        self.task = "UXC100002R1"
        self.control(self.prior, 10)
        self.invalid = {self.prior}
        repo = self.work / ("checkout-" + self.key)
        repo.mkdir(parents=True)
        build = self.work / ("build-" + self.key)
        build.mkdir()
        save(self.work / (self.key + ".json"), {})
        save(build / "build.json", dict(base="base"))
        self.job = self.key, self.work, {}, (self.key, repo, dict(base="base"))
        self.events = []
        for module in [council, recall]:
            self.enterContext(patch.object(module, "inspect_baseline", side_effect=self.inspect))
        self.enterContext(patch.object(council, "launch", side_effect=self.launch))
        self.enterContext(patch.object(council, "run_one", side_effect=self.run_one))
        self.enterContext(redirect_stdout(StringIO()))

    def control(self, task, start):
        f = self.root / "scratch" / task
        f.mkdir(parents=True)
        save(
            f / "run-context.json",
            dict(
                attempt_id=task,
                run_id=task,
                framework_commit="base",
                workload_sha256="input",
                target="target",
                deployment_sha256="deploy",
            ),
        )
        (self.root / (task + ".control")).write_text(
            "GPU-12345678 acquired MiB 14\nGPU-12345678 released\n"
        )
        save(f / "clean", dict(code=0, time_ns=start + 5))
        (f / "lease").write_text(str(start))

    def inspect(self, root, task):
        if task in self.invalid:
            return dict(status="INVALID", reasons=["request_conservation"])
        return dict(status="READY")

    def launch(self, root, task):
        self.events.append(("restore", task))
        self.control(task, 20)

    def run_one(self, root, work, turn, first, prepared, device):
        self.events.append(("candidate", first))
        return dict(status="INVALID", reasons=["site_trial_failed"]), first

    def replay(self, row):
        controls = {self.root: self.prior}
        recall._recover_control([self.site], controls, row, self.key)
        return controls[self.root]

    def test_invalid_prior_recovers_once_and_preserves_later_failure(self):
        row = council.evaluate(self.site, self.job)[-1]
        self.assertEqual(self.events, [("restore", self.task), ("candidate", self.task)])
        self.assertEqual(row["status"], "INVALID")
        self.assertEqual(self.replay(row), self.task)
        self.assertEqual(self.site.first, self.task)
        self.assertEqual(
            [
                json.loads(x)["event"]
                for x in (self.work / "journal.jsonl").read_text().splitlines()
            ],
            ["control.recovery.start", "control.recovery.ready"],
        )
        with self.assertRaises(KeyError):
            self.replay(dict(status="INVALID"))
        with self.assertRaises(ValueError):
            self.replay(dict(row, recovery=dict(row["recovery"], device="other")))
        self.invalid.clear()
        with self.assertRaises(ValueError):
            self.replay(row)

    def test_valid_prior_or_legacy_record_does_not_refresh(self):
        self.invalid.clear()
        row = council.evaluate(self.site, self.job)[-1]
        self.assertEqual(self.events, [("candidate", self.prior)])
        self.assertNotIn("recovery", row)
        self.assertEqual(self.replay(row), self.prior)

    def test_failed_recovery_pauses_without_running_candidate(self):
        self.invalid.add(self.task)
        with self.assertRaises(SiteUnsafe):
            council.evaluate(self.site, self.job)
        self.assertEqual(self.events, [("restore", self.task)])
        self.assertTrue((self.root / "PAUSED.json").exists())
        self.assertEqual(self.site.first, self.prior)

    def test_replay_rejects_modified_control_or_missing_evidence(self):
        row = council.evaluate(self.site, self.job)[-1]
        f = self.root / "scratch" / self.task
        save(f / "added.json", {})
        with self.assertRaises(ValueError):
            self.replay(row)
        (f / "added.json").unlink()
        (f / "lease").write_text("13")
        with self.assertRaises(ValueError):
            self.replay(row)
