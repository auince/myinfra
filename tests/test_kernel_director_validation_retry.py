"""Offline Director validation recovery and continuous launcher defaults."""

import json
import os
import shlex
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures
import test_kernel_fast_reject_advance as fast_reject

from agent_framework.pilots.kernel_loop import council, trace_archive, trace_report, utilization
from agent_framework.pilots.kernel_loop.observe import save


INVALID = json.dumps(dict(action="continue", parents=["l1r2"], count=1,
                          reason="try", instructions="edit"))
STOP = json.dumps(dict(action="stop", parents=[], count=0, reason="done", instructions=""))


class DirectorValidationRetry(unittest.TestCase):
    def exercise(self, responses, **options):
        fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.dest = fixture.path
        state = fast_reject.snapshot()
        state.pop("stage")
        state.update(round=1, remaining=1, slots=1)
        council.complete.side_effect = responses
        with patch.object(council, "overview", return_value=state), redirect_stdout(StringIO()):
            result = council.run(
                self.dest, [fixture.site], fixture.root / "cfg", [], 1, 1,
                layered=False, memory=False, **options,
            )
        self.prompts = [call.args[1] for call in council.complete.call_args_list]
        events = map(json.loads, (self.dest / "journal.jsonl").read_text().splitlines())
        self.retries = [row for row in events if row["event"] == "director.validation_retry"]
        return result

    def test_corrects_fast_rejected_parent(self):
        self.assertEqual(self.exercise([INVALID, STOP], director_validation_retries=2), "director")
        first, second = self.prompts
        self.assertNotIn("宿主校验提示", first)
        self.assertIn("宿主校验提示：上次指令未通过校验（unknown or ineligible parent）", second)
        self.assertIn("fast_rejected: true", second)
        retry, = self.retries
        self.assertEqual((retry["epoch"], retry["attempt"], retry["reason"]),
                         (1, 0, "unknown or ineligible parent"))
        self.assertTrue((self.dest / "failed-director1-val1" / "snapshot.json").is_file())
        summary = json.loads((self.dest / "summary.json").read_text())
        self.assertEqual(summary["costs"]["calls"], 2)

    def test_exhaustion(self):
        result = self.exercise([INVALID, INVALID], director_validation_retries=1)
        self.assertEqual(result, "director_failed")
        self.assertEqual(len(self.prompts), 2)
        self.assertEqual(len(self.retries), 1)

    def test_retry_preserves_timing_billing_and_archived_replies(self):
        vault = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve() / "vault"
        replies = iter((INVALID, STOP))

        def complete(config, prompt, out):
            reply = next(replies)
            digest = sha256(prompt.encode()).hexdigest()
            save(out / "request.json", {"model": "test", "prompt_sha256": digest})
            save(out / "proposal.json", {"text": reply})
            if reply == INVALID:
                # A scan while the first call is live must survive its subsequent rename.
                trace_archive.archive(vault, [self.dest.parent], only_run=self.dest.name)
            return reply

        self.assertEqual(self.exercise(complete, director_validation_retries=1), "director")
        events = list(map(json.loads, (self.dest / "journal.jsonl").read_text().splitlines()))
        starts = {r["request"]: r["ts_ns"] for r in events if r["event"] == "api.start"}
        ends = {r["request"]: r["ts_ns"] for r in events if r["event"] == "api.end"}
        self.assertEqual(list(starts), ["director1", "director1-attempt2"])
        self.assertEqual(list(ends), list(starts))
        timeline = utilization.report(self.dest)
        self.assertEqual(timeline["api"]["requests"], 2)
        self.assertEqual(timeline["api"]["untimed"], 0)
        self.assertNotIn("duplicate_events", timeline["issues"])
        with closing(sqlite3.connect(self.dest / "tree.db")) as db:
            self.assertEqual(
                dict(db.execute("SELECT id, calls FROM charges")),
                {"director1": 1, "director1:retry1": 1},
            )

        trace_archive.archive(vault, [self.dest.parent], only_run=self.dest.name)
        rows = map(json.loads, (vault / "index.jsonl").read_text().splitlines())
        latest = {r["request"]: r for r in rows}
        self.assertEqual(latest.keys(), starts.keys())
        for key, reply in zip(starts, (INVALID, STOP), strict=True):
            row = latest[key]
            self.assertEqual((row["start_ns"], row["end_ns"]), (starts[key], ends[key]))
            proposal = json.loads((vault / row["path"] / "proposal.json").read_text())
            self.assertEqual(proposal["text"], reply)
        self.assertEqual(trace_report.report(vault)["archive"]["verified"], 2)

    def test_disabled_by_default(self):
        self.assertEqual(self.exercise([INVALID]), "director_failed")
        self.assertEqual(len(self.prompts), 1)
        self.assertEqual(self.retries, [])

    def test_launcher_defaults(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        site = root / "sites" / "one"
        site.mkdir(parents=True)
        (site / "UNSYS.control").write_text("GPU-12345678-1234-1234-1234-123456789abc\n")
        output = subprocess.check_output(
            ["bash", "scripts/run_continuous_l40.sh", "--dry-run"],
            env=dict(PATH=os.environ["PATH"], MYINFRA_SPRINT_DIR=str(root)), text=True,
        )
        args = shlex.split(output)
        self.assertEqual(args[args.index("--director-validation-retries") + 1], "2")
        self.assertIn("--monitor-report", args)
