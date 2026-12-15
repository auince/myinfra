"""Offline Director validation recovery and continuous launcher defaults."""

import json
import os
import shlex
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures
import test_kernel_fast_reject_advance as fast_reject

from agent_framework.pilots.kernel_loop import council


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
