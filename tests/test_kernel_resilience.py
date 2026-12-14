"""Offline director retries and checkpoint publication."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework.pilots.kernel_loop import council, resilience
from agent_framework.pilots.kernel_loop.resilience import load_checkpoint, save_checkpoint


class ResilienceTest(unittest.TestCase):
    def exercise(self, responses, **options):
        fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.dest = fixture.path
        self.delays = []
        council.complete.side_effect = responses
        with redirect_stdout(StringIO()):
            result = council.run(
                self.dest, [fixture.site], fixture.root / "cfg", [], 1, 1,
                layered=False, memory=False, _sleep=self.delays.append, **options,
            )
        events = map(json.loads, (self.dest / "journal.jsonl").read_text().splitlines())
        self.retries = [row for row in events if row["event"] == "director.retry"]
        self.assertEqual(council.complete.call_count, len(self.retries) + 1)
        return result

    def test_transient_error_retries_and_succeeds(self):
        stop = dict(action="stop", count=0, parents=[], instructions="", reason="done")
        responses = [council.TransportError(), council.TransportError(), json.dumps(stop)]
        self.assertEqual(self.exercise(responses, director_retries=2), "director")
        self.assertEqual(self.delays, [2.0, 4.0])
        self.assertEqual(
            [(e["epoch"], e["attempt"], e["delay_s"], e["reason"]) for e in self.retries],
            [(1, 0, 2.0, "TransportError"), (1, 1, 4.0, "TransportError")],
        )
        self.assertEqual(load_checkpoint(self.dest)["termination"], "director")
        summary = json.loads((self.dest / "summary.json").read_text())
        self.assertEqual(summary["costs"]["calls"], 3)

    def test_exhausted_retries_writes_checkpoint_and_fails(self):
        result = self.exercise(council.CapacityTimeout, director_retries=1)
        self.assertEqual(result, "director_failed")
        self.assertEqual([e["reason"] for e in self.retries], ["CapacityTimeout"])
        checkpoint = load_checkpoint(self.dest)
        self.assertEqual(checkpoint["termination"], result)
        self.assertEqual((checkpoint["epoch"], checkpoint["used"], checkpoint["budget"]), (1, 0, 1))

    def test_non_transient_errors_never_retried(self):
        for error, reason in [(council.OperatorStop, "operator"), (ValueError, "director_failed")]:
            with self.subTest(error=error):
                self.assertEqual(self.exercise(error, director_retries=3), reason)
                self.assertEqual(self.retries, [])
                self.assertEqual(self.delays, [])
                self.assertEqual(load_checkpoint(self.dest)["termination"], reason)

    def test_default_zero_retries_preserves_legacy_behavior(self):
        self.assertEqual(self.exercise(council.TransportError), "director_failed")
        self.assertEqual(self.retries, [])
        self.assertEqual(self.delays, [])
        self.assertIsNone(load_checkpoint(self.dest))

    def test_checkpoint_roundtrip_and_missing(self):
        dest = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.assertIsNone(load_checkpoint(dest))
        fields = dict(epoch=2, stage="compute", used=3, budget=5)
        save_checkpoint(dest, **fields, parents={"z": {}, "a": {}})
        data = load_checkpoint(dest)
        self.assertGreater(data["updated_at_ns"], 0)
        self.assertEqual(
            data, dict(fields, version=1, updated_at_ns=data["updated_at_ns"],
                       parent_ids=["a", "z"], termination=None),
        )
        with patch.object(resilience.os, "replace", side_effect=OSError):
            with self.assertRaises(OSError):
                save_checkpoint(dest, **fields, parents={})
        self.assertEqual(load_checkpoint(dest), data)
        path = dest / "checkpoint.json"
        self.assertEqual(list(dest.iterdir()), [path])
        for invalid in ({"version": 2}, {"used": 6}, {"epoch": True}, {"parent_ids": "a"}):
            path.write_text(json.dumps(dict(data, **invalid)))
            with self.assertRaises(ValueError):
                load_checkpoint(dest)
