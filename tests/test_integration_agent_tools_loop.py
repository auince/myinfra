"""Continuous host boundary tests. No real provider configuration or site environment."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from agent_framework.integration.agent_tools import loop
from agent_framework.integration.agent_tools._loop_host import ParentReader, export, redact


class LoopBoundaryTests(unittest.TestCase):
    def test_public_arguments_do_not_authorize(self):
        for argv in ([], ["run"], ["resume"], ["run", "--mock"], ["--api-config", "-"]):
            out = StringIO()
            with redirect_stdout(out):
                self.assertEqual(loop.main(argv), 2)
            reply = json.loads(out.getvalue())
            self.assertIn("trusted controller and site deployment", reply["missing"])
            self.assertFalse(reply["ok"])

    def test_ownership_is_exclusive_and_route_is_continuous(self):
        with TemporaryDirectory() as directory:
            work = Path(directory).resolve()
            with loop.ownership(work), self.assertRaises(BlockingIOError):
                with loop.ownership(work):
                    self.fail()
            for mode in ("run", "resume"):
                self.assertEqual(loop.cli(mode, work, work / "route")[1:4],
                                 ["cli.js", mode, "--continuous"])
            with self.assertRaises(ValueError):
                loop.cli("steer", work, work / "route")

    def test_absent_claim_reader_never_falls_back(self):
        reader = ParentReader(None, "fixture", "marker.py")
        args = dict(path="marker.py", repo_id="fixture", revision_id="same")
        for body in (args, dict(args, continue_id="other")):
            self.assertFalse(reader.call("source_read", body)["ok"])

    def test_monitor_file_keeps_cursor_and_withholds_text(self):
        data = dict(nodes=[dict(hypothesis="internal", analysis=dict(
            findings="internal", next_steps="internal", decision="stop", evidence_ids=["internal"]))],
                    snapshot_cursor=11, cursor=9, has_more=True)
        with TemporaryDirectory() as directory:
            work = Path(directory)
            export(work, redact(data))
            path = work / "tree.json"
            self.assertFalse(path.stat().st_mode & 0o077)
            self.assertNotIn("internal", path.read_text())
            public = json.loads(path.read_text())
            self.assertEqual(public["snapshot_cursor"], 11)
            self.assertEqual(public["nodes"][0]["analysis"]["decision"], "stop")
            self.assertEqual(data["nodes"][0]["hypothesis"], "internal")
