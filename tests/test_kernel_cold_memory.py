"""Explicit cold controls keep current-tree learning and write-only publication."""

import hashlib
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework.pilots.kernel_loop import council, learning, recall
from agent_framework.pilots.kernel_loop.observe import save
from agent_framework.pilots.kernel_loop.planner import load


class ColdMemory(unittest.TestCase):
    def setUp(self):
        f = self.fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(patch.object(learning, "catalog", return_value=f.index))

        def complete(config, prompt, out):
            save(
                out / "request.json",
                {"model": "fixture", "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()},
            )
            return f.complete(config, prompt, out)

        council.complete.side_effect = complete

    def exercise(self, name, *, histories=(), **options):
        f = self.fixture
        dest = f.root / name
        council.run(dest, [f.site], f.root / "cfg", histories, 2, 4, reserve=0, **options)
        return load(dest / "summary.json")

    def test_cold_skips_history_keeps_methods_learns_locally_and_publishes(self):
        f = self.fixture
        old = self.exercise("C8")
        scope = old["memory"]["scope"]
        index = f.root / ".council-memory" / scope
        self.assertTrue((index / "C8.json").is_file())
        scan, read = os.scandir, Path.open

        def no_scan(path):
            self.assertNotIn(path, (index, str(index)))
            return scan(path)

        def no_history(path, *args, **kwargs):
            self.assertNotIn(index, path.parents)
            self.assertNotIn(f.root / "C8", path.parents)
            return read(path, *args, **kwargs)

        with (
            patch.object(os, "scandir", no_scan),
            patch.object(Path, "open", no_history),
            patch.object(recall, "read_council", side_effect=AssertionError("history replay")),
        ):
            cold = self.exercise("C9", cold_memory=True)
        tree = f.root / "C9"
        self.assertEqual(cold["termination"], "budget")
        self.assertEqual(cold["scheduling"], old["scheduling"])
        expected = {"enabled": True, "scope": scope, "recalled": [], "ignored": 0}
        self.assertEqual(cold["memory"], expected)
        self.assertEqual(load(tree / "memory-policy.json"), expected)
        journal = list(map(json.loads, (tree / "journal.jsonl").read_text().splitlines()))
        events = [row["event"] for row in journal]
        self.assertEqual(events.count("memory.cold"), 1)
        self.assertLess(events.index("memory.cold"), events.index("director.request"))
        self.assertNotIn("memory.replayed", events)
        self.assertNotIn("memory.ignored", events)
        self.assertEqual(load(index / "C9.json")["run"], "C9")
        for before, after in (
            ("director1", "director1"),
            ("C800001/round1-call1", "C900001/round1-call1"),
        ):
            prior, current = f.root / "C8" / before, tree / after
            packet = load(current / "memory.json")
            self.assertTrue(packet["methods"])
            self.assertEqual(packet, load(prior / "memory.json"))
            self.assertEqual(
                load(prior / "role.json")["skill_sha256"],
                load(current / "role.json")["skill_sha256"],
            )
        lessons = load(tree / "director2/memory.json")["lessons"]
        self.assertEqual({item["run"] for item in lessons}, {"C9"})
        self.assertTrue(load(tree / "C900004/round1-call1/memory.json")["unmeasured_reasons"])
        warm = self.exercise("C10")
        self.assertCountEqual(warm["memory"]["recalled"], ["C8", "C9"])
        report = learning.report(f.root, [f.site])
        self.assertEqual(report["excluded"], {})
        self.assertEqual(
            {w["run"]: w["mode"] for w in report["waves"]},
            {"C8": "cold", "C9": "cold", "C10": "replayed"},
        )
        self.assertEqual(len({w["context"] for w in report["waves"]}), 1)

    def test_no_publication_after_director_failure(self):
        f = self.fixture
        f.failed.add("director2")
        summary = self.exercise("C8", cold_memory=True)
        self.assertEqual(summary["termination"], "director_failed")
        index = f.root / ".council-memory" / summary["memory"]["scope"]
        self.assertFalse((index / "C8.json").exists())

    def test_index_collision_is_never_opened_or_overwritten(self):
        f = self.fixture
        inputs = load(f.site.root / "F1/observation.json")["inputs"]
        f.site.first = "UBF1"
        library = council.Library(f.path, [f.site], inputs, f.index, True, cold_memory=True)
        target = library.path / "C8.json"
        target.write_bytes(b"opaque")
        with self.assertRaisesRegex(ValueError, "conflicting memory reference"):
            self.exercise("C8", cold_memory=True)
        self.assertEqual(target.read_bytes(), b"opaque")
        with self.assertRaisesRegex(ValueError, "cold memory"):
            library.publish(f.root / "C9")

    def test_programmatic_conflicts_fail_before_run_creation(self):
        f = self.fixture
        for args in (
            {"cold_memory": True, "memory": False},
            {"cold_memory": True, "histories": [(f.root, "C2")]},
            {"cold_memory": True, "recall": ["C2"]},
            {"cold_memory": 1},
        ):
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, "cold memory"):
                self.exercise("C8", **args)
        with self.assertRaisesRegex(ValueError, "cold memory"):
            council.Library(f.path, [f.site], {}, f.index, True, ["C2"], cold_memory=True)
        self.assertFalse(f.path.exists())
        self.assertFalse((f.root / ".council-memory").exists())
        council.complete.assert_not_called()

    def test_cli_forwards_cold_and_rejects_conflicting_flags(self):
        argv = [
            "council",
            "C8",
            "--config",
            "cfg",
            "--site",
            "one",
            "device",
            "F1",
            "--cold-memory",
        ]
        with patch.object(council, "run") as run, patch.object(os, "umask"):
            for extra in (["--no-memory"], ["--history", "path", "C1"], ["--recall", "C1"]):
                with (
                    self.subTest(extra=extra),
                    patch.object(sys, "argv", argv + extra),
                    redirect_stderr(StringIO()) as err,
                ):
                    with self.assertRaises(SystemExit) as exc:
                        council.main()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("--cold-memory cannot", err.getvalue())
            run.assert_not_called()
            with patch.object(sys, "argv", argv):
                council.main()
            self.assertIs(run.call_args.kwargs["cold_memory"], True)
            self.assertIs(run.call_args.kwargs["memory"], True)
