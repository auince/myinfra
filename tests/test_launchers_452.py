"""Offline checks for startup validation and site pause handling."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import observe


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="."))).resolve()

    def test_live_start_requires_config_directory_before_site_discovery(self):
        env = dict(PATH=os.defpath, MYINFRA_SPRINT_DIR=str(self.root))
        config = self.root / "config.json"
        config.write_text("private fixture")
        for settings in (env, dict(env, MYINFRA_CONFIG=str(config))):
            with self.subTest(settings=settings):
                result = subprocess.run(
                    ["scripts/run_continuous_l40.sh"], env=settings,
                    capture_output=True, text=True, timeout=2,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
                self.assertIn("MYINFRA_CONFIG", result.stderr)
                self.assertIn("directory", result.stderr)
                self.assertNotIn("private fixture", result.stderr)

    def test_existing_control_preserved_without_launch_or_pause(self):
        probe = self.root / "nsys-N40001/probe.py"
        probe.parent.mkdir()
        probe.touch()
        control = self.root / "UNSYSN40001.control"
        control.write_bytes(b"prior run")
        with patch.object(observe.subprocess, "run") as run:
            with self.assertRaises(FileExistsError):
                observe.launch(self.root, "UNSYSN40001", probe=probe)
            run.assert_not_called()
        self.assertEqual(control.read_bytes(), b"prior run")
        self.assertFalse((self.root / "PAUSED.json").exists())

    def test_file_exists_error_from_subprocess_still_pauses_site(self):
        with patch.object(observe.subprocess, "run", side_effect=FileExistsError):
            with self.assertRaises(observe.SiteUnsafe):
                observe.launch(self.root, "UBD1")
        self.assertEqual(json.loads((self.root / "PAUSED.json").read_text()),
                         {"task": "UBD1", "reason": "FileExistsError"})
