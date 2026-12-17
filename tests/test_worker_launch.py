"""Execution boundary regression tests independent of host CUDA availability."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from agent_framework.pilots import worker_launch as runner


class WorkerBoundary(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.arm = self.root / "arm"
        self.arm.mkdir()
        self.env = {}

    def launch(self, *sources, devices=()):
        return runner.launch_command(["/usr/bin/python3", "-B"], self.arm, self.env,
                                     devices=devices, readonly=sources, restricted=True)[0]

    def test_physical_minor_is_independent_of_cuda_ordinal(self):
        xml = b"<nvidia_smi_log><gpu><uuid>GPU-ab</uuid><minor_number>8</minor_number></gpu>" \
              b"<gpu><uuid>GPU-cd</uuid><minor_number>6</minor_number></gpu></nvidia_smi_log>"
        with patch.object(runner.subprocess, "check_output", return_value=xml):
            cmd = self.launch(devices=["1"])
            self.assertEqual(self.env["CUDA_VISIBLE_DEVICES"], "GPU-cd")
            self.assertIn("/dev/nvidia6", cmd)
            self.assertNotIn("/dev/nvidia8", cmd)
            self.assertNotIn("/dev/nvidia1", cmd)
            self.assertIn("--unshare-net", cmd)
            self.assertFalse(any(arg in ["--dev-bind", "--ro-bind", "--bind"] and cmd[i+1] == "/dev"
                                 for i, arg in enumerate(cmd)))
            for invalid in (["1", "1"], ["2"], ["-1"]):
                with self.assertRaises(ValueError):
                    runner._leased_gpus(invalid)

    def test_reject_ambient_mounts_even_behind_link(self):
        link = self.root / "weights"
        link.symlink_to("/")
        for path in ("/", "/dev", Path.home(), Path.home() / ".ssh", self.root, link):
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.launch(path)

    def test_no_implicit_trust_or_provider_environment(self):
        with patch.dict(os.environ, {"MYINFRA_API_KEY": "private", "SSH_AUTH_SOCK": "private"}, clear=True):
            self.assertTrue(runner.isolated())
            self.assertNotIn("private", runner.worker_environment().values())
            with patch.object(runner.shutil, "which", return_value=None):
                self.assertEqual(self.launch()[0], "bwrap")
            os.environ["MYINFRA_EXECUTION_MODE"] = "automatic"
            with self.assertRaises(ValueError):
                runner.isolated()
            os.environ["MYINFRA_EXECUTION_MODE"] = "trusted"
            self.assertFalse(runner.isolated())
