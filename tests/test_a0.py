import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

from agent_framework.drivers.api import validate_call
from agent_framework.drivers.codex import read_session
from agent_framework.harness.integrity import MANIFEST_FILES, verify
from agent_framework.site import PACKAGE, SiteError, gpu_device, supervise
from agent_framework.store import Store


class A0Test(unittest.TestCase):
    def test_frozen_manifest_rejects_tampering(self):
        expected = verify(PACKAGE)
        with TemporaryDirectory() as directory:
            copy = Path(directory)
            for filename in (*MANIFEST_FILES, "harness/judge.sha256"):
                target = copy / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(PACKAGE / filename, target)
            self.assertEqual(verify(copy), expected)
            (copy / "bench/a0_probe.py").write_text("changed")
            with self.assertRaises(ValueError):
                verify(copy)

    def test_site_selects_device_minor_by_uuid_and_blocks_compute(self):
        profile = {"gpu_index": 0, "gpu_uuid": "GPU-granted"}
        xml = (
            "<nvidia_smi_log><gpu><uuid>GPU-granted</uuid><minor_number>3</minor_number>"
            "<processes>{}</processes></gpu></nvidia_smi_log>"
        )
        for kind in ("G", "C+G"):
            entry = f"<process_info><type>{kind}</type></process_info>"
            with patch("agent_framework.site.host_cmd", side_effect=["GPU-granted", xml.format(entry)]):
                if kind == "G":
                    self.assertEqual(gpu_device(profile), Path("/dev/nvidia3"))
                else:
                    with self.assertRaises(SiteError) as caught:
                        gpu_device(profile)
                    self.assertEqual(caught.exception.status, "blocked")
        with patch("agent_framework.site.host_cmd", return_value="GPU-other"):
            with self.assertRaises(SiteError):
                gpu_device(profile)

    def test_claim_cancel_and_terminal_result_are_idempotent(self):
        job = str(uuid4())
        with TemporaryDirectory() as directory:
            store = Store(directory)
            self.assertTrue(store.claim(job, "api"))
            self.assertFalse(store.claim(job, "codex"))
            self.assertEqual(store.status(job)["driver"], "api")
            self.assertTrue(store.cancel(job))
            self.assertTrue(store.status(job)["cancel_requested"])
            store.finish({"job_id": job, "status": "succeeded"})
            result = store.status(job)
            self.assertEqual(result["status"], "cancelled")
            store.finish({"job_id": job, "status": "succeeded"})
            self.assertFalse(store.cancel(job))
            self.assertEqual(store.status(job), result)

    def test_supervisor_cancels_and_times_out(self):
        idle = [sys.executable, "-c", "import time; time.sleep(10)"]
        for cancelled, timeout, expected in ((lambda: True, 3, "cancelled"),
                                              (lambda: False, 0.08, "failed_retryable")):
            with self.subTest(expected=expected):
                with self.assertRaises(SiteError) as caught:
                    supervise(idle, subprocess.DEVNULL, subprocess.DEVNULL, timeout, cancelled)
                self.assertEqual(caught.exception.status, expected)

    def test_api_only_accepts_one_empty_tool_call(self):
        call = {"type": "function_call", "name": "run_a0", "arguments": "{}"}
        response = {"id": "resp_a0", "status": "completed", "output": [call]}
        self.assertEqual(validate_call(response), "resp_a0")
        for output in ([], [call, call], [{**call, "arguments": '{"gpu": 3}'}]):
            with self.assertRaises(ValueError):
                validate_call({**response, "output": output})

    def test_codex_resume_must_match_the_session(self):
        session = str(uuid4())
        events = json.dumps({"type": "thread.started", "thread_id": session})
        self.assertEqual(read_session(events, None), session)
        self.assertEqual(read_session(events, session), session)
        with self.assertRaises(ValueError):
            read_session(events, str(uuid4()))


if __name__ == "__main__":
    unittest.main()
