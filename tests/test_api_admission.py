from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, chdir, redirect_stderr, redirect_stdout
import io
import json
import os
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch
from uuid import uuid4

from agent_framework import a0, api_site, site
from agent_framework.drivers import api
from agent_framework.store import Store


class ApiAdmissionTest(unittest.TestCase):
    def setUp(self):
        self.root = self.enterContext(TemporaryDirectory())
        self.runner = object.__new__(site.SiteRunner)
        self.runner.store = Store(self.root)
        self.runner.profile = {"site_ref": "fixture@r1"}
        self.runner.execute = self.fake_probe
        self.counts = Counter()
        self.job = str(uuid4())
        self.fault = None
        self.status_failed = False
        self.start_together = None
        self.replay_finished = Event()
        self.args = SimpleNamespace(job_id=self.job, ssh="offline.invalid", port=22,
                                    deployment="/fixture", python="python", model="fixture",
                                    api_config=None, cwd=".", codex="codex", resume="fixture")
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "fixture"}, clear=True))
        self.site_query = self.enterContext(patch.object(a0, "query_site", side_effect=self.query))
        opener = self.enterContext(patch.object(api, "build_opener")).return_value
        opener.open.side_effect = self.http

        @asynccontextmanager
        async def stdio(params):
            job = shlex.split(params.args[-1])[-1]
            if self.start_together:
                self.start_together.wait()
            with api_site.api_attempt(self.runner, job, Event()) as attempt:
                yield attempt, None

        @asynccontextmanager
        async def session(attempt, _, **kwargs):
            async def tool(name, arguments):
                self.assertEqual(arguments, {})
                receipt = {"job_id": attempt.job_id}
                if name == "reserve_a0":
                    receipt["accepted"] = attempt.reserve()
                    if self.fault == "admission_disconnect":
                        raise ConnectionError("synthetic admission disconnect")
                else:
                    self.assertEqual(name, "run_a0")
                    self.counts["submit"] += 1
                    attempt.run()
                    if self.fault == "submit_disconnect":
                        raise ConnectionError("synthetic submission disconnect")
                return SimpleNamespace(is_error=False, structured_content=receipt)

            yield SimpleNamespace(initialize=AsyncMock(), call_tool=tool)

        self.enterContext(patch.dict(sys.modules, {
            "mcp": SimpleNamespace(ClientSession=session, StdioServerParameters=SimpleNamespace),
            "mcp.client.stdio": SimpleNamespace(stdio_client=stdio),
        }))

    def query(self, args, action):
        if action == "cancel":
            self.counts["cancel"] += 1
            return {"job_id": args.job_id, "cancel_requested": self.runner.store.cancel(args.job_id)}
        self.assertEqual(action, "status")
        if self.fault == "status_disconnect" and self.counts["submit"] and not self.status_failed:
            self.status_failed = True
            raise ConnectionError("synthetic final status disconnect")
        return api_site.status(self.runner, args.job_id)

    def http(self, *args, **kwargs):
        self.counts["http"] += 1
        if self.start_together:
            self.assertTrue(self.replay_finished.wait(5))
        if self.fault == "http_timeout":
            raise TimeoutError("synthetic HTTP timeout")
        if self.fault == "http_disconnect":
            raise ConnectionError("synthetic HTTP disconnect")
        return io.BytesIO(
            b'{"id":"fixture","status":"completed","output":'
            b'[{"type":"function_call","name":"run_a0","arguments":"{}"}]}'
        )

    def fake_probe(self, job, stop):
        self.counts["probe"] += 1
        return {"harness_unchanged": True}

    def cli(self, action, job=None):
        args = ["a0", action, "--ssh", "offline.invalid", "--deployment", "/fixture"]
        if action == "api":
            args.extend(("--model", "fixture"))
        if job:
            args.extend(("--job-id", job))
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()) as stdout:
            with redirect_stderr(io.StringIO()) as stderr:
                code = a0.main()
        return code, json.loads(stdout.getvalue() or "null"), stderr.getvalue()

    def rows(self):
        with self.runner.store.connect() as db:
            return db.execute("SELECT COUNT(*) FROM a0_jobs").fetchone()[0]

    def test_existing_running_then_terminal_replays_return_without_work(self):
        with site.exclusive(self.runner.store.path / f"{self.job}.lock"):
            self.assertTrue(self.runner.store.claim(self.job, "api"))
            code, result, _ = self.cli("api", self.job)
            self.assertEqual((code, result["status"], result["session_ref"]), (1, "running", None))
            self.runner.store.finish({"job_id": self.job, "driver": "api", "status": "succeeded"})
        code, result, _ = self.cli("api", self.job)
        self.assertEqual((code, result["status"], result["session_ref"]), (0, "succeeded", None))
        self.assertEqual(self.counts, {})
        self.assertEqual(self.rows(), 1)

    def test_unknown_busy_or_unreachable_state_cannot_charge(self):
        with site.exclusive(self.runner.store.path / f"{self.job}.lock"):
            code, result, stderr = self.cli("api", self.job)
            self.assertEqual((code, result), (1, None))
            self.assertIn("reservation declined and no trusted status", stderr)
        self.site_query.side_effect = TimeoutError("synthetic status timeout")
        self.assertEqual(self.cli("api", self.job)[:2], (1, None))
        self.assertEqual(self.counts, {})
        self.assertEqual(self.rows(), 0)

    def test_cross_entry_ownership_both_directions(self):
        for driver in ("site", "codex"):
            job = str(uuid4())
            with site.exclusive(self.runner.store.path / f"{job}.lock"):
                self.assertTrue(self.runner.store.claim(job, driver))
                code, result, stderr = self.cli("api", job)
                self.assertEqual((code, result), (1, None))
                self.assertIn("another invocation", stderr)
        with api_site.api_attempt(self.runner, self.job, Event()) as reservation:
            self.assertTrue(reservation.reserve())
            for driver in ("site", "codex"):
                with self.assertRaisesRegex(ValueError, "owned by another invocation"):
                    self.runner.run(self.job, driver, Event())
        self.assertEqual(self.rows(), 3)
        self.assertEqual(self.counts, {})

    def test_simultaneous_first_attempts_charge_and_submit_only_once(self):
        self.start_together = Barrier(2, timeout=5)

        def execute():
            try:
                result = a0.execute(self.args, "api")
                return result["status"], result["session_ref"]
            except RuntimeError as error:
                self.assertIn("reservation declined and no trusted status", str(error))
                return "aborted", None
            finally:
                self.replay_finished.set()

        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(execute) for _ in range(2)]
            outcomes = [call.result(timeout=10) for call in calls]
        outcomes.remove(("succeeded", "fixture"))
        self.assertIn(outcomes[0], (("running", None), ("aborted", None)))
        self.assertEqual(self.counts, {"http": 1, "submit": 1, "probe": 1})
        self.assertEqual(self.rows(), 1)

    def test_timeouts_or_disconnects_are_not_reissued(self):
        for fault, status, expected in (
            ("admission_disconnect", "failed_retryable", {}),
            ("http_timeout", "failed_retryable", {"http": 1}),
            ("http_disconnect", "failed_retryable", {"http": 1}),
            ("submit_disconnect", "succeeded", {"http": 1, "submit": 1, "probe": 1}),
            ("status_disconnect", "succeeded", {"http": 1, "submit": 1, "probe": 1}),
        ):
            with self.subTest(fault=fault):
                self.counts.clear()
                self.fault = fault
                job = str(uuid4())
                self.assertEqual(self.cli("api", job)[:2], (1, None))
                self.assertEqual(self.counts, expected)
                code, result, _ = self.cli("api", job)
                self.assertEqual((code, result["status"], result["session_ref"]),
                                 (int(status != "succeeded"), status, None))
                self.assertEqual(self.counts, expected)
        self.assertEqual(self.rows(), 5)

    def test_process_crash_revokes_running_status_and_preserves_manual_cancel(self):
        owner_code = """
import sys
from threading import Event
from agent_framework.api_site import api_attempt
from agent_framework.site import SiteRunner
from agent_framework.store import Store
runner = object.__new__(SiteRunner)
runner.store = Store(sys.argv[1])
runner.profile = {"site_ref": "fixture@r1"}
with api_attempt(runner, sys.argv[2], Event()) as attempt:
    assert attempt.reserve()
    print("locked", flush=True)
    sys.stdin.read()
"""
        with subprocess.Popen([sys.executable, "-B", "-c", owner_code, self.root, self.job],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as owner:
            try:
                self.assertEqual(owner.stdout.readline().strip(), "locked")
                self.assertEqual(self.cli("status", self.job)[1]["status"], "running")
                owner.kill()
                owner.wait(timeout=5)
            finally:
                owner.stdin.close()
        self.assertEqual(self.cli("status", self.job)[1]["status"], "failed_retryable")
        self.assertEqual(self.cli("api", self.job)[1]["status"], "failed_retryable")
        cancel_job = str(uuid4())
        with api_site.api_attempt(self.runner, cancel_job, Event()) as attempt:
            self.assertTrue(attempt.reserve())
            self.assertTrue(self.cli("cancel", cancel_job)[1]["cancel_requested"])
        self.assertEqual(self.cli("status", cancel_job)[1]["status"], "cancelled")
        self.assertEqual(self.counts, {"cancel": 1})
        self.assertEqual(self.rows(), 2)

    def test_session_disconnect_holds_the_lock_until_probe_stops(self):
        started, release, stop = Event(), Event(), Event()

        def probe(job, stop_signal):
            started.set()
            self.assertTrue(stop_signal.wait(5))
            self.assertTrue(release.wait(5))
            raise site.SiteError(None, "Cancellation requested", "cancelled")

        self.runner.execute = probe
        with ThreadPoolExecutor(max_workers=2) as pool:
            def disconnect():
                with api_site.api_attempt(self.runner, self.job, stop) as attempt:
                    self.assertTrue(attempt.reserve())
                    run = pool.submit(attempt.run)
                    self.assertTrue(started.wait(5))
                return run.result(timeout=5)

            connection = pool.submit(disconnect)
            try:
                self.assertTrue(stop.wait(5))
                self.assertEqual(api_site.status(self.runner, self.job)["status"], "running")
                with api_site.api_attempt(self.runner, self.job, Event()) as duplicate:
                    self.assertFalse(duplicate.reserve())
            finally:
                release.set()
            self.assertEqual(connection.result(timeout=5)["status"], "cancelled")
        self.assertEqual(self.rows(), 1)

    def test_new_id_and_native_codex_resume_keep_separate_entrypoints(self):
        code, result, _ = self.cli("api")
        self.assertEqual((code, result["driver"], result["status"]), (0, "api", "succeeded"))

        def codex(command, job, *args):
            self.assertIn("agent_framework.site mcp", command[-1])
            self.assertIn("--driver codex", command[-1])
            self.assertEqual(args[-1], "fixture")
            self.runner.run(job, "codex", Event())
            return "fixture-session"

        with chdir(self.root), patch.object(a0.codex, "execute", side_effect=codex):
            result = a0.execute(self.args, "codex")
        self.assertEqual((result["driver"], result["session_ref"]), ("codex", "fixture-session"))
        self.assertEqual(self.rows(), 2)
        self.assertEqual(self.counts, {"http": 1, "submit": 1, "probe": 2})
