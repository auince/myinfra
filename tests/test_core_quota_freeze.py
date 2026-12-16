"""Offline quota recovery tests. No live provider or GPU is required."""
from concurrent.futures import ThreadPoolExecutor
from email.message import Message
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from agent_framework import api_quota_freeze as freeze, studio_data
from agent_framework.drivers.api import load_target, _NoRedirect
from agent_framework.pilots import proposal_api
from agent_framework.pilots.grpo_loop.loop import astra_proposer
from agent_framework.pilots.qwen3_loop import transport as api
from agent_framework.time_budget import TimeBudgetController


def response(**data):
    stream = BytesIO(json.dumps(data).encode())
    stream.headers = Message()
    stream.headers["Content-Type"] = "application/json"
    return stream


class QuotaTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.config = self.root / "astra"
        self.config.mkdir()
        self.run = self.root / "run"
        self.traces = self.run / "api-traces"
        self.traces.mkdir(parents=True)
        self.settings = self.config / "config.toml"
        self.base = ('model="a"\nmodel_provider="p"\n[model_providers.p]\n'
                     'base_url="https://example.invalid/v1/"\nwire_api="responses"\n')
        self.settings.write_text(self.base + 'balance_url="https://example.invalid/balance"\n')
        (self.config / "api.key").write_text("private-key")
        (self.config / "allowed_endpoint.sha256").write_text(
            hashlib.sha256(b"https://example.invalid/v1/responses").hexdigest())
        for path in self.config.iterdir():
            path.chmod(0o600)

    def test_classification(self):
        self.assertEqual(api._classify(402, b""), "http_402")
        self.assertEqual(api._classify(401, b""), "http_401")
        self.assertIn("http_401", api.PERMANENT_ERRORS)
        self.assertFalse(api.PERMANENT_ERRORS & api.QUOTA_ERRORS)
        self.assertEqual(api._terminal_failure({"message": "quota"}), "provider_failed")
        for code in (400, 403, 429):
            for label in ("insufficient_quota", "insufficient_balance", "billing_hard_limit_reached",
                          "usage_limit_reached", "payment_required"):
                reason = api._classify(code, json.dumps(dict(error=dict(code=label))))
                self.assertTrue(api.is_quota_error(api.TransportError(reason)))
            for message in ("Insufficient funds", "credit balance is too low", "余额不足", "额度不足", "欠费"):
                raw = json.dumps(dict(error=dict(message=message)))
                self.assertEqual(api._classify(code, raw), "provider_failed_insufficient_quota")
        reason = api._classify(429, b'{"error":{"code":"rate_limit_exceeded","message":"RPM TPM"}}')
        self.assertEqual(reason, "http_429")
        self.assertTrue(proposal_api._retryable(reason))

    def test_pinning_and_policy(self):
        self.assertEqual(load_target(None, self.settings).balance_url, "https://example.invalid/balance")
        for url in ("https://evil.invalid", "https://example.invalid:443", "https://user@example.invalid",
                    "http://example.invalid", "https://example.invalid/x y"):
            self.settings.write_text(self.base + f'balance_url="{url}"')
            with self.assertRaises(ValueError):
                load_target(None, self.settings)
        for setting in ("initial_s=0", "initial_s=nan", "max_s=59", "max_s=inf", "multiplier=0.9",
                        "multiplier=true"):
            self.settings.write_text(self.base + "quota_probe_" + setting)
            with self.assertRaises(ValueError):
                load_target(None, self.settings)

    @patch.object(api, "build_opener")
    def test_pinned_probes_and_rotation(self, build):
        send = build.return_value.open
        send.side_effect = [
            response(balance="0"), response(hard_limit_usd=10, total_usage=9), response(remaining=True),
            HTTPError("", 404, "", {}, BytesIO()), response(status="completed", text="private-key"),
            response(status="incomplete", incomplete_details={"reason": "max_output_tokens"}),
            HTTPError("", 429, "", {}, BytesIO()), HTTPError("", 401, "", {}, BytesIO(b"private-key")),
        ]
        for expected in ("insufficient", "available", None, None):
            self.assertEqual(api.probe_balance(self.config), expected)
            self.assertEqual(send.call_args.args[0].get_method(), "GET")
        (self.config / "api.key").write_text("rotated-key")
        for idx in range(2):
            self.assertEqual(api.probe_availability(self.config, self.run / str(idx)), (True, "recovered"))
            request = send.call_args.args[0]
            self.assertEqual(request.get_header("Authorization"), "Bearer rotated-key")
            self.assertEqual(json.loads(request.data)["max_output_tokens"], 1)
            self.assertIsInstance(build.call_args.args[0], _NoRedirect)
        self.assertEqual(api.probe_availability(self.config), (False, "http_429"))
        with self.assertRaisesRegex(api.TransportError, "http_401"):
            api.probe_availability(self.config, self.run / "error")
        for receipt in self.run.glob("*/probe.json"):
            self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
            self.assertNotIn("key", receipt.read_text())

    def test_backoff_budget_and_studio(self):
        self.settings.write_text(self.base + "quota_probe_max_s=500")
        monitor = self.run / "monitor.json"
        monitor.write_text('{"round":7}')
        delays = []
        budget = TimeBudgetController(60, clock=lambda: sum(delays))

        def sleep(delay):
            task = studio_data.detail("x", self.run, "", [])["task"]
            self.assertEqual(task["status"], "frozen")
            self.assertEqual(task["quota_freeze"]["probe_count"], len(delays))
            self.assertEqual(json.loads(monitor.read_text())["status"], "frozen")
            delays.append(delay)

        freeze.wait_for_quota_recovery(
            self.config, "http_402", run_dir=self.run, controller=budget, sleep_fn=sleep,
            clock_fn=lambda: sum(delays), probe_fn=lambda: (len(delays) == 6, "private-key " + str(self.root)))
        self.assertEqual(delays, [60, 120, 240, 480, 500, 500])
        for value in (-1, float("nan"), float("inf")):
            budget.add_paused_time(value)
        self.assertEqual(budget.snapshot_dict()["paused_s"], sum(delays))
        self.assertEqual(budget.elapsed_s(), 0)
        for path in (monitor, self.run / "quota_freeze.json", self.config / "quota_freeze.json"):
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertNotIn("private-key", path.read_text())
            self.assertNotIn(str(self.root), path.read_text())
        data = json.loads(monitor.read_text())
        self.assertEqual((data["round"], data["status"]), (7, "running"))
        self.assertFalse(data["quota_freeze"]["frozen"])
        self.assertEqual(data["quota_freeze"]["probe_count"], 6)

    def test_resumes_and_grpo(self):
        self.settings.write_text("quota_probe_initial_s=0.001\n" + self.settings.read_text())
        success = Mock()
        fault = api.TransportError("http_402")
        with (patch.object(api, "probe_balance", side_effect=["insufficient", None, "available"]),
              patch.object(api, "probe_availability", return_value=(True, "recovered")) as probe,
              patch.object(api, "complete", side_effect=[fault, api.TransportError("http_503"), "ok",
                                                        fault, '{"action":"stop"}']) as send):
            answer = proposal_api.complete_with_retry(self.config, "p", self.traces / "turn", None, 1,
                                                       on_success=success)
            self.assertEqual(answer, "ok")
            success.assert_called_once_with()
            self.assertEqual([c.args[2].name for c in send.call_args_list], ["turn", "turn_resume_1", "turn_retry_1"])
            (self.root / "a.py").write_text("pass")
            propose = astra_proposer(self.config, self.root, trace_dir=self.traces)
            self.assertEqual(propose(1, [], ["a.py"]), {"action": "stop"})
            self.assertTrue(send.call_args.args[2].name.endswith("_resume_1"))
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(probe.call_args_list[0].args[1], self.traces / "quota_probes/probe_0002")

    def test_fixed_receipt_paths_and_repeated_freezes(self):
        self.settings.write_text(self.base + "quota_probe_initial_s=0.001")
        receipts = self.run / "request.json"

        def send(config, prompt, work):
            with receipts.open("x") as stream:
                stream.write("{}")
            if not (work / "quota_attempt_0001").exists():
                (work / "transport.json").write_text("{}")
                raise api.TransportError("http_402")
            return "ok"

        with patch.object(api, "build_opener") as build:
            build.return_value.open.side_effect = [response(status="completed"), response(status="completed")]
            self.assertEqual(proposal_api.complete_reserved(self.config, "p", self.run, send=send), "ok")
            self.assertTrue((self.run / "quota_attempt_0001/transport.json").is_file())
            self.assertFalse((self.run / "transport.json").exists())
            self.assertTrue(receipts.is_file())
            freeze.wait_for_quota_recovery(self.config, "http_402", trace_root=self.run)
            for idx in (1, 2):
                self.assertTrue((self.run / f"quota_probes/probe_{idx:04d}/probe.json").is_file())

    def test_studio_monitor_fallback_sanitizes_fields(self):
        data = dict(frozen=True, reason="private-key", last_probe_result=str(self.root), probe_count=2,
                    backoff_s="private-key", raw="private-key")
        (self.run / "monitor.json").write_text(json.dumps(dict(quota_freeze=data)))
        task = studio_data.detail("task", self.run, "", [], summary_only=True)
        self.assertEqual(task["status"], "frozen")
        self.assertEqual(task["quota_freeze"]["probe_count"], 2)
        self.assertNotIn("private-key", str(task))
        self.assertNotIn(str(self.root), str(task))

    def test_shared_leader_isolation_and_permanent_failure(self):
        for permanent in (False, True):
            entered, joined, competing = Event(), Event(), Event()
            other = self.root / "other"
            sibling = self.root / "sibling"
            persist = freeze._task_state

            def observe(directory, state):
                persist(directory, state)
                if directory == other and state["frozen"]:
                    competing.set()
                if directory == sibling and state["frozen"]:
                    joined.set()

            def probe():
                entered.set()
                self.assertTrue(joined.wait(5))
                self.assertTrue(competing.wait(5))
                if permanent:
                    raise api.TransportError("http_401")
                return True, "recovered"

            calls = Mock(side_effect=probe)
            with (patch.object(freeze, "_task_state", observe), ThreadPoolExecutor(3) as pool):
                leader = pool.submit(freeze.wait_for_quota_recovery, self.config, "http_402",
                                     run_dir=self.run, sleep_fn=lambda _: None, probe_fn=calls)
                self.assertTrue(entered.wait(5))
                with patch.object(api, "complete", return_value="ok"):
                    self.assertEqual(proposal_api.complete_with_retry(other, "p", self.root / str(permanent),
                                                                     None, 0), "ok")
                waiter = pool.submit(freeze.wait_if_frozen, self.config, run_dir=sibling)
                contender = pool.submit(freeze.wait_for_quota_recovery, self.config, "http_402",
                                        run_dir=other, sleep_fn=lambda _: None, probe_fn=calls)
                for future in (leader, waiter, contender):
                    if permanent:
                        with self.assertRaisesRegex(api.TransportError, "http_401"):
                            future.result(6)
                    else:
                        future.result(6)
            calls.assert_called_once()
            for run in (sibling, self.run, other):
                data = json.loads((run / "quota_freeze.json").read_text())
                self.assertFalse(data["frozen"])
                self.assertEqual(data["last_probe_result"], "http_401" if permanent else "recovered")
