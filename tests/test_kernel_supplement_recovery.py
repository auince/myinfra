"""Exercise the real dispatcher, accounting and replay with synthetic device/API receipts."""

import hashlib
import json
import sqlite3
import threading
import unittest
from contextlib import closing, redirect_stdout
from email.message import Message
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

import test_kernel_adaptive as fixtures
from test_kernel_pacing import sample

from agent_framework.pilots.kernel_loop import council, recall, supplement_recovery
from agent_framework.pilots.kernel_loop.observe import save
from agent_framework.pilots.kernel_loop.planner import load
from agent_framework.pilots.qwen3_loop import api_trace

TRANSIENT = "provider_failed_upstream_failed"
UPSTREAM = "provider_failed_upstream"


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        f = self.fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.root = f.path
        self.original = self.root / "director1-extra"
        self.fresh = self.root / "director1-extra2"
        self.calls = []

    def orders(self):
        f = self.fixture
        state, own = recall._sealed(f.path)
        recall._guidance(f.path, [f.site])
        return recall._orders(f.path, state, own, f.index)

    def exercise(
        self,
        *,
        reason=TRANSIENT,
        again="approve",
        recovery=True,
        memory=False,
        unbound=False,
        trace=None,
        lag=False,
    ):
        f = self.fixture
        f.measured = True
        f.stats.return_value.__enter__.return_value.snapshot.side_effect = lambda: sample(20)
        followup = threading.Event()
        during_post = threading.Event()
        cooled = threading.Event()
        finished = []
        original = council.event
        queued = set()

        def event(folder, name, **fields):
            original(folder, name, **fields)
            if name == "node.finished":
                finished.append(fields["node"])
                if len(finished) == 3:
                    during_post.set()
            if name == "supplement.cooldown":
                cooled.set()
            if name == "queued":
                queued.add(fields["node"])
                if len(queued) == 4:
                    f.queued.set()
            if name == "supplement.cooldown" or (name == "supplement.skipped" and not recovery):
                f.extra.set()

        def evaluate(site, job):
            if lag and f.finished == 3:
                self.assertTrue(cooled.wait(5))
            if recovery and f.finished == 3:
                self.assertTrue(followup.wait(5))
            return f.evaluate(site, job)

        def complete(config, prompt, out):
            if out.name.startswith("director"):
                self.calls.append(out.name)
            if out == self.fresh:
                followup.set()
                if again == "defer":
                    save(out / "proposal.json", {"text": "[]"})
                    return "[]"
            if out == self.original or out == self.fresh and again == "fail":
                if lag:
                    f.extra.set()
                    self.assertTrue(during_post.wait(5))
                digest = hashlib.sha256(prompt.encode()).hexdigest()
                if not unbound:
                    save(out / "request.json", {"model": "fixture", "prompt_sha256": digest})
                save(
                    out / "transport.json",
                    {"reason": reason, "retry": False, "billing": "unconfirmed"},
                )
                if trace:
                    body = {"model": "fixture", "input": prompt}
                    flight = api_trace.Trace(
                        out / "api-trace", body, "offline", json.dumps(body).encode()
                    )
                    headers = Message()
                    headers["Content-Type"] = "text/event-stream"
                    flight.headers(
                        SimpleNamespace(status=403 if trace == "denied" else 200, headers=headers)
                    )
                    flight.frame({"type": "response.created"}, 20)
                    if trace != "no_text":
                        flight.frame({"type": "response.output_text.delta"}, 10)
                    if trace != "no_fault":
                        flight.frame({"type": "response.failed"}, 20)
                    flight.finish(reason=reason)
                raise council.TransportError(reason)
            return f.complete(config, prompt, out)

        council.complete.side_effect = complete
        council.evaluate.side_effect = evaluate
        with (
            redirect_stdout(StringIO()),
            patch.object(council, "event", side_effect=event),
            patch.object(
                council,
                "replay",
                side_effect=lambda root, key: load(root / ("proof-" + key) / "verdict.json"),
            ),
            patch.object(council, "patch_record", return_value={"sha256": "d" * 64}),
            patch.object(council.Library, "publish"),
        ):
            council.run(
                f.path,
                [f.site],
                f.root / "cfg",
                [],
                3,
                9,
                reserve=1,
                lookahead=2,
                memory=memory,
                adaptive=True,
                low_water=True,
            )
        return load(f.path / "summary.json")

    def test_one_new_consultation_after_receipts_and_binding(self):
        summary = self.exercise(memory=True)
        self.assertEqual(summary["used"], 9)
        self.assertEqual(self.calls.count("director1-extra"), 1)
        self.assertEqual(self.calls.count("director1-extra2"), 1)
        self.assertIn("d1-x2-1", self.orders())
        snapshot = load(self.fresh / "snapshot.json")
        ticket = snapshot["after_failure"]
        self.assertEqual(ticket["completed"], 1)
        self.assertEqual(ticket["valid"], 1)
        self.assertEqual(snapshot["pacing"]["valid"], 3)
        self.assertEqual(snapshot["pacing"]["queued"], 1)
        self.assertNotEqual(
            load(self.original / "role.json")["prompt_sha256"],
            load(self.fresh / "role.json")["prompt_sha256"],
        )
        self.assertEqual(
            set(ticket["proof"]),
            {"request.json", "role.json", "snapshot.json", "memory.json", "transport.json"},
        )
        for name in ticket["proof"]:
            file = self.original / name
            raw = file.read_bytes()
            file.write_bytes(raw + b" ")
            with self.subTest(receipt=name), self.assertRaises(ValueError):
                self.orders()
            file.write_bytes(raw)
        save(self.original / "proposal.json", {"text": "[]"})
        with self.assertRaises(ValueError):
            self.orders()

    def test_second_failure_seals_without_a_third_consultation(self):
        self.exercise(again="fail")
        self.assertNotIn("director1-extra3", self.calls)
        self.assertNotIn("d1-x2-1", self.orders())
        (self.original / "request.json").unlink()
        with self.assertRaises(ValueError):
            self.orders()

    def test_reopened_director_can_explicitly_defer(self):
        self.exercise(again="defer")
        self.assertNotIn("d1-x2-1", self.orders())
        self.assertEqual(self.calls.count("director1-extra2"), 1)

    def test_unbound_failure_does_not_reopen(self):
        self.exercise(recovery=False, unbound=True)
        self.assertNotIn("director1-extra2", self.calls)
        self.assertNotIn("d1-x2-1", self.orders())

    def test_generic_upstream_requires_a_verified_post_text_fault_with_memory(self):
        self.exercise(memory=True, reason=UPSTREAM, trace="full")
        self.assertIn("d1-x2-1", self.orders())
        proof = load(self.fresh / "snapshot.json")["after_failure"]["proof"]
        self.assertIn("memory.json", proof)
        self.assertIn("api-trace/summary.json", proof)
        self.assertIn("api-trace/events.jsonl", proof)
        stream = self.original / "api-trace/events.jsonl"
        stream.write_bytes(stream.read_bytes() + b"{}\n")
        with self.assertRaises(ValueError):
            self.orders()

    def test_no_text_upstream_stays_closed(self):
        self.exercise(reason=UPSTREAM, trace="no_text", recovery=False)
        self.assertNotIn("director1-extra2", self.calls)

    def test_upstream_http_denial_or_no_terminal_frame_is_not_transient(self):
        self.exercise(reason=UPSTREAM, trace="denied", recovery=False)
        self.assertNotIn("director1-extra2", self.calls)
        state = load(self.original / "snapshot.json")
        (self.original / "api-trace/summary.json").unlink()
        self.assertIsNone(supplement_recovery.receipt(self.root, state))

    def test_upstream_without_a_provider_failure_frame_is_not_enough(self):
        self.exercise(reason=UPSTREAM, trace="no_fault", recovery=False)
        self.assertNotIn("director1-extra2", self.calls)

    def test_device_results_during_the_failed_post_are_not_new_evidence(self):
        self.exercise(lag=True, recovery=False)
        rows = map(json.loads, (self.root / "journal.jsonl").read_bytes().splitlines())
        ticket = next(r["ticket"] for r in rows if r["event"] == "supplement.cooldown")
        self.assertEqual(ticket["valid"], 3)
        self.assertNotIn("director1-extra2", self.calls)

    def test_failure_requires_its_original_charge_even_if_cost_sum_is_unchanged(self):
        self.exercise()
        with closing(sqlite3.connect(self.root / "tree.db")) as db, db:
            db.execute("UPDATE charges SET id='unrelated' WHERE id='director1-extra'")
        with self.assertRaises(ValueError):
            self.orders()

    def test_service_rejection_cannot_reopen(self):
        self.exercise(recovery=False, reason="http_400_upstream_rejected")
        self.assertNotIn("director1-extra2", self.calls)
        self.assertNotIn("d1-x2-1", self.orders())
        state = load(self.original / "snapshot.json")
        for reason in (
            "provider_failed_invalid_api_key",
            "provider_failed_insufficient_quota",
            "http_429",
            "provider_failed_usage_limit_reached",
            "http_400_invalid_request",
            UPSTREAM,
            "unknown_transport_or_protocol",
            "provider_failed",
        ):
            (self.original / "transport.json").write_text(
                json.dumps({"reason": reason, "retry": False, "billing": "unconfirmed"})
            )
            self.assertIsNone(supplement_recovery.receipt(self.root, state))

    def test_new_receipts_and_low_water_required_together(self):
        ticket = {"consultation": 3, "device_results": 5, "valid": 3}

        def gate(queued=3, count=7, valid=4, number=4):
            return supplement_recovery.gate(
                ticket,
                {
                    "consultation": number,
                    "queue": {"devices": 2},
                    "pacing": {"device_results": count, "valid": valid, "queued": queued},
                },
            )

        self.assertTrue(gate())
        self.assertFalse(gate(queued=4))
        self.assertFalse(gate(count=6))
        self.assertFalse(gate(valid=3))
        self.assertFalse(gate(number=5))
