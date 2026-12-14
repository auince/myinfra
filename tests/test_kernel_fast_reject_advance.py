"""Fast rejects can close a layer but cannot supply a patch."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import test_kernel_adaptive as fixtures
import test_kernel_roles as role_fixtures

from agent_framework.pilots.kernel_loop import council, layers, roles
from agent_framework.pilots.kernel_loop.planner import load


def advance(evidence):
    return dict(action="advance", count=0, parents=[], evidence=evidence,
                reason="slow trial", instructions="")


def snapshot():
    fixture = role_fixtures.RoleTests()
    fixture.setUp()
    fixture.node["fast_rejected"] = True
    return fixture.layered()


class FastRejectAdvance(unittest.TestCase):
    def test_stage_requires_replay_for_pass(self):
        nodes = [
            dict(node_id=key, decision_id="d1", status=status,
                 review=dict(status=status, replayed=False, fast_rejected=True))
            for key, status in (("slow", "REJECT"), ("unverified", "PASS"))
        ]
        data = dict(decisions=[dict(decision_id="d1", action="continue")], nodes=nodes)
        stage = layers.stage_view(data, [], start_layer="subgraph")
        self.assertEqual(stage["measured"], ["slow"])
        self.assertEqual(stage["failed"], ["unverified"])
        self.assertEqual(stage["streak"], 1)

    def test_advance_accepts_fast_reject(self):
        step = advance(["l1r2"])
        self.assertEqual(roles.parse_batch(json.dumps(step), snapshot()), [step])

    def test_fast_reject_cannot_parent_a_branch_or_merge(self):
        for action, parents in (("continue", ["l1r2"]), ("merge", ["l2r1", "l1r2"])):
            step = dict(action=action, parents=parents, count=1, reason="try", instructions="edit")
            with self.subTest(action=action), self.assertRaisesRegex(
                ValueError, "unknown or ineligible parent"
            ):
                roles.parse_batch(json.dumps(step), snapshot())

    def test_council_advances_and_reports(self):
        f = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        src = f.root / "vllm" / f.file
        f.file = "vllm/model_executor/layers/demo.py"
        target = f.root / "vllm" / f.file
        target.parent.mkdir(parents=True)
        target.write_bytes(src.read_bytes())
        f.index[f.file] = council.sha(target)

        def complete(config, prompt, out):
            if out.name == "director2":
                stage = load(out / "snapshot.json")["stage"]
                return json.dumps(advance(stage["measured"]))
            return f.complete(config, prompt, out)

        def evaluate(site, job, *, fast_reject_margin):
            self.assertEqual(fast_reject_margin, 0.005)
            row = dict(status="REJECT", fast_rejected=True, reasons=["slow"], speedup=0.98)
            return *job[:3], site.root, row

        with (
            patch.object(council, "complete", complete),
            patch.object(council, "evaluate", evaluate),
            redirect_stdout(StringIO()),
        ):
            council.run(f.path, [f.site], f.root / "cfg", [], 1, 2, memory=False,
                        start_layer="subgraph", fast_reject_margin=0.005, monitor_report=True)
        self.assertEqual(load(f.path / "epoch2.json")["current_layer"], "operator")
        events = map(json.loads, (f.path / "journal.jsonl").read_text().splitlines())
        reports = [e for e in events if e["event"] == "monitor.epoch"]
        self.assertEqual([e["epoch"] for e in reports], [1, 2, 3])
        for event in reports:
            report = load(f.path / f"monitor-epoch{event['epoch']}.json")
            self.assertEqual(event["status"], report["status"])
            self.assertEqual(event["alerts"], [a["code"] for a in report["alerts"]])
