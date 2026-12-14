"""No live API or GPU needed. Exercise the real scheduler, reservations and role routing."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import council
from agent_framework.pilots.kernel_loop.dispatch import Seen, Site, capacity, dispatch
from agent_framework.pilots.kernel_loop.observe import save, sha


class Dispatch(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name).resolve()
        self.sites = [Site(self.root / "sites" / str(i), str(i), f"D{i}", "") for i in (1, 2)]

    def test_concurrent_optimizers_use_exclusive_resources(self):
        proposals = threading.Barrier(4, timeout=8)
        execution = threading.Barrier(2, timeout=8)
        busy = set()
        seen = []
        lock = threading.Lock()

        def plan(job):
            proposals.wait()
            return job

        def measure(site, item):
            with lock:
                self.assertNotIn(site.device, busy)
                busy.add(site.device)
            execution.wait()
            with lock:
                busy.remove(site.device)
            return item

        dispatch(range(4), self.sites, 200, plan, measure, seen.append)
        self.assertEqual(sorted(seen), list(range(4)))
        with self.assertRaises(ValueError):
            dispatch([], self.sites, 201, plan, measure, seen.append)
        with self.assertRaises(ValueError):
            dispatch([], self.sites * 2, 2, plan, measure, seen.append)

    def test_capacity_and_duplicates(self):
        folder = self.root / "caps"
        with capacity(folder, maximum=1):
            with self.assertRaises(TimeoutError):
                with capacity(folder, timeout=0, maximum=1):
                    self.fail("overbooked")
        with capacity(folder, timeout=0, maximum=1):
            pass
        seen = Seen()
        seen.reserve("x")
        with self.assertRaises(ValueError):
            seen.reserve("x")

    def test_wait_for_provider_slot_can_be_stopped(self):
        folder = self.root / "caps"
        check = unittest.mock.Mock(side_effect=[None, council.OperatorStop()])
        with capacity(folder, maximum=1), self.assertRaises(council.OperatorStop):
            with capacity(folder, maximum=1, timeout=5, check=check):
                self.fail("overbooked")
        self.assertEqual(check.call_count, 2)

    def test_across_parents_then_stop(self):
        for site in self.sites:
            folder = site.root / site.observation
            folder.mkdir(parents=True)
            save(folder / "profile.json", dict(kernels=[], pct={}))
            save(
                folder / "observation.json",
                dict(
                    inputs={},
                    profile_sha256=sha(folder / "profile.json"),
                    baseline="UB" + site.observation,
                ),
            )
        config = self.root / "config"

        def order(action, parents, count=1):
            return dict(
                action=action,
                parents=parents,
                count=count,
                reason="test reason",
                instructions="test",
            )

        plans = [
            [order("brainstorm", ["root"], 2)],
            [order("continue", ["c100001r1"]), order("continue", ["c100002r1"])],
            [order("merge", ["c100003r1", "c100004r1"])],
            [order("stop", [], 0)],
        ]

        def ask(conf, prompt, out):
            role = json.loads((out / "role.json").read_text())["role"]
            if role == "director":
                return json.dumps(plans.pop(0))
            self.assertEqual(role, "optimizer")
            key = out.parent.name
            if key == "C100005":
                self.assertIn("patch-c100003r1", prompt)
                self.assertIn("patch-c100004r1", prompt)
            if out.name.endswith("call1"):
                data = dict(
                    action="read", diagnosis="analysis", rationale="hypothesis", files=["model.py"]
                )
            else:
                data = dict(
                    action="edit",
                    diagnosis="analysis",
                    rationale="hypothesis",
                    file="model.py",
                    edits=[dict(old="a", new="b")],
                )
            save(out / "proposal.json", dict(text=json.dumps(data)))
            return json.dumps(data)

        source = self.root / "vllm"
        source.mkdir()
        (source / "model.py").write_text("a")

        def fake_run(site, job):
            key, work, decision = job
            return (
                key,
                work,
                decision,
                site.root,
                dict(status="REJECT", reasons=["insufficient_speedup"], label=key),
            )

        def result(root, row):
            import hashlib

            return dict(
                status="REJECT",
                metrics=dict(baseline_tps=1, candidate_tps=1, speedup=1, threshold=1.02),
                reasons=row["reasons"],
                review=dict(
                    status="REJECT",
                    replayed=True,
                    verdict_sha256=hashlib.sha256(row["label"].encode()).hexdigest(),
                ),
            )

        dest = self.root / "C1"
        with (
            patch.object(council, "complete", side_effect=ask),
            patch.object(council, "inspect_baseline", return_value={"status": "READY", "tps": 1}),
            patch.object(council, "catalog", return_value={"model.py": sha(source / "model.py")}),
            patch.object(council, "prebuild", side_effect=lambda item, *a: item),
            patch.object(council, "evaluate", side_effect=fake_run),
            patch.object(council, "checked_trial", side_effect=result),
            patch.object(
                council, "patch_record", side_effect=lambda r, k: dict(sha256=k, diff="patch-" + k)
            ),
        ):
            council.run(dest, self.sites, config, [], 4, 6, layered=False)
        summary = json.loads((dest / "summary.json").read_text())
        self.assertEqual(summary["state"], "stopped")
        self.assertEqual(summary["used"], 5)
        self.assertEqual(summary["costs"]["calls"], 14)
        self.assertEqual(summary["nodes"][-1]["parents"], ["c100003r1", "c100004r1"])
        self.assertEqual(summary["nodes"][-1]["status"], "REJECT")
        self.assertEqual(summary["no_gain_streak"], 5)
