"""Run the council, real Git staging and scheduler with a local scripted API and mock device."""

import json
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import council, library, recall, roles, utilization
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import save, sha


class QueueFlow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run_path = self.root / "C1"
        self.site = Site(self.root / "sites" / "one", "a", "F1", "")
        path = self.site.root / "F1"
        path.mkdir(parents=True)
        save(path / "profile.json", dict(kernels=[], pct={}))
        save(
            path / "observation.json",
            dict(inputs={}, profile_sha256=sha(path / "profile.json"), baseline="UBF1"),
        )
        self.name = "vllm/v1/worker/demo.py"
        repo = self.root / "vllm"
        self.source = repo / self.name
        self.source.parent.mkdir(parents=True)
        self.source.write_text("def score():\n    return 0\n")
        for args in (["init", "-q"], ["add", self.name], ["commit", "-q", "-m", "fixture"]):
            subprocess.run(
                [
                    "git",
                    "-c",
                    "user.name=test",
                    "-c",
                    "user.email=test@example.org",
                    "-c",
                    "commit.gpgsign=false",
                    "-c",
                    "core.hooksPath=/dev/null",
                    *args,
                ],
                cwd=repo,
                check=True,
            )
        self.first_pair = threading.Barrier(2, timeout=10)
        self.stopping = False
        self.performed = []
        self.failure = None

    def complete(self, config, prompt, out):
        data = json.loads(prompt.strip().splitlines()[-1])
        if out.name == "director1":
            self.assertEqual(data["queue"], dict(width=2, reserve=2, target=4, devices=1))
            result = [
                dict(
                    action="brainstorm",
                    parents=["root"],
                    count=2,
                    instructions=label,
                    reason="distinct",
                )
                for label in ("first", "second")
            ]
        else:
            n = int(out.parent.name[-1])
            if out.name == "round1-call1":
                if n <= 2:
                    self.first_pair.wait()
                if self.stopping:
                    (self.run_path / "STOP").touch(exist_ok=True)
                if n == self.failure:
                    raise council.TransportError("test")
                result = dict(action="read", files=[self.name], diagnosis="x", rationale="read")
            else:
                result = dict(
                    action="edit",
                    file=self.name,
                    edits=[dict(old="return 0", new=f"return {n}")],
                    diagnosis="x",
                    rationale="y",
                )
        save(out / "proposal.json", dict(text=json.dumps(result), model="test", response="fixture"))
        return json.dumps(result)

    def device(self, root, work, turn, first, prepared, device):
        key, checkout, meta = prepared
        self.assertTrue((root / (key + ".json")).is_file())
        self.assertEqual(sha(checkout / self.name), meta["source_sha256"])
        self.assertEqual(sha(root / ("build-" + key) / "edited.py"), meta["source_sha256"])
        self.assertFalse((work / checkout.name).exists())
        self.assertEqual(
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip(),
            meta["commit"],
        )
        self.assertEqual(first, self.performed[-1] if self.performed else "UBF1")
        self.performed.append(key)
        return dict(status="INVALID", reasons=["site_trial_failed"]), key

    def exercise(self, width=2, budget=4):
        with (
            patch.object(council, "inspect_baseline", return_value={"status": "READY", "tps": 1}),
            patch.object(council, "catalog", return_value={self.name: sha(self.source)}),
            patch.object(council, "complete", side_effect=self.complete),
            patch.object(council, "run_one", side_effect=self.device),
            redirect_stdout(StringIO()),
        ):
            council.run(
                self.run_path, [self.site], self.root / "config", [], width, budget, reserve=2
            )
        return json.loads((self.run_path / "summary.json").read_bytes()), utilization.report(
            self.run_path
        )

    def test_additional_directions_with_devices_still_busy_and_verified_replay(self):
        original = self.complete
        extra_sent = threading.Event()
        four_queued = threading.Event()
        six_queued = threading.Event()
        queued = set()
        device = self.device

        def event(root, what, **kwargs):
            if what == "queued":
                queued.add(kwargs["node"])
                if len(queued) == 4:
                    four_queued.set()
                if len(queued) == 6:
                    six_queued.set()
            real_event(root, what, **kwargs)

        def simulate(*args):
            # Allow the third device job after one refill and the fourth after both.
            n = len(self.performed)
            if n == 0:
                self.assertTrue(four_queued.wait(8))
            if n == 2:
                self.assertTrue(six_queued.wait(8))
            if n == 4:
                self.assertTrue(extra_sent.wait(8))
            return device(*args)

        def approve(config, prompt, out):
            if not out.name.startswith("director"):
                return original(config, prompt, out)
            data = json.loads(prompt.strip().splitlines()[-1])
            extra = out.name == "director1-extra"
            if extra:
                extra_sent.set()
                self.assertEqual(data["queue"], dict(width=2, reserve=0, target=2, devices=1))
                self.assertEqual(data["progress"][0]["pending"], 2)
                self.assertEqual(data["progress"][0]["INVALID"], 4)
                self.assertEqual([n["node_id"] for n in data["nodes"]], ["root"])
                self.assertEqual(roles.parse_batch("[]", data), [])
                with self.assertRaisesRegex(ValueError, "wave still pending"):
                    roles.parse_batch(
                        json.dumps(
                            dict(action="stop", parents=[], count=0, reason="wait", instructions="")
                        ),
                        data,
                    )
            else:
                self.assertEqual(out.name, "director1")
                self.assertEqual(data["queue"]["target"], 6)
                with self.assertRaises(ValueError):
                    roles.parse_batch("[]", data)
            msg = json.dumps(
                dict(
                    action="brainstorm",
                    parents=["root"],
                    count=2 if extra else 6,
                    instructions="new" if extra else "first",
                    reason="distinct",
                )
            )
            save(out / "proposal.json", dict(text=msg))
            return msg

        self.complete = approve
        self.device = simulate
        real_event = council.event
        with patch.object(council, "event", side_effect=event):
            summary, report = self.exercise(4, 8)
        self.assertEqual(summary["used"], 8)
        self.assertEqual(report["nodes"]["refilled"], 4)
        self.assertEqual(report["api"]["requests"], 18)
        self.assertEqual(len(self.performed), 8)
        own = [n for n in summary["nodes"] if n["node_id"] != "root"]
        index = {self.name: sha(self.source)}
        self.assertEqual(set(recall._orders(self.run_path, summary, own, index)), {"d1-1", "d1-x1"})
        extra_path = self.run_path / "director1-extra" / "snapshot.json"
        extra = json.loads(extra_path.read_text())
        extra["progress"][0].update(INVALID=3, PASS=1)
        extra_path.write_text(json.dumps(extra))
        with self.assertRaises(ValueError):
            recall._orders(self.run_path, summary, own, index)

    def test_full_pipeline_and_refills(self):
        summary, report = self.exercise()
        self.assertEqual(len(set(self.performed)), 4)
        self.assertEqual(summary["used"], 4)
        self.assertEqual(summary["costs"]["calls"], 9)
        self.assertEqual(report["api"]["peak"], 2)
        self.assertEqual(report["devices"]["peak"], 1)
        self.assertEqual(report["nodes"]["refilled"], 2)
        self.assertEqual(report["issues"], {})
        self.assertEqual(self.source.read_text(), "def score():\n    return 0\n")

    def test_one_failed_model_request_does_not_drain_siblings(self):
        self.failure = 1
        summary, report = self.exercise()
        self.assertEqual(len(self.performed), 3)
        self.assertEqual(report["api"]["requests"], 8)
        self.assertEqual(report["devices"]["jobs"], 3)
        self.assertEqual(summary["used"], 4)
        self.assertEqual(
            len([n for n in summary["nodes"] if n["reasons"] == ["provider_request_failed"]]), 1
        )

    def test_stop_does_not_charge_for_reserves(self):
        self.stopping = True
        summary, report = self.exercise()
        self.assertEqual(summary["termination"], "operator")
        self.assertEqual((summary["used"], summary["costs"]["calls"]), (2, 3))
        self.assertEqual(report["devices"]["jobs"], 0)
        self.assertFalse(any((self.root / ".council-memory").rglob("C1.json")))

        with self.assertRaisesRegex(ValueError, "invalid memory summary"):
            library._reference(self.run_path, summary["memory"]["scope"])

    def test_stop_while_moving_clone_prevents_device_launch(self):
        self.run_path.mkdir()
        work = self.run_path / "C100001"
        work.mkdir()
        key = "c100001r1"
        checkout = work / ("checkout-" + key)
        checkout.mkdir()
        (work / ("build-" + key)).mkdir()
        (work / (key + ".json")).touch()
        move = council.shutil.move

        def stop_after_move(src, dst):
            move(src, dst)
            (self.run_path / "STOP").touch(exist_ok=True)

        with (
            patch.object(council.shutil, "move", side_effect=stop_after_move),
            patch.object(council, "run_one") as launch,
        ):
            row = council.evaluate(self.site, (key, work, {}, (key, checkout, {})))[-1]
        launch.assert_not_called()
        self.assertEqual(row["reasons"], ["operator_stop"])

    def test_preflight_retains_diagnostic_and_releases_slot(self):
        original = council.propose

        def propose(work, *args, **kwargs):
            decision, req = original(work, *args, **kwargs)
            if work.name == "C100001":
                raise council.PreflightError("unsupported symbol")
            return decision, req

        with patch.object(council, "propose", side_effect=propose):
            summary, report = self.exercise()
        failed = [node for node in summary["nodes"] if node["status"] == "BUILD_REJECT"]
        self.assertEqual([f["reasons"] for f in failed], [["unsupported symbol"]])
        self.assertEqual(report["devices"]["jobs"], 3)
        self.assertEqual(report["nodes"]["refilled"], 2)

    def test_bad_slot_limit_is_rejected_before_using_the_api(self):
        for width, reserve in ((12, -1), (200, 1), (190, True)):
            with self.assertRaises(ValueError):
                council.run(
                    self.run_path, [self.site], self.root / "config", [], width, 10, reserve=reserve
                )
        snapshot = dict(nodes=[], profile={}, slots=4, remaining=4, round=1, no_gain_streak=0)
        queue = dict(width=2, reserve=2, target=4, devices=1)
        for extra in (dict(width=0), dict(devices=0), dict(reserve=3), dict(target=5)):
            with self.assertRaises(ValueError):
                roles.director_prompt(dict(snapshot, queue={**queue, **extra}))
