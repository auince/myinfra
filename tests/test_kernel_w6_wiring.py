"""CPU-only regression coverage for rolling fast rejects and opt-in launch helpers."""

import json
import os
import shlex
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures
from test_kernel_pacing import sample

from agent_framework.pilots.kernel_loop import council, feedback, roles, runner
from agent_framework.pilots.kernel_loop.observe import save, sha


def events(work, name):
    rows = map(json.loads, (work / "journal.jsonl").read_text().splitlines())
    return [row for row in rows if row["event"] == name]


class KernelW6Wiring(unittest.TestCase):
    def fixture(self):
        f = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.enterContext(redirect_stdout(StringIO()))
        return f

    def test_v4_rolling_refill_handles_fast_rejected_node_without_crashing(self):
        f = self.fixture()
        f.stats.return_value.__enter__.return_value.snapshot.side_effect = lambda: sample(0)
        prefixes = []
        update = feedback.update

        def capture(extra, initial, finished, *args):
            result = update(extra, initial, finished, *args)
            if result and finished:
                prefixes.append((extra, initial, list(finished), args, result))
                f.extra.set()
            return result

        def reject(site, item, *, fast_reject_margin):
            self.assertEqual(fast_reject_margin, 0.005)
            if f.finished == 1:
                # Keep a sibling active until the first mid-wave consultation.
                self.assertTrue(f.extra.wait(1))
            f.finished += 1
            row = dict(status="REJECT", fast_rejected=True, reasons=["slow"])
            return *item[:3], site.root, row

        council.evaluate.side_effect = reject
        with patch.object(feedback, "update", side_effect=capture):
            council.run(
                f.path, [f.site], f.root / "cfg", [], 2, 7, reserve=1, lookahead=2,
                memory=False, adaptive=True, low_water=True, fast_reject_margin=0.005,
            )
        self.assertTrue(prefixes)
        extra, initial, finished, args, result = prefixes[0]
        self.assertEqual(initial["admission"]["version"], 4)
        node, = finished
        self.assertEqual(node, dict(decision_id=node["decision_id"], status="REJECT",
                                    fast_rejected=True))
        self.assertEqual(result["fresh_parents"], [])
        payload = json.loads(roles.director_prompt(result).strip().splitlines()[-1])
        self.assertEqual(payload["fresh_parents"], [])
        self.assertEqual(result["pacing"]["completed"], 1)
        nested = dict(status="REJECT", review=dict(status="REJECT", replayed=False,
                                                   fast_rejected=True))
        self.assertEqual(feedback.update(extra, initial, [nested], *args)["fresh_parents"], [])

    def test_prepare_with_cache_auto_preflight_blocks_broken_triton(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="."))).resolve()

        def prepare(work, code):
            request = work / "round1-call1"
            request.mkdir(parents=True)
            decision = dict(action="edit", diagnosis="fixture", rationale="fixture",
                            file="vllm/v1/demo.py", edits=[dict(old="pass", new=code)])
            raw = request / "proposal.json"
            save(raw, dict(text=json.dumps(decision), response="fixture", model="fixture"))
            save(work / "decision1.json", dict(request=request.name, response_sha256=sha(raw),
                                               decision=decision))

            def materialize(repo, change, build):
                build.mkdir()
                path = repo / change["file"]
                path.parent.mkdir(parents=True)
                path.write_text(code)
                return dict(file=change["file"], source_sha256=sha(path), commit="fixture")

            with patch.object(runner, "_checkout", return_value=1), patch.object(
                runner, "materialize", side_effect=materialize
            ):
                return runner.prepare_with_cache(root, root, work, 1, None, [], auto_preflight=True)

        with self.assertRaisesRegex(ValueError, "kernel preflight rejected: COMPILE_FAIL"):
            prepare(root / "bad", "@triton.jit\ndef broken(:\n    pass")
        rejected, = events(root / "bad", "preflight.auto")
        self.assertEqual(rejected["decision"], "REJECT_PREFLIGHT")
        self.assertFalse(events(root / "bad", "build.ready"))
        prepare(root / "plain", "x = 1")
        skipped, = events(root / "plain", "preflight.auto")
        self.assertEqual((skipped["status"], skipped["decision"]), ("SKIPPED", "PROMOTE_TO_E2E"))

    def test_council_warm_weights_dir_emits_event(self):
        f = self.fixture()
        weights = f.root / "weights"
        weights.mkdir()
        (weights / "config.json").write_bytes(b"{}")
        with patch.object(council, "warm_model_weights", wraps=council.warm_model_weights) as warm:
            council.run(f.path, [f.site], f.root / "cfg", [], 1, 2, memory=False,
                        warm_weights_dir=weights)
        warm.assert_called_once_with(weights)
        record, = events(f.path, "weights.warmed")
        self.assertEqual((record["files"], record["bytes_warmed"]), (1, 2))

    def test_continuous_script_forwards_warm_weights_and_auto_preflight(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="."))).resolve()
        site = root / "sites" / "one"
        site.mkdir(parents=True)
        (site / "UNSYS1.control").write_text("GPU-12345678-1234-1234-1234-123456789abc\n")
        env = dict(PATH=os.environ["PATH"], MYINFRA_SPRINT_DIR=str(root),
                   MYINFRA_WARM_WEIGHTS_DIR="/tmp/qwen", MYINFRA_AUTO_PREFLIGHT="1")
        output = subprocess.check_output(
            ["bash", "scripts/run_continuous_l40.sh", "--dry-run"], env=env, text=True
        )
        args = shlex.split(output)
        self.assertEqual(args[args.index("--warm-weights-dir") + 1], "/tmp/qwen")
        self.assertEqual(args.count("--auto-preflight"), 1)
