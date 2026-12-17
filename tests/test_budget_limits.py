"""Budget composition across raw options, the scheduler CLI and trial admission."""

import io
import json
import unittest
from contextlib import redirect_stdout
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework import multi_task_scheduler as scheduler
from agent_framework.pilots import unified_loop
from agent_framework.pilots.grpo_loop.loop import GRPO_TARGET_FILES
from agent_framework.task_registry import GenericWorkloadSpec
from agent_framework.time_budget import loop_budget


class BudgetLimits(unittest.TestCase):
    def test_independent_limits_and_idempotence(self):
        cases = (
            ((), (None, 6, False)),
            ((" UNLIMITED ", 3), (None, 3, False)),
            (("1m30s", " Unlimited "), (90, None, False)),
            ((20, 2), (20, 2, False)),
            ((None, "unlimited"), (None, None, True)),
            (("unlimited", None), (None, None, True)),
            (("unlimited", "unlimited"), (None, None, True)),
            ((20, 2, True), (None, None, True)),
        )
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(loop_budget(*raw), expected)
                self.assertEqual(loop_budget(*expected), expected)

    def test_unlimited_does_not_mask_invalid_companion(self):
        for raw in (("unlimited", 0), ("unlimited", True), ("unlimited", 1.5),
                    (0, "unlimited"), ("bad", "unlimited"), ("unlimited", None, 1)):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                loop_budget(*raw)

    def test_cli_overrides_and_inherited_limits_reach_prepared_task(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        repo = root / "repo"
        target = repo / GRPO_TARGET_FILES[0]
        target.parent.mkdir(parents=True)
        (repo / "trl/__init__.py").touch()
        target.touch()
        manifest = root / "tasks.json"
        cases = (
            (dict(duration_s="3m"), ["--max-rounds", "unlimited"], [180, None, False]),
            (dict(max_rounds=5), ["--duration", "unlimited"], [None, 5, False]),
            (dict(unlimited=True), ["--max-rounds", "2"], [None, 2, False]),
            (dict(unlimited=True), ["--duration", "10s"], [10, None, False]),
            (dict(duration_s="1m", max_rounds=5, unlimited=True), [], [None, None, True]),
            ({}, ["--unlimited", "--max-rounds", "2", "--duration", "10"], [None, None, True]),
        )

        def capture(spec, config, **kwargs):
            return config.duration_s, config.max_rounds, config.unlimited

        task = dict(task_id="task", adapter="grpo", config_dir=str(root),
                    spec=dict(trl_repo=str(repo), mode="synthetic"))
        with (patch("agent_framework.pilots.qwen3_loop.transport.validate_provider_config"),
              patch("agent_framework.pilots.grpo_loop.run_grpo_loop", capture)):
            for i, (defaults, options, expected) in enumerate(cases):
                with self.subTest(options=options), redirect_stdout(io.StringIO()) as output:
                    manifest.write_text(json.dumps(dict(tasks=[task], **defaults)))
                    scheduler.main(["--manifest", str(manifest), "--session-dir", str(root / str(i)), *options])
                    self.assertEqual(json.loads(output.getvalue())["task"], expected)

    def test_unified_loop_stops_on_either_remaining_limit(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        source = root / "source"
        (source / "pkg").mkdir(parents=True)
        (source / "pkg/__init__.py").touch()
        (source / "pkg/x.py").write_text("x = 1\n")
        spec = GenericWorkloadSpec(source, "pkg")

        def run(name, duration, rounds):
            return unified_loop.run_unified_loop(
                spec, root / name, root, targets=("pkg/x.py",), snapshot_fn=lambda *a, **kw: {},
                duration_s=duration, max_rounds=rounds, clock=count().__next__, live_observe=False,
            )

        with patch.object(unified_loop.WavePlanner, "plan", side_effect=AssertionError("past deadline")):
            timed = run("timed", 1, "unlimited")
        self.assertEqual((timed["termination"], timed["rounds_run"]), ("time_budget", 0))

        def reply(config, prompt, *args, **kwargs):
            if prompt.startswith(unified_loop.UNIFIED_DIRECTOR_PROMPT):
                branch = dict(focus="speed", hypothesis="test", instructions="assess")
                return json.dumps(dict(action="branch", parent_id="base", reason="test", branches=[branch] * 3))
            return json.dumps(dict(action="skip", reason="unsafe"))

        with patch.object(unified_loop, "complete_with_retry", reply):
            bounded = run("bounded", "unlimited", 2)
        self.assertEqual((bounded["termination"], bounded["rounds_run"]), ("max_rounds", 2))
