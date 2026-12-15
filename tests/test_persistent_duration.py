"""Offline pacing, soft deadlines, sealed evidence and launcher compatibility."""

import json
import math
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

if __package__:
    from . import test_kernel_adaptive as fixtures
    from .test_kernel_layers import order
else:
    import test_kernel_adaptive as fixtures
    from test_kernel_layers import order

from agent_framework.pilots.grpo_loop import loop
from agent_framework.pilots.kernel_loop import council, layers, learning, recall, roles
from agent_framework.pilots.kernel_loop.dispatch import BackgroundRefill
from agent_framework.pilots.kernel_loop.observe import save
from agent_framework.pilots.kernel_loop.planner import load
from agent_framework.pilots.kernel_loop.resilience import load_checkpoint, resume_plan
from agent_framework.time_budget import TimeBudgetController, parse_duration_s


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


class DurationTests(unittest.TestCase):
    def test_parse(self):
        for value, seconds in [
            ("30m", 1800), ("2h", 7200), ("1h30m", 5400), ("45s", 45), ("1.5h", 5400),
            ("1h2m3s", 3723), ("3600", 3600), (125, 125), (30.25, 30), ("0.5m", 30),
        ]:
            with self.subTest(value=value):
                self.assertEqual(parse_duration_s(value), seconds)
                self.assertIs(type(parse_duration_s(value)), int)

    def test_reject_invalid(self):
        for value in (
            True, False, None, -1, 0, 0.0, math.nan, math.inf, -math.inf,
            "0", "0h0m", "-3s", "", " ", "nan", "Inf", "3d", "h30", "1:30", "1h3",
            "1..5h", "1m1h", "1m3m", "1h-2s", "10s junk", "3ms", "1e3",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_duration_s(value)

    def test_clock_average_phases_and_limits(self):
        clock = Clock()
        clock.now = 100
        c = TimeBudgetController(1000, devices=2, clock=clock)
        self.assertEqual(c.avg_trial_s(), 120.0)
        for duration in (0, -10, math.nan, math.inf, 60, 40):
            c.record_trial(duration)
        self.assertEqual(c.snapshot_dict(), dict(
            mode="persistent", target_s=1000, elapsed_s=0, remaining_s=1000, progress_pct=0.0,
            phase="explore", avg_trial_s=50.0, estimated_remaining_trials=40, grace_s=100,
        ))
        self.assertEqual(c.estimated_remaining_trials(), 40)
        self.assertEqual(c.recommended_wave_slots(8, 4), 4)
        self.assertEqual(c.recommended_wave_slots(8, 90), 8)
        self.assertEqual(c.recommended_wave_slots(8, 0), 0)
        for elapsed, phase in [(649, "explore"), (650, "exploit"), (899, "exploit"), (900, "wrap_up")]:
            clock.now = 100 + elapsed
            self.assertEqual(c.phase(), phase)
            self.assertEqual(c.snapshot_dict()["phase"], phase)
        self.assertLessEqual(c.recommended_wave_slots(8, 90), 2)
        clock.now = 1074
        self.assertFalse(c.should_stop_refill())
        clock.now += 1
        self.assertTrue(c.should_stop_refill())
        self.assertFalse(c.should_stop_before_epoch())
        clock.now = 1100
        self.assertTrue(c.should_stop_before_epoch())
        self.assertTrue(c.should_stop_refill())
        self.assertEqual(c.recommended_wave_slots(8, 90), 0)
        clock.now += 27
        self.assertEqual((c.elapsed_s(), c.remaining_s(), c.overtime_s()), (1027, 0, 27))
        self.assertEqual(c.snapshot_dict()["progress_pct"], 100)

    def test_short_tail_and_grace(self):
        clock = Clock()
        c = TimeBudgetController(200, initial_trial_s=100, clock=clock)
        self.assertEqual(c.grace_s, 60)
        clock.now = 75
        self.assertEqual(c.phase(), "explore")
        clock.now += 1
        self.assertEqual(c.phase(), "wrap_up")
        self.assertEqual(TimeBudgetController(8000).grace_s, 600)
        self.assertEqual(TimeBudgetController(8000, grace_s=-1).grace_s, 0)
        for target in (True, -1, 0):
            with self.assertRaises(ValueError):
                TimeBudgetController(target)


class DirectorTests(unittest.TestCase):
    def setUp(self):
        self.snapshot = dict(nodes=[], profile={}, round=1, no_gain_streak=0, slots=1, remaining=1)
        self.timing = TimeBudgetController(1800, clock=Clock()).snapshot_dict()

    def test_both_archived_prompts_and_current_pin(self):
        current = roles.director_prompt(self.snapshot)
        self.assertIn("持久时长模式", current)
        self.assertIn(roles.skill_sha256("director"), current)
        for version, digest in (
            (3, roles._LEGACY_DIRECTOR),
            (4, "1f09554572ca66af5e00e9aec2ee41a02c23d2e78bae63e50e45dbbe0baa9372"),
        ):
            archived = roles.replay_director(self.snapshot, digest)
            expected = roles._ROOT / "director" / f"director-v{version}.md"
            self.assertTrue(archived.startswith(expected.read_text() + f"\nskill_sha256={digest}\n"))
            self.assertEqual(archived.splitlines()[-2], current.splitlines()[-2])
            with self.assertRaises(ValueError):
                roles.replay_director(dict(self.snapshot, time_budget=self.timing), digest)
        with self.assertRaises(ValueError):
            roles.replay_director(self.snapshot, "0" * 64)

    def test_project_only_valid_host_fields(self):
        snapshot = dict(self.snapshot, time_budget=dict(self.timing, private="discard"))
        self.assertEqual(roles._snapshot(snapshot)["time_budget"], self.timing)
        self.assertNotIn("discard", roles.director_prompt(snapshot))
        for bad in (
            None, {}, dict(self.timing, target_s=True), dict(self.timing, elapsed_s=-1),
            dict(self.timing, remaining_s=9999), dict(self.timing, avg_trial_s=math.inf),
            dict(self.timing, progress_pct=math.nan), dict(self.timing, phase="wait"),
            dict(self.timing, mode="other"), dict(self.timing, estimated_remaining_trials=False),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                roles._snapshot(dict(self.snapshot, time_budget=bad))

    def test_stop_evidence_never_weakens_advance_or_legacy_gate(self):
        stage = layers.stage_view({"decisions": [], "nodes": []}, ["vllm/v1/worker/test.py"])
        legacy = dict(self.snapshot, stage=stage)
        persistent = dict(legacy, time_budget=self.timing)
        stop = order("stop", "time_budget")
        roles.validate_directive(stop, persistent)
        with self.assertRaises(ValueError):
            roles.validate_directive(stop, legacy)
        with self.assertRaises(ValueError):
            roles.validate_directive(order("advance", "time_budget"), persistent)
        for files, measured, proof in [([], [], "scope"), (["test"], ["a", "b"], "b")]:
            view = dict(stage, eligible_files=files, measured=measured)
            layers.gate(view, order("stop", proof), allow_early_stop=True)
            for bad in ([], ["other"], ["time_budget"], [proof, "other"]):
                with self.assertRaises(ValueError):
                    layers.gate(view, order("stop", *bad), allow_early_stop=True)


class CouncilTests(unittest.TestCase):
    def setUp(self):
        f = self.f = fixtures.AdaptiveCouncil()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.clock = Clock()
        self.seconds = 20
        self.enterContext(patch.object(learning, "catalog", return_value=f.index))

        def complete(config, prompt, out):
            save(out / "request.json", dict(model="offline", prompt_sha256=sha256(prompt.encode()).hexdigest()))
            return f.complete(config, prompt, out)

        def evaluate(site, job):
            self.clock.now += self.seconds
            return f.evaluate(site, job)

        self.enterContext(patch.object(council, "complete", side_effect=complete))
        self.enterContext(patch.object(council, "evaluate", side_effect=evaluate))
        self.enterContext(redirect_stdout(StringIO()))

    def exercise(self, duration=30, width=1, budget=10, **opts):
        f = self.f
        return council.run(
            f.path, [f.site], f.root / "cfg", [], width, budget,
            duration_s=duration, _clock=self.clock, **opts,
        )

    def events(self):
        return list(map(json.loads, (self.f.path / "journal.jsonl").read_text().splitlines()))

    def test_soft_deadline_seals_publishes_and_learns(self):
        f = self.f
        self.assertEqual(self.exercise(width=4, adaptive=True, low_water=True, grace_s=3), "time_budget")
        self.assertEqual(set(f.directors), {"director1", "director2"})
        self.assertEqual(f.directors["director1"]["slots"], 1)
        self.assertEqual(f.directors["director2"]["time_budget"]["avg_trial_s"], 20)
        self.assertEqual(f.directors["director2"]["time_budget"]["remaining_s"], 10)
        self.assertFalse(any("time_budget" in w for w in f.workers))
        (stop,) = [r for r in self.events() if r["event"] == "director.time_budget"]
        self.assertEqual((stop["epoch"], stop["target_s"], stop["elapsed_s"], stop["grace_s"]),
                         (2, 30, 40, 3))
        summary = load(f.path / "summary.json")
        env = load(f.path / "env_snapshot.json")["workload"]
        for key, value in dict(duration_s=30, elapsed_s=40, grace_s=3).items():
            self.assertEqual(summary["scheduling"][key], value)
            self.assertEqual(env[key], value)
        self.assertEqual(load_checkpoint(f.path)["termination"], "time_budget")
        with self.assertRaises(ValueError):
            resume_plan(f.path)
        self.assertEqual(recall._sealed(f.path)[0]["termination"], "time_budget")
        self.assertEqual(f.replay()[0]["used"], 2)
        self.assertTrue((f.root / ".council-memory" / summary["memory"]["scope"] / "C8.json").is_file())
        report = learning.report(f.root, [f.site])
        self.assertEqual(report["excluded"], {})
        self.assertEqual([w["epoch"] for w in report["waves"]], [1, 2])

    def test_explicit_hard_ceiling_with_retries_still_replays(self):
        self.assertEqual(self.exercise(3600, budget=2, director_retries=3,
                                       director_validation_retries=2), "budget")
        state, _ = self.f.replay()
        self.assertEqual(state["used"], 2)
        self.assertEqual(state["limits"]["calls"], 4 * 2 + 12 * (2 + len(layers.LAYERS)))
        self.assertNotIn("director.time_budget", {r["event"] for r in self.events()})

    def test_expiry_during_setup(self):
        f = self.f
        with patch.object(council, "catalog", side_effect=lambda *_: self.advance_setup()):
            self.assertEqual(self.exercise(adaptive=True), "time_budget")
        self.assertFalse(f.directors)
        self.assertEqual(load_checkpoint(f.path)["epoch"], 0)
        self.assertEqual(f.replay()[0]["used"], 0)
        self.assertEqual(learning.report(f.root, [f.site])["excluded"], {})

    def advance_setup(self):
        self.clock.now += 45
        return self.f.index

    def test_reject_forged_deadline_or_unsealed_epoch(self):
        self.assertEqual(self.exercise(memory=False), "time_budget")
        folder = self.f.path
        journal = folder / "journal.jsonl"
        events = self.events()
        prefix, stop, end = events[:-2], events[-2], events[-1]
        for tail in (
            [], [stop, stop], [dict(stop, target_s=True)], [dict(stop, elapsed_s=29)],
            [dict(stop, epoch=3)], [stop, dict(event="node.finished")],
        ):
            journal.write_text("\n".join(map(json.dumps, [*prefix, *tail, end])))
            with self.subTest(tail=tail), self.assertRaises(ValueError):
                recall._sealed(folder)
        journal.write_text("\n".join(map(json.dumps, [*prefix, stop, dict(event="cache.done"), end])))
        recall._sealed(folder)
        for name, changes in [
            ("checkpoint.json", dict(termination="budget")),
            ("summary.json", dict(scheduling=dict(load(folder / "summary.json")["scheduling"], duration_s=28))),
            ("epoch1.json", dict(nodes=[])),
        ]:
            path = folder / name
            original = path.read_bytes()
            path.write_text(json.dumps(dict(load(path), **changes)))
            with self.subTest(name=name), self.assertRaises(ValueError):
                recall._sealed(folder)
            path.write_bytes(original)
        (folder / "epoch3.json").touch()
        with self.assertRaises(ValueError):
            recall._sealed(folder)

    def controlled_dispatch(self, jobs, sites, width, plan, evaluate, receive, queued, *, refill, **opts):
        # Control the completion prefix without sleeps or races between worker threads.
        pending = []

        def admit(items):
            for item in items:
                answer = plan(item)
                queued(answer)
                pending.append(answer)

        admit(jobs)
        admit(refill(1))  # pre-approved standby
        self.assertEqual(len(pending), 3)
        while pending:
            receive(evaluate(sites[0], pending.pop(0)))
            more = refill(1)
            if isinstance(more, BackgroundRefill):
                self.assertEqual(self.clock.now, 200)
                more = more.admit(more.ask())
                self.seconds = 400  # next result crosses the deadline
            admit(more)

    def test_refill_suppressed_near_and_after_deadline(self):
        self.seconds = 450  # 150 seconds left after one result, less than half a trial
        with patch.object(council, "dispatch", side_effect=self.controlled_dispatch):
            self.assertEqual(self.exercise(600, width=2, reserve=1), "time_budget")
        self.assertEqual(set(self.f.directors), {"director1"})
        self.assertEqual(self.f.replay()[0]["used"], 3)

    def test_supplement_receives_fresh_clock_and_replays(self):
        self.seconds = 200
        with patch.object(council, "dispatch", side_effect=self.controlled_dispatch):
            self.assertEqual(self.exercise(600, width=2, reserve=1), "time_budget")
        extra = self.f.directors["director1-extra"]["time_budget"]
        self.assertEqual((extra["remaining_s"], extra["avg_trial_s"]), (400, 200))
        self.assertEqual(self.f.replay()[0]["used"], 4)

    def test_director_can_stop_on_logic_only_with_time_budget(self):
        def stop(config, prompt, out):
            reply = json.dumps(order("stop", "time_budget"))
            save(out / "proposal.json", dict(text=reply))
            return reply

        with patch.object(council, "complete", side_effect=stop):
            self.assertEqual(self.exercise(memory=False), "director")
            self.assertEqual(self.f.replay()[0]["current_layer"], "logic")
            self.assertEqual(load_checkpoint(self.f.path)["used"], 0)
            self.f.path = self.f.root / "C9"
            self.assertEqual(self.exercise(None, memory=False), "director_failed")
            self.assertNotIn("time_budget", load(self.f.path / "director1/snapshot.json"))
            self.assertFalse((self.f.path / "checkpoint.json").exists())


class GrpoTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.work = self.repo / "run"
        self.spec = loop.GrpoWorkloadSpec("", "", str(self.repo), sys.executable, mode="synthetic")
        self.target = loop.GRPO_TARGET_FILES[0]
        source = self.repo / self.target
        source.parent.mkdir(parents=True)
        source.write_text("tile = 1\n")
        self.proposal = dict(name="tile", target_file=self.target, edits=[dict(old="1", new="2")])
        self.clock = Clock()
        self.arms = []

    def trial(self, overlay):
        self.arms.append(overlay is not None)
        self.clock.now += 15
        return loop.GrpoMeasurement(110 if overlay else 100, 10, 0, 1, [1] * 4, 4)

    def exercise(self, proposer, duration=20):
        return loop.run_grpo_loop(
            self.spec, self.work, proposer, run_trial_fn=self.trial, clock=self.clock,
            config=loop.GrpoLoopConfig(duration_s=duration, grace_s=0),
        )

    def test_soft_deadline_finishes_rollback(self):
        proposer = Mock(return_value=self.proposal)
        result = self.exercise(proposer)
        self.assertEqual((result.termination, result.rounds_run, result.passes), ("time_budget", 1, 1))
        self.assertEqual(self.arms, [False, True, False])
        self.assertEqual(proposer.call_count, 1)
        budget = proposer.set_time_budget.call_args.args[0]
        self.assertEqual((budget["target_s"], budget["remaining_s"]), (20, 20))
        summary = load(self.work / "summary.json")
        self.assertEqual(summary["time_budget"]["avg_trial_s"], 45)
        self.assertEqual(summary["time_budget"]["elapsed_s"], 45)
        env = load(self.work / "env_snapshot.json")["workload"]
        self.assertEqual((env["duration_s"], env["elapsed_s"], env["grace_s"]), (20, 45, 0))

    def test_astra_sees_updated_budget_and_stops_without_invalid_round(self):
        replies = [self.proposal, dict(action="stop", reason="no further headroom")]
        with patch("agent_framework.pilots.qwen3_loop.transport.complete",
                   side_effect=map(json.dumps, replies)) as complete:
            propose = loop.astra_proposer(self.repo, self.repo, trace_dir=self.work / "traces")
            result = self.exercise(propose, duration=500)
        self.assertEqual((result.termination, result.rounds_run, result.invalids), ("director", 1, 0))
        self.assertEqual(len(self.arms), 3)
        self.assertEqual(complete.call_count, 2)
        prompt = complete.call_args.args[1]
        timing = json.loads(prompt.splitlines()[-1])["time_budget"]
        self.assertEqual((timing["remaining_s"], timing["avg_trial_s"]), (455, 45))
        self.assertFalse((self.work / "trajectories/round_02.json").exists())

    def test_direct_stop_needs_a_reason(self):
        propose = Mock(side_effect=[{"action": "stop"}, {"action": "stop", "reason": "done"}])
        result = self.exercise(propose)
        self.assertEqual((result.termination, result.history, self.arms), ("director", [], []))
        self.assertEqual(propose.call_count, 2)


class CliTests(unittest.TestCase):
    def test_council_ceiling_and_explicit_budget(self):
        base = ["council", "C1", "--config", "cfg", "--site", "a", "gpu1", "F1",
                "--site", "b", "gpu2", "F1", "--flat", "--grace-s", "5"]
        for extra, expected in [
            ([], 4), (["--duration", "45s"], 48), (["--duration", "1h30m"], 360),
            (["--duration", "24h"], 1000), (["--budget", "4", "--duration", "2h"], 4),
        ]:
            with (self.subTest(extra=extra), patch("sys.argv", base + extra),
                  patch("os.umask"), patch.object(council, "run") as run):
                council.main()
                self.assertEqual(run.call_args.args[5], expected)
                self.assertEqual(run.call_args.kwargs["grace_s"], 5)
                if extra:
                    self.assertEqual(run.call_args.kwargs["duration_s"], parse_duration_s(extra[-1]))

    def test_grpo_round_ceiling(self):
        summary = loop.GrpoLoopSummary(0, 0, 0, 0, None, 0, "director", [])
        for flags, expected in [([], 6), (["--duration", "2h"], 200),
                                (["--duration", "2h", "--max-rounds", "6"], 6)]:
            with (self.subTest(flags=flags), patch.object(loop, "astra_proposer"),
                  patch.object(loop, "run_grpo_loop", return_value=summary) as run,
                  redirect_stdout(StringIO())):
                loop.main(["--run", "run", "--config", "cfg", "--grace-s", "9", *flags])
                config = run.call_args.kwargs["config"]
                self.assertEqual(config.max_rounds, expected)
                self.assertEqual((config.duration_s, config.grace_s), (7200 if flags else None, 9))

    def test_launcher_dry_runs(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        site = root / "sites" / "one"
        site.mkdir(parents=True)
        (site / "UNSYSF1.control").write_text("device=GPU-00000000-0000-0000-0000-000000000001\n")

        def dry(script, **env):
            output = subprocess.check_output(
                [f"scripts/run_{script}_l40.sh", "--dry-run"], text=True, timeout=5,
                env=dict(PATH=os.environ["PATH"], MYINFRA_SPRINT_DIR=str(root), **env),
            )
            return shlex.split(output)

        for script in ("continuous", "grpo"):
            with self.subTest(script=script):
                old = dry(script)
                self.assertNotIn("--duration", old)
                self.assertNotIn("--grace-s", old)
                timed = dry(script, MYINFRA_DURATION="1h30m", MYINFRA_GRACE_S="0")
                self.assertEqual(timed[timed.index("--duration") + 1], "1h30m")
                self.assertEqual(timed[timed.index("--grace-s") + 1], "0")
                if script == "continuous":
                    self.assertEqual(old[old.index("--budget") + 1], "48")
                    self.assertNotIn("--budget", timed)
                    both = dry(script, MYINFRA_DURATION="2h", MYINFRA_BUDGET="11")
                    self.assertEqual(both[both.index("--budget") + 1], "11")
