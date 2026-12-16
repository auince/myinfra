"""Exercise the frozen judge and council with local evidence and a virtual clock."""

import json
import shutil
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import (
    audit, council, learning, pid_namespace, recall, retest, roles, round_report, verifier,
)
from agent_framework.pilots.kernel_loop.dispatch import BackgroundRefill, Site
from agent_framework.pilots.kernel_loop.observe import save, sha
from agent_framework.pilots.kernel_loop.planner import load
from agent_framework.pilots.kernel_loop.resilience import load_checkpoint, resume_plan
from agent_framework.pilots.qwen3_loop import judge
from agent_framework.site import PACKAGE, verify
from agent_framework.time_budget import TimeBudgetController, parse_duration_s

TESTS = Path(__file__).resolve().parent
FILE = "vllm/v1/worker/demo.py"
WORKLOAD = "a" * 64
SECOND = 10**9


def context(root, task, commit="base"):
    folder = root / "scratch" / task
    folder.mkdir(parents=True)
    save(folder / "run-context.json", dict(attempt_id=task, run_id="run-" + task,
         target="fixture", framework_commit=commit, workload_sha256=WORKLOAD))
    return folder


def judge_trial(site, key, first, base, edited, *, isolated=False):
    """Generate ordered baseline, candidate and rollback windows for the actual judge."""
    root = site.root
    proof = root / ("proof-" + key)
    proof.mkdir()
    tasks = (first, "UC" + key.upper(), "UR" + key.upper())
    save(proof / "plan.json", dict(gpu_uuid=site.device, workload_sha256=WORKLOAD,
         base_sha256=base, candidate_sha256=edited, judge_sha256=verifier.JUDGE_SHA256,
         **judge.POLICY))
    for i, (role, task) in enumerate(zip(judge.ROLES, tasks, strict=True)):
        commit, source, duration = ("candidate", edited, 12) if role == "c" else ("base", base, 16)
        folder = root / "scratch" / task if i == 0 else context(root, task, commit)
        start = (100 + i * 300) * SECOND
        pid = 34 if isolated else 3000 + i
        instance = f"engine-{i}"
        if isolated:
            engine = dict(role="engine", pid=pid, instance=instance)
            snap = dict(attempt_id=task, run_id="run-" + task, processes=[engine], unobserved=[])
            save(folder / "process-begin.json", dict(snap, after_ns=start))
            save(folder / "process-end.json", dict(snap, before_ns=start + 190 * SECOND))
            stamp = dict(pid=3000 + i, local_pid=pid, instance=instance,
                         observed_ns=start + 1, boot_sha256="b" * 64)
            record = json.dumps(dict(task=task, engine=stamp)).encode()
            (root / (task + ".control")).write_bytes(pid_namespace._MARKER + record + b"\n")
        windows = [
            dict(start_ns=t, end_ns=t + duration * SECOND, ids=[[n] * 24 for n in range(64)],
                 ttft_ms=[120] * 64, tpot_ms=[20] * 64)
            for t in (start + j * 40 * SECOND for j in range(5))
        ]
        save(proof / (role + ".json"), dict(
            pid=pid, instance=instance, run_id="run-" + task, commit=commit,
            start_ns=start, end_ns=start + 190 * SECOND, windows=windows,
            workload_sha256=WORKLOAD, source_sha256=source, loaded_sha256=source,
            gpu_uuid=site.device, raw_sha256={p.name: sha(p) for p in folder.glob("*.json")},
        ))
    verdict = judge.evaluate(*(proof / (name + ".json") for name in ("plan", *judge.ROLES)))
    save(proof / "verdict.json", verdict)
    return tasks, verdict


class FrozenEvidenceTests(unittest.TestCase):
    def test_frozen_a0_manifest_verify(self):
        self.assertEqual(verify(PACKAGE), sha(PACKAGE / "harness/judge.sha256"))

    def test_pid_namespace_host_process_verification(self):
        root = Path(self.enterContext(TemporaryDirectory(dir=TESTS)))
        site = Site(root, "GPU-isolated", "F1", "UBF1")
        context(root, site.first)
        shutil.copyfile(judge.__file__, root / "judge.py")
        (root / "bin").mkdir()
        (root / "bin/run.py").write_text("args = ['--unshare-pid']")
        key = "c100001r1"
        proof = root / ("proof-" + key)
        tasks, local = judge_trial(site, key, site.first, "b" * 64, "c" * 64, isolated=True)
        self.assertEqual(local["reasons"], ["ValueError: reused pid"])
        with patch.object(pid_namespace.sys, "platform", "linux"):
            self.assertTrue(pid_namespace.isolated(root))
            pid_namespace.require_current(root, site.first)
        # Extraction is already complete. Pin only its placeholder, keeping judge.py frozen.
        extractor = root / "extract.py"
        extractor.touch()
        with patch.object(verifier, "EXTRACT_SHA256", sha(extractor)):
            self.assertEqual(pid_namespace.project(root, proof, tasks, 2), 0)
        checked = audit.replay(root, key)
        self.assertEqual(checked["status"], "PASS")
        self.assertEqual([checked["runs"][r]["pid"] for r in judge.ROLES], [3000, 3001, 3002])
        self.assertEqual(load(proof / "sandbox/verdict.json"), local)
        control = root / (tasks[1] + ".control")
        control.write_bytes(control.read_bytes().replace(b'"pid": 3001', b'"pid": 3000'))
        with self.assertRaisesRegex(verifier._Invalid, "^process_reuse$"):
            pid_namespace.bindings(root, tasks)
        with self.assertRaisesRegex(ValueError, "host process evidence"):
            audit.replay(root, key)


class CouncilTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=TESTS)))
        self.site = Site(self.root / "sites/one", "GPU-one", "F1", "UBF1")
        self.site.root.mkdir(parents=True)
        shutil.copyfile(judge.__file__, self.site.root / "judge.py")
        self.observe("F1")
        source = self.root / "vllm" / FILE
        source.parent.mkdir(parents=True)
        source.write_text("def score():\n    return 0\n")
        self.index = {FILE: sha(source)}
        self.now, self.trial_seconds = 0, 20
        self.measured = set()
        self.orders = {}
        self.enterContext(redirect_stdout(StringIO()))
        for module in (council, recall):
            baseline = dict(status="READY", tps=96)
            self.enterContext(patch.object(module, "inspect_baseline", return_value=baseline))
        for module in (council, learning):
            self.enterContext(patch.object(module, "catalog", return_value=self.index))
        self.enterContext(patch.object(council, "record_run_snapshot", return_value=None))
        self.enterContext(patch.object(council, "recover", return_value=None))
        self.enterContext(patch.object(council, "prebuild", self.prebuild))
        self.calls = self.enterContext(patch.object(council, "complete", side_effect=self.reply))
        self.trials = self.enterContext(patch.object(council, "run_one", side_effect=self.trial))

    def observe(self, name):
        self.site.observation = name
        folder = self.site.root / name
        folder.mkdir()
        save(folder / "profile.json", dict(kernels=[], pct={}))
        save(folder / "observation.json", dict(
            baseline="UB" + name, profile_sha256=sha(folder / "profile.json"),
            inputs={"judge.py": sha(self.site.root / "judge.py")},
        ))
        return context(self.site.root, "UB" + name) / "run-context.json"

    def reply(self, config, prompt, out):
        save(out / "request.json", dict(model="offline", prompt_sha256=sha256(prompt.encode()).hexdigest()))
        if out.name.startswith("director"):
            snap = load(out / "snapshot.json")
            order = self.orders.get(out.name)
            if isinstance(order, Exception):
                raise order
            reply = order or dict(action="brainstorm", count=snap["slots"], parents=["root"],
                                  reason="fixture", instructions="group " + out.name)
        elif out.name == "round1-call1":
            reply = dict(action="read", files=[FILE], diagnosis="inspect", rationale="read source")
        else:
            reply = dict(action="edit", file=FILE, edits=[dict(old="return 0", new="return 1")],
                         diagnosis="slow", rationale="change constant")
        text = json.dumps(reply)
        save(out / "proposal.json", dict(text=text))
        return text

    def prebuild(self, job, *_):
        key, work, _ = job
        checkout, build = work / ("checkout-" + key), work / ("build-" + key)
        checkout.mkdir()
        build.mkdir()
        shutil.copyfile(work / "round1-call2/proposal.json", work / (key + ".json"))
        (build / "edited.py").write_text("def score():\n    return 1\n")
        (build / "candidate.patch").write_text("-    return 0\n+    return 1\n")
        meta = dict(file=FILE, base="base", commit="candidate", base_sha256=self.index[FILE],
                    source_sha256=sha(build / "edited.py"), patch_sha256=sha(build / "candidate.patch"),
                    response_sha256=sha(work / (key + ".json")))
        save(build / "build.json", meta)
        return *job, (key, checkout, meta)

    def trial(self, root, work, turn, first, prepared, device, **options):
        key, _, meta = prepared
        self.now += self.trial_seconds
        row = dict(label=key, turn=turn, launched=True, source_sha256=meta["source_sha256"])
        if key not in self.measured:
            return dict(row, status="REJECT", fast_rejected=True, speedup=0.98,
                        reasons=["fast_reject_insufficient_speedup"]), first
        tasks, verdict = judge_trial(self.site, key, first, self.index[FILE], meta["source_sha256"])
        self.assertEqual(verdict["status"], "PASS", verdict["reasons"])
        row.update({k: verdict[k] for k in ("status", "reasons", "baseline_tps", "candidate_tps",
                                            "speedup", "threshold")})
        return row, tasks[-1]

    def exercise(self, name="C1", *, budget=10, width=1, **options):
        self.path = self.root / name
        return council.run(self.path, [self.site], self.root / "cfg", [], width, budget,
                           _clock=lambda: self.now, fast_reject_margin=0.005, **options)

    def replay(self):
        return recall.read_council(self.path, [self.site], self.index)

    def events(self):
        return [json.loads(line) for line in (self.path / "journal.jsonl").read_text().splitlines()]

    def test_time_budget_deadline_and_drain(self):
        for value, seconds in (("1h2m3s", 3723), ("1.5h", 5400), ("30m", 1800), ("45", 45)):
            self.assertEqual(parse_duration_s(value), seconds)
        for bad in ("1m1h", "3ms", 0, True, float("nan")):
            with self.assertRaises(ValueError):
                parse_duration_s(bad)
        timer = TimeBudgetController(1000, devices=2, clock=lambda: self.now)
        timer.record_trial(40)
        timer.record_trial(60)
        self.assertEqual(timer.estimated_remaining_trials(), 40)
        for elapsed, phase in ((649, "explore"), (650, "exploit"), (899, "exploit"), (900, "wrap_up")):
            self.now = elapsed
            self.assertEqual(timer.phase(), phase)
        self.now = 975
        self.assertTrue(timer.should_stop_refill())
        self.assertFalse(timer.should_stop_before_epoch())
        self.now = 1000
        self.assertTrue(timer.should_stop_before_epoch())
        self.assertEqual(timer.recommended_wave_slots(8, 10), 0)

        # The second trial starts with 10s left. Its rollback must still be judged.
        self.measured.add("c100002r1")
        self.assertEqual(self.exercise(duration_s=30, grace_s=3), "time_budget")
        self.assertEqual(self.trials.call_count, 2)
        self.assertFalse((self.path / "director3").exists())
        state, patches = self.replay()
        self.assertEqual((state["state"], state["termination"], state["used"]), ("stopped", "time_budget", 2))
        self.assertEqual(set(patches), self.measured)
        self.assertEqual(load_checkpoint(self.path)["termination"], "time_budget")
        stop, end = self.events()[-2:]
        self.assertEqual((stop["event"], stop["target_s"], stop["elapsed_s"]),
                         ("director.time_budget", 30, 40))
        self.assertEqual(end["event"], "director.finished")
        with self.assertRaisesRegex(ValueError, "already completed"):
            resume_plan(self.path)

    def test_late_supplement_deferral_and_replay(self):
        self.trial_seconds = 200

        def delayed_reply(config, prompt, out):
            if out.name == "director1-extra":
                self.assertEqual(self.now, 200)
                self.now = 610
            return self.reply(config, prompt, out)

        self.calls.side_effect = delayed_reply

        def dispatch(jobs, sites, width, plan, evaluate, receive, queued, *, refill, **options):
            # Finish one trial, then deliver a paid refill after its admission deadline.
            pending = [plan(job) for job in [*jobs, *refill(1)]]
            self.assertEqual(len(pending), 3)
            for item in pending:
                queued(item)
            receive(evaluate(sites[0], pending.pop(0)))
            extra = refill(1)
            self.assertIsInstance(extra, BackgroundRefill)
            self.assertEqual(extra.admit(extra.ask()), [])
            for item in pending:
                receive(evaluate(sites[0], item))
            self.assertEqual(refill(1), [])

        with patch.object(council, "dispatch", dispatch):
            self.assertEqual(self.exercise(duration_s=600, width=2, reserve=1), "time_budget")
        self.assertEqual(self.trials.call_count, 1)
        rows = self.events()
        (late,) = [r for r in rows if r["event"] == "director.unassigned"]
        self.assertEqual((late["epoch"], late["consultation"], late["reason"], late["elapsed_s"]),
                         (1, 1, "time_budget", 610))
        self.assertEqual(late["proposal_sha256"], sha(self.path / "director1-extra/proposal.json"))
        state, _ = self.replay()
        self.assertEqual(state["used"], 3)
        self.assertEqual([n["reasons"] for n in state["nodes"][1:]], [["time_budget"]] * 2)
        late["elapsed_s"] = 400
        (self.path / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(ValueError):
            self.replay()

    def test_resume_workload_guard_and_retest_sealed(self):
        parent = "c100001r1"
        self.measured.add(parent)
        self.orders["director2"] = council.TransportError("offline")
        self.assertEqual(self.exercise(budget=4, duration_s=90, start_layer="hardware", memory=False),
                         "director_failed")
        original = self.path
        plan = resume_plan(original)
        self.assertEqual((plan["remaining_budget"], plan["stage"], plan["parent_ids"]),
                         (3, "hardware", [parent]))
        live = self.observe("F2")
        raw = self.site.root / "scratch/UCC100001R1/run-context.json"
        self.now += 1200  # Downtime must not consume the remaining 70 seconds.
        self.calls.reset_mock()
        for run, path in (("C2", live), ("C3", raw)):
            before = path.read_bytes()
            if path == live:
                path.write_text(json.dumps(dict(load(path), workload_sha256="e" * 64)))
            else:
                path.unlink()
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "checkpoint parent evidence"):
                self.exercise(run, resume_from=original, memory=False)
            path.write_bytes(before)
        self.calls.assert_not_called()

        self.orders["director3"] = dict(action="continue", parents=[parent], count=1,
                                        reason="improve", instructions="extend patch")
        self.assertEqual(self.exercise("C4", resume_from=original, memory=False, max_stagnant_epochs=1),
                         "stagnation")
        resumed = self.path
        opening = load(resumed / "director3/snapshot.json")
        self.assertEqual((opening["remaining"], opening["stage"]["key"]), (3, "hardware"))
        self.assertEqual((opening["time_budget"]["remaining_s"], opening["time_budget"]["avg_trial_s"]),
                         (70, 20))
        digest = sha(self.site.root / f"build-{parent}/candidate.patch")
        self.assertEqual(opening["resume_parents"], {parent: digest})
        self.assertEqual(load(resumed / "C400001/lineage.json")["inputs"], [digest])
        self.assertEqual(self.replay()[0]["nodes"][0]["parents"], [parent])

        self.orders.clear()
        self.assertEqual(self.exercise("C5", duration_s=10, memory=False), "time_budget")
        sites = {self.site.root: self.site.observation}
        runs = [resumed, self.path]
        retest.backfill(runs, sites, self.root / "reports")
        self.assertTrue((self.root / "reports/planned.json").is_file())
        checkpoint = self.path / "checkpoint.json"
        checkpoint.write_text(json.dumps(dict(load_checkpoint(self.path), used=0)))
        output = self.root / "invalid"
        with self.assertRaises(ValueError):
            retest.backfill(runs, sites, output)
        self.assertFalse(output.exists())

    def test_fast_reject_kpi_and_memory_time_basis(self):
        self.measured.add("c100002r1")
        self.assertEqual(self.exercise(budget=2, duration_s=90), "budget")
        state, patches = self.replay()
        fast = state["nodes"][0]
        self.assertTrue(fast["review"]["fast_rejected"])
        self.assertEqual(set(patches), self.measured)
        self.assertEqual(load_checkpoint(self.path)["parent_ids"], sorted(self.measured))
        kpi = round_report.report(self.path, [self.site])["kpi"]
        self.assertEqual((kpi["jobs"], kpi["fast_rejected"], kpi["valid"], kpi["valid_pct"]),
                         (2, 1, 1, 50))
        snapshot = load(self.path / "director2/snapshot.json")
        bad = dict(action="continue", parents=[fast["node_id"]], count=1,
                   reason="reuse", instructions="extend patch")
        with self.assertRaisesRegex(ValueError, "ineligible parent"):
            roles.validate_directive(bad, snapshot)

        # Recall an explicit time-based stop into the next director's actual prompt evidence.
        self.orders["director1"] = dict(action="stop", evidence=["time_budget"], parents=[],
                                        count=0, instructions="", reason="no time left")
        self.assertEqual(self.exercise("C2", duration_s=30), "director")
        self.assertEqual(self.exercise("C3", duration_s=30, recall=["C2"]), "director")
        transitions = load(self.path / "director1/memory.json")["transitions"]
        self.assertEqual([t["basis"] for t in transitions if t["run"] == "C2"], ["time_budget"])
        report = learning.report(self.root, [self.site])
        self.assertEqual(report["excluded"], {})
        totals = report["strata"][0]["groups"]["enabled"]
        self.assertEqual((totals["assigned"], totals["valid"], totals["distinct_verdicts"]), (2, 1, 1))
        self.assertEqual(report["waves"][-1]["api"]["director_history_calls"], 1)
