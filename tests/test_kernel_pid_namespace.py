"""Cross-sandbox checks with a synthetic process tree and the real pinned judge."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_kernel_dimension_binding as fixture
from test_kernel_loop_verifier import put
from test_qwen3_loop import record

from agent_framework.pilots.kernel_loop import audit, pid_namespace as ns, verifier as v
from agent_framework.pilots.qwen3_loop import judge


def simulate_site(case, *, local=34):
    for i, (role, task) in enumerate(zip(v.ROLES, fixture.TASKS, strict=True)):
        folder = case.trial(i, role, task, pid=local)
        summary = v._load(folder / "summary.json")
        for phase in ("begin", "end"):
            path = folder / f"process-{phase}.json"
            snapshot = dict(v._load(path), attempt_id=task)
            put(path, snapshot)
            summary[f"{phase}_sha256"] = v._digest(snapshot)
        put(folder / "summary.json", summary)
        t = v._load(folder / "process-begin.json")["after_ns"]
        stamp = dict(pid=3000 + i, local_pid=local, observed_ns=t + 1,
                     instance=f"engine-{i}", boot_sha256="a" * 64)
        with (case.root / (task + ".control")).open("ab") as control:
            control.write(ns._MARKER + json.dumps(dict(task=task, engine=stamp)).encode() + b"\n")


class HostPID(unittest.TestCase):
    def test_proc_sample_binds_parent_namespace_and_start_tick(self):
        proc = Path(self.enterContext(tempfile.TemporaryDirectory()))
        boot = proc / "sys/kernel/random/boot_id"
        boot.parent.mkdir(parents=True)
        boot.write_text("boot-A\n")
        for pid, ppid, comm in ((10, 1, "python"), (21, 10, "VLLM::EngineCor")):
            root = proc / str(pid)
            children = root / f"task/{pid}/children"
            children.parent.mkdir(parents=True)
            children.write_text("21" if pid == 10 else "")
            (root / "status").write_text(f"PPid: {ppid}\nNSpid: {pid} 34\n")
            (root / "comm").write_text(comm)
            (root / "stat").write_text(f"{pid} (name) S " + "0 " * 18 + "2300 0")
        stamp = ns._sample(10, proc)
        self.assertEqual((stamp["pid"], stamp["local_pid"]), (21, 34))
        self.assertEqual(stamp["instance"], v._digest(dict(pid=34, boot="boot-A", start_ticks="2300")))
        for fault in ("PPid: 99\nNSpid: 21 34", "PPid: 10\nNSpid: 21"):
            (proc / "21/status").write_text(fault)
            with self.assertRaises(ValueError):
                ns._sample(10, proc)


class Evidence(unittest.TestCase):
    def setUp(self):
        case = self.case = fixture.DimensionBinding()
        self.addCleanup(case.doCleanups)
        case.setUp()
        simulate_site(case)
        self.root = case.root

    def test_dimensions_validate_process_boundary_across_equal_local_pids(self):
        self.assertEqual(self.case.assess()["dimensions"]["throughput"]["status"], "PASS")
        control = self.root / (fixture.TASKS[1] + ".control")
        original = control.read_bytes()
        for before, after in (
            (b'3001', b'3000'), (b'engine-1', b'engine-0'), (b'34', b'77'),
            (b'"a' + b'a' * 63, b'"b' + b'b' * 63), (ns._MARKER, b""),
        ):
            with self.subTest(field=before):
                control.write_bytes(original.replace(before, after))
                self.case.unbound()
        control.write_bytes(original + original.splitlines(keepends=True)[-1])
        self.case.unbound()

    def test_live_baseline_requires_host_evidence_before_new_api_work(self):
        (self.root / "bin/run.py").write_text("args = ['--unshare-pid']")
        with patch.object(ns.sys, "platform", "linux"):
            ns.require_current(self.root, fixture.TASKS[0])
            control = self.root / (fixture.TASKS[0] + ".control")
            control.write_bytes(control.read_bytes().split(ns._MARKER)[0])
            with self.assertRaisesRegex(ValueError, "fresh site observation"):
                ns.require_current(self.root, fixture.TASKS[0])

    def test_legacy_records_do_not_gain_pid_exception(self):
        for task in fixture.TASKS:
            path = self.root / (task + ".control")
            path.write_bytes(path.read_bytes().split(ns._MARKER)[0])
        self.case.unbound()

    def project(self, tamper=False):
        path = self.root / "judge.py"
        shutil.copyfile(judge.__file__, path)
        self.enterContext(patch.object(v, "JUDGE_SHA256", v._sha(path)))
        proof = self.root / ("proof-" + fixture.LABEL)
        proof.mkdir()
        plan = dict(gpu_uuid="GPU-isolated", workload_sha256="a" * 64, base_sha256="b" * 64,
                    candidate_sha256="c" * 64, judge_sha256=v.JUDGE_SHA256, **judge.POLICY)
        put(proof / "plan.json", plan)
        for i, (role, task) in enumerate(zip(v.ROLES, fixture.TASKS, strict=True)):
            directory = self.root / "scratch" / task
            t = v._load(directory / "process-begin.json")["after_ns"]
            row = record(role, 34, t, (12 if role == "c" else 16) * 10**9)
            if tamper and role == "c":
                row["holdout_ids"][0][0] += 1
            row.update(instance=f"engine-{i}", run_id="run-" + task,
                       raw_sha256={p.name: v._sha(p) for p in directory.glob("*.json")})
            put(proof / (role + ".json"), row)
        verdict = judge.evaluate(*(proof / (k + ".json") for k in ("plan", *v.ROLES)))
        self.assertEqual(verdict["reasons"], ["ValueError: reused pid"])
        put(proof / "verdict.json", verdict)
        ns.project(self.root, proof, fixture.TASKS, 2)
        self.assertEqual(v._load(proof / "sandbox/verdict.json"), verdict)
        checked = audit.replay(self.root, fixture.LABEL)
        self.assertEqual([checked["runs"][r]["pid"] for r in v.ROLES], [3000, 3001, 3002])
        return checked

    def test_projection_replays_and_rechecks_control(self):
        self.assertEqual(self.project()["status"], "PASS")
        path = self.root / (fixture.TASKS[1] + ".control")
        path.write_bytes(path.read_bytes().replace(b"3001", b"4000"))
        with self.assertRaises(ValueError):
            audit.replay(self.root, fixture.LABEL)

    def test_rejudging_still_rejects_different_holdouts(self):
        self.assertEqual(self.project(tamper=True)["status"], "REJECT")
