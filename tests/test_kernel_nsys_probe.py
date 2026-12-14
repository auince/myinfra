"""Exercise the Nsight adapter with a pinned synthetic site and a real local SQLite file."""

import json
import runpy
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import (
    build_window,
    fastsite,
    nsys_probe,
    observe,
)

HOST = """def prepare(task, overlays, ve):
    args=['sandbox']
    args+=['--chdir','/tmp','--',ve+'/bin/python','-Bu','/job/bin/'+('tracing.py' if task.startswith('UPROF') else 'trial.py')]
    return args
"""
DRIVER = """def trace(args, post):
    args+=['--profiler-config',json.dumps({'profiler':'torch'})]
    post('warmup')
    post('start_profile')
    post('workload')
    post('stop_profile')
"""
TASK = "UNSYSP1"
DEVICE = "GPU-" + "a" * 8 + "-0000-1111-2222-333333333333"


class NsightProbe(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        base = Path(tmp).resolve()
        self.binary = base / "nsight" / "target-linux-x64" / "nsys"
        self.binary.parent.mkdir(parents=True)
        self.binary.write_bytes(b"fixture")
        self.site = base / "site"
        self.folder = self.site / "nsys-P1"
        self.probe = self.folder / "probe.py"
        self.artifacts = self.site / "scratch" / TASK
        self.receipt = self.folder / "receipt.json"
        self.control = self.site / (TASK + ".control")
        for sub in ("bin", "F1", "scratch"):
            (self.site / sub).mkdir(parents=True)
        for name in fastsite._CONTROLS:
            (self.site / "bin" / name).write_bytes(b"fixture")
        (self.site / "bin/run.py").write_text(HOST)
        (self.site / "bin/tracing.py").write_text(DRIVER)
        for name in ("judge.py", "extract.py"):
            file = self.site / name
            file.write_text(name)
            self.enterContext(
                patch.object(fastsite, name[:-3].upper() + "_SHA256", observe.sha(file))
            )
        self.pins = {
            str(p.relative_to(self.site)): observe.sha(p)
            for p in self.site.rglob("*")
            if p.is_file()
        }
        for name in ("checked.json", "bin/build.json"):
            (self.site / name).write_text("{}")
        observe.save(
            self.site / "F1/observation.json", {"baseline": "UBF1", "inputs": self.pins}
        )
        self.which = self.enterContext(
            patch.object(nsys_probe.shutil, "which", return_value=str(self.binary))
        )
        self.run = self.enterContext(
            patch.object(observe.subprocess, "run", side_effect=self.simulated_site)
        )
        self.enterContext(redirect_stdout(StringIO()))

    def simulated_site(self, cmd, *, cwd, stdout, stderr, timeout, env):
        self.assertEqual(cwd, self.site)
        self.assertEqual(
            cmd, [sys.executable, "-B", "-u", str(self.probe), TASK, "local"]
        )
        self.assertEqual(set(env), {"HOME", "PATH"})
        self.assertEqual(Path(stdout.name), self.control)
        self.assertEqual(stderr, subprocess.STDOUT)
        self.assertGreater(timeout, 0)
        with (
            self.assertRaises(RuntimeError),
            build_window.launching(self.site, "UOTHER"),
        ):
            self.fail("concurrent site use")
        stdout.write(
            f"{DEVICE[:12]} acquired MiB 14\n{DEVICE[:12]} released\n".encode()
        )
        folder = self.artifacts
        folder.mkdir()
        (folder / "lease").write_text("10")
        (folder / "window.nsys-rep").write_bytes(b"fixture")
        observe.save(folder / "command.json", {"argv": ["fixture"]})
        observe.save(folder / "run-context.json", {"attempt_id": TASK, "run_id": "one"})
        observe.save(
            folder / "clean", {"start": 14, "post": 14, "code": 0, "time_ns": 20}
        )
        with closing(sqlite3.connect(folder / "window.sqlite")) as db:
            db.executescript("""
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start, end, deviceId, name);
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1000,5000,0,'example');
            """)
        return subprocess.CompletedProcess(cmd, 0)

    def capture(self):
        return nsys_probe.capture(self.site, "P1", "F1")

    def read(self):
        return nsys_probe.read(self.site, "P1", "F1", DEVICE)

    def test_render_profile_only_for_stock_and_preserve_range(self):
        code, driver = nsys_probe.render(HOST, DRIVER, self.binary)
        args, posts = [], []
        self.folder.mkdir()
        path = self.folder / "driver.py"
        path.write_text(driver)
        namespace = runpy.run_path(str(path), init_globals={"json": json})
        namespace["trace"](args, posts.append)
        self.assertEqual(posts, ["warmup", "start_profile", "workload", "stop_profile"])
        self.assertEqual(
            json.loads(args[1]), {"profiler": "cuda", "ignore_frontend": True}
        )

        process = SimpleNamespace(argv=[str(self.probe), TASK, "local"])
        self.probe.write_text(code)
        host = runpy.run_path(
            str(self.probe), init_globals={"Path": Path, "sys": process}
        )
        prepare = host["prepare"]
        command = prepare(TASK, [], "/env")
        self.assertIn("--ro-bind", command)
        self.assertIn(str(self.folder / "driver.py"), command)
        self.assertEqual(
            command[command.index("--") + 1 :][:2], [str(self.binary), "profile"]
        )
        self.assertIn("--trace=cuda,nvtx", command)
        self.assertIn("--capture-range=cudaProfilerApi", command)
        self.assertIn("--capture-range-end=stop", command)
        self.assertIn("--cuda-graph-trace=node", command)
        self.assertIn("--export=sqlite", command)
        self.assertEqual(
            command[-3:], ["/env/bin/python", "-Bu", "/job/bin/tracing.py"]
        )
        with self.assertRaises(ValueError):
            prepare(TASK, ["candidate"], "/env")
        with self.assertRaises(ValueError):
            prepare("UPROFF1", [], "/env")
        process.argv.append("checkout")
        with self.assertRaises(ValueError):
            prepare(TASK, [], "/env")

    def test_render_rejects_unknown_site_or_tool(self):
        for host, driver, binary in (
            (HOST + HOST, DRIVER, self.binary),
            (HOST.replace("trial.py", "other.py"), DRIVER, self.binary),
            (HOST, DRIVER + DRIVER, self.binary),
            (HOST, DRIVER.replace("'torch'", "'custom'"), self.binary),
            (HOST, DRIVER.replace("stop_profile", "other"), self.binary),
            (HOST, DRIVER, "target-linux-x64/nsys"),
            (HOST, DRIVER, "/usr/bin/nsys"),
            (HOST, DRIVER, self.binary.with_name("other")),
        ):
            with self.subTest(binary=binary), self.assertRaises(ValueError):
                nsys_probe.render(host, driver, binary)

    def test_capture_replays_raw_timeline_and_does_not_replace_site(self):
        receipt = self.capture()
        self.assertEqual(receipt["summary"], self.read())
        self.assertEqual(receipt["summary"]["num_kernels"], 1)
        self.assertEqual(receipt["summary"]["gpu_busy_us"], 4)
        self.assertEqual(receipt["task"], TASK)
        self.assertEqual(receipt["profiler"], observe.sha(self.binary))
        self.assertEqual(receipt["inputs"], self.pins)
        self.assertEqual({k: observe.sha(self.site / k) for k in self.pins}, self.pins)
        events = list(
            map(json.loads, (self.folder / "journal.jsonl").read_text().splitlines())
        )
        self.assertEqual([e["event"] for e in events], ["nsys.start", "nsys.done"])
        self.assertEqual(events[-1]["receipt"], observe.sha(self.receipt))
        self.assertNotIn(str(self.site), json.dumps(self.read()))
        with self.assertRaises(FileExistsError):
            self.capture()
        self.run.assert_called_once()

    def test_preflight_requires_named_observation_and_profiler(self):
        for name in ("P", "../P1", "P123456789", "p1"):
            with self.assertRaises(ValueError):
                nsys_probe.capture(self.site, name, "F1")
            with self.assertRaises(ValueError):
                nsys_probe.read(self.site, name, "F1", DEVICE)
        self.which.return_value = None
        with self.assertRaises(RuntimeError):
            self.capture()
        (self.site / "bin/requests.json").write_text("changed")
        with self.assertRaises(ValueError):
            self.capture()
        self.assertFalse(self.folder.exists())
        self.run.assert_not_called()

    def test_launcher_rechecked_after_source_validation(self):
        def switch(name):
            (self.site / "bin/run.py").write_text(HOST + "# drift")
            return str(self.binary)

        self.which.side_effect = switch
        with self.assertRaises(ValueError):
            self.capture()
        self.run.assert_not_called()

    def test_device_and_observation_must_match(self):
        self.capture()
        with self.assertRaises(ValueError):
            nsys_probe.read(self.site, "P1", "F1", "GPU-" + "b" * 8)
        with self.assertRaises(ValueError):
            nsys_probe.read(self.site, "P1", "F2", DEVICE)
        (self.site / "bin/trial.py").write_text("changed")
        with self.assertRaises(ValueError):
            self.read()

    def test_every_capture_input_bound_and_no_linked_artifacts(self):
        receipt = self.capture()
        keys = [self.probe, self.folder / "driver.py", self.control]
        keys.extend(
            self.artifacts / name
            for name in (
                "window.nsys-rep",
                "window.sqlite",
                "command.json",
                "run-context.json",
                "lease",
                "clean",
            )
        )
        for file in keys:
            with self.subTest(file=file.name):
                self.assertEqual(
                    receipt["files"][str(file.relative_to(self.site))],
                    observe.sha(file),
                )
                old = file.read_bytes()
                file.write_bytes(old + b" ")
                with self.assertRaises((ValueError, observe.SiteUnsafe)):
                    self.read()
                file.write_bytes(old)
        original = self.artifacts / "window.nsys-rep"
        moved = original.rename(self.site / "moved")
        original.symlink_to(moved)
        with self.assertRaises(ValueError):
            self.read()

    def rehash(self, receipt):
        # A coherent digest chain must not replace an independent identity check.
        receipt["files"] = {k: observe.sha(self.site / k) for k in receipt["files"]}
        self.receipt.write_text(json.dumps(receipt))
        log = self.folder / "journal.jsonl"
        start, done = map(json.loads, log.read_text().splitlines())
        done["receipt"] = observe.sha(self.receipt)
        log.write_text(json.dumps(start) + "\n" + json.dumps(done) + "\n")

    def test_rehashed_wrong_lease_order_identity_or_launcher(self):
        receipt = self.capture()
        acquire, release = self.control.read_text().splitlines()
        for path, bad in (
            (self.artifacts / "lease", "0"),
            (self.artifacts / "lease", "20"),
            (self.artifacts / "run-context.json", '{"attempt_id":"UNSYSP2"}'),
            (self.control, acquire),
            (self.control, release),
            (self.control, release + "\n" + acquire),
            (self.control, acquire + "\n" + release + "\n" + release),
            (self.probe, "pass"),
            (self.folder / "driver.py", "pass"),
        ):
            with self.subTest(path=path.name, bad=bad):
                old = path.read_bytes()
                path.write_text(bad)
                self.rehash(receipt)
                with self.assertRaises(ValueError):
                    self.read()
                path.write_bytes(old)
        self.rehash(receipt)
        self.assertEqual(self.read(), receipt["summary"])

    def test_original_tool_and_sealed_journal_required(self):
        self.capture()
        log = self.folder / "journal.jsonl"
        start, done = map(json.loads, log.read_text().splitlines())
        for records in (
            [start],
            [done, start],
            [start, {**done, "event": "nsys.start"}],
            [start, {**done, "task": "UNSYSP2"}],
            [start, {**done, "receipt": "0" * 64}],
        ):
            with self.subTest(records=records):
                log.write_text("".join(json.dumps(event) + "\n" for event in records))
                with self.assertRaises(ValueError):
                    self.read()
        log.write_text(json.dumps(start) + "\n" + json.dumps(done) + "\n")
        self.binary.write_text("different profiler")
        with self.assertRaises(ValueError):
            self.read()

    def test_forged_summary_and_rehashed_timeline_rejected(self):
        receipt = self.capture()
        self.rehash({**receipt, "summary": {**receipt["summary"], "num_kernels": 2}})
        with self.assertRaises(ValueError):
            self.read()
        db = self.artifacts / "window.sqlite"
        with closing(sqlite3.connect(db)) as conn:
            conn.executescript("UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET end=7000")
        self.rehash(receipt)
        with self.assertRaises(ValueError):
            self.read()

    def test_probe_requires_designated_regular_launcher_and_no_checkout(self):
        self.folder.mkdir()
        self.probe.write_text("fixture")
        for task, checkout, probe in (
            (TASK, None, None),
            ("UBF1", None, self.probe),
            ("UNSYSP1R1", None, self.probe),
            ("UNSYSP2", None, self.probe),
            (TASK, self.site, self.probe),
            (TASK, None, self.site / "bin/run.py"),
        ):
            with self.subTest(task=task), self.assertRaises(ValueError):
                observe.launch(self.site, task, checkout, probe=probe)
        self.probe.unlink()
        self.probe.symlink_to(self.site / "bin/run.py")
        with self.assertRaises(ValueError):
            observe.launch(self.site, TASK, probe=self.probe)
        self.run.assert_not_called()

    def test_unconfirmed_cleanup_pauses_site_and_never_issues_receipt(self):
        self.run.side_effect = None
        self.run.return_value = subprocess.CompletedProcess([], 0)
        with self.assertRaises(observe.SiteUnsafe):
            self.capture()
        self.assertEqual(
            json.loads((self.site / "PAUSED.json").read_bytes())["task"], TASK
        )
        self.assertFalse(self.receipt.exists())
        with self.assertRaises(observe.SiteUnsafe):
            observe.launch(self.site, "UBF1")
        self.run.assert_called_once()

    def test_timeout_pauses_and_releases_in_process_reservation(self):
        self.run.side_effect = subprocess.TimeoutExpired(["probe"], 420)
        with self.assertRaises(observe.SiteUnsafe):
            self.capture()
        self.assertTrue((self.site / "PAUSED.json").is_file())
        self.assertFalse(self.receipt.exists())
        with build_window.launching(self.site, "UOTHER"):
            pass

    def test_confirmed_failed_probe_stops_with_no_score_or_pause(self):
        self.artifacts.mkdir()
        observe.save(self.artifacts / "clean", {"start": 10, "post": 10, "code": 2})
        self.run.side_effect = None
        self.run.return_value = subprocess.CompletedProcess([], 2)
        with self.assertRaises(observe.TrialFailed):
            self.capture()
        self.assertFalse((self.site / "PAUSED.json").exists())
        self.assertFalse(self.receipt.exists())
