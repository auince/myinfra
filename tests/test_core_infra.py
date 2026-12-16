"""Offline checks of host evidence, launch contracts and distributed diagnostics."""

import json
import os
import shlex
import stat
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from agent_framework import env_snapshot
from agent_framework.pilots.grpo_loop import evaluator
from agent_framework.pilots.kernel_loop import council
from agent_framework.pilots.kernel_loop.dispatch import Site

TESTS = Path(__file__).resolve().parent


class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(dir=TESTS)))

    def test_env_snapshot_atomic_permissions_and_scrub(self):
        path = self.root / "env_snapshot.json"
        path.write_text("previous")
        path.chmod(0o644)
        (self.root / ".git").mkdir()

        def probe(tool, *args):
            if tool == "git":
                return "# branch.oid " + "a" * 40 + "\n# branch.head main\n? canary"

        workload = dict(mode="trainer", nested={"access_token": "canary"},
                        url="https://user:canary@example.org", env={"key": "canary"})
        with patch.dict(os.environ, OPENAI_API_KEY="canary"), patch.object(env_snapshot, "_probe", probe):
            snapshot = env_snapshot.collect_env_snapshot(
                track="grpo", run_id="trial", workload=workload, repo_dirs={"trl": self.root},
                sandbox={"config": {"secret": "canary"}},
            )
        self.assertEqual(snapshot["git"]["myinfra"]["path"], str(TESTS.parent))
        self.assertEqual(snapshot["git"]["trl"], dict(path=str(self.root), commit="a" * 40,
                                                     branch="main", dirty=True))
        self.assertEqual(snapshot["runtime"]["controller_python"]["executable"], sys.executable)
        self.assertEqual(snapshot["workload"]["mode"], "trainer")
        self.assertNotRegex(json.dumps(snapshot), "canary|OPENAI_API_KEY|access_token")
        replace = os.replace

        def publish(src, dst):
            self.assertEqual((Path(src).parent, Path(dst)), (self.root, path))
            self.assertEqual(stat.S_IMODE(Path(src).stat().st_mode), 0o600)
            self.assertEqual(json.loads(Path(src).read_text()), snapshot)
            self.assertEqual(path.read_text(), "previous")
            replace(src, dst)

        with patch.object(os, "replace", side_effect=publish) as rename:
            env_snapshot.write_env_snapshot(path, snapshot)
        rename.assert_called_once()
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(json.loads(path.read_text()), snapshot)
        with patch.object(os, "replace", side_effect=OSError), self.assertRaises(OSError):
            env_snapshot.write_env_snapshot(path, {})
        self.assertEqual(json.loads(path.read_text()), snapshot)
        self.assertEqual(set(self.root.iterdir()), {self.root / ".git", path})

    def test_launcher_config_and_site_slot_guard(self):
        def launch(name, *args, **settings):
            return subprocess.run(
                [TESTS.parent / f"scripts/run_{name}_l40.sh", *args], cwd=self.root,
                env=dict(PATH=os.defpath, MYINFRA_SPRINT_DIR=str(self.root), **settings),
                capture_output=True, text=True, timeout=2,
            )

        config = self.root / "private config"
        config.write_text("canary")
        env = dict(MYINFRA_CONFIG=str(config))
        invalid = launch("continuous", **env)
        self.assertEqual((invalid.returncode, invalid.stdout), (2, ""))
        self.assertIn("MYINFRA_CONFIG", invalid.stderr)
        self.assertIn("directory", invalid.stderr)
        self.assertNotIn("canary", invalid.stderr)
        config.unlink()
        config.mkdir()
        self.assertIn("No sites", launch("continuous", **env).stderr)
        device = "GPU-00000000-0000-0000-0000-000000000001"
        site = Site(self.root / "sites/one", device, "F1", "UBF1")
        site.root.mkdir(parents=True)
        (site.root / "UNSYSF1.control").write_text(f"device={device}\n")
        # Each leftover alone would collide with one of council.evaluate's moves.
        for number, pattern in enumerate(("build-{}", "checkout-{}", "{}.json"), 1):
            key = f"c{number}00001r1"
            (site.root / pattern.format(key)).touch()
            work = self.root / "work"
            job = (key, work, {}, (key, work / f"checkout-{key}", {}))
            with self.assertRaisesRegex(ValueError, "occupied site slot"):
                council.evaluate(site, job)
        (site.root / "UBD4.control").touch()
        (site.root / "scratch/UNSYSN40005").mkdir(parents=True)
        dry = launch("continuous", "--dry-run", MYINFRA_NSYS_ID="N4", **env)
        dry.check_returncode()
        args = shlex.split(dry.stdout)
        self.assertEqual(args[args.index("--config") + 1], str(config))
        self.assertIn(str(self.root / "C6"), args)
        self.assertEqual(args[args.index("--nsys") + 1], "N40006")
        i = args.index("--site")
        self.assertEqual(args[i + 1:i + 4], [str(site.root), device, "D6"])

        for mode, batch in (("kernel-bench", "2"), ("grpo-trainer", "4")):
            dry = launch("grpo", "--dry-run", "--mode", mode, MYINFRA_GRPO_DEVICES="1")
            dry.check_returncode()
            args = shlex.split(dry.stdout)
            for flag, value in (("--devices", "1"), ("--mode", mode), ("--batch-size", batch),
                                ("--num-generations", "4")):
                self.assertEqual(args[args.index(flag) + 1], value)

    def test_grpo_rank_error_reporting(self):
        spec = evaluator.GrpoWorkloadSpec("model", "train", str(self.root), sys.executable,
                                          devices=("0", "1", "2", "3"), mode="grpo-trainer")

        def worker(command, *, env, stdout, **kwargs):
            rank = int(env["RANK"])
            stdout.write(f"RuntimeError: worker {rank} failed\n")
            return Mock(**{"poll.return_value": 7 if rank == 3 else 0})

        with patch.object(evaluator.socket, "socket") as sock, patch.object(subprocess, "Popen", worker):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 48123)
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                evaluator.run_trl_subprocess(spec, self.root)
        error = failure.exception
        self.assertEqual((error.rank, error.returncode), (3, 7))
        self.assertTrue(error.output.startswith("[driver_rank3.log]"))
        for rank in range(4):
            self.assertIn(f"[driver_rank{rank}.log]\nRuntimeError: worker {rank} failed", error.output)
