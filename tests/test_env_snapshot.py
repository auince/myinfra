"""Offline environment snapshots and GRPO launcher contracts."""

import json
import os
import shlex
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework import env_snapshot as env
from agent_framework.pilots.grpo_loop import loop
from agent_framework.pilots.kernel_loop import council


class EnvironmentSnapshot(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def test_schema_private_metadata_and_offline_mode(self):
        workload = {"model_dir": Path("模型"), "layers": (1, {"max": float("inf")}),
                    "nested": {"OPENAI_API_KEY": "canary", "access_token": "canary"},
                    "env": {"anything": "canary"}, "url": "https://user:canary@example.org"}
        sandbox = {"sites": [{"device": "2", "config": {"data": "canary"}}]}
        with (
            patch.dict(os.environ, OPENAI_API_KEY="canary", ASTRA_API_KEY="canary"),
            patch.object(subprocess, "run") as run,
        ):
            snapshot = env.collect_env_snapshot(
                track="host", run_id="检查", devices=("2",), python_bin="unused",
                sandbox=sandbox, workload=workload, probe_external=False,
            )
        run.assert_not_called()
        workload["layers"][1]["max"] = 3
        sandbox["sites"].clear()
        self.assertEqual(snapshot["schema"], "myinfra-env-snapshot/v1")
        self.assertEqual((snapshot["track"], snapshot["run_id"]), ("host", "检查"))
        self.assertEqual(datetime.fromisoformat(snapshot["captured_at_utc"]).utcoffset(), timedelta(0))
        self.assertEqual(set(snapshot["host"]), {
            "hostname", "platform", "kernel", "arch", "cpu_count", "cpu_model", "ram_total_mib",
        })
        self.assertEqual(snapshot["gpus"], {"devices": [], "selected_devices": ["2"]})
        self.assertIsNone(snapshot["cuda"]["nvcc_version"])
        self.assertIsNone(snapshot["runtime"]["target_python"])
        self.assertEqual(snapshot["runtime"]["controller_python"]["executable"], sys.executable)
        self.assertEqual(snapshot["git"]["myinfra"]["path"], str(Path(env.__file__).resolve().parents[1]))
        self.assertEqual(snapshot["sandbox"]["sites"], [{"device": "2"}])
        self.assertEqual(snapshot["workload"]["model_dir"], "模型")
        self.assertEqual(snapshot["workload"]["layers"], [1, {"max": None}])
        self.assertNotRegex(json.dumps(snapshot, allow_nan=False), "canary|OPENAI_API_KEY|ASTRA_API_KEY")

    def test_atomic_replace_is_private_even_over_public_file(self):
        path = self.root / "run" / "env_snapshot.json"
        path.parent.mkdir()
        path.write_text("old")
        path.chmod(0o644)
        replace = os.replace

        def publish(src, dst):
            self.assertEqual(Path(src).parent, path.parent)
            self.assertEqual(stat.S_IMODE(Path(src).stat().st_mode), 0o600)
            self.assertEqual(path.read_text(), "old")
            replace(src, dst)

        with patch.object(os, "replace", side_effect=publish) as call:
            self.assertEqual(env.write_env_snapshot(path, {"run_id": "试验"}), path)
        call.assert_called_once()
        self.assertEqual(path.read_text().strip(), '{\n  "run_id": "试验"\n}')
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_failed_write_preserves_previous_snapshot_and_cleans_up(self):
        path = self.root / "nested" / "env_snapshot.json"
        env.write_env_snapshot(path, {"old": True})
        with self.assertRaises(ValueError):
            env.write_env_snapshot(path, {"invalid": float("nan")})
        with patch.object(os, "replace", side_effect=OSError), self.assertRaises(OSError):
            env.write_env_snapshot(path, {})
        self.assertEqual(json.loads(path.read_text()), {"old": True})
        self.assertEqual(list(path.parent.iterdir()), [path])

    def test_missing_tools_and_non_git_directory(self):
        with patch.dict(os.environ, PATH=str(self.root)):
            snapshot = env.collect_env_snapshot(
                track="host", run_id="missing", python_bin="unavailable",
                repo_dirs={"trl": self.root},
            )
        self.assertEqual(snapshot["gpus"]["devices"], [])
        self.assertTrue(snapshot["gpus"]["nvidia_smi_error"])
        self.assertIsNone(snapshot["cuda"]["nvcc_version"])
        self.assertIsNone(snapshot["runtime"]["target_python"]["python_version"])
        for info in snapshot["git"].values():
            self.assertIsNone(info["branch"])
            self.assertIsNone(info["commit"])
            self.assertIsInstance(info["dirty"], bool)
        self.assertIsNone(snapshot["sandbox"]["bwrap_path"])
        self.assertIsNone(snapshot["sandbox"]["bwrap_version"])
        self.assertFalse(snapshot["sandbox"]["bwrap_usable"])

    def test_linux_probes_parse_allowlisted_fields(self):
        def probe(*args, timeout=5):
            if args[0] == "git":
                return "# branch.oid " + "a" * 40 + "\n# branch.head main\n? canary"
            if args[0] == "nvcc":
                return "Cuda compilation tools, release 12.4, V12.4.99"
            if args[0] == "nvidia-smi":
                return '0, "GPU, A", GPU-123, 46068, 550.9, 8.9\nmalformed\n2, B, GPU-456, 24, 550.9, 8.0'
            if args[0] == "/train/python":
                return 'canary\n{"python_version":"3.11.4","torch.__version__":"2.5.0+cu124",' \
                       '"torch.version.cuda":"12.4","trl.__version__":"canary","other":"canary"}'
            if args[1] == "--version":
                return "bubblewrap 0.9.0"
            self.assertEqual((args, timeout), (("/bin/bwrap", "--ro-bind", "/", "/", "true"), 5))
            return ""

        with (
            patch.object(env.platform, "system", return_value="Linux"),
            patch.object(env.shutil, "which", return_value="/bin/bwrap"),
            patch.object(env, "_proc_field", side_effect=["Test CPU", "2097152 kB"]),
            patch.object(env, "_probe", side_effect=probe),
        ):
            snapshot = env.collect_env_snapshot(
                track="vllm", run_id="V1", devices=["2"], python_bin="/train/python",
                sandbox={"isolation_mode": "bwrap_site"},
            )
        self.assertEqual(snapshot["host"]["cpu_model"], "Test CPU")
        self.assertEqual(snapshot["host"]["ram_total_mib"], 2048)
        self.assertEqual([d["index"] for d in snapshot["gpus"]["devices"]], ["0", "2"])
        self.assertEqual(snapshot["gpus"]["devices"][0], dict(
            index="0", name="GPU, A", uuid="GPU-123", memory_total_mib=46068,
            driver_version="550.9", compute_cap="8.9",
        ))
        self.assertEqual(snapshot["cuda"]["nvcc_version"], "12.4")
        target = snapshot["runtime"]["target_python"]
        self.assertEqual(target["torch.__version__"], "2.5.0+cu124")
        self.assertEqual(target["torch.version.cuda"], "12.4")
        for name in ("triton", "vllm", "transformers", "trl", "accelerate"):
            self.assertIsNone(target[name + ".__version__"])
        self.assertEqual(snapshot["git"]["myinfra"]["branch"], "main")
        self.assertTrue(snapshot["git"]["myinfra"]["dirty"])
        self.assertEqual(snapshot["sandbox"], dict(
            isolation_mode="bwrap_site", bwrap_path="/bin/bwrap", bwrap_version="0.9.0",
            bwrap_usable=True,
        ))
        self.assertNotIn("canary", json.dumps(snapshot))

    def test_failures_and_timeouts_never_record_diagnostics(self):
        def fail(args, **kwargs):
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            self.assertNotIn("ASTRA_API_KEY", kwargs["env"])
            self.assertGreater(kwargs["timeout"], 0)
            self.assertEqual(kwargs["stderr"], subprocess.DEVNULL)
            if args[0] == "nvidia-smi":
                raise subprocess.CalledProcessError(1, args, stderr="canary")
            raise subprocess.TimeoutExpired(args, kwargs["timeout"], output="canary")

        with (
            patch.dict(os.environ, OPENAI_API_KEY="canary", ASTRA_API_KEY="canary"),
            patch.object(env.platform, "processor", return_value="test"),
            patch.object(env.platform, "system", return_value="Linux"),
            patch.object(env.shutil, "which", return_value="/bin/bwrap"),
            patch.object(subprocess, "run", side_effect=fail),
        ):
            snapshot = env.collect_env_snapshot(track="host", run_id="failed", python_bin="python")
        self.assertTrue(snapshot["gpus"]["nvidia_smi_error"])
        self.assertIs(snapshot["sandbox"]["bwrap_usable"], False)
        self.assertNotIn("canary", json.dumps(snapshot))

    def test_module_cli_with_target_python_and_multiple_repos(self):
        path = self.root / "env_snapshot.json"
        result = subprocess.run(
            [sys.executable, "-m", "agent_framework.env_snapshot", "--out", str(path),
             "--track", "host", "--run-id", "cli", "--python", sys.executable,
             "--devices", "2,3", "--repo", f"one={self.root}", f"two={self.root / 'missing'}"],
            env=dict(PATH=os.defpath, OPENAI_API_KEY="canary", ASTRA_API_KEY="canary"),
            capture_output=True, timeout=45, check=True,
        )
        self.assertEqual((result.stdout, result.stderr), (b"", b""))
        self.assertNotIn("canary", path.read_text())
        snapshot = json.loads(path.read_text())
        self.assertEqual(snapshot["gpus"]["selected_devices"], ["2", "3"])
        self.assertEqual(set(snapshot["git"]), {"one", "two", "myinfra"})
        self.assertIsNone(snapshot["git"]["one"]["commit"])
        self.assertEqual(snapshot["runtime"]["target_python"]["python_version"],
                         snapshot["runtime"]["controller_python"]["version"])


class RunSnapshots(unittest.TestCase):
    def test_grpo_synthetic_and_mocked_runs_skip_external_probes(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        config = loop.GrpoLoopConfig(max_rounds=0, chain_best=True, target_files=loop.GRPO_TARGET_FILES[:1])
        for mode, trial in (("synthetic", None), ("grpo-trainer", lambda _: None)):
            with self.subTest(mode=mode), patch.object(env, "_probe") as probe:
                work = root / mode
                spec = loop.GrpoWorkloadSpec("model", "data", str(root), "unused", ("2", "3"), mode)
                loop.run_grpo_loop(spec, work, None, run_trial_fn=trial, config=config)
                probe.assert_not_called()
                snapshot = json.loads((work / "env_snapshot.json").read_text())
                self.assertEqual((snapshot["track"], snapshot["run_id"]), ("grpo", mode))
                self.assertEqual(snapshot["gpus"]["selected_devices"], ["2", "3"])
                self.assertEqual(snapshot["git"]["trl"]["path"], str(root))
                self.assertEqual(snapshot["sandbox"]["isolation_mode"], "isolated_overlay_subprocess")
                self.assertEqual(snapshot["workload"], dict(
                    mode=mode, model_dir="model", train_file="data", max_steps=4,
                    per_device_batch_size=2, num_generations=4, max_completion_length=128,
                    chain_best=True, target_files=list(config.target_files),
                ))

    def test_grpo_records_before_gpu_guard_and_survives_write_errors(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        spec = loop.GrpoWorkloadSpec("model", "data", str(root), "/train/python", mode="grpo-trainer")
        with (
            patch.object(loop, "check_gpus_free", return_value="busy"),
            patch.object(env, "_probe", return_value=None),
        ):
            loop.run_grpo_loop(spec, root, None)
            snapshot = json.loads((root / "env_snapshot.json").read_text())
            self.assertEqual(snapshot["runtime"]["target_python"]["executable"], spec.python_bin)
            with (
                patch.object(env, "write_env_snapshot", side_effect=OSError("canary")),
                self.assertLogs(env.__name__) as logs,
            ):
                summary = loop.run_grpo_loop(spec, root / "second", None)
            self.assertIn("gpu_busy_external", summary.termination)
            self.assertNotIn("canary", str(logs.output))

    def run_council(self):
        fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        with redirect_stdout(StringIO()):
            reason = council.run(fixture.path, [fixture.site], fixture.root / "private-config",
                                 [], 1, 1, memory=False, start_layer="logic")
        self.assertEqual(reason, "budget")
        return fixture

    def test_council_records_site_and_workload(self):
        with patch.object(env, "_probe", return_value=None):
            fixture = self.run_council()
        path = fixture.path / "env_snapshot.json"
        self.assertNotIn("private-config", path.read_text())
        snapshot = json.loads(path.read_text())
        self.assertEqual((snapshot["track"], snapshot["run_id"]), ("vllm", fixture.path.name))
        self.assertEqual(snapshot["gpus"]["selected_devices"], [fixture.site.device])
        self.assertEqual(snapshot["sandbox"]["isolation_mode"], "bwrap_site")
        self.assertEqual(snapshot["sandbox"]["sites"][0]["observation"], fixture.site.observation)
        self.assertEqual(snapshot["workload"]["budget"], 1)
        self.assertEqual(snapshot["workload"]["start_layer"], "logic")
        self.assertEqual(snapshot["workload"]["max_files"], 1)

    def test_council_survives_collection_failure(self):
        with (
            patch.object(env, "collect_env_snapshot", side_effect=RuntimeError("canary")),
            self.assertLogs(env.__name__) as logs,
        ):
            self.run_council()
        self.assertNotIn("canary", str(logs.output))


class GrpoLauncher(unittest.TestCase):
    def dry_run(self, devices=None, *, allow=False, generations=4, batch=None, reject=False):
        settings = dict(PATH=os.defpath, MYINFRA_GRPO_NUM_GENERATIONS=str(generations))
        if devices is not None:
            settings["MYINFRA_GRPO_DEVICES"] = devices
        if allow:
            settings["MYINFRA_GRPO_ALLOW_ANY_DEVICES"] = "1"
        if batch is not None:
            settings["MYINFRA_GRPO_BATCH_SIZE"] = str(batch)
        run = subprocess.run(["scripts/run_grpo_l40.sh", "--dry-run"], env=settings,
                             capture_output=True, text=True, timeout=5)
        if reject:
            self.assertEqual((run.returncode, run.stdout), (2, ""))
            return
        self.assertEqual(run.returncode, 0)
        args = shlex.split(run.stdout)
        selected = args[args.index("--devices") + 1]
        size = int(args[args.index("--batch-size") + 1])
        self.assertEqual(selected, devices or "0,1")
        self.assertEqual(size * len(selected.split(",")) % generations, 0)
        return size

    def test_strict_l40_default(self):
        self.assertEqual(self.dry_run(), 2)
        for devices in ("2", "1,0", "0,1,2", "0,0"):
            with self.subTest(devices=devices):
                self.dry_run(devices, reject=True)

    def test_opt_in_batch_uses_device_count_and_generations(self):
        for devices, generations, expected in (
            ("2,3", 4, 2), ("0,1,2,3", 4, 1), ("1,0", 6, 3), ("5,7,11", 8, 8),
            ("0,1,2,3", 6, 3), ("0,1,2,3,4,5,6,7,8,9", 999999999999999999, 999999999999999999),
        ):
            with self.subTest(devices=devices, generations=generations):
                self.assertEqual(self.dry_run(devices, allow=True, generations=generations), expected)
        self.assertEqual(self.dry_run("2,3", allow=True, batch=6), 6)
        self.dry_run("2,3", allow=True, batch=3, reject=True)

    def test_opt_in_rejects_duplicate_or_malformed_indices(self):
        for devices in ("0,0", "3,2,3", "2,02", "-1", "2,", "1,,2", "", "1, 2", "0+1", "0\n1"):
            with self.subTest(devices=devices):
                self.dry_run(devices, allow=True, reject=True)
