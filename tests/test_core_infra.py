"""Offline checks of host evidence, launch contracts and distributed diagnostics."""

import hashlib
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

from agent_framework import env_snapshot, hardware_fallback
from agent_framework.pilots.grpo_loop import evaluator
from agent_framework.pilots.kernel_loop import council
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.qwen3_loop import transport
from agent_framework.pilots.transformers_loop import bench_driver, loop
from agent_framework.pilots.transformers_loop import evaluator as inference

TESTS = Path(__file__).resolve().parent


def director_plan():
    return json.dumps(dict(action="branch", parent_id="base", reason="measure",
                           branches=[dict(focus="cache", hypothesis="fuse", instructions="test")]))


class InfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("agent_framework.env_snapshot.platform.processor", return_value="test-cpu"))
        self.enterContext(patch("agent_framework.pilots.worker_launch._gpu_inventory",
                                return_value=[(f"GPU-abc{i}", str(i)) for i in range(8)]))
        self.enterContext(patch("agent_framework.gpu_telemetry.GpuPowerMonitor._sample"))
        self.root = Path(self.enterContext(TemporaryDirectory(dir=TESTS)))
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))

    def test_env_snapshot_atomic_permissions_and_scrub(self):
        path = self.root / "env_snapshot.json"
        path.write_text("previous")
        path.chmod(0o644)
        (self.root / ".git").mkdir()

        def probe(tool, *args, **kwargs):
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

    def test_hardware_fallback_detection_and_decision(self):
        gpu = dict(index="1", name="NVIDIA TITAN Xp", memory_total_mib=12288)
        runtime = {"torch.__version__": "2.6", "torch.version.cuda": "12.4",
                   "vllm.__version__": "0.8", "transformers.__version__": "4.51"}
        snapshot = dict(gpus=dict(devices=[dict(index="0", compute_cap="8.9"), gpu],
                                  selected_devices=["1"]), runtime=dict(target_python=runtime),
                        host=dict(hostname="private-canary"))
        check = hardware_fallback.detect_framework_compatibility(snapshot, "vllm")
        self.assertFalse(check["compatible"])
        self.assertEqual(check["compute_capability"], 6.1)
        self.assertEqual(check["recommended_fallbacks"], ["transformers", "llama.cpp"])
        discover = hardware_fallback.discover_fallback_engine
        offline = discover(snapshot, "vllm")
        self.assertEqual((offline["selected_framework"], offline["target_pilot"]),
                         ("transformers", "transformers_loop"))
        minimal = discover(snapshot, "vllm", installed_frameworks={"torch"})
        self.assertEqual(minimal["target_pilot"], "llamacpp")
        self.assertIn("sm_61", minimal["install_steps"][0])
        gpu["memory_total_mib"] = 4096
        self.assertEqual(discover(snapshot, "vllm")["selected_framework"], "llama.cpp")
        gpu.update(memory_total_mib=12288, compute_capability="6.1")

        config = self.root / "config"
        config.mkdir()
        settings = ('model="fixture"\nmodel_provider="astra"\n[model_providers.astra]\n'
                    'base_url="https://astra.invalid"\nwire_api="responses"')
        for name, value in {"config.toml": settings, "api.key": "secret-canary",
                            "allowed_endpoint.sha256": hashlib.sha256(
                                b"https://astra.invalid/responses").hexdigest()}.items():
            (config / name).write_text(value)
            (config / name).chmod(0o600)
        answer = dict(selected_framework="transformers", target_pilot="transformers_loop",
                      rationale="FP16 fits", install_steps=[], citations=["https://example.org"])
        response = dict(id="fixture", model="fixture", status="completed", output=[
            dict(type="web_search_call", status="completed"),
            dict(type="message", role="assistant", content=[dict(type="output_text", text=json.dumps(answer))]),
        ])
        with (patch.object(transport, "build_opener") as opener,
              patch.object(transport, "_read", return_value=response),
              patch.dict(os.environ, MYINFRA_ENABLE_WEB_SEARCH="0")):
            self.assertEqual(discover(snapshot, "vllm", api_config=config), offline)
            opener.assert_not_called()
            os.environ["MYINFRA_ENABLE_WEB_SEARCH"] = "1"
            web = discover(snapshot, "vllm", api_config=config, run_dir=self.root)
            body = json.loads(opener.return_value.open.call_args.args[0].data)
            self.assertEqual(body["tools"], [{"type": "web_search"}])
            self.assertNotIn("canary", json.dumps(body))
            self.assertEqual((web["source"], web["citations"]), ("web_search", answer["citations"]))
            gpu["compute_cap"] = "8.9"
            self.assertTrue(discover(snapshot, "vllm", api_config=config)["compatibility"]["compatible"])
            opener.assert_called_once()
        gpu["compute_cap"] = "6.1"
        for failure in (TimeoutError("secret-canary"), "not JSON"):
            with patch.object(transport, "complete", side_effect=[failure]):
                result = discover(snapshot, "vllm", api_config=config, enable_web_search=True,
                                  run_dir=self.root)
            self.assertEqual(result, offline)
        path = self.root / "fallback_decision.json"
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertNotIn("canary", path.read_text())
        self.assertEqual(json.loads(path.read_text()), offline)

    def test_transformers_loop_verdict_and_correctness(self):
        torch = Mock()
        torch.cuda.is_bf16_supported.side_effect = [False, True]
        self.assertIs(bench_driver.select_dtype(torch), torch.float16)
        torch.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        self.assertIs(bench_driver.select_dtype(torch), torch.bfloat16)
        repo, work = self.root / "repo", self.root / "run"
        src = repo / "src"
        target = "transformers/cache_utils.py"
        (src / "transformers").mkdir(parents=True)
        (src / "transformers/__init__.py").touch()
        (src / target).write_text("def step(x):\n    return x * 1\n")
        spec = inference.TransformersWorkloadSpec("model", "train", str(repo), num_prompts=1,
                                                   device_map="auto", confirm_max_new_tokens=2,
                                                   confirm_min_new_tokens=0, confirm_num_prompts=1,
                                                   screen_min_speedup=1.02)
        launches = []

        def propose(config, prompt, trace):
            if trace.name.startswith("director_"):
                return director_plan()
            idx = max(1, len(launches) // 3)
            old = 1 if idx == 1 else 2
            return json.dumps(dict(name=f"p{idx}", file_edits={
                target: [dict(old=f"x * {old}", new=f"x * {idx + 1}")]}))

        def driver(command, *, cwd, env, **kwargs):
            launches.append(cwd.name)
            node = cwd.parent.parent if cwd.parent.name == "stage2_realistic" else cwd.parent
            idx = int(node.name.split("_")[-1])
            candidate = cwd.name == "c"
            roots = env["PYTHONPATH"].split(os.pathsep)
            expected = node / "overlay" if candidate else src
            self.assertEqual(Path(roots[0]), expected)
            self.assertEqual(Path(roots[int(candidate)]), src)
            self.assertNotIn("--max-input-tokens", command)
            self.assertEqual(command[command.index("--device-map") + 1], "auto")
            self.assertIn(f"x * {idx + 1 if candidate else 1}", (expected / target).read_text())
            origin = src if idx == 4 else expected
            rate = 100
            if candidate:
                rate = 101 if idx == 5 else 120
            elif idx == 3 and cwd.name == "b2":
                rate = 116
            receipt = dict(tokens_per_s=rate, ttft_ms=5, tpot_ms=2, peak_mem_mib=8000,
                           peak_by_device_mib={"cuda:0": 8000}, placement={"": "cuda:0"},
                           dtype="torch.float16", device="cuda:0", input_sha256="a" * 64, from_driver=False,
                           token_ids=[[1, 3 if candidate and idx == 2 else 2]],
                           transformers_file=str(origin / "transformers/__init__.py"))
            (cwd / "metrics.json").write_text(json.dumps(receipt))

        with (patch.object(env_snapshot, "_probe", return_value=None),
              patch.object(inference, "check_gpus_free", return_value=None) as guard,
              patch.object(transport, "complete", propose), patch.object(subprocess, "run", driver)):
            result = loop.run_transformers_loop(
                spec, work, self.root, targets=(target,), chain_best=True, max_rounds=5,
                duration_s=30, grace_s=3, clock=lambda: 0,
            )
        self.assertEqual(launches, ["b1", "c", "b2"] * 6)
        self.assertTrue((work / "round_0001/raw_verdict.json").is_file())
        self.assertTrue((work / "round_0001/stage2_realistic/raw_verdict.json").is_file())
        self.assertNotIn("token_ids", json.dumps(result["history"]))
        self.assertGreaterEqual(guard.call_count, len(launches))
        self.assertEqual([(r["status"], r["reasons"]) for r in result["history"]], [
            ("PASS", []), ("REJECT", ["token_mismatch"]), ("INVALID", ["baseline_drift"]),
            ("INVALID", ["source_mismatch"]), ("REJECT", ["insufficient_speedup"]),
        ])
        self.assertIn("x * 1", (src / target).read_text())
        self.assertIn("x * 2", (work / result["best_overlay"] / target).read_text())
        self.assertEqual(json.loads((work / "monitor.json").read_text())["best_speedup"], 1.2)
        self.assertEqual(json.loads((work / "env_snapshot.json").read_text())["workload"]["grace_s"], 3)
        self.assertFalse(json.loads((work / "round_0002/verdict.json").read_text())["correctness_ok"])
        changed_api = dict(name="bad", file_edits={target: [dict(old="step(x)", new="step(x, y)")]})
        with self.assertRaisesRegex(ValueError, "interface"):
            loop.apply_overlay(src, changed_api, self.root / "bad", (target,))

    def test_transformers_steady_stop_and_realistic_confirmation(self):
        # Stable throughput alone cannot mask a large change in time per output token.
        def variable_tpot(i):
            return [i], [1, 2], 0.8 if i == 0 else 0.1, 1.0

        rows, metrics = bench_driver.measure_prompts(range(8), variable_tpot, early_stop_steady=True)
        self.assertEqual((len(rows), metrics["early_stopped_steady"]), (5, True))

        repo, work = self.root / "repo", self.root / "run"
        target = "transformers/cache_utils.py"
        (repo / "transformers").mkdir(parents=True)
        (repo / "transformers/__init__.py").touch()
        (repo / target).write_text("def step(x):\n    return x * 1\n")
        train = self.root / "train.jsonl"
        train.write_text("".join(json.dumps({"prompt": str(i)}) + "\n" for i in range(8)))
        spec = inference.TransformersWorkloadSpec("model", str(train), str(repo), max_new_tokens=128,
                                                  max_input_tokens=4096,
                                                  min_free_mem_mib=0)
        proposal = dict(name="fast", file_edits={target: [dict(old="x * 1", new="x")]})
        launches = []

        def driver(command, *, cwd, env, timeout, **kwargs):
            length = int(command[command.index("--max-new-tokens") + 1])
            self.assertEqual(command[command.index("--max-input-tokens") + 1], "4096")
            count = int(command[command.index("--num-prompts") + 1])
            steady = "--early-stop-steady" in command
            launches.append((length, cwd.name))
            self.assertEqual((count, steady, timeout),
                             (8 if length == 512 else 4, False, 1200 if length == 512 else 420))
            prompts = bench_driver.load_deterministic_prompts(
                Path(command[command.index("--train-file") + 1]), count)
            candidate = cwd.name == "c"
            rate = 120 if candidate else 100

            def generate(prompt):
                ids = [int(prompt)] * length
                if candidate and length == 512 and int(prompt) == 4:
                    ids[-1] += 1  # Fast, but the final long-decode ID differs.
                return [1], ids, 0.01, length / rate

            if length == 512:
                self.assertEqual(command[command.index("--min-new-tokens") + 1], "512")
            rows, metrics = bench_driver.measure_prompts(prompts, generate, early_stop_steady=steady)
            self.assertEqual((metrics["early_stopped_steady"], metrics["steady_prompts_observed"]),
                             (False, count))
            source = Path(env["PYTHONPATH"].split(os.pathsep)[0])
            receipt = dict(tokens_per_s=rate, ttft_ms=10, tpot_ms=metrics["prompt_tpot_ms"][0],
                           peak_by_device_mib={"cuda:0": 500}, placement={"": "cuda:0"},
                           token_ids=[r[1] for r in rows], peak_mem_mib=500, dtype="torch.float16", device="cuda:0",
                           input_sha256="a" * 64, transformers_file=str(source / "transformers/__init__.py"),
                           **metrics)
            (cwd / "metrics.json").write_text(json.dumps(receipt))

        with (patch.object(loop, "record_run_snapshot", return_value={}),
              patch.object(transport, "complete", return_value=director_plan()),
              patch.object(loop, "_propose", return_value=proposal) as propose,
              patch.object(subprocess, "run", driver)):
            result = loop.run_transformers_loop(spec, work, self.root, targets=(target,), max_rounds=1)
        stages = propose.call_args.args[4]["staged_verification"]
        self.assertEqual(stages["stage2_realistic"]["max_new_tokens"], 512)
        self.assertEqual(launches, [(n, arm) for n in (128, 512) for arm in ("b1", "c", "b2")])
        row, = result["history"]
        self.assertEqual(row, json.loads((work / "summary.json").read_text())["history"][0])
        self.assertEqual(row["stage1_screen"]["status"], "PASS")
        self.assertEqual(row["stage2_realistic"]["status"], "REJECT")
        self.assertEqual(row["reasons"], ["stage2_confirm_failed", "token_mismatch"])
        self.assertEqual((row["status"], row["promoted"], result["best_overlay"]), ("REJECT", False, None))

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

        with patch.dict("os.environ", MYINFRA_EXECUTION_MODE="trusted"), patch.object(evaluator.socket, "socket") as sock, patch.object(subprocess, "Popen", worker):
            sock.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 48123)
            with self.assertRaises(subprocess.CalledProcessError) as failure:
                evaluator.run_trl_subprocess(spec, self.root)
        error = failure.exception
        self.assertEqual((error.rank, error.returncode), (3, 7))
        self.assertTrue(error.output.startswith("[driver_rank3.log]"))
        for rank in range(4):
            self.assertIn(f"[driver_rank{rank}.log]\nRuntimeError: worker {rank} failed", error.output)
