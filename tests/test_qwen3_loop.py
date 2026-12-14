"""Offline fault injection. No GPU, network, model or third-party library."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

from agent_framework.pilots.qwen3_loop import judge


def record(role, pid, start, duration):
    source = "c" * 64 if role == "c" else "b" * 64
    windows = []
    for i in range(5):
        left = start + i * 40_000_000_000
        windows.append(dict(
            start_ns=left, end_ns=left + duration,
            ids=[[n + 1] * 24 for n in range(64)],
            ttft_ms=[120.0] * 64, tpot_ms=[19.91] * 64,
        ))
    return dict(pid=pid, instance=f"engine-{pid}-8888", start_ns=start,
                end_ns=windows[-1]["end_ns"] + 5_000_000_000, workload_sha256="a" * 64,
                source_sha256=source, loaded_sha256=source, windows=windows,
                gpu_uuid="GPU-isolated", holdout_ids=[[1, 2], [4, 5, 6]])


class JudgeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = [Path(temp.name) / (role + ".json")
                      for role in ("plan", *judge.ROLES)]
        self.plan = dict(
            gpu_uuid="GPU-isolated", workload_sha256="a" * 64,
            base_sha256="b" * 64, candidate_sha256="c" * 64,
            windows=5, requests=64, output_tokens=24, concurrency=4,
            judge_sha256=hashlib.sha256(Path(judge.__file__).read_bytes()).hexdigest(),
        )
        self.b1 = record("b1", 101, 100_000_000_000, 16_000_000_000)
        self.c = record("c", 102, 400_000_000_000, 12_000_000_000)
        self.b2 = record("b2", 103, 700_000_000_000, 16_000_000_000)

    def write(self):
        for data, path in zip((self.plan, self.b1, self.c, self.b2), self.paths):
            path.write_text(json.dumps(data), encoding="utf-8")

    def verify(self, expected, reason=None):
        self.write()
        report = judge.evaluate(*self.paths)
        self.assertEqual(report["status"], expected, report["reasons"])
        self.assertFalse(report["formal"])
        self.assertFalse(report["acceptance_eligible"])
        if reason is not None:
            self.assertIn(reason, str(report["reasons"]))
        return report

    def test_matches_derived_from_raw_ids_and_timestamps(self):
        self.c["speedup"] = 100
        report = self.verify("PASS")
        self.assertAlmostEqual(report["speedup"], 4 / 3)
        self.assertEqual(report["runs"]["c"]["tps"], 128)
        self.assertEqual(report["runs"]["c"]["tokens"], 7680)
        self.assertEqual(report["threshold"], 1.02)
        self.assertTrue(report["holdout_match"])
        self.assertEqual(report["mismatched_requests"], 0)

    def test_optional_holdout(self):
        for item in (self.b1, self.c, self.b2):
            del item["holdout_ids"]
        self.assertNotIn("holdout_match", self.verify("PASS"))

    def test_holdout_change(self):
        self.c["holdout_ids"][1][-1] += 1
        self.verify("REJECT", "holdout token IDs")

    def test_holdout_missing_in_one_run(self):
        del self.c["holdout_ids"]
        self.verify("INVALID", "incomplete holdout")

    def test_single_token_changed(self):
        self.c["windows"][4]["ids"][63][-1] += 1
        self.assertEqual(self.verify("REJECT", "greedy")["mismatched_requests"], 1)

    def test_unstable_control(self):
        self.b2["windows"][0]["ids"][0][0] += 1
        self.verify("INVALID", "not repeatable")

    def test_timing_or_identity_tampering(self):
        for key, value, reason in (
            ("instance", self.b1["instance"], "reused instance"),
            ("pid", self.b1["pid"], "reused pid"),
            ("gpu_uuid", "GPU-alt", "gpu_uuid"),
            ("workload_sha256", "e" * 64, "workload_sha256"),
            ("loaded_sha256", "b" * 64, "module mismatch"),
            ("source_sha256", "b" * 64, "module mismatch"),
            ("start_ns", self.b1["end_ns"] - 1, "overlap"),
        ):
            with self.subTest(field=key):
                old = self.c[key]
                self.c[key] = value
                self.verify("INVALID", reason)
                self.c[key] = old

    def test_assumption_tampering(self):
        for key, value in (("concurrency", 3), ("judge_sha256", "0" * 64),
                           ("requests", True), ("candidate_sha256", "b" * 64)):
            with self.subTest(field=key):
                old = self.plan[key]
                self.plan[key] = value
                self.verify("INVALID")
                self.plan[key] = old

    def test_window_sanity(self):
        w = self.c["windows"][1]
        for key, value in (
            ("start_ns", self.c["windows"][0]["start_ns"]),
            ("end_ns", w["start_ns"] + 1),
            ("ttft_ms", [0] * 64), ("ttft_ms", [float("nan")] * 64),
            ("tpot_ms", [True] * 64), ("tpot_ms", [10] * 63),
            ("ids", [[12] * 24] * 63), ("ids", [[-1] * 24] * 64),
            ("ids", [[True] * 24] * 64), ("ids", [[1] * 23] * 64),
        ):
            with self.subTest(field=key):
                old = w[key]
                w[key] = value
                self.verify("INVALID")
                w[key] = old

    def test_window_spread(self):
        self.c["windows"][0]["end_ns"] += 2_000_000_000
        self.verify("INVALID", "window spread")

    def test_baseline_drift(self):
        for window in self.b2["windows"]:
            window["end_ns"] += 3_000_000_000
        self.verify("INVALID", "baseline drift")

    def test_strict_speed_threshold(self):
        for item, duration in [(self.b1, 15_300_000_000), (self.b2, 15_300_000_000),
                               (self.c, 15_000_000_000)]:
            for w in item["windows"]:
                w["end_ns"] = w["start_ns"] + duration
        self.assertEqual(self.verify("REJECT", "threshold")["speedup"], 1.02)

    def test_drift_adjusts_speed_threshold(self):
        for w in self.b2["windows"]:
            w["end_ns"] += 800_000_000
        for w in self.c["windows"]:
            w["end_ns"] += 3_500_000_000
        report = self.verify("REJECT", "threshold")
        self.assertGreater(report["speedup"], 1.02)
        self.assertAlmostEqual(report["threshold"], 1 + float(Fraction(4, 41)))

    def test_nearest_rank_p95_and_relative_budget(self):
        self.c["windows"][0]["ttft_ms"][:16] = [150.0] * 16
        self.verify("PASS")
        self.c["windows"][0]["ttft_ms"][16] = 150.0
        self.verify("REJECT", "ttft P95")

    def test_absolute_budget(self):
        for item in (self.b1, self.b2, self.c):
            for w in item["windows"]:
                w["ttft_ms"] = [261 if item is self.c else 250] * 64
        self.verify("REJECT", "exceeds 260")
        self.b1["windows"][0]["ttft_ms"] = [262] * 64
        self.verify("INVALID", "baseline ttft")

    def test_tpot_violation(self):
        self.c["windows"][0]["tpot_ms"][:17] = [66] * 17
        for w in self.c["windows"]:
            w["end_ns"] += 2_000_000_000
        self.verify("REJECT", "exceeds 65")

    def test_bad_json(self):
        self.write()
        self.paths[0].write_text('{"gpu_uuid": "a", "gpu_uuid": "b"}')
        self.assertIn("duplicate", str(judge.evaluate(*self.paths)["reasons"]))

    def test_cli_exit_codes(self):
        command = [sys.executable, "-I", "-B", "-S", judge.__file__, *map(str, self.paths)]
        self.write()
        for code, expected in enumerate(("PASS", "REJECT", "INVALID")):
            result = subprocess.run(command, check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertEqual(json.loads(result.stdout)["status"], expected)
            if code == 0:
                self.c["holdout_ids"][0][0] += 1
                self.write()
            elif code == 1:
                self.paths[0].unlink()


class ControllerTests(unittest.TestCase):
    PATCH = """```python
if (
    'qwen3-4b' in self.model_config.model.lower()
    and self.model_config.dtype == torch.bfloat16
    and self.parallel_config.tensor_parallel_size == 1
    and self.model_config.max_model_len == 2048
    and self.scheduler_config.max_num_seqs == 4
    and self.compilation_config.mode == CompilationMode.NONE
    and self.compilation_config.cudagraph_mode is None
    and not self.model_config.enforce_eager
    and self.model_config.quantization is None
):
    self.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    if self.compilation_config.cudagraph_capture_sizes is None:
        self.compilation_config.cudagraph_capture_sizes = [1, 2, 3, 4]
    logger.info("ASTRA_L40 enabled FULL")
```"""

    def setUp(self):
        from agent_framework.pilots.qwen3_loop import controller
        self.ctrl = controller
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.source = self.path / "vllm.py"
        self.work = self.path / "host"
        self.initial = "class Config:\n    def apply(self):\n" + controller.ANCHOR + "\n"
        self.source.write_text(self.initial)

    def simulate(self, work):
        plan = json.loads((work / "pins.json").read_bytes())
        plan.update(gpu_uuid="GPU-test", workload_sha256="d"*64)
        self.ctrl.save(work / "plan.json", plan)
        for i, role in enumerate(judge.ROLES):
            data = record(role, i+1, 100_000_000_000 + 300_000_000_000*i,
                          12_000_000_000 if role == "c" else 16_000_000_000)
            data.update(gpu_uuid=plan["gpu_uuid"], workload_sha256=plan["workload_sha256"],
                        holdout_ids=[[j]*24 for j in range(8)])
            data["source_sha256"] = data["loaded_sha256"] = plan[
                "candidate_sha256" if role == "c" else "base_sha256"]
            self.ctrl.save(work / (role+".json"), data)

    def test_controller_preserves_source_and_blocks_request_replay(self):
        result = self.ctrl.optimize(self.work, self.source, "profile", self.simulate,
                                    lambda prompt, work: self.PATCH)
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(self.source.read_text(), self.initial)
        with self.assertRaises(FileExistsError):
            self.ctrl.optimize(self.work, self.source, "profile", self.fail, self.fail)

    def test_host_cannot_replace_pins(self):
        def change(work):
            self.simulate(work)
            (work / "plan.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "pinned"):
            self.ctrl.optimize(self.work, self.source, "profile", change, lambda *_: self.PATCH)

    def test_forbidden_edits_never_launch(self):
        for a, b in [("logger.info", "open"), ("logger.info", "import os\n    logger.info"),
                     ("'qwen3-4b' in", "'qwen3-4b' =="), ("is None", "is not None"),
                     ("[1, 2, 3, 4]", "[4, 8]"), (" = CUDAGraphMode.FULL", " = 1"),
                     ("torch.bfloat16", "torch.float16"), (" and ", " or ")]:
            with self.subTest(b=b), self.assertRaises(ValueError):
                self.ctrl.check_source(self.PATCH.replace(a,b))

    def test_quantization_log_and_unreachable_assignment(self):
        condition = "    and self.model_config.quantization is None"
        assign = "    self.compilation_config.cudagraph_mode = CUDAGraphMode.FULL"
        log = '    logger.info("ASTRA_L40 enabled FULL")'
        for edit in (self.PATCH.replace(condition, ""),
                     self.PATCH.replace(condition, condition.replace("is None", "is not None")),
                     self.PATCH.replace(log, ""),
                     self.PATCH.replace(assign, "    if False:\n    " + assign)):
            with self.assertRaises(ValueError):
                self.ctrl.check_source(edit)

    def test_profile_omits_prompts_and_rejects_missing_requests(self):
        from agent_framework.pilots.qwen3_loop.profile import summarize
        for c in [1,2,4]:
            row = {"warmup":False, "concurrency":c, "matched":64, "ids":[[123456]],
                   "metrics":{"output_tokens":1536,"window_s":10,"successful_requests":64},
                   "engine":[{f"request_{k}_time_seconds_sum":time for k in
                              ["queue","prefill","decode"]} for time in [0,1]]}
            (self.path/f"measure{c}.json").write_text(json.dumps(row))
        self.assertEqual(summarize(self.path)[0], [1,153.6,15.625,15.625,15.625])
        row["matched"]=63
        (self.path/"measure4.json").write_text(json.dumps(row))
        with self.assertRaises(ValueError):
            summarize(self.path)


if __name__ == "__main__":
    unittest.main()
