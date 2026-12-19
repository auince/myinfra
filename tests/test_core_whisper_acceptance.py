"""Offline acceptance across registry, scheduling, frozen metrics and Studio."""

import json
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from agent_framework import director_chat, task_registry, task_skills, web_studio
from agent_framework.multi_task_scheduler import MultiTaskScheduler
from agent_framework.pilots import unified_loop
from agent_framework.pilots.eval_drivers import embed_retrieval_driver as retrieval
from agent_framework.pilots.eval_drivers import resnet_food101_driver as food
from agent_framework.pilots.eval_drivers import sft_lora_driver as sft
from agent_framework.pilots.eval_drivers import vllm_serve_driver as serving


def receipt(times=(2, 4)):
    return {
        "device": "cuda:0",
        "inputs": "frozen-audio-and-checkpoint",
        "clips": [
            {"id": str(i), "text": "hello world", "processing_time_s": t, "audio_duration_s": 1 + 9 * i}
            for i, t in enumerate(times)
        ],
    }


class WhisperAcceptance(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("agent_framework.gpu_leases._SIMULATION_DIR", self.root / "locks"))
        self.repo = self.root / "repo"
        self.target = "whisper/transcribe.py"
        (self.repo / "whisper").mkdir(parents=True)
        (self.repo / "whisper/__init__.py").touch()
        (self.repo / self.target).write_text("def step(x):\n    return x * 1\n")
        self.data = self.root / "clips.jsonl"
        with self.data.open("w") as f:
            for i in ("0", "1"):
                (self.root / i).touch()
                print(json.dumps({"id": i, "path": i, "text": "Hello world!"}), file=f)
        self.adapter = task_registry.get_adapter("whisper")
        self.spec = self.adapter.spec_type(
            self.repo, self.data, self.root / "0", confirm_num_clips=2, devices=("3",)
        )

    def test_frozen_guards(self):
        def judge(candidate):
            return self.adapter.judge_bcb(
                self.spec.confirmation(), lambda path: candidate if path else receipt(), "overlay"
            )

        for bad in (
            receipt((1,)),
            dict(receipt(), device="cpu"),
            dict(receipt(), device="cuda:1"),
            receipt((1, float("nan"))),
        ):
            with self.assertRaises(ValueError):
                judge(bad)
        dup = receipt()
        dup["clips"][1]["id"] = "0"
        with self.assertRaises(ValueError):
            judge(dup)
        wrong = receipt((1, 2))
        wrong["clips"][1]["text"] = "hello word"
        result = judge(wrong)
        self.assertEqual(result["wer_delta"], 0.25)
        self.assertEqual(result["reasons"], ["wer_regression", "cer_regression"])
        self.assertEqual(judge(receipt((0.1, 4.5)))["reasons"], ["p95_regression"])

    def test_scheduler_and_http(self):
        session = self.root / "session"
        work = session / "audio"
        director_chat.append_message(work, "user", "preserve every clip")
        name = "asr-whisper"
        nodes = []

        def complete(config, prompt, trace):
            ctx = json.loads(prompt.splitlines()[-1])
            if prompt.startswith(unified_loop.UNIFIED_DIRECTOR_PROMPT):
                self.assertIn(name, [s["name"] for s in ctx["available_skills"]])
                if nodes:
                    self.assertIn(name, ctx["loaded_director_skills"])
                    return json.dumps(
                        {"action": "stop", "reason": "A1 confirmed", "evidence_ids": ["A1"], "parent_id": "base", "branches": []}
                    )
                return json.dumps(
                    {
                        "action": "branch",
                        "reason": "measure",
                        "parent_id": "base",
                        "director_skills": [name],
                        "optimizer_skills": [name],
                        "branches": [
                            {"focus": k, "hypothesis": k, "instructions": "test"} for k in ("mel", "decode")
                        ],
                    }
                )
            self.assertEqual(ctx["assigned_skills"], task_skills.load_skills([name])[0])
            self.assertEqual(ctx["user_guidance"][0]["text"], "preserve every clip")
            nodes.append(ctx["node_id"])
            return json.dumps(
                {"name": "identity", "file_edits": {self.target: [{"old": "x * 1", "new": "x"}]}}
            )

        def launch(cmd, **kwargs):
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "GPU-abc3")
            count = int(cmd[cmd.index("--num-clips") + 1])
            times = (2, 4) if cmd[cmd.index("--root") + 1] == str(self.repo) else (1, 2)
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(receipt(times[:count])))

        config = {
            "adapter": "whisper",
            "task_id": "audio",
            "spec": self.spec,
            "config_dir": self.root,
            "unlimited": True,
            "branches_per_wave": 2,
        }
        with (
            patch.object(unified_loop.transport, "complete", complete),
            patch.object(unified_loop.transport, "validate_provider_config"),
            patch.object(unified_loop, "record_run_snapshot", return_value={}),
            patch.object(unified_loop.GpuPowerMonitor, "_sample"),
            patch("agent_framework.multi_task_scheduler.record_run_snapshot"),
            patch("agent_framework.pilots.worker_launch._gpu_inventory",
                  return_value=[(f"GPU-abc{i}", str(i)) for i in range(4)]),
            patch("subprocess.run", launch),
        ):
            result = MultiTaskScheduler(session, [config], gpu_idle_checker=lambda _: True).run()["audio"]
        self.assertEqual(nodes, ["A1", "A2"])
        self.assertEqual((result["passes"], result["termination"]), (2, "director"))
        for row in map(json.loads, (work / "journal.jsonl").read_text().splitlines()):
            self.assertEqual(row["stage1_screen"]["unique_clips_verified"], 1)
            metrics = row["stage2_realistic"]
            self.assertEqual(metrics["unique_clips_verified"], 2)
            self.assertEqual(metrics["rtf"], 3 / 11)
            self.assertEqual((metrics["speedup"], metrics["p95_s"], metrics["wer"]), (2, 2, 0))
        server = web_studio.Studio(("127.0.0.1", 0), [session], None, poll_interval=0.01)
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, 1)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

        def request(suffix, body=None, status=200):
            conn = HTTPConnection(*server.server_address, timeout=2)
            try:
                conn.request(
                    "POST" if body else "GET",
                    "/api/v1/tasks/session%3A%3Aaudio" + suffix,
                    json.dumps(body) if body else None,
                    {"Content-Type": "application/json"},
                )
                response = conn.getresponse()
                self.assertEqual(response.status, status)
                return json.loads(response.read())
            finally:
                conn.close()

        detail = request("?session=session")
        self.assertEqual({x["id"] for x in detail["tree"]["nodes"]}, {"base", "A1", "A2"})
        request("/chat?session=other", {"text": "wrong"}, 404)
        request("/chat?session=session", {"text": "next"})
        self.assertEqual(len(director_chat.pending_guidance(work)), 1)


class DriverTests(unittest.TestCase):
    def test_cli_contracts(self):
        with TemporaryDirectory() as d:
            out = Path(d) / "metrics"
            for module in (sft, retrieval, food, serving):
                adapter = task_registry.get_adapter(module.__name__.split(".")[-1].removesuffix("_driver"))
                for stage in (1, 2):
                    with self.subTest(module=module.__name__, stage=stage):
                        self.check_driver(module, adapter, d, out, stage)

    def check_driver(self, module, adapter, d, out, stage):
        spec = adapter.spec_type(d, d, d, devices=(), stage=stage)
        row = dict(inputs="fixture", **adapter.expected(stage))
        if module is sft:
            row.update(
                input_tokens=300,
                supervised_tokens=40,
                loss=[1] * row["steps"],
                grad_norm=[1] * row["steps"],
                held_out_nll=1,
            )
        if module is retrieval:
            for k in ("scifact", "fiqa"):
                row[k] = {
                    "docs": row.pop(k + "_docs"),
                    "queries": row.pop(k + "_queries"),
                    "ndcg_at_10": 1,
                    "recall_at_100": 1,
                }
            row["query_p95_ms"] = 2
        if module is food:
            row.update(top1=0.5, loss=1, train_loss=1)
        if module is serving:
            row.update(output_tokens=4 * row["requests"], max_tokens=spec.max_tokens)
            for k in ("1", "4"):
                row[k] = {
                    "completed": row.pop(k + "_completed"),
                    "output_tokens": 2 * row["requests"],
                    "tpot_samples": row["requests"],
                    "single_token_requests": 0,
                    "exact": "tokens",
                    "ttft_p95_ms": 2,
                    "tpot_p95_ms": 1,
                }

        def fake(args):
            self.assertEqual(args.stage, stage)
            return row

        with patch.object(module, "run", fake):
            module.main(
                [
                    "--data",
                    d,
                    "--model",
                    d,
                    "--out",
                    str(out),
                    "--device",
                    "cpu",
                    "--stage",
                    str(stage),
                ],
            )

        def trial(path):
            result = json.loads(out.read_text())
            result[adapter.elapsed] = 10 if path else 12
            if module is serving:
                for k in ("1", "4"):
                    result[k]["elapsed_s"] = result[adapter.elapsed] / 2
            count = (2048 if stage == 1 else 8192) if module is retrieval else adapter.units(result)
            result[adapter.rate] = count / result[adapter.elapsed]
            return result

        self.assertEqual(adapter.judge_bcb(spec, trial, "overlay")["status"], "PASS")

        def incomplete(path):
            r = trial(path)
            if path:
                if module is serving:
                    r["4"]["completed"] -= 1
                if module is retrieval:
                    r["fiqa"]["queries"] -= 1
                if module is food:
                    r["batches"].pop()
                if module is sft:
                    r["reload_ok"] = False
            return r

        with self.assertRaises(ValueError):
            adapter.judge_bcb(spec, incomplete, "overlay")
        self.assertEqual(
            adapter.judge_bcb(
                spec, lambda p: dict(trial(p), inputs="changed" if p else "fixture"), "overlay"
            )["status"],
            "REJECT",
        )

    def test_metric_paths(self):
        tok = Mock()
        tok.encode.side_effect = lambda text, **kw: list(text.encode())
        ids, labels, count = sft.encode(
            tok, [{"role": "user", "content": "x"}, {"role": "assistant", "content": "ok"}]
        )
        self.assertEqual(count, len("ok<|im_end|>\n"))
        self.assertEqual(len(ids), len(labels))
        self.assertEqual(retrieval.scores(["a", "c"], {"a": 1}), (1, 1))
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "meta").mkdir()
            (root / "meta/train.txt").write_text(
                "".join(f"{i}/{j}\n" for i in range(101) for j in range(102))
            )
            train, val = food.samples(root, 100)
            self.assertEqual((len(train), len(val), len(train) % 128), (10100, 202, 116))
            self.assertFalse(set(train) & set(val))
        engine = Mock()

        def reply(done):
            return SimpleNamespace(
                request_id="0",
                finished=done,
                outputs=[SimpleNamespace(token_ids=[1, 2] if done else [1], finish_reason="stop")],
            )

        engine.step.side_effect = [[reply(False)], [reply(True)]]
        self.assertEqual(
            serving.replay(engine, None, [[1]], 1, iter(range(5)).__next__),
            ({"0": [1, 2]}, 4, [1000], [1000]),
        )
