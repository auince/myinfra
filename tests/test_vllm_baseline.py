import asyncio
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, IsolatedAsyncioTestCase
from unittest.mock import patch

from agent_framework.core import ArtifactRegistry
from agent_framework.pilots.vllm_baseline.archive import record_pair
from agent_framework.pilots.vllm_baseline.freeze import (
    MODEL, SITE, VERSION, example, load, prepare, snapshot, write,
)
from agent_framework.pilots.vllm_baseline.metrics import compare_outputs, summarize, timing_input
from agent_framework.pilots.vllm_baseline.replay import replay
from agent_framework.pilots.vllm_baseline.service import (
    Demo, Service, StreamError, bind_service, parse_metrics, service_port,
)
from agent_framework.schemas import canonical_digest


def single(size=3):
    plan = example()
    plan["requests"] = plan["requests"][:1]
    plan["concurrency"] = 1
    plan["requests"][0]["output_tokens"] = size
    return plan


def choice(ids, finish=None):
    return {"choices": [{"index": 0, "token_ids": ids, "finish_reason": finish}]}


def usage(count):
    return {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": count}}


def deployment_fixture(root):
    """Synthetic metadata only. No network, package import or hardware claim."""
    write(root / "config.json", {"model_type": "qwen3", "vocab_size": 151936,
                                 "torch_dtype": "bfloat16"})
    for name in ("model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        (root / name).write_bytes(b"fixture")
    plan = example()
    plan["mode"] = "service"
    dep = plan["deployment"]
    dep.update(snapshot(root), torch_commit="1" * 40, vllm_source_sha256="2" * 64,
               torch_source_sha256="3" * 64, torch_build_sha256="4" * 64, device={
                   "index": 0, "uuid": SITE["gpu_uuid"], "protected": False,
                   "pci_bus_id": "0000:01:00.0", "numa_node": 3, "memory_mib": 46068,
               })
    identity = {"target": "http://127.0.0.1:8100", "task_id": "test-task",
                "workload_sha256": prepare(plan)["workload_sha256"], "service_process_sha256": "5" * 64}
    loaded = dict(identity, install_mode="local_source", loaded=True)
    proof = {"evidence_sha256": "6" * 64, "packages": {
        "vllm": dict(loaded, version=VERSION, commit=dep["vllm_commit"], source_sha256="2" * 64,
                     build_sha256=dep["build_sha256"]),
        "torch": dict(loaded, version=dep["torch"], commit="1" * 40, source_sha256="3" * 64,
                      build_sha256="4" * 64),
    }}
    record = dict(identity, deployment=dep, exclusive=True, bwrap=True, worker_start="spawn",
                  source_proof_sha256=canonical_digest(proof))
    write(root / "proof.json", proof)
    write(root / "site.json", record)
    return plan, record, proof


class Scripted(Demo):
    def __init__(self, *events):
        self.events = events

    async def stream(self, payload):
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield event


class FreezeTest(TestCase):
    def test_digest_and_private_trace(self):
        plan = example()
        frozen = prepare(plan)
        self.assertNotIn("prompt_ids", json.dumps(frozen))
        spec = frozen["workload"]
        self.assertEqual(frozen["workload_sha256"], canonical_digest(spec))
        self.assertEqual(prepare(dict(reversed(list(plan.items())))), frozen)
        low = prepare(dict(plan, concurrency=1))["workload"]
        self.assertEqual(low["per_rank_batch"], plan["target_batch_size"])
        self.assertNotEqual(low["revision"], spec["revision"])
        for field, value in (("prompt_ids", [9, 8, 7]), ("seed", 12), ("output_tokens", 8)):
            changed = example()
            changed["requests"][0][field] = value
            self.assertNotEqual(prepare(changed)["workload_sha256"], frozen["workload_sha256"])
        for change in ({"prefix_cache": "isolated"}, {"tokenizer_sha256": "f" * 64}):
            changed = example()
            changed["deployment"].update(change)
            self.assertNotEqual(prepare(changed)["workload_sha256"], frozen["workload_sha256"])

    def test_rejects_drift_and_bad_trace(self):
        for key, value in (("model", "other"), ("tokenizer", "other"), ("vllm_version", "latest"),
                           ("vllm_commit", "5df63a7"), ("dtype", "fp16"), ("kv_dtype", "int8"),
                           ("quantization", "awq"), ("data_parallel_size", True),
                           ("prefix_cache", "unknown"), ("compile_cache_state", "mixed"),
                           ("max_model_len", 5), ("build_sha256", ""), ("temperature", 1)):
            plan = example()
            plan["deployment"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare(plan)
        for key, value in (("arrival_ms", 1), ("input_tokens", 2), ("output_tokens", 0),
                           ("seed", True), ("prompt_ids", [1, 2, 151936]), ("prompt_ids", [1, 2, -1]),
                           ("prompt_ids", [False, 1, 2]), ("text", "PRIVATE")):
            plan = example()
            plan["requests"][0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                prepare(plan)
        for change in ({"requests": []}, {"concurrency": 0}, {"concurrency": 1.0},
                       {"timeout_ms": False}, {"mode": "service"}):
            with self.assertRaises(ValueError):
                prepare({**example(), **change})
        plan = example()
        plan["requests"][1]["arrival_ms"] = 6
        with self.assertRaises(ValueError):
            prepare(plan)

    def test_explicit_target_and_site_attestation(self):
        for target in (None, "http://localhost:8000", "https://127.0.0.1:8000",
                       "http://127.0.0.1:22", "http://127.0.0.1:8000@other",
                       "http://127.0.0.1:8000/v1", "http://127.0.0.1:65536"):
            with self.subTest(target=target), self.assertRaises(ValueError):
                service_port(target)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, record, _ = deployment_fixture(root)
            frozen = prepare(plan)
            target = record["target"]
            path = root / "site.json"
            options = dict(task_id="test-task", source_proof=root / "proof.json")
            bound = bind_service(frozen, target, path, root, **options).binding
            self.assertEqual(canonical_digest(record), bound.evidence["attestation_sha256"])
            self.assertEqual(frozen["workload_sha256"], bound.workload_sha256)
            with self.assertRaises(ValueError):
                bind_service(frozen, "http://127.0.0.1:8101", path, root, **options)
            for key, value in (("index", 2), ("uuid", "GPU-other"), ("protected", True),
                               ("numa_node", 1), ("pci_bus_id", "unknown")):
                changed = deepcopy(plan)
                changed["deployment"]["device"][key] = value
                with self.assertRaises(ValueError):
                    prepare(changed)
            for name in ("model.safetensors", "tokenizer.json"):
                (root / name).write_bytes(b"tamper")
                with self.assertRaises(ValueError):
                    bind_service(frozen, target, path, root, **options)
                (root / name).write_bytes(b"fixture")

    def test_requires_both_source_builds_from_this_service(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            plan, site, proof = deployment_fixture(root)
            proof_path, site_path = root / "proof.json", root / "site.json"

            def bind(task="test-task", path=proof_path):
                return bind_service(prepare(plan), site["target"], site_path, root,
                                    task_id=task, source_proof=path)

            bound = bind().binding
            bound.check()
            with self.assertRaises(ValueError):
                bind(task="other")
            with self.assertRaises(ValueError):
                bind(path=None)
            for name in ("torch", "vllm"):
                for field, other in (("install_mode", "wheel"), ("loaded", False),
                                     ("commit", "a" * 40), ("build_sha256", "b" * 64),
                                     ("source_sha256", "c" * 64), ("service_process_sha256", "d" * 64),
                                     ("task_id", "other"), ("version", "other")):
                    changed = deepcopy(proof)
                    changed["packages"][name][field] = other
                    proof_path.write_text(json.dumps(changed))
                    site_path.write_text(json.dumps(dict(site, source_proof_sha256=canonical_digest(changed))))
                    with self.subTest(name=name, field=field), self.assertRaises(ValueError):
                        bind()
            with self.assertRaises(ValueError):
                bound.check()  # rotation invalidates a previously accepted process
            del plan["deployment"]["torch_commit"]
            with self.assertRaises(ValueError):
                prepare(plan)

    def test_cli_no_site_or_gpu_packages(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cmd = [sys.executable, "-B", "-S", "-m", "agent_framework.pilots.vllm_baseline"]

            def execute(*args, code=0):
                result = subprocess.run([*cmd, *args], capture_output=True, text=True)
                self.assertEqual(result.returncode, code, result.stderr)
                return result.stdout

            private, frozen, output = root / "input", root / "prepared", root / "out"
            execute("example", "--output", private)
            execute("prepare", "--input", private, "--output", frozen)
            run = ("run", "--input", private, "--prepared", frozen, "--output", output)
            execute(*run, "--target", "http://127.0.0.1:9999", code=2)
            self.assertFalse(output.exists())
            self.assertEqual(json.loads(execute(*run))["runs"], ["pending", "pending"])
            execute(*run, code=2)  # never reuse an existing ledger
            plan = load(private)
            plan["requests"][0]["seed"] += 1
            private.write_text(json.dumps(plan))
            execute(*run[:-1], root / "other", code=2)
            self.assertFalse((root / "other").exists())


class ReplayTest(IsolatedAsyncioTestCase):
    async def test_boundaries_singletons_and_window(self):
        events = Scripted(choice([1]), choice([2]), choice([3], "length"), usage(3))
        ticks = iter(t * 1_000_000 for t in (0, 1, 1, 1, 3, 5, 7, 13, 14, 15, 16, 21, 23))
        raw = await replay(single(), events, "A", asyncio.Event(), clock=ticks.__next__)
        row = raw["requests"][0]
        self.assertEqual([e["at_ns"] for e in row["events"]], [5_000_000, 7_000_000, 13_000_000])
        summary = summarize(raw)
        self.assertEqual(summary["ttft_p50_ms"], 4)  # queue included
        self.assertEqual(summary["tpot_p99_ms"], 4)
        self.assertEqual(summary["itl_p50_ms"], 2)
        self.assertEqual(summary["itl_p95_ms"], 6)
        self.assertEqual(summary["output_tok_s"], 150)  # full 20 ms window, including usage
        raw = await replay(single(1), Demo(), "B", asyncio.Event())
        values = summarize(raw)
        self.assertEqual(values["ttft_samples"], 1)
        self.assertIsNone(values["tpot_p95_ms"])
        self.assertIsNone(values["itl_p50_ms"])
        self.assertEqual(values["zero_token_requests"], 0)

    async def test_coalesced_ids_are_not_single_tokens(self):
        stream = Scripted(choice([8, 9]), choice([3], "length"), usage(3))
        raw = await replay(single(), stream, "A", asyncio.Event())
        metrics = summarize(raw)
        self.assertEqual(metrics["output_tokens"], 3)
        self.assertEqual(metrics["coalesced_requests"], 1)
        for name in ("ttft_p95_ms", "tpot_p95_ms", "itl_p95_ms"):
            self.assertIsNone(metrics[name])

    async def test_empty_missing_inconsistent_and_failed(self):
        stop = choice([], "stop")
        done = choice([8, 9, 3], "length")
        text = {"choices": [{"index": 0, "text": "PRIVATE"}]}
        for reason, events in [
            ("empty_stream", []), ("missing_usage", [done]), ("bad_usage", [done, usage(True)]),
            ("zero_tokens", [stop, usage(0)]), ("usage_mismatch", [done, usage(2)]),
            ("wrong_model", [dict(done, model="other"), usage(3)]),
            ("unexpected_choice", [{"choices": [{"index": False}]}]),
            ("prompt_mismatch", [{"choices": [{"index": 0, "prompt_token_ids": [1]}]}]),
            ("length_mismatch", [choice([1], "stop"), usage(1)]),
            ("missing_token_boundary", [text]), ("service_error", [{"error": "PRIVATE"}]),
            ("transport_or_protocol", [OSError("PRIVATE")]), ("deadline", [TimeoutError()]),
            ("missing_done", [done, usage(3), StreamError("missing_done")]),
        ]:
            with self.subTest(reason=reason):
                raw = await replay(single(), Scripted(*events), "A", asyncio.Event())
                self.assertEqual(raw["requests"][0]["reason"], reason)
                self.assertNotIn("PRIVATE", json.dumps(raw))
                metrics = summarize(raw)
                self.assertEqual(metrics["zero_token_requests"], int(reason == "zero_tokens"))
                self.assertEqual(metrics["timed_out_requests"], int(reason == "deadline"))
                self.assertEqual(metrics["failed_requests"], int(reason != "deadline"))
                self.assertEqual(metrics["offered_requests"], 1)
                self.assertEqual(metrics["error_rate"], 1)
                self.assertIsNone(metrics["output_tok_s"])

    async def test_deadline_while_queued_and_cancellation(self):
        entered = asyncio.Event()

        class Waiting(Demo):
            async def stream(self, payload):
                entered.set()
                await asyncio.Event().wait()
                yield {}

        plan = single()
        plan["requests"] *= 2
        plan["timeout_ms"] = 20
        raw = await replay(plan, Waiting(), "A", asyncio.Event())
        self.assertEqual(summarize(raw)["timed_out_requests"], 2)
        self.assertIsNone(raw["requests"][1]["sent_ns"])
        entered.clear()
        plan["timeout_ms"] = 5000
        plan["requests"].append(dict(plan["requests"][0], arrival_ms=2000))
        cancel = asyncio.Event()
        task = asyncio.create_task(replay(plan, Waiting(), "B", cancel))
        await asyncio.wait_for(entered.wait(), 1)
        cancel.set()
        raw = await asyncio.wait_for(task, 1)
        metrics = summarize(raw)
        self.assertEqual(raw["problem"], "cancelled")
        self.assertEqual(metrics["offered_requests"], 2)
        self.assertEqual(metrics["cancelled_requests"], 2)
        self.assertEqual(metrics["failed_requests"], 2)

    async def test_concurrency_bound(self):
        class Counting(Demo):
            active = peak = 0

            async def stream(self, payload):
                self.active += 1
                self.peak = max(self.peak, self.active)
                try:
                    async for event in super().stream(payload):
                        yield event
                finally:
                    self.active -= 1

        source = Counting()
        raw = await replay(example(), source, "A", asyncio.Event())
        self.assertEqual(source.peak, 2)
        self.assertEqual(summarize(raw)["successful_requests"], 3)
        self.assertEqual([r["ordinal"] for r in raw["requests"]], [0, 1, 2])

    async def test_cache_samples_and_reset(self):
        values = parse_metrics(
            'vllm:kv_cache_usage_perc{model_name="Qwen3-4B",engine="0"} 0.7\n'
            'vllm:kv_cache_usage_perc{model_name="other"} 1\n'
            'vllm:prefix_cache_hits_total 8.0\nvllm:prefix_cache_queries_total 20\n'
            'vllm:num_preemptions_total 7\n'
        )
        self.assertEqual(values, {"kv": .7, "hits": 8, "queries": 20, "preemptions": 7})
        raw = await replay(single(), Demo(), "A", asyncio.Event())
        self.assertIsNone(summarize(raw)["kv_cache_peak_util"])
        raw["cache_samples"] = [
            dict(phase="before", kv=1, queries=12, hits=2, preemptions=6),
            dict(phase="during", **values), dict(phase="after", **values),
        ]
        metrics = summarize(raw)
        self.assertEqual(metrics["kv_cache_peak_util"], .7)
        self.assertEqual(metrics["prefix_cache_hit_rate"], .75)
        self.assertEqual(metrics["preemption_count"], 1)
        raw["cache_samples"][1]["hits"] = 1
        self.assertIsNone(summarize(raw)["prefix_cache_hit_rate"])
        self.assertIsNone(parse_metrics("vllm:kv_cache_usage_perc NaN")["kv"])

    async def test_pair_and_registry(self):
        plan = example()
        frozen = prepare(plan)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo"
            index = await record_pair(plan, frozen, out, Demo(), asyncio.Event())
            db = ArtifactRegistry(out)
            runs = [db.get_benchmark_result(r["run_id"]) for r in index["runs"]]
            self.assertFalse(db.compare_runs(*(r["run_id"] for r in runs))["comparable"])
            self.assertEqual(index["pair"]["greedy_exact_match_rate"], 1)
            windows = []
            for run in runs:
                self.assertEqual(run["status"], "pending")
                self.assertEqual(run["judge"]["verdict"], "pending")
                self.assertIsNone(run["inference"]["slo_passed"])
                self.assertEqual(run["provenance"]["gpu_uuids"], [])
                self.assertIsNone(run["provenance"]["source_binding"])
                self.assertEqual(run["provenance"]["build_ids"], [])
                spec = db.get_workload_spec(run["workload_ref"])
                self.assertEqual(canonical_digest(spec), frozen["workload_sha256"])
                for ref in run["evidence_refs"]:
                    self.assertTrue(db.verify_artifact(ref["artifact_id"]))
                    path = Path(db.get_artifact(ref["artifact_id"])["path"])
                    doc = load(path)
                    self.assertEqual(ref["sha256"], canonical_digest(doc))
                    self.assertNotIn("prompt_ids", json.dumps(doc))
                    self.assertNotIn('"token_ids"', json.dumps(doc))
                    if ref["kind"] == "vllm-window":
                        windows.append(doc)
                        metrics = summarize(doc)
                        self.assertEqual(timing_input(doc, metrics), doc["timing_input"])
                        self.assertEqual(doc["timing_input"]["counts"], {
                            "offered_requests": 3, "successful_requests": 3,
                            "failed_requests": 0, "timed_out_requests": 0, "zero_token_requests": 0,
                        })
                        self.assertEqual(metrics | {"greedy_exact_match_rate": 1}, run["inference"])
            trace = spec["task_profile"]["inputs"]["trace"]
            windows[1]["source_binding"] = {"service_process_sha256": "0" * 64}
            self.assertFalse(compare_outputs(windows, trace)["complete"])
            windows[1]["source_binding"] = None
            windows[1]["requests"][2]["output_sha256"] = "0" * 64
            self.assertEqual(compare_outputs(windows, trace)["different_ordinals"], [2])
            windows[1]["requests"][1]["request_sha256"] = "0" * 64
            self.assertIsNone(compare_outputs(windows, trace)["greedy_exact_match_rate"])
            path.write_bytes(b"tampered")
            self.assertFalse(db.verify_artifact(ref["artifact_id"]))

    async def test_changed_output_and_unavailable_metrics(self):
        class Changing(Demo):
            sequence = 0

            async def metrics(self):
                raise OSError("no monitoring")

            async def stream(self, payload):
                self.sequence += 1
                yield choice([self.sequence], "length")
                yield usage(1)

        with TemporaryDirectory() as tmp:
            plan = single(1)
            index = await record_pair(plan, prepare(plan), Path(tmp) / "pair",
                                      Changing(), asyncio.Event())
            self.assertEqual(index["pair"]["different_ordinals"], [0])
            for run in index["runs"]:
                self.assertEqual(run["status"], "invalid")
                self.assertEqual(run["inference"]["greedy_exact_match_rate"], 0)
                self.assertIsNone(run["inference"]["prefix_cache_hit_rate"])
                self.assertIsNone(run["inference"]["kv_cache_peak_util"])

    async def test_interrupted_and_blocked_archive_without_scores(self):
        class Missing(Demo):
            async def check(self):
                raise ConnectionRefusedError

        with TemporaryDirectory() as tmp:
            plan = single()
            cancel = asyncio.Event()
            for status in ("blocked", "cancelled"):
                index = await record_pair(plan, prepare(plan), Path(tmp) / status,
                                          Missing(), cancel)
                self.assertEqual(len(index["runs"]), 1)
                self.assertEqual(index["runs"][0]["status"], status)
                self.assertIsNone(index["runs"][0]["inference"]["window_s"])
                self.assertIsNone(index["pair"]["greedy_exact_match_rate"])
                cancel.set()

    async def test_no_connection_on_plan_drift(self):
        plan = single()
        frozen = prepare(plan)
        with TemporaryDirectory() as tmp, patch.object(Demo, "check") as check:
            with self.assertRaises(ValueError):
                await record_pair(plan, frozen, Path(tmp) / "out", Service(8000, 4096), asyncio.Event())
            plan["requests"][0]["seed"] += 1
            with self.assertRaises(ValueError):
                await record_pair(plan, frozen, Path(tmp) / "out", Demo(), asyncio.Event())
            check.assert_not_called()

    async def test_stale_service_proof_stops_before_http(self):
        with TemporaryDirectory() as tmp, patch("asyncio.open_connection") as connect:
            root = Path(tmp)
            plan, site, proof = deployment_fixture(root)
            frozen = prepare(plan)
            service = bind_service(frozen, site["target"], root / "site.json", root,
                                   task_id=site["task_id"], source_proof=root / "proof.json")
            proof["packages"]["torch"]["loaded"] = False
            (root / "proof.json").write_text(json.dumps(proof))
            with self.assertRaises(ValueError):
                await record_pair(plan, frozen, root / "out", service, asyncio.Event())
            with self.assertRaises(ValueError):
                await service.check()
            connect.assert_not_called()
            self.assertFalse((root / "out").exists())

    async def test_loopback_transport_matches_scripted_source(self):
        # No model is loaded. HTTP chunks split JSON and contain multiple SSE events.
        received = []
        events = [choice([3]), choice([5]), choice([7], "length"), usage(3)]
        events[0]["choices"][0]["text"] = "SENSITIVE"
        version = VERSION

        async def serve(reader, writer):
            head = (await reader.readuntil(b"\r\n\r\n")).decode().splitlines()
            _, path, _ = head[0].split()
            if path == "/v1/completions":
                length = int(next(h.split(":")[1] for h in head if h.startswith("Content-Length")))
                received.append(json.loads(await reader.readexactly(length)))
                text = ": heartbeat\r\n\r\n" + "".join(
                    "data: " + json.dumps(e) + "\r\n\r\n" for e in events
                ) + "data: [DONE]\r\n\r\n"
                body = text.encode()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
                             b"Transfer-Encoding: chunked\r\n\r\n")
                for part in (body[:41], body[41:62], body[62:]):
                    writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
                writer.write(b"0\r\n\r\n")
            else:
                responses = {
                    "/version": json.dumps({"version": version}),
                    "/v1/models": json.dumps({"data": [{"id": MODEL, "max_model_len": 4096}]}),
                    "/metrics": "vllm:num_preemptions_total 12\n",
                }
                body = responses[path].encode()
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        plan = single()
        plan["deployment"]["prefix_cache"] = "isolated"
        expected = await replay(plan, Scripted(*events), "fixture", asyncio.Event())
        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            service = Service(server.sockets[0].getsockname()[1], 4096)
            for run_id in ("first", "second"):
                raw = await replay(plan, service, run_id, asyncio.Event())
                self.assertNotIn("SENSITIVE", json.dumps(raw))
                self.assertEqual(raw["requests"][0]["output_sha256"],
                                 expected["requests"][0]["output_sha256"])
                self.assertEqual(summarize(raw)["preemption_count"], 0)
                for key in ("ttft_samples", "tpot_samples", "itl_samples", "output_tokens",
                            "successful_requests"):
                    self.assertEqual(summarize(raw)[key], summarize(expected)[key])
            self.assertEqual([p["cache_salt"] for p in received], ["first", "second"])
            self.assertTrue(received[0]["return_token_ids"])
            self.assertTrue(received[0]["stream_options"]["include_usage"])
            self.assertEqual(received[0]["prompt"], plan["requests"][0]["prompt_ids"])
            self.assertFalse(received[0]["add_special_tokens"])
            self.assertEqual(received[0]["temperature"], 0)
            version = "wrong"
            blocked = await replay(plan, service, "wrong", asyncio.Event())
            self.assertEqual(blocked["problem"], "service_preflight")
            self.assertIsNone(summarize(blocked)["output_tok_s"])
            self.assertEqual(len(received), 2)
