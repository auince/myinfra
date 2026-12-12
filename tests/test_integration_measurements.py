"""CPU only. All substituted events, process receipts and timing controls are test fixtures."""

import asyncio
from copy import deepcopy
from itertools import count
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from agent_framework.core import ArtifactRegistry
from agent_framework.integration.measurements import create_backend, validate_launch, validate_observation
from agent_framework.integration.measurements.validation import launch_gaps, observation_gaps
from agent_framework.schemas import canonical_digest, validate_benchmark_result, validate_workload_spec

ROOT = Path(__file__).resolve().parents[1]
HAS_TIMING = (ROOT / "agent_framework/bench/timing.py").is_file()
if HAS_TIMING:
    from agent_framework.bench import timing
    from agent_framework.bench.telemetry import TelemetryAdapter
    from agent_framework.integration.measurements import offline, pilots
    from agent_framework.integration.measurements.screen import screen_timing
    from agent_framework.pilots.grpo_baseline import provenance
    from agent_framework.pilots.vllm_baseline import binding, freeze, service
    from tests.test_bench_timing import example as synthetic_controls
    from tests.test_vllm_baseline import deployment_fixture


# Only missing or ineligible inputs. No successful site approval or job is simulated.
class HostBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.identity = dict(task_id="task", run_id="run", attempt_id="attempt")
        self.args = dict(request_id="request", workload_id="workload",
                         revision_id="revision", build_id="build")
        self.snapshot = dict(revision_id=self.args["revision_id"], repos=[])
        self.expected = {**self.identity, **self.args, **self.snapshot, "proof_id": "proof",
                         "operation": "time", "baseline_id": None, "timing_id": None, "final": False}
        self.unready = dict(version="source-runtime-live/v1", status="checks_only",
                            source_ready=dict(train=False, infer=False), contract=dict(approved=False))

    def test_no_permit_or_job_from_readiness_or_local_projection(self):
        original = deepcopy((self.expected, self.unready))
        gaps = launch_gaps(self.expected, self.unready)
        for field in ("checks_only", "source_ready.infer", "source_ready.train",
                      "contract.approved", "contract.site_attestation",
                      "contract.workload_sha256", "contract.build_sha256"):
            self.assertIn(field, gaps)
        for missing in (None, {}, self.unready, {"kind": "local_exercise"}):
            self.assertIs(validate_launch(self.expected, missing), False)
            self.assertIs(validate_observation(self.expected, missing, None), False)
        self.assertEqual((self.expected, self.unready), original)

    def test_no_promotion_from_a_receipt_or_a_different_run(self):
        header = dict(self.expected, evidence_id="id", registered=True, process_verified=True)
        self.assertIs(validate_observation(self.expected, self.unready, header), False)
        self.assertIn("unsupported_observation", observation_gaps(self.expected, self.unready, header))
        for key in ("task_id", "run_id", "attempt_id", "revision_id", "build_id",
                    "proof_id", "workload_id", "request_id"):
            other = dict(header, **{key: "different"})
            self.assertIn("record.expected", observation_gaps(self.expected, self.unready, other))
        self.assertIs(validate_launch(dict(self.expected, operation="check"), self.unready), False)

    def test_missing_executor_writes_nothing(self):
        with TemporaryDirectory() as root:
            backend = create_backend(dict(self.identity, state_dir=root))
            for args in (self.args, dict(self.args, approval=self.unready, process_verified=True)):
                result = backend.call("bench_run", args)
                self.assertIs(result["ok"], False)
                self.assertEqual(result["error"]["code"], "unavailable")
            self.assertEqual(list(Path(root).iterdir()), [])

    @unittest.skipUnless((ROOT / "agent_framework/optimizer_tools/evaluation.py").is_file(),
                         "requires #34 evaluation")
    def test_shared_time_stops_before_execution_and_inspection(self):
        from agent_framework.optimizer_tools.evaluation import Adapters, measure
        from agent_framework.optimizer_tools.journal import Journal

        inspector = Mock(spec=["authorize", "inspect"])
        inspector.authorize.side_effect = lambda expected: validate_launch(expected, self.unready)
        measurement = Mock(spec=["call"])
        with TemporaryDirectory() as root:
            config = dict(self.identity, state_dir=root, repos={}, runtime={},
                          workload_ids=[self.args["workload_id"]])
            journal = Journal(config)
            with journal.session() as db:
                journal.bind(db, config)
                reply = measure(db, Adapters(inspector=inspector, measurement=measurement),
                                journal.identity, self.snapshot, {"proof": "proof", "generation": 1},
                                "bench_run", self.args, config["repos"], lambda: False)
                self.assertEqual(db.execute("SELECT count(*) FROM evidence").fetchone()[0], 0)
        inspector.authorize.assert_called_once_with(self.expected)
        self.assertEqual(reply["error"]["code"], "unavailable")
        measurement.call.assert_not_called()
        inspector.inspect.assert_not_called()


@unittest.skipUnless(HAS_TIMING, "requires the archived pilot and timing deliveries")
class LocalCase(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.task = "fixture-task"

    def train(self):
        return next(pilots.training(self.task, self.root / "train"))

    def infer(self):
        return asyncio.run(pilots.inference(self.task, clock=count(0, 1000000).__next__))


class IntegrationTests(LocalCase):
    def test_both_pilots_reach_the_same_gate_and_strict_registry_without_monitor(self):
        out = self.root / "run"
        with (patch.object(timing, "assess", wraps=timing.assess) as assess,
              patch.object(timing, "benchmark_fragment", wraps=timing.benchmark_fragment) as fragment,
              patch("asyncio.open_connection", side_effect=AssertionError),
              patch.object(TelemetryAdapter, "start", side_effect=AssertionError)):
            summary = offline.demo(out)
        self.assertEqual(json.loads((out / "summary.json").read_bytes()), summary)
        self.assertFalse(summary["monitoring"])
        self.assertEqual((assess.call_count, fragment.call_count), (5, 5))
        db = ArtifactRegistry(out / "registry")
        self.assertEqual(len(db.list_benchmark_results()), 5)
        for item, call in zip(summary["runs"], assess.call_args_list, strict=True):
            plan, run = call.args
            doc = db.get_benchmark_result(item["run_id"])
            validate_benchmark_result(doc, kind=item["kind"])
            ref = item["evidence_id"]
            self.assertTrue(db.verify_artifact(ref))
            saved = json.loads(Path(db.get_artifact(ref)["path"]).read_bytes())
            self.assertEqual((plan, run), (saved["plan"], saved["run"]))
            self.assertEqual(item["sha256"], canonical_digest(saved))
            self.assertEqual(doc["task_id"], summary["task_id"])
            self.assertEqual(run["workload_sha256"], plan["workload_sha256"])
            self.assertEqual(run["declared"]["build_ids"], doc["provenance"]["build_ids"])
            self.assertEqual(doc["resource_usage"]["timing"], item["timing"])
            self.assertEqual(doc["memory_by_gpu_mib"], saved["pilot"]["draft"]["memory_by_gpu_mib"])
            self.assertFalse(item["judge"]["final_mode"])
            self.assertIsNone(item["timing"]["speedup"])
            self.assertEqual(item["formal"], "blocked")
            self.assertEqual(item["status"], "invalid")
            check = item["timing"]["runs"]["single"]
            self.assertIn("counters", check["missing"])
            self.assertIn("ranks", check["missing"])
            self.assertIn("entry_sha256", check["missing"])
            self.assertNotIn("quantized", run)
            if item["kind"] == "inference":
                collector = doc["provenance"]["collector_versions"]
                self.assertEqual(collector["commit"], "f675c8f7261d65e78415652f4b11dde81cbe2775")
                self.assertEqual(collector["source_sha256"], pilots.VLLM_PY_DIGEST)
                self.assertEqual(collector["origin"], "pinned_archive")
                self.assertEqual(run["declared"]["git_commits"]["myinfra"], collector["commit"])
                self.assertEqual(item["metrics"]["output_tokens"], 6)
                self.assertEqual(item["request_counts"]["offered_requests"], 3)
                self.assertIsNone(run["source_binding"])
                self.assertTrue(item["pair"]["complete"])
                self.assertEqual(item["windows"], [item["metrics"]["output_tok_s"]])
                self.assertIn("invalid_windows", check["invalid"])
                self.assertIn("slo_passed", check["missing"])
                self.assertNotIn("prompt_ids", json.dumps(saved))
            else:
                self.assertIsNone(run["source_receipts"])
                self.assertEqual(item["execution_status"], "succeeded")
                self.assertEqual(item["metrics"]["loss_completion_tokens"], 8)
                self.assertEqual(item["metrics"]["wall_s"], 6)
                self.assertEqual(item["metrics"]["effective_completion_tok_s"], 8 / 6)
                self.assertEqual(item["windows"], [2, 1])
                self.assertIn("window_spread", check["invalid"])
                self.assertNotEqual(check["mean"], item["metrics"]["effective_completion_tok_s"])
        sync, asynchronous, centered = summary["runs"][2:]
        self.assertEqual([r["arm"] for r in (sync, asynchronous, centered)],
                         ["sync", "async", "centered"])
        self.assertEqual(sync["plan"]["workload_sha256"], asynchronous["plan"]["workload_sha256"])
        self.assertNotEqual(sync["plan"]["workload_sha256"], centered["plan"]["workload_sha256"])
        comparison = db.compare_runs(sync["run_id"], asynchronous["run_id"])
        self.assertFalse(comparison["comparable"])
        self.assertIsNone(comparison["training"]["effective_completion_tok_s"]["speedup"])

    def test_reject_changed_collector_before_replay(self):
        original = Path.read_bytes
        target = Path(freeze.__file__)

        def changed(path):
            data = original(path)
            return data + b"\n# changed\n" if path == target else data

        with (patch.object(Path, "read_bytes", changed),
              patch.object(pilots.replay, "replay", side_effect=AssertionError) as replay,
              self.assertRaisesRegex(ValueError, "pinned delivery")):
            self.infer()
        replay.assert_not_called()

    def test_reject_previous_collector_digest(self):
        previous = "2858160fde68e36d1cbdcfb1f51122e69f45280388a930067fd7ccb02e694ff3"
        with (patch.object(pilots, "canonical_digest", return_value=previous),
              self.assertRaisesRegex(ValueError, "pinned delivery")):
            pilots._collector()

    def test_no_overwrite_or_shared_state(self):
        out = self.root / "a"
        a = offline.demo(out)
        with self.assertRaises(FileExistsError):
            offline.demo(out)
        b = offline.demo(self.root / "b")
        self.assertNotEqual(a["task_id"], b["task_id"])
        other = ArtifactRegistry(self.root / "b" / "registry")
        for row in a["runs"]:
            self.assertIsNone(other.get_artifact(row["evidence_id"]))

    def test_replay_is_idempotent_and_tampering_blocks_reopen(self):
        db = ArtifactRegistry(self.root / "ledger")
        for sample in (self.train(), self.infer()[0]):
            receipt = offline.register(db, self.task, sample)
            again = ArtifactRegistry(db.root_dir)
            with patch.object(again, "put_artifact", side_effect=AssertionError):
                self.assertEqual(offline.register(again, self.task, sample), receipt)
            verified = offline.verify(again, self.task, receipt)
            with self.assertRaises(ValueError):
                offline.verify(again, "other", receipt)
            with self.assertRaises(ValueError):
                offline.verify(again, self.task, dict(receipt, digest="f" * 64))
            Path(db.get_artifact(verified["evidence_id"])["path"]).write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "corrupt"):
                offline.verify(again, self.task, receipt)
            with self.assertRaises(ValueError):
                offline.register(again, self.task, sample)
        self.assertEqual(len(db.list_benchmark_results()), 2)

    def test_reject_drift_wrong_task_version_and_forged_final(self):
        db = ArtifactRegistry(self.root / "ledger")
        infer, train = self.infer()[0], self.train()
        with self.assertRaises(ValueError):
            offline.register(db, "other", train)
        for sample, path in (
            (infer, ("raw", "timing_input", "counts", "zero_token_requests")),
            (infer, ("draft", "provenance", "workload_sha256")),
            (train, ("updates", "steps", 0, "loss_completion_tokens")),
            (train, ("draft", "training", "loss_completion_tokens")),
            (train, ("draft", "provenance", "build_ids")),
            (train, ("draft", "judge", "final_mode")),
        ):
            wrong = deepcopy(sample)
            field = wrong["payload"]
            for key in path[:-1]:
                field = field[key]
            field[path[-1]] = 99
            with self.subTest(path=path), self.assertRaises(ValueError):
                offline.register(db, self.task, wrong)
        with patch.object(pilots, "VLLM_PY_DIGEST", "0" * 64), self.assertRaises(ValueError):
            self.infer()
        forged = deepcopy(train["payload"])
        forged["draft"]["judge"].update(final_mode=True, verdict="PASS")
        with self.assertRaisesRegex(ValueError, "acceptance claim"):
            offline.register(db, self.task, pilots._sample(self.task, **forged))
        self.assertFalse(db.list_benchmark_results())

    def test_injected_clocks_and_sampler_keep_timing_independent(self):
        sample = self.infer()[0]
        raw = sample["payload"]["raw"]
        self.assertEqual(raw["clock"], "fixture_ns")
        db = ArtifactRegistry(self.root / "ledger")
        reference = offline.register(db, self.task, sample)
        clock = Mock(return_value=0.)
        adapter = TelemetryAdapter(["test-only"], sampler=lambda _: {"power_w": 3},
                                   clock=clock, interval_s=60)
        adapter.discover(path=self.root / "missing")
        with adapter:
            clock.return_value = 2.
        second = ArtifactRegistry(self.root / "with-telemetry")
        receipt = offline.register(second, self.task, sample, telemetry=adapter)
        usage = second.get_benchmark_result(receipt["run_id"])["resource_usage"]
        self.assertEqual(usage["telemetry"]["source"], "injected")
        self.assertEqual(usage["telemetry"]["energy_j"], 6)
        self.assertEqual(usage["timing"], offline.verify(db, self.task, reference)["timing"])
        with self.assertRaisesRegex(ValueError, "conflicting"):
            offline.register(db, self.task, sample, telemetry=adapter)

    def test_synthetic_zero_timeout_and_unknown_are_distinct(self):
        async def stream(_, payload):
            if payload["max_tokens"] == 1:
                yield {"choices": [{"index": 0, "finish_reason": "stop", "token_ids": []}]}
                yield {"choices": [], "usage": {"completion_tokens": 0, "prompt_tokens": 4}}
            elif payload["max_tokens"] == 2:
                raise TimeoutError
            else:
                async for event in original(_, payload):
                    yield event

        original = service.Demo.stream
        with patch.object(service.Demo, "stream", stream):
            sample = self.infer()[0]
        db = ArtifactRegistry(self.root / "ledger")
        observed = offline.verify(db, self.task, offline.register(db, self.task, sample))
        section = observed["metrics"]
        self.assertEqual([section[k + "_requests"] for k in
                          ("successful", "failed", "timed_out", "zero_token", "unknown_token")],
                         [1, 1, 1, 1, 1])
        self.assertIsNone(observed["request_counts"])
        self.assertEqual(observed["pilot_status"], "failed_retryable")
        self.assertIsNone(observed["timing"]["speedup"])

    def test_confirmed_zero_and_pilot_count_disagreement(self):
        original = service.Demo.stream

        async def one_zero(instance, payload):
            if payload["max_tokens"] == 1:
                yield {"choices": [{"index": 0, "finish_reason": "stop", "token_ids": []}]}
                yield {"choices": [], "usage": {"completion_tokens": 0, "prompt_tokens": 4}}
            else:
                async for event in original(instance, payload):
                    yield event

        with patch.object(service.Demo, "stream", one_zero):
            sample = self.infer()[0]
        _, _, _, run = pilots.inputs(sample, self.task)
        counts = run["request_counts"]
        self.assertEqual(counts["zero_token_requests"], 1)
        self.assertEqual(counts["failed_requests"], 1)
        self.assertEqual(counts["successful_requests"], 2)
        summarize = pilots.metrics.summarize
        with patch.object(pilots.metrics, "summarize",
                          lambda raw: dict(summarize(raw), zero_token_requests=1)):
            drift = self.infer()[0]
        with self.assertRaisesRegex(ValueError, "count drift"):
            pilots.inputs(drift, self.task)

    def test_synthetic_loss_mask_drift_reaches_pilot_and_cannot_score(self):
        original = pilots.example.example_rows

        def fewer(plan):
            rows = original(plan)
            for record in rows[1]["completions"]:
                record["loss_mask"][1] = 0
            return rows

        with patch.object(pilots.example, "example_rows", fewer):
            trial = self.train()
        _, _, _, run = pilots.inputs(trial, self.task)
        self.assertIn("token_budget_mismatch", run["incomplete"])
        self.assertEqual(run["training"]["loss_completion_tokens"], 6)
        self.assertIsNone(run["training"]["effective_completion_tok_s"])
        db = ArtifactRegistry(self.root / "ledger")
        result = offline.verify(db, self.task, offline.register(db, self.task, trial))
        self.assertEqual(result["pilot_status"], "invalid")
        self.assertEqual(result["formal"], "blocked")


class SyntheticBoundaryTests(LocalCase):
    """Isolated proof-shape negative controls only. No site evidence enters a registry."""

    def test_service_proof_is_scoped_to_task_build_and_process(self):
        plan, site, proof = deployment_fixture(self.root)
        prepared = freeze.prepare(plan)
        proof_file = self.root / "proof.json"

        def bind(task, path):
            binding.bind_source(prepared, site["target"], task, self.root / "site.json", path)

        with self.assertRaises(ValueError):
            bind(site["task_id"], None)
        with self.assertRaises(ValueError):
            bind("another-task", proof_file)
        for field in ("service_process_sha256", "build_sha256", "commit"):
            altered = deepcopy(proof)
            altered["packages"]["torch"][field] = "wrong"
            proof_file.write_text(json.dumps(altered))
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "loaded framework"):
                bind(site["task_id"], proof_file)

    def test_missing_training_source_lock_receipts_wrong_process_or_build(self):
        plan = self.train()["payload"]["frozen"]
        self.assertIsNone(provenance.bind_processes(plan, "test", "attempt", None))
        plan["data_kind"] = "replay"
        with self.assertRaisesRegex(ValueError, "source_lock"):
            provenance.bind_processes(plan, "test", "attempt", None)
        inputs = plan["spec"]["task_profile"]["inputs"]
        frameworks = {
            name: {"source_root": str(self.root / name),
                   "commit": plan["git_commits"].get(name, "1" * 40),
                   "build_sha256": inputs["sha256"]["rollout_build"]}
            for name in ("trl", "torch", "vllm")
        }
        slots = ("trainer:0", "trainer:1", "rollout:0")
        inputs["source_lock"] = {"frameworks": frameworks,
                                 "processes": {k: list(frameworks) for k in slots}}
        receipts = {
            name: dict(process_id=name, verified=True, proof_sha256="0" * 64, run_id="test",
                       attempt_id="attempt", binding_sha256=canonical_digest(plan),
                       frameworks=deepcopy(frameworks))
            for name in slots
        }
        with self.assertRaisesRegex(ValueError, "missing or unexpected"):
            provenance.bind_processes(plan, "test", "attempt", None)
        for field, value in (("process_id", "trainer:0"), ("attempt_id", "stale"),
                             ("frameworks", {})):
            wrong = deepcopy(receipts)
            wrong["rollout:0"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                provenance.bind_processes(plan, "test", "attempt", wrong)
        # The pilot only sees unique slot IDs. A different unique PID requires a trusted verifier.
        receipts["trainer:0"]["process_id"] = "different-process"
        self.assertEqual(provenance.bind_processes(plan, "test", "attempt", receipts),
                         canonical_digest(receipts))
        backend = create_backend(dict(task_id=self.task, run_id="test", attempt_id="attempt",
                                      state_dir=str(self.root)))
        self.assertEqual(backend.call("bench_run", {"receipts": receipts})["error"]["code"],
                         "unavailable")

    def test_no_live_path_or_fast_check_can_authorize_final(self):
        context = dict(task_id=self.task, run_id="r", attempt_id="a", state_dir=str(self.root))
        backend = create_backend(context)
        for tool in ("profile_run", "bench_run", "check_run", "compare_runs"):
            for extra in ({}, {"task_id": "other", "verified": True, "verdict": "PASS",
                               "final_mode": True, "proof_id": "fabricated"}):
                result = backend.call(tool, dict(request_id="test", revision_id="r",
                                                 workload_id="w", build_id="b", **extra))
                self.assertFalse(result["ok"])
                self.assertEqual(result["error"]["code"], "unavailable")
        self.assertFalse(list(self.root.iterdir()))
        with self.assertRaises(ValueError):
            create_backend(dict(context, state_dir="relative"))


class SyntheticScreenTests(LocalCase):
    """Controlled time and quality examples only. Never feed these to B0."""

    def setUp(self):
        super().setUp()
        spec, self.plan, self.observation = synthetic_controls("inference")
        spec.update(timing_boundary="fixture_time_s",
                    primary_metric={"name": "time_s", "higher_is_better": False})
        self.observation["workload_sha256"] = canonical_digest(validate_workload_spec(spec))
        self.plan.update(task_id=self.task, higher_is_better=False, timing_boundary=spec["timing_boundary"],
                         workload_sha256=self.observation["workload_sha256"], replay_ref=spec["replay_ref"])

    def row(self, label, elapsed):
        identity = dict(task_id=self.task, run_id=label, attempt_id="A1", revision_id="rev-" + label,
                        build_id="build-" + label, timing_boundary=self.plan["timing_boundary"],
                        replay_ref=self.plan["replay_ref"])
        run = dict(deepcopy(self.observation), **identity, windows=[elapsed] * 3)
        run["inference"]["window_s"] = elapsed
        return dict(identity, run=run, resource_usage=None)

    def screen(self, candidate):
        return screen_timing(self.plan, original=self.row("initial", 100),
                             best=self.row("round1", 80), candidate=candidate)

    def test_original_100_best_80_candidate_90(self):
        report = self.screen(self.row("round2", 90))
        comparisons = report["relative_to"]
        self.assertEqual(comparisons["original"]["comparison"]["verdict"], "benefit")
        self.assertEqual(comparisons["best"]["comparison"]["verdict"], "no_benefit")
        self.assertEqual(report["formal"], "blocked")
        self.assertEqual([r["build_id"] for r in report["roles"].values()],
                         ["build-initial", "build-round1", "build-round2"])

    def test_faster_but_wrong_and_correct_without_benefit(self):
        # The two recorded outputs supply an actual pilot equality check, not a numerical tier.
        exact = asyncio.run(pilots.inference(self.task))[0]["payload"]
        self.assertEqual(exact["pair"]["greedy_exact_match_rate"], 1)
        correct = self.screen(dict(self.row("same", 100), pilot=exact["pair"]))
        self.assertEqual(correct["relative_to"]["original"]["comparison"]["verdict"], "no_benefit")
        original = service.Demo.stream
        altered = False

        async def wrong_token(instance, payload):
            nonlocal altered
            async for event in original(instance, payload):
                if not altered and payload["max_tokens"] == 3 and event["choices"]:
                    event["choices"][0]["token_ids"] = [999]
                    altered = True
                yield event

        with patch.object(service.Demo, "stream", wrong_token):
            wrong = asyncio.run(pilots.inference(self.task))[0]
        pair = wrong["payload"]["pair"]
        self.assertTrue(pair["complete"])
        self.assertEqual(pair["different_ordinals"], [0])
        db = ArtifactRegistry(self.root / "ledger")
        recorded = offline.verify(db, self.task, offline.register(db, self.task, wrong))
        self.assertEqual(recorded["pilot_status"], "invalid")
        self.assertFalse(recorded["judge"]["final_mode"])
        faster = self.screen(dict(self.row("wrong", 70), pilot=pair))
        decision = faster["relative_to"]["original"]["comparison"]
        self.assertEqual(faster["roles"]["candidate"]["run"]["status"], "succeeded")
        self.assertEqual(decision["verdict"], "benefit")
        self.assertFalse(timing.benchmark_fragment(decision)["judge"]["final_mode"])
        self.assertEqual(faster["formal"], "blocked")

    def test_missing_evidence_wrong_precision_and_execution_failure(self):
        for changes, expected in (({"counters": None}, "blocked"), ({"windows": []}, "INVALID"),
                                  ({"quantized": True}, "INVALID"),
                                  ({"status": "failed_retryable"}, "INVALID")):
            candidate = self.row("negative", 70)
            candidate["run"].update(changes)
            outcome = self.screen(candidate)
            with self.subTest(changes=changes):
                self.assertEqual(outcome["relative_to"]["original"]["comparison"]["verdict"],
                                 expected)
                self.assertEqual(outcome["roles"]["candidate"]["run"]["status"],
                                 changes.get("status", "succeeded"))
        for field in ("task_id", "revision_id", "build_id", "timing_boundary"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.screen(dict(self.row("unbound", 70), **{field: "other"}))
