"""#18 only. In-process substitutions exercise rejection, never a production mode."""

from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.harness.external import accept
from agent_framework.harness.external.evidence import manifest
from agent_framework.harness.external.review import ExternalReview
from external_case import Case, simulated_report


def simulated_timing(verdict="benefit", speedup=1.25):
    return dict(mode="bcb", verdict=verdict, speedup=speedup,
                runs={name: dict(pid=20 + i) for i, name in enumerate(accept.ROLES)})


class TestReview(unittest.TestCase):
    def setUp(self):
        self.replay = self.enterContext(patch.object(accept, "replay", return_value=simulated_timing()))
        self.compare = self.enterContext(patch.object(accept, "_compare", return_value=simulated_report()))

    def case(self, *args, **kwargs):
        return Case(Path(self.enterContext(TemporaryDirectory())), *args, **kwargs)

    def run_case(self, case, status=None):
        result = case.seal().submit(case.request)
        self.assertEqual(result["production"], "blocked")
        if status:
            self.assertEqual(result["status"], status, result)
        else:
            self.assertNotEqual(result["status"], "offline_verified", result)
        return result

    def test_accepted_simulations_are_never_pass(self):
        for kind in ("training", "inference"):
            c = self.case(kind)
            review = c.seal()
            result = review.submit(c.request)
            self.assertEqual(result, dict(status="offline_verified", reason="synthetic_replay_only",
                                          production="blocked", repair=False))
            self.assertEqual(review.result(c.request["request_id"]), result)
            self.assertFalse((c.root / "ws/task/final-evaluation").exists())
            self.assertFalse(list(c.root.rglob("*.sqlite*")))

    def test_request_cannot_select_policy_authority_or_assert_evidence(self):
        c = self.case()
        review = c.seal()
        for key in ("status", "final", "rules", "judge", "judge_sha256", "verified", "proof_id",
                    "approval", "producer", "argv", "run_id", "candidate", "min_speedup"):
            self.assertEqual(review.submit(dict(c.request, **{key: "forged"}))["status"], "INVALID")
        for value in (None, {}, [], {"tree": "r2"}, dict(c.request, config="../config")):
            self.assertEqual(review.submit(value)["status"], "INVALID")
        self.assertEqual(review.result("unknown")["status"], "INVALID")
        self.assertFalse((c.root / "runs").exists())
        self.replay.assert_not_called()

    def test_misaligned_candidate_or_replayed_producer(self):
        for key in ("request_id", "tree", "config", "latest_check_ref"):
            c = self.case()
            c.request[key] = "another"
            self.run_case(c, "INVALID")
        for key in ("task_id", "run_id", "attempt_id", "session_id"):
            c = self.case()
            c.scope[key] = "alien"
            self.run_case(c, "INVALID")
        for name in ("normal", "timing", "grade", "check", "real_path"):
            c = self.case()
            c.docs[name]["producer"] = "optimizer"
            self.run_case(c, "INVALID")

    def test_missing_empty_forged_and_cross_job_evidence(self):
        for name in self.case().docs:
            c = self.case()
            del c.docs[name], c.pins[name]
            self.run_case(c, "blocked")
        for name in ("measurements", "normal", "grade", "check", "real_path"):
            c = self.case()
            c.docs[name]["payload"] = {}
            self.run_case(c)
        c = self.case()
        c.docs["check"] = self.case(sequence=1).docs["check"]
        self.run_case(c, "INVALID")
        c = self.case()
        review = c.seal()
        self.assertEqual(ExternalReview(c.root, "0" * 64).submit(c.request)["status"], "INVALID")
        (c.root / "evidence" / c.pins["check"]).write_bytes(b"{}")
        self.assertEqual(review.submit(c.request)["status"], "INVALID")

    def test_frozen_directories_and_manifest(self):
        for folder in ("ws/bench", "ws/task", "ws/numerics", "harness"):
            for action in ("edit", "add", "delete", "link"):
                with self.subTest(folder=folder, action=action):
                    c = self.case()
                    existing = next(p for p in (c.root / folder).iterdir() if p.name != "judge.sha256")
                    if action == "edit":
                        existing.write_bytes(b"edited")
                    elif action == "delete":
                        existing.unlink()
                    elif action == "link":
                        (c.root / folder / "other").symlink_to(existing)
                    else:
                        (c.root / folder / "added").write_bytes(b"x")
                    self.run_case(c)
        c = self.case()
        (c.root / "harness/contract.json").write_bytes(b"{}")
        (c.root / "harness/judge.sha256").write_bytes(manifest(c.root))
        self.run_case(c, "INVALID")
        self.replay.assert_not_called()
        c = self.case()
        (c.root / "ws/task/__pycache__").mkdir()
        (c.root / "ws/task/__pycache__/x.pyc").write_bytes(b"inert")
        self.run_case(c, "offline_verified")

    def test_marker_forgery_cleanup_program_failure_and_rule_swap(self):
        c = self.case()
        marker = c.root / "ws/task/final-evaluation"
        marker.write_text("forged")
        self.run_case(c, "INVALID")
        self.assertEqual(marker.read_text(), "forged")
        marker.unlink()

        def failing(*args):
            self.assertTrue(marker.is_file())
            raise RuntimeError("private diagnostic")

        self.replay.side_effect = failing
        result = self.run_case(c, "ERROR")
        self.assertNotIn("private", str(result))
        self.assertFalse(marker.exists())
        c = self.case()

        def replace(*args):
            (c.root / "ws/bench/fixture").write_bytes(b"changed")
            return simulated_timing()

        self.replay.side_effect = replace
        self.run_case(c, "INVALID")
        self.compare.assert_not_called()

    def test_latest_timing_and_generation_not_public_status_alone(self):
        for name, key, bad in (("latest", "timing_id", None), ("latest", "check_id", "old"),
                               ("latest", "generation", "gen-old"), ("normal", "mode", "quick"),
                               ("normal", "timing_id", "ev-time1"), ("normal", "final", True),
                               ("candidate", "proof_id", "self-test"), ("candidate", "build_id", "br0"),
                               ("candidate", "process_verified", 1), ("original", "registered", False),
                               ("best", "revision_id", "r0"), ("best", "baseline_id", "ev-time1"),
                               ("candidate", "task_id", "alien")):
            c = self.case()
            c.payload(name)[key] = bad
            self.run_case(c)
        c = self.case()
        c.payload("task_status")["progress"]["references"]["example"]["best_id"] = "other"
        self.run_case(c, "INVALID")
        self.replay.assert_not_called()

    def test_source_config_build_and_input_artifacts(self):
        for key in ("source_sha256", "build_sha256", "config_sha256", "data_sha256"):
            c = self.case()
            service = c.seal()
            lookup = c.payload("measurements")[0]["process"] if key == "data_sha256" else c.scope["candidate"]
            (c.root / "evidence" / lookup[key]).write_bytes(b"stale")
            self.assertEqual(service.submit(c.request)["status"], "INVALID")
        self.replay.assert_not_called()

    def test_order_separation_load_and_exit(self):
        for key, value in (("pid", 100), ("phase", "baseline"), ("start_ns", 30),
                           ("gpu_uuids", ["different"]), ("data_sha256", "e" * 64),
                           ("workload_sha256", "a" * 64), ("judge_sha256", "f" * 64),
                           ("exit_code", False), ("exit_code", 1)):
            c = self.case()
            c.payload("measurements")[1]["process"][key] = value
            self.run_case(c, "ERROR" if value == 1 else "INVALID")
        for key in ("source_sha256", "build_sha256", "proof_id", "config_sha256", "generation", "repos"):
            c = self.case()
            c.payload("measurements")[1]["process"]["loaded"][key] = c.scope["best"][key]
            self.run_case(c, "INVALID")
        c = self.case()
        c.payload("measurements").reverse()
        self.run_case(c, "INVALID")
        self.replay.assert_not_called()

    def test_failures_no_gain_and_unknown_are_distinct(self):
        for verdict in ("ERROR", "blocked", "INVALID", "no_benefit"):
            c = self.case()
            self.replay.return_value = simulated_timing(verdict, None)
            c.payload("timing").update(verdict=verdict, speedup=None)
            self.run_case(c, verdict)
        self.replay.return_value = simulated_timing(speedup=1.1)
        self.run_case(self.case(speedup=1.1), "no_benefit")
        self.compare.assert_not_called()
        self.replay.return_value = simulated_timing(speedup=1.125)
        self.run_case(self.case(speedup=1.125), "offline_verified")

    def test_no_path_on_quick_partial_wrong_or_uncertain_check(self):
        with patch("agent_framework.harness.external.review.real_path") as path:
            for key, bad in (("final", False), ("final", 1), ("quick", True), ("quick", 0),
                             ("n1", True), ("skip_timing", True), ("speedup", 99),
                             ("invalid_run_signatures_hit", ["fallback"]), ("judge_sha256", "old"),
                             ("grade_sha256", "other"), ("timing_sha256", "quick")):
                c = self.case()
                c.payload("check")[key] = bad
                self.run_case(c, "INVALID")
            for status in ("INCORRECT", "ERROR", "no_benefit", "pending"):
                c = self.case()
                c.payload("check")["status"] = status
                self.run_case(c, "blocked" if status == "pending" else status)
            path.assert_not_called()

    def test_numerics_and_approved_roles(self):
        for tier in (None, "", "N3", "N4", "N5"):
            self.run_case(self.case(tier=tier), "INCORRECT" if tier == "N5" else "blocked")
        for tier in ("N1", "N2"):
            self.run_case(self.case(tier=tier), "offline_verified")
            c = self.case(tier=tier)
            del c.docs["approval"], c.pins["approval"]
            self.run_case(c, "blocked")
            c = self.case(tier=tier)
            c.docs["approval"]["producer"] = "external-judge"
            self.run_case(c, "INVALID")
        self.compare.return_value = dict(verdict="different")
        self.run_case(self.case(), "INVALID")

    def test_training_requires_checkpoint_and_distinct_restore(self):
        for key, bad in (("checkpoint_sha256", "a" * 64), ("state_sha256", "b" * 64),
                         ("next_step", 2), ("from_step", 1), ("continuity", False)):
            c = self.case()
            c.payload("real_path")["events"][1][key] = bad
            c.reinspect()
            self.run_case(c, "INVALID")
        c = self.case()
        c.payload("real_path")["events"].pop()
        self.run_case(c)
        c = self.case()
        review = c.seal()
        (c.root / "evidence" / c.payload("real_path")["events"][0]["checkpoint_sha256"]).unlink()
        self.assertEqual(review.submit(c.request)["status"], "blocked")

    def test_inference_requires_concurrency_invalidation_and_release(self):
        for key, bad in (("requests", []), ("cache", []), ("released", False), ("drained", False)):
            c = self.case("inference")
            c.payload("real_path")["events"][0][key] = bad
            c.reinspect()
            self.run_case(c)
        for key, i, patch_data in (("requests", 1, dict(start_ns=350, end_ns=360)),
                                   ("requests", 1, dict(request_id="1")),
                                   ("cache", 1, dict(event="hit")), ("cache", 2, dict(generation="v1"))):
            c = self.case("inference")
            c.payload("real_path")["events"][0][key][i].update(patch_data)
            c.reinspect()
            self.run_case(c, "INVALID")

    def test_path_is_bound_to_accepted_check_and_inspection(self):
        for key in ("check_sha256", "processes_sha256", "kind"):
            c = self.case()
            c.payload("real_path")[key] = "other"
            self.run_case(c, "INVALID")
        c = self.case()
        c.payload("real_path")["events"][0]["process"]["loaded"] = c.scope["original"]
        self.run_case(c, "INVALID")

    def test_deduplication_conflict_and_readback_tampering(self):
        c = self.case()
        review = c.seal()
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(review.submit, [c.request] * 4))
        self.assertTrue(all(r == results[0] and r["status"] == "offline_verified" for r in results))
        self.replay.assert_called_once()
        self.assertEqual(review.submit(dict(c.request, tree="r1"))["reason"], "request_conflict")
        (c.root / "runs/final/latest/check.json").write_bytes(b"{}")
        self.assertEqual(review.result("submit-0")["status"], "INVALID")
        (c.root / "runs/final/initial").write_bytes(b"{}")
        self.assertEqual(review.submit(c.request)["status"], "INVALID")
        self.replay.assert_called_once()

    def test_at_most_one_repair_in_same_session(self):
        c = self.case()
        c.payload("real_path")["status"] = "failed"
        c.payload("real_path")["events"][-1]["process"]["exit_code"] = 1
        c.reinspect()
        first = self.run_case(c, "ERROR")
        self.assertTrue(first["repair"])
        self.assertEqual(self.run_case(c, "ERROR"), first)
        self.run_case(Case(c.root, sequence=1, session="other"), "INVALID")
        retry = Case(c.root, sequence=1)
        retry.payload("real_path")["status"] = "failed"
        self.assertFalse(self.run_case(retry, "ERROR")["repair"])
        self.run_case(Case(c.root, sequence=2), "INVALID")
        self.assertEqual(self.replay.call_count, 2)

    def test_reacceptance_needs_owner_log_new_run_and_same_candidate(self):
        old = self.case()
        previous = old.seal()
        original = (old.root / "assignment.json").read_bytes()
        for mode in ("same", "wrong_authority", "relax", "different", "no_prior"):
            c = self.case(previous=old, sequence=int(mode == "different"))
            if mode == "wrong_authority":
                c.docs["change"]["producer"] = "optimizer"
            if mode == "relax":
                c.payload("change")["action"] = "relax"
            review = ExternalReview(c.root, c.seal().pin,
                                    previous=None if mode == "no_prior" else previous)
            result = review.submit(c.request)
            self.assertEqual(result["status"] == "offline_verified", mode == "same", result)
        self.assertEqual((old.root / "assignment.json").read_bytes(), original)
        self.assertFalse((old.root / "runs").exists())
        self.replay.assert_called_once()

    def test_rejected_reference_tampering_and_stale_replay_code(self):
        c = self.case()
        with patch("agent_framework.harness.external.handoff.verifier_sha256", return_value="0" * 64):
            self.run_case(c, "blocked")
        self.replay.assert_not_called()
        c = self.case()
        review = c.seal()
        self.assertEqual(review.submit(c.request)["status"], "offline_verified")
        (c.root / "evidence" / c.scope["best"]["build_sha256"]).write_bytes(b"other")
        self.assertEqual(review.result(c.request["request_id"])["status"], "INVALID")


class TestFixedDependencies(unittest.TestCase):
    def test_cli_without_substitutions(self):
        available = all(importlib.util.find_spec(name) for name in
                        ("agent_framework.bench.timing", "agent_framework.numerics", "tests.numerics_examples"))
        for kind, quick in (("training", False), ("inference", False), ("training", True)):
            with TemporaryDirectory() as tmp:
                c = Case(Path(tmp), kind, live=available)
                c.payload("check")["quick"] = quick
                review = c.seal()
                cmd = [sys.executable, "-B", "-S", "-m", "agent_framework.harness.external",
                       "--private", tmp, "--assignment-sha256", review.pin]
                result = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                self.assertFalse(result.stderr)
                self.assertEqual(result.returncode, 0 if available and not quick else 2)
                verdict = json.loads(result.stdout)
                self.assertEqual(verdict["production"], "blocked")
                if available:
                    self.assertEqual(verdict["status"], "INVALID" if quick else "offline_verified")
                else:
                    self.assertNotEqual(verdict["status"], "offline_verified")
                (c.root / "ws/FINAL.json").write_text('{"tree":1,"tree":2}')
                saved = subprocess.run(cmd + ["--result", "submit-0"], capture_output=True,
                                       text=True, timeout=15)
                self.assertEqual(saved.returncode, result.returncode)
                self.assertEqual(json.loads(saved.stdout), verdict)
                malformed = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                self.assertEqual(json.loads(malformed.stdout)["status"], "INVALID")

    def test_real_numerics_negative_or_unavailable(self):
        if not all(importlib.util.find_spec(name) for name in
                   ("agent_framework.bench.timing", "agent_framework.numerics", "tests.numerics_examples")):
            with self.assertRaises(accept.Refusal) as err:
                if importlib.util.find_spec("agent_framework.bench.timing") is None:
                    accept.replay({}, [], None)
                else:
                    accept._compare({}, {})
            self.assertEqual(err.exception.status, "blocked")
            return
        for bias, status in ((3, "blocked"), (0.125, "INCORRECT")):
            with TemporaryDirectory() as tmp:
                c = Case(Path(tmp), live=True, bias=bias)
                self.assertEqual(c.seal().submit(c.request)["status"], status)

    def test_public_shared_service_projection(self):
        if not importlib.util.find_spec("agent_framework.optimizer_tools"):
            with TemporaryDirectory() as tmp:
                c = Case(Path(tmp))
                del c.docs["latest"], c.pins["latest"]
                self.assertEqual(c.seal().submit(c.request)["status"], "blocked")
            return
        from test_optimizer_tools import Fixture, config, fixture_service, write_config

        class Recorder(Fixture):
            def inspect(self, evidence_id):
                records[evidence_id] = super().inspect(evidence_id)
                return records[evidence_id]

        records = {}
        with TemporaryDirectory() as tmp, TemporaryDirectory() as state:
            root = Path(state)
            service = fixture_service(write_config(root, config(root)), Recorder())

            def call(tool, **kwargs):
                result = service.call(tool, kwargs)
                self.assertTrue(result["ok"], result)
                return result["data"]

            for i in range(3):
                if i:
                    from test_optimizer_tools import PATCH
                    call("source_apply", repo_id="demo", expected_revision_id=f"r{i-1}",
                         patch=PATCH, request_id=f"edit{i}")
                call("env_build", revision_id=f"r{i}", request_id=f"build{i}")
                args = dict(revision_id=f"r{i}", build_id=f"br{i}")
                call("env_verify", **args, request_id=f"verify{i}")
                args.update(workload_id="example")
                call("bench_run", **args, request_id=f"time{i}")
                if i == 1:
                    call("check_run", **args, request_id="normal")
                    call("compare_runs", baseline_id="ev-time0", candidate_id="ev-time1",
                         request_id="compare")
            call("check_run", **args, request_id="normal-0")
            c = Case(Path(tmp))
            c.docs["task_status"]["payload"] = call("task_status")
            for i, name in enumerate(("original", "best", "candidate")):
                c.docs[name]["payload"] = records[f"ev-time{i}"]
            c.docs["normal"]["payload"] = records[c.request["latest_check_ref"]]
            with patch.object(accept, "replay", return_value=simulated_timing()), \
                    patch.object(accept, "_compare", return_value=simulated_report()):
                self.assertEqual(c.seal().submit(c.request)["status"], "offline_verified")
