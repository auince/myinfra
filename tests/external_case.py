"""Synthetic archive author for #18 tests only. Never installed into the harness."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from agent_framework.harness.external.evidence import manifest, verifier_sha256
from agent_framework.harness.external.review import ExternalReview
from agent_framework.schemas import canonical_digest


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def simulated_report():
    return dict(verdict="equivalent", match="bitwise", observed_impact={"grade": None})


def numerical_example(kind, run_id, bias):
    # Use the public #15 functions on small CPU observations when present.
    from agent_framework.numerics import calibrate, compare
    from tests.numerics_examples import sample, plan

    def arm(label, offset=0):
        data = sample(label, offset)
        if kind == "inference":
            data["kind"] = kind
            for row in data["samples"]:
                meta = row["metadata"]
                del meta["dtype_trace"]["optimizer"]
                meta["dtype_trace"]["kv"] = "bfloat16"
                meta["workload"] = dict(tokens=2, requests=1)
                row["tensors"] = dict(greedy=dict(dtype="int64", shape=[1], values=[1]),
                                      logprob=dict(dtype="float32", shape=[1], values=[-1 - offset]))
        return data

    config = plan()
    config.pop("control_lr_factor")
    if kind == "inference":
        config.update(target="logprob", floors=dict(logprob=0))
    frozen = calibrate(arm("ref"), arm("repeat"), [arm("v1", 0.125), arm("v2", -0.125)],
                       [arm("control", 4)], config)
    candidate = arm(run_id, bias)
    return frozen, candidate, compare(frozen, candidate)


def timing_example(kind, workload, live):
    if live:
        from agent_framework.bench.gate0 import SIGNATURES, loader_probe
        ranks = [loader_probe(0, batches=[[1, 2], [3, 4]], cursor_start=0, cursor_end=4,
                              step_ids=[0, 1], metadata=dict(seed=7), rng="cpu")]
        counters = dict.fromkeys(SIGNATURES, 0)
    else:
        ranks, counters = [], {}
    common = dict(entry_sha256="e" * 64, workload_sha256=canonical_digest(workload),
                  gpu_uuids=["GPU-synthetic"], compile_cache_state="cold", per_rank_batch=2,
                  steps=2, ranks=ranks)
    plan = dict(common, kind=kind, higher_is_better=True, window_count=2, max_baseline_drift=0)
    raw = dict(common, status="succeeded", quantized=False, counters=counters,
               dtypes=dict(weights="bf16", kv="bf16", ops=["bf16"]))
    if kind == "inference":
        plan.update(offered_requests=4)
        raw.update(inference=dict(offered_requests=4, successful_requests=4, failed_requests=0,
                                  timed_out_requests=0, zero_token_requests=0, slo_passed=True))
    else:
        raw.update(training=dict(loss_completion_tokens=20, wall_s=2))
    return plan, raw


class Case:
    def __init__(self, root, kind="training", *, live=False, tier="N0", sequence=0,
                 speedup=1.25, bias=0, session="optimizer", previous=None):
        self.root = root
        self.pins = {}
        self.docs = {}
        for path in ("evidence", "ws/task", "ws/bench", "ws/numerics", "harness"):
            (root / path).mkdir(parents=True, exist_ok=True)
        for path in ("harness/judge.sh", "harness/accept.py", "harness/sandbox.sh",
                     "harness/real_path.sh", "ws/bench/fixture", "ws/task/judge_changes.md"):
            (root / path).write_text("synthetic only, inert\n")
        identity = dict(task_id="trial", run_id="run-1", attempt_id="attempt-1")
        if previous:
            identity.update(run_id="run-2", attempt_id="attempt-2")
            journal = ("Recheck after harness revision from " + previous.scope["judge_sha256"]).encode()
            (root / "ws/task/judge_changes.md").write_bytes(journal)
        if live:
            frozen, sample, report = numerical_example(kind, identity["run_id"], bias)
        else:
            frozen, sample, report = (dict(fake=True), dict(run_id=identity["run_id"], kind=kind), simulated_report())
        (root / "ws/numerics/calibration.json").write_bytes(encode(frozen))
        spec = dict(site_ref="fixture@1", workload_id="example", revision="1", kind=kind,
                    engine_refs={"execution": "cpu@1"}, model_ref="fixture@1",
                    precision_policy="pure_bf16_no_quant", replay_ref="fixture@1",
                    target_world_size=1, global_batch_size=2, per_rank_batch=2,
                    timing_boundary="fixture_window", primary_metric={"name": "throughput",
                                                                   "higher_is_better": True})
        plan, raw = timing_example(kind, spec, live)
        data = self.blob(b"sample inputs")
        rules = dict(workload=spec, data_sha256=data, plan=plan, min_speedup=1.125,
                     verifier_sha256=verifier_sha256())
        (root / "harness/contract.json").write_bytes(encode(rules))
        frozen_files = manifest(root)
        (root / "harness/judge.sha256").write_bytes(frozen_files)
        judge = sha256(frozen_files).hexdigest()
        roles = "controller inspector timing numerics auditor owner judge real_path".split()
        original, best, candidate = (self.version(i) for i in (0, 1, 2 + sequence))
        self.request = dict(request_id="recheck" if previous else f"submit-{sequence}",
                            tree=candidate["revision_id"],
                            config=candidate["config_sha256"], latest_check_ref=f"ev-normal-{sequence}")
        (root / "ws/FINAL.json").write_bytes(encode(self.request))
        self.scope = dict(identity, session_id=session, request_id=self.request["request_id"],
                          latest_check_ref=self.request["latest_check_ref"], judge_sha256=judge,
                          producers={k: "external-" + k for k in roles}, original=original,
                          best=best, candidate=candidate)
        if previous:
            self.add("change", "owner", dict(
                previous_assignment=sha256((previous.root / "assignment.json").read_bytes()).hexdigest(),
                previous_judge_sha256=previous.scope["judge_sha256"], judge_sha256=judge,
                journal_sha256=sha256(journal).hexdigest(), action="non_relaxing_revision"))
        refs = dict(baseline_id=original["timing_id"], best_id=best["timing_id"])
        self.add("task_status", "controller", dict(
            identity, revision_id=candidate["revision_id"], repos=candidate["repos"],
            progress=dict(verified=True, unresolved=0, build_id=candidate["build_id"],
                          references=dict(example=refs))))
        self.add("latest", "controller", dict(generation=candidate["generation"],
                                              timing_id=candidate["timing_id"],
                                              check_id=self.request["latest_check_ref"]))
        for name in ("original", "best", "candidate", "normal"):
            check = name == "normal"
            version = candidate if check else self.scope[name]
            row = {k: version[k] for k in ("revision_id", "build_id", "proof_id", "repos")}
            row.update(identity, workload_id="example", request_id="dev-" + name, final=False,
                       process_verified=True, registered=True, operation="check" if check else "time",
                       timing_id=candidate["timing_id"] if check else None,
                       baseline_id=None if name == "original" else original["timing_id"],
                       evidence_id=self.request["latest_check_ref"] if check else version["timing_id"])
            if check:
                row.update(mode="normal")
            self.add(name, "inspector", row)

        def process(i, role, loaded=candidate):
            return dict(phase=role, pid=100 + i, start_ns=100 * i, end_ns=100 * i + 90,
                        exit_code=0, loaded=loaded, data_sha256=data, workload_sha256=plan["workload_sha256"],
                        judge_sha256=judge, gpu_uuids=plan["gpu_uuids"])

        measurements = []
        for i, role in enumerate(("baseline", "candidate", "rebaseline")):
            value = 100 * speedup if i == 1 else 100
            measurements.append(dict(process=process(i, role, candidate if i == 1 else original),
                                     observation=dict(raw, windows=[value, value])))
        self.add("measurements", "inspector", measurements)
        self.add("timing", "timing", dict(measurements_sha256=self.pins["measurements"], mode="bcb",
                                          pids=[100, 101, 102], verdict="benefit", speedup=speedup))
        self.add("numerical_sample", "inspector", sample)
        self.add("grade", "numerics", dict(timing_sha256=self.pins["timing"], tier_measured=tier,
                                           gate2="PASS" if tier == "N0" else "escalated",
                                           gate3="not_applicable" if tier == "N0" else "PASS",
                                           exact_metadata=True, target_kernel=True, rounding_reference=True,
                                           report_sha256=self.blob(encode(report))))
        if tier in ("N1", "N2"):
            self.add("approval", "auditor" if tier == "N1" else "owner",
                     dict(grade_sha256=self.pins["grade"],
                          action="review_no_downcast" if tier == "N1" else "signed_off"))
        self.add("check", "judge", dict(status="PASS", final=True, quick=False, n1=False,
                                        skip_timing=False, invalid_run_signatures_hit=[], speedup=speedup,
                                        timing_sha256=self.pins["timing"], grade_sha256=self.pins["grade"],
                                        approval_sha256=self.pins.get("approval"), judge_sha256=judge))
        if kind == "training":
            state = {key: self.blob(("fixture-" + key).encode())
                     for key in "weights optimizer scheduler rng cursor groups policy_version".split()}
            checkpoint = dict(checkpoint_sha256=self.blob(b"saved fixture checkpoint"),
                              state_sha256=self.blob(encode(state)))
            events = [dict(checkpoint, process=process(3, "save"), step=2),
                      dict(checkpoint, process=process(4, "restore"), from_step=2, next_step=3,
                           continuity=True)]
        else:
            events = [dict(process=process(3, "serve"), drained=True, released=True,
                           requests=[dict(request_id=str(i), start_ns=310 + i, end_ns=330 + i,
                                          completed=True) for i in (1, 2)],
                           cache=[dict(event=name, key="prefix", generation="v2" if i == 2 else "v1",
                                       at_ns=320 + i) for i, name in enumerate(("hit", "invalidate", "miss"))])]
        self.add("path_processes", "inspector", dict(events_sha256=canonical_digest({"events": events})))
        self.add("real_path", "real_path", dict(check_sha256=self.pins["check"], kind=kind,
                                                status="succeeded", events=events,
                                                processes_sha256=self.pins["path_processes"]))

    def reinspect(self):
        events = self.payload("real_path")["events"]
        self.add("path_processes", "inspector", dict(events_sha256=canonical_digest({"events": events})))
        self.payload("real_path")["processes_sha256"] = self.pins["path_processes"]

    def blob(self, raw):
        key = sha256(raw).hexdigest()
        (self.root / "evidence" / key).write_bytes(raw)
        return key

    def version(self, i):
        return dict(revision_id=f"r{i}", repos=[dict(repo_id="demo", commit=chr(97 + i) * 40,
                                                     tree="d" * 40)], build_id=f"br{i}",
                    proof_id=f"proof-br{i}", generation=f"gen-{i}", timing_id=f"ev-time{i}",
                    source_sha256=self.blob(f"source {i}".encode()),
                    build_sha256=self.blob(f"build {i}".encode()),
                    config_sha256=self.blob(f"config {i}".encode()))

    def add(self, name, role, payload):
        self.docs[name] = dict(purpose=name, producer=self.scope["producers"][role],
                               binding=canonical_digest(self.scope), payload=deepcopy(payload))
        self.pins[name] = self.blob(encode(self.docs[name]))

    def payload(self, name):
        return self.docs[name]["payload"]

    def seal(self):
        for key in self.docs:
            self.pins[key] = self.blob(encode(self.docs[key]))
        raw = encode(dict(scope=self.scope, pins=self.pins))
        (self.root / "assignment.json").write_bytes(raw)
        return ExternalReview(self.root, sha256(raw).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("kind", choices=("training", "inference"))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.root.mkdir(mode=0o700)
    case = Case(args.root, args.kind, live=True)
    if args.quick:
        case.payload("check")["quick"] = True
    print(case.seal().pin)
