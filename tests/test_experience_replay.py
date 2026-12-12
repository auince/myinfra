"""Offline subprocess experiment. Run with PYTHONPATH=. and --demo for JSON."""

import ast
from collections import Counter
import inspect
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from agent_framework.experience import create_backend
from agent_framework.experience.curation import audit, maintain
from agent_framework.schemas import canonical_digest


TOOLS = ["recipe_match", "skills_read", "recipe_register", "recipe_feedback"]


def context(root, name="A", project="project"):
    root = Path(root)
    state = root / name
    directory = root / project
    for path in (state, directory):
        path.mkdir(exist_ok=True, mode=0o700)
    records = {}
    cfg = {
        "mode": "rehearsal", "purpose": "development",
        "project_dir": str(directory), "project_id": "local",
        "scope": "group1", "policy_revision": "r1", "expires_at": 4102444800,
        "history": True, "learning": True, "cold_start": False, "blind": False,
        "methods": ["group", "deduplicate", "batch", "reuse"],
        "profile": {
            "task": "count", "goal": "lower_latency", "site_ref": "local@1",
            "engine_refs": {"execution": "toy@1"}, "dependencies": "stdlib-v1",
            "hardware": "cpu", "topology": "single", "precision": "int",
            "shape": [8192], "cache_state": "warm", "timing_boundary": "compute_only",
            "bottleneck": "repeated_scans",
        },
    }
    return {"task_id": "task-" + name, "run_id": "run-" + name, "attempt_id": "try-" + name,
            "state_dir": str(state), "experience": cfg, "cancelled": lambda: False,
            "allow_tools": TOOLS.copy(), "resolve_evidence": records.get}, records


def evidence(ctx, records, key, method="group", *, reuse=None, correct=True,
             baseline=100, candidate=50, workload="fixture", simulated=False, edit=None):
    common = {k: ctx[k] for k in ("task_id", "run_id", "attempt_id")}
    common.update(authorized=True, simulated=simulated, observed_at=time.time(),
                  expires_at=time.time() + 3600)
    trial = dict(common, kind="trial", evidence_id=key, attempted=True, reuse=reuse,
                 profile_sha256=canonical_digest(ctx["experience"]["profile"]),
                 workload_sha256=canonical_digest({"input": workload}),
                 revision_id=ctx["task_id"] + "-revision-" + key,
                 build_id=ctx["task_id"] + "-build-" + key,
                 baseline_run_id="original-" + key, candidate_run_id="candidate-" + key,
                 method=method, baseline_ns=baseline, candidate_ns=candidate)
    if edit:
        trial.update(edit_sha256=edit, share_code=reuse is None)
    review = dict(common, kind="review", evidence_id=key + "-check", independent=True,
                  trial_sha256=canonical_digest(trial), comparable=True, correct=correct,
                  decision="keep" if correct and candidate < baseline else "revert")
    if reuse and "candidate_id" in reuse:
        measured = {k: trial[k] for k in ("revision_id", "build_id", "workload_sha256")}
        review.update(mode="normal", timing_id=key, retested_sha256=canonical_digest(measured))
    records[key] = trial
    records[key + "-check"] = review
    return [key, key + "-check"]


def register(ids, request="write"):
    return {"request_id": request, "evidence_ids": ids, "lesson": "检查重复项的计数"}


def ok(backend, tool, **args):
    reply = backend.call(tool, args)
    if not reply["ok"]:
        raise AssertionError((tool, reply))
    return reply["data"]


def _measure(function, values):
    samples = []
    for _ in range(3):
        start = time.perf_counter_ns()
        result = function(values)
        samples.append(time.perf_counter_ns() - start)
    return result, sorted(samples)[1]


def _baseline(xs):
    return {k: xs.count(k) for k in set(xs)}


def _group(xs):
    return dict(Counter(xs))


def _body(function):
    source = inspect.getsource(function)
    statement, = ast.parse(source).body[0].body
    if not isinstance(statement, ast.Return):
        raise AssertionError("unexpected synthetic implementation")
    return ast.get_source_segment(source, statement.value)


def _trial(ctx, records, method, values, reuse=None, inject=False, edit=None):
    # The independent oracle sorts and groups. Neither implementation is used
    # as its own correctness check. Only the candidate computation is timed.
    oracle = {k: len(list(group)) for k, group in itertools.groupby(sorted(values))}
    original, base_ns = _measure(_baseline, values)
    if original != oracle:
        raise AssertionError("bad baseline")
    if method == "group":
        candidate = _group
    elif method == "deduplicate":
        def candidate(xs):
            return dict.fromkeys(xs, 1)
    else:
        raise AssertionError(method)
    output, elapsed = _measure(candidate, values)
    if edit:
        measured = canonical_digest({"before": _body(_baseline), "after": _body(candidate)})
        if measured != edit:
            raise AssertionError("unexpected synthetic edit")
        edit = measured
    if inject:
        output[values[0]] -= 1
    correct = output == oracle
    ids = evidence(ctx, records, "observed-" + method, method, reuse=reuse, correct=correct,
                   baseline=base_ns, candidate=elapsed, workload=values, edit=edit)
    return ids, {"method": method, "correct": correct, "baseline_ns": base_ns,
                 "candidate_ns": elapsed, "qualified": correct and elapsed < base_ns}


def _run_arm(ctx, records, arm, values):
    backend = create_backend(ctx)
    start = time.perf_counter_ns()
    items = {}
    cards = {}
    if arm in ("B", "C", "counter"):
        for item in ok(backend, "recipe_match")["items"]:
            method = item["method"]
            items[method] = item
            cards[method] = ok(backend, "skills_read", skill_id=item["skill_id"])["content"]
            if item["description"] not in cards[method]:
                raise AssertionError("index and card disagree")
    if arm == "disabled":
        for tool in TOOLS:
            if backend.call(tool, {})["ok"]:
                raise AssertionError("disabled arm used history")
    attempts, skipped = [], []
    # Same policy, input and budget for B and the isolated disabled copy.
    for method in ("deduplicate", "group"):
        item = items.get(method)
        if item and item["label"] in ("no_gain", "incorrect"):
            skipped.append({"method": method, "reason": item["label"], "version": item["version"]})
            continue
        reuse = {k: item[k] for k in ("skill_id", "version")} if item else None
        ids, result = _trial(ctx, records, method, values, reuse, inject=arm == "counter")
        result["reason"] = item["reason"] if item else "fixed search order"
        attempts.append(result)
        if arm == "A":
            result["receipt"] = ok(backend, "recipe_register", **register(ids, method))
        elif reuse:
            result["receipt"] = ok(backend, "recipe_feedback", **reuse,
                                   evidence_ids=ids, request_id=method)
        if result["qualified"]:
            break
    elapsed = time.perf_counter_ns() - start
    return {"budget": 2, "input_sha256": canonical_digest({"input": values}),
            "items": list(items.values()), "cards": cards, "attempts": attempts,
            "skipped": skipped, "elapsed_ns": elapsed,
            "first_qualified_round": next((i for i, t in enumerate(attempts, 1)
                                           if t["qualified"]), None),
            "repeated_failures": sum(t["method"] == "deduplicate" and not t["correct"]
                                     for t in attempts) if arm != "A" else 0,
            "correct": attempts[-1]["correct"], "final_ns": attempts[-1]["candidate_ns"],
            "model_usage": None, "gpu_usage": None, "framework_performance": None}


def worker(root, arm, skill):
    ctx, records = context(root, arm)
    cfg = ctx["experience"]
    if arm == "C":
        cfg["profile"]["engine_refs"]["execution"] = "toy@2"
    if arm == "disabled":
        cfg.update(history=False, learning=False, cold_start=True)
    rng = random.Random(41 if arm == "A" else 91)
    values = rng.choices(range(512), k=8192)
    if arm in ("A", "B", "disabled", "C", "counter"):
        return _run_arm(ctx, records, arm, values)
    cfg["curate"] = True
    before = audit(ctx, skill)
    index = ok(create_backend(ctx), "recipe_match", query=skill)["items"]
    opts = {}
    action = arm
    if arm in ("revise", "revise_again"):
        action = "revise"
        opts["evidence_ids"], measurement = _trial(ctx, records, "group", values)
        if not measurement["qualified"]:
            raise AssertionError(measurement)
    elif arm == "rollback":
        opts["target"] = "2"
    result = maintain(ctx, skill, before["epoch"], action, **opts)
    result["matched_before"] = bool(index)
    if arm == "rollback":
        result["audit"] = audit(ctx, skill)
        backend = create_backend(ctx)
        item, = ok(backend, "recipe_match", query=skill)["items"]
        result["current"] = ok(backend, "skills_read", skill_id=item["skill_id"])
    return result


def processes():
    with TemporaryDirectory() as directory:
        base = Path(directory)
        for group in ("shared", "changed", "control"):
            (base / group).mkdir()
        summary = {}
        skill = ""
        for arm in ("A", "B", "C", "disabled", "counter", "revise", "revise_again",
                    "archive", "restore", "rollback"):
            folder = {"C": "changed", "disabled": "control"}.get(arm, "shared")
            root = base / folder
            if arm == "C":
                shutil.copytree(base / "shared/project", root / "project")
            run = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(root),
                 arm, "" if arm in ("A", "B", "C", "disabled", "counter") else skill],
                cwd=root, env={"PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                               "TMPDIR": str(root)},
                capture_output=True, text=True, timeout=30,
            )
            if run.returncode:
                raise AssertionError((arm, run.stderr))
            summary[arm] = json.loads(run.stdout)
            if arm == "A":
                skill = summary[arm]["attempts"][-1]["receipt"]["skill_id"]
            if arm == "disabled" and any((root / "project").iterdir()):
                raise AssertionError("control opened a library")
        return summary


class ExperienceReplay(unittest.TestCase):
    def test_process_replay(self):
        result = processes()
        a, b, c, off = (result[k] for k in ("A", "B", "C", "disabled"))
        self.assertEqual([t["receipt"]["label"] for t in a["attempts"]], ["incorrect", "supported"])
        self.assertNotEqual(a["input_sha256"], b["input_sha256"])
        self.assertEqual((off["input_sha256"], off["budget"]), (b["input_sha256"], b["budget"]))
        self.assertEqual([i["method"] for i in b["attempts"]], ["group"])
        self.assertEqual(b["skipped"][0]["method"], "deduplicate")
        self.assertEqual(len(b["cards"]), 2)
        self.assertEqual(b["attempts"][0]["receipt"]["label"], "supported")
        self.assertEqual((b["first_qualified_round"], off["first_qualified_round"]), (1, 2))
        self.assertEqual((b["repeated_failures"], off["repeated_failures"]), (0, 1))
        self.assertTrue(b["correct"] and off["correct"] and c["correct"])
        self.assertEqual(c["items"], [])
        self.assertEqual(c["first_qualified_round"], 2)
        self.assertTrue(result["counter"]["attempts"][-1]["receipt"]["frozen"])
        self.assertFalse(result["revise"]["matched_before"])
        self.assertFalse(result["archive"]["available"])
        self.assertFalse(result["restore"]["matched_before"])
        self.assertTrue(result["restore"]["available"])
        rollback = result["rollback"]
        self.assertEqual(rollback["current"]["version"], "2")
        self.assertTrue(rollback["audit"]["versions"][0]["frozen"])
        self.assertEqual(len(rollback["audit"]["versions"]), 3)
        kinds = [e["kind"] for e in rollback["audit"]["events"]]
        for kind in ("counterexample", "viewed", "attempted", "independent_review",
                     "archive", "restore", "rollback"):
            self.assertIn(kind, kinds)
        if "--demo" in sys.argv:
            print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(*sys.argv[2:])))
    else:
        unittest.main(argv=sys.argv[:1])
