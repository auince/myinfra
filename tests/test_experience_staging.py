"""CPU-only rehearsal from registered measurements to a new input and local retest."""

import hashlib
import inspect
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from agent_framework.core import ArtifactRegistry
from agent_framework.experience import create_backend
from agent_framework.experience.curation import audit
from agent_framework.experience.evidence import staging_method
from agent_framework.schemas import canonical_digest

from test_experience_replay import context, ok


def setup(root, name):
    ctx, _ = context(root, name)
    ctx["experience"].update(methods=["batch", "reuse"], profile={
        "task": "fixed_input_staging", "goal": "lower_scratch_bytes", "site_ref": "local@1",
        "engine_refs": {"execution": "python@" + platform.python_version()},
        "hardware": "cpu", "topology": "single", "precision": "uint8",
        "dependencies": "stdlib-v1", "shape": [65, 128], "cache_state": "warm",
        "timing_boundary": "stage_window", "bottleneck": "repeated_scratch_allocation",
    })
    return ctx


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stage(rows, option, group_size, fault):
    """Materialize fixed-width requests. Count only explicit scratch allocations."""
    stats = dict(bytes=0, allocations=0, calls=0)

    def allocate(size):
        buf = bytearray(size)
        stats["bytes"] += len(buf)
        stats["allocations"] += 1
        return buf

    width = len(rows[0])
    shared = allocate(4 * width) if option == "reuse" else None
    stride = group_size if option == "batch" else 1
    outputs = []
    for start in range(0, len(rows), stride):
        group = rows[start:start + stride]
        stats["calls"] += 1
        buf = shared
        if buf is None:
            buf = allocate(len(group) * width if option == "batch" else 4 * width)
        for i, row in enumerate(group):
            # Controlled defects: a skipped partial batch or stale last byte.
            if fault and option == "batch" and len(group) < stride:
                break
            size = width - 1 if fault and option == "reuse" else width
            offset = i * width
            buf[offset:offset + size] = row[:size]
        outputs.extend(bytes(buf[i * width:(i + 1) * width]) for i in range(len(group)))
    return stats, outputs


def stage_current(rows, option, group_size, fault):
    """B's local implementation uses views. Its batched path misses partial groups."""
    stats = dict(bytes=0, allocations=0, calls=0)
    width = len(rows[0])
    outputs = []
    buf = None
    size = group_size if option == "batch" else 1
    for start in range(0, len(rows), size):
        group = rows[start:start + size]
        if buf is None or option != "reuse":
            capacity = len(group) if option == "batch" else 4
            buf = memoryview(bytearray(width * capacity))
            stats["bytes"] += buf.nbytes
            stats["allocations"] += 1
        stats["calls"] += 1
        for i, row in enumerate(group):
            view = buf[i * width:(i + 1) * width]
            if not fault or len(group) == size:
                view[:] = row
            outputs.append(view.tobytes())
    return stats, outputs


def measure(runner, rows, option, group_size, fault):
    settings = dict(option=option, group_size=group_size, fault=fault)
    runner(rows, **settings)  # warm up outside the measured window
    observed = []

    def step(index):
        observed.append(runner(rows, **settings))
        return index

    if "--pilots" in sys.argv:
        from agent_framework.bench.timing import measure_windows
        elapsed = [round(seconds * 1e9) for seconds in measure_windows(
            step, window_count=3, steps_per_window=1)]
    else:
        elapsed = []
        for index in range(3):
            start = time.perf_counter_ns()
            step(index)
            elapsed.append(time.perf_counter_ns() - start)
    samples = [dict(ns=ns, stats=stats, outputs=list(map(digest, outputs)))
               for ns, (stats, outputs) in zip(elapsed, observed, strict=True)]
    revision = canonical_digest(dict(entry=digest(inspect.getsource(runner).encode()), **settings))
    return dict(samples=samples, revision=revision)


def review_windows(windows, expected):
    """Independent oracle: every request must emerge byte-for-byte, in order."""
    if any(sample["stats"] != windows[0]["stats"] for sample in windows):
        raise ValueError("inconsistent window statistics")
    return all(sample["outputs"] == expected for sample in windows)


def check_pilot_outputs(original, candidate, expected):
    """Optional second calculation with the inference pilot's pure reducer."""
    from agent_framework.pilots.vllm_baseline.metrics import compare_outputs
    trace = [dict(ordinal=i, request_sha256=h) for i, h in enumerate(expected)]
    for left, right in zip(original["samples"], candidate["samples"], strict=True):
        windows = []
        for run, sample in ((original, left), (candidate, right)):
            records = [dict(request, status="successful", output_sha256=output)
                       for request, output in zip(trace, sample["outputs"], strict=True)]
            windows.append(dict(run_id=run["revision"], workload_sha256=run["workload"],
                                problem=None, requests=records))
        result = compare_outputs(windows, trace)
        mismatches = [i for i, (actual, wanted) in enumerate(zip(right["outputs"], expected, strict=True))
                      if actual != wanted]
        if not result["complete"] or result["different_ordinals"] != mismatches:
            raise ValueError("pilot output disagreement")


class Recorder:
    """Trusted fixture for one attempt. Only its two public projections are resolvable."""

    def __init__(self, ctx, seed, runner=stage):
        self.ctx = ctx
        self.profile = p = ctx["experience"]["profile"]
        self.runner = runner
        self.group_size = 8 if runner is stage else 4
        self.registry = ArtifactRegistry(Path(ctx["state_dir"]) / "measurements")
        n, width = p["shape"]
        rng = random.Random(seed)
        self.rows = [rng.randbytes(width) for _ in range(n)]
        self.expected = list(map(digest, self.rows))
        self.workload = self.registry.register_workload_spec(dict(
            workload_id="synthetic-staging", revision="r1", kind="inference",
            engine_refs=p["engine_refs"], model_ref="none@1", site_ref=p["site_ref"],
            replay_ref="inputs@" + canonical_digest({"ordered": self.expected}),
            precision_policy=p["precision"], timing_boundary=p["timing_boundary"],
            target_world_size=1, global_batch_size=n, per_rank_batch=n,
            primary_metric={"name": "scratch_bytes", "higher_is_better": False},
        ))
        self.published = {}
        ctx["resolve_evidence"] = self.resolve

    def put(self, kind, data):
        blob = json.dumps(data, sort_keys=True).encode()
        ref = self.registry.put_artifact(blob, kind, run_id=self.ctx["run_id"])
        return ref["artifact_id"]

    def load(self, key, kind):
        item = self.registry.get_artifact(key)
        if (not item or item["run_id"] != self.ctx["run_id"] or item["kind"] != kind
                or not self.registry.verify_artifact(key)):
            raise ValueError("invalid evidence reference")
        blob = Path(item["path"]).read_bytes()
        if digest(blob) != item["sha256"]:
            raise ValueError("changed evidence")
        return json.loads(blob)

    def run(self, option, fault=False):
        result = measure(self.runner, self.rows, option, self.group_size, fault)
        result["workload"] = self.workload["digest"]
        return self.put("window", result)

    def resolve(self, key):
        if key not in self.published:
            return None
        pair = self.published[key]
        for run in pair["windows"]:
            self.load(run, "window")
        return self.load(pair["artifact"], pair["kind"])

    def compare(self, option, fault, reuse=None):
        before = self.run("baseline")
        change = self.run(option, fault)
        after = self.run("baseline")
        windows = [before, change, after]
        original, candidate, restored = (self.load(k, "window") for k in windows)
        spec = self.registry.get_workload_spec(self.workload["workload_ref"])
        if (canonical_digest(spec) != self.workload["digest"]
                or spec["replay_ref"] != "inputs@" + canonical_digest({"ordered": self.expected})
                or any(r["workload"] != self.workload["digest"] for r in (original, candidate, restored))
                or original["revision"] != restored["revision"]
                or not all(review_windows(r["samples"], self.expected) for r in (original, restored))):
            raise ValueError("baseline or rollback mismatch")
        stats = {"baseline": original["samples"][0]["stats"],
                 "candidate": candidate["samples"][0]["stats"]}
        method = staging_method(self.profile, stats)
        common = {k: self.ctx[k] for k in ("task_id", "run_id", "attempt_id")}
        common.update(authorized=True, simulated=False, expires_at=time.time() + 3600)
        pair_id = canonical_digest({"runs": windows, "observations": [original, candidate, restored]})
        trial = dict(common, evidence_id=pair_id, kind="trial", observed_at=time.time(),
                     method=method, attempted=True, reuse=reuse, staging=stats,
                     baseline_run_id=before, candidate_run_id=change,
                     profile_sha256=canonical_digest(self.profile),
                     workload_sha256=self.workload["digest"], revision_id=candidate["revision"],
                     build_id=canonical_digest({"revision": candidate["revision"],
                                                "runtime": spec["engine_refs"]}),
                     baseline_ns=sum(s["ns"] for s in original["samples"]),
                     candidate_ns=sum(s["ns"] for s in candidate["samples"]))
        correct = review_windows(candidate["samples"], self.expected)
        if "--pilots" in sys.argv:
            check_pilot_outputs(original, candidate, self.expected)
        improved = stats["candidate"]["bytes"] < stats["baseline"]["bytes"]
        review = dict(common, kind="review", observed_at=time.time(), independent=True,
                      trial_sha256=canonical_digest(trial), comparable=True, correct=correct,
                      decision="keep" if correct and improved else "revert",
                      evidence_id=canonical_digest({"checked": windows}))
        for record in (trial, review):
            kind = record["kind"]
            self.published[record["evidence_id"]] = dict(
                artifact=self.put(kind, record), kind=kind, windows=windows)
        return [pair_id, review["evidence_id"]], dict(
            method=method, correct=correct, rollback_checked=True, stats=stats,
            ns=[trial["baseline_ns"], trial["candidate_ns"]], decision=review["decision"])


def experiment(root, arm, private):
    if arm not in ("history", "inverse", "off", "current", "changed"):
        raise ValueError("unknown experiment")
    historical = arm in ("history", "inverse")
    ctx = setup(private, arm)
    cfg = ctx["experience"]
    if arm != "off":
        project = root / "project"
        project.mkdir(exist_ok=True, mode=0o700)
        cfg["project_dir"] = str(project)
    if arm == "changed":
        cfg["profile"]["engine_refs"]["execution"] = "python@other"
    if arm == "off":
        cfg["learning"] = False
    recorder = Recorder(ctx, 1) if historical else Recorder(ctx, 2, stage_current)
    service = create_backend(ctx)
    index = service.call("recipe_match", {})
    if arm == "off":
        if index["ok"] or index["error"]["code"] != "unavailable":
            raise AssertionError("disabled history was accessible")
        items = []
    else:
        items = index["data"]["items"]
    if historical and items:
        raise AssertionError("history must start empty")
    hints = {}
    for item in items:
        card = ok(service, "skills_read", skill_id=item["skill_id"])
        if ("candidate" in card or card["version"] != item["version"]
                or card["skill_id"] != item["skill_id"]):
            raise AssertionError("expected only the indexed method")
        hints[item["method"]] = dict(skill_id=card["skill_id"], version=card["version"],
                                     description=item["description"], label=item["label"],
                                     reason=item["reason"], body=card["content"])
    result = dict(task_id=ctx["task_id"], profile=cfg["profile"], workload=recorder.workload["digest"],
                  hints=hints, attempts=[], compared=None)
    if arm == "changed":
        return result

    # Same local menu for both histories and for the control. Never execute
    # the card body or look up a known skill ID. Negative advice excludes work.
    for option in cfg["methods"]:
        hint = hints.get(option)
        if hint and hint["label"] != "supported":
            continue
        reuse = {k: hint[k] for k in ("skill_id", "version")} if hint else None
        broken = "reuse" if arm == "inverse" else "batch"
        ids, facts = recorder.compare(option, option == broken, reuse)
        args = dict(request_id=option, evidence_ids=ids)
        if historical:
            receipt = ok(service, "recipe_register", lesson="核对暂存输出", **args)
        elif hint:
            receipt = ok(service, "recipe_feedback", **reuse, **args)
        elif arm == "off":
            if service.call("recipe_register", dict(args, lesson="核对暂存输出"))["ok"]:
                raise AssertionError("disabled history accepted evidence")
            receipt = None
        else:
            raise AssertionError("missing method history")
        facts["receipt"] = receipt
        result["attempts"].append(facts)
        if not historical and facts["decision"] == "keep":
            result["compared"] = option
            break
    if arm != "off":
        result["remaining"] = [i["method"] for i in ok(service, "recipe_match")["items"]]
    return result


def child(root, arm):
    flags = ["--pilots"] if "--pilots" in sys.argv else []
    completed = subprocess.run([sys.executable, "-B", __file__, "--arm", str(root), arm, *flags],
                               env={"PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                                    "TMPDIR": str(root)},
                               check=True, stdout=subprocess.PIPE, text=True)
    return json.loads(completed.stdout)


class StagingTest(unittest.TestCase):
    def test_new_task(self):
        report = {}
        for history, advised in (("history", "reuse"), ("inverse", "batch")):
            with TemporaryDirectory() as root:
                a = child(root, history)
                self.assertEqual(a["hints"], {})
                self.assertEqual(a["remaining"], ["batch", "reuse"])
                self.assertEqual(child(root, "changed")["hints"], {})
                control = child(root, "off")
                b = child(root, "current")
                self.assertNotEqual(a["task_id"], b["task_id"])
                self.assertEqual(a["profile"], b["profile"])
                self.assertEqual(b["profile"], control["profile"])
                self.assertNotEqual(a["workload"], b["workload"])
                self.assertEqual(b["workload"], control["workload"])
                self.assertEqual(control["hints"], {})
                self.assertEqual([t["correct"] for t in control["attempts"]], [False, True])
                self.assertTrue(all(t["receipt"] is None for t in control["attempts"]))
                self.assertEqual(control["compared"], "reuse")
                self.assertEqual([t["method"] for t in b["attempts"]], [advised])
                current = b["attempts"][0]
                self.assertEqual(b["compared"], "reuse" if current["correct"] else None)
                self.assertEqual(current["correct"], advised == "reuse")
                self.assertEqual(current["receipt"]["frozen"], not current["correct"])
                self.assertEqual(advised in b["remaining"], current["correct"])
                for t in a["attempts"] + b["attempts"] + control["attempts"]:
                    self.assertTrue(t["rollback_checked"] and all(n > 0 for n in t["ns"]))
                    if t["receipt"]:
                        self.assertNotIn("adoption_allowed", t["receipt"])
                        self.assertEqual(t["receipt"]["label"], "supported" if t["correct"] else "incorrect")

                curator = setup(root, "audit")
                curator["experience"]["curate"] = True
                for t in a["attempts"]:
                    hint = b["hints"][t["method"]]
                    receipt = t["receipt"]
                    self.assertEqual(hint["label"], receipt["label"])
                    self.assertIn(receipt["source_ref"], hint["body"])
                    self.assertIn("总字节数下降" if t["correct"] else "输出核对失败", hint["body"])
                    self.assertNotIn(a["workload"], hint["body"])
                    self.assertNotIn("核对暂存输出", hint["body"])
                    ledger = audit(curator, hint["skill_id"])
                    observations = ledger["observations"]
                    self.assertEqual(observations[0]["facts"]["staging"], t["stats"])
                    self.assertEqual(len(observations), 1 + int(t["method"] == advised))
                    if t["method"] == advised:
                        self.assertEqual(observations[1]["source"], current["receipt"]["source_ref"])
                        self.assertNotEqual(observations[0]["facts"]["workload_sha256"],
                                            observations[1]["facts"]["workload_sha256"])
                        self.assertNotEqual(observations[0]["facts"]["revision_id"],
                                            observations[1]["facts"]["revision_id"])
                        self.assertEqual(observations[1]["facts"]["reuse"]["version"], hint["version"])
                        self.assertEqual("counterexample" in [e["kind"] for e in ledger["events"]],
                                         not current["correct"])
                report[history] = {"A": a, "B": b, "off": control}
        self.assertEqual(report["history"]["B"]["workload"], report["inverse"]["B"]["workload"])
        if "--demo" in sys.argv:
            print(json.dumps(report, ensure_ascii=False))

    def test_corrupt_window(self):
        with TemporaryDirectory() as root:
            ctx = setup(root, "corrupt")
            store = Recorder(ctx, 1)
            ids, _ = store.compare("reuse", False)
            original = store.resolve(ids[0])["baseline_run_id"]
            self.assertIsNone(store.resolve(original))
            Path(store.registry.get_artifact(original)["path"]).write_bytes(b"corrupt")
            service = create_backend(ctx)
            self.assertFalse(service.call("recipe_register", dict(
                request_id="one", lesson="核对暂存输出", evidence_ids=ids))["ok"])
            self.assertEqual(ok(service, "recipe_match")["items"], [])

    def test_metric_and_pattern_binding(self):
        with TemporaryDirectory() as root:
            ctx = setup(root, "invalid")
            store = Recorder(ctx, 1)
            ids, _ = store.compare("reuse", False)
            for variant in ("method", "size", "decision", "edit", "missing", "goal", "equal"):
                trial, review = map(store.resolve, ids)
                profile = dict(store.profile)
                if variant == "method":
                    trial["method"] = "batch"
                elif variant == "size":
                    trial["staging"]["candidate"]["bytes"] = True
                elif variant == "decision":
                    review["decision"] = "revert"
                elif variant == "edit":
                    trial.update(edit_sha256="a" * 64, share_code=True)
                elif variant == "missing":
                    del trial["staging"]
                elif variant == "goal":
                    profile["goal"] = "lower_latency"
                    trial["profile_sha256"] = canonical_digest(profile)
                else:
                    trial["staging"]["candidate"]["bytes"] = trial["staging"]["baseline"]["bytes"]
                    trial.update(candidate_ns=1, baseline_ns=2)  # timing alone cannot override this goal
                    review["decision"] = "revert"
                review["trial_sha256"] = canonical_digest(trial)
                ctx["experience"]["profile"] = profile
                ctx["resolve_evidence"] = dict(zip(ids, [trial, review])).get
                reply = create_backend(ctx).call("recipe_register", dict(
                    request_id=variant, lesson="核对暂存输出", evidence_ids=ids))
                if variant == "equal":
                    self.assertEqual(reply["data"]["label"], "no_gain")
                else:
                    self.assertFalse(reply["ok"], variant)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--arm"]:
        with TemporaryDirectory(dir=sys.argv[2]) as private:
            print(json.dumps(experiment(Path(sys.argv[2]), sys.argv[3], private)))
    else:
        unittest.main(argv=[sys.argv[0]])
