"""Temporary, on-disk three-role evidence. Never invoke a checker, model or accelerator."""

import json
import py_compile
import shutil
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from test_kernel_dimension_metrics import FIXTURES, MS, PRIVATE, TOKENS, make_window
from test_kernel_loop_verifier import DEVICE, put

from agent_framework.pilots.kernel_loop import (
    dimension_metrics,
    dimension_queue,
    dimensions,
    retest,
)
from agent_framework.pilots.kernel_loop import verifier as v

LABEL = "c9200001r1"
TASKS = ("UBF1", "UCC9200001R1", "URC9200001R1")
REPLAY = "UDCC9200001R1"
FILE = "vllm/v1/worker/example.py"
MODULE = FILE[:-3].replace("/", ".")


@contextmanager
def altered(path, mutate):
    before = path.read_bytes()
    value = json.loads(before)
    mutate(value)
    put(path, value)
    try:
        yield value
    finally:
        path.write_bytes(before)


class DimensionBinding(unittest.TestCase):
    def setUp(self):
        project = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = project / "sites" / "one"
        self.build = self.root / ("build-" + LABEL)
        self.build.mkdir(parents=True)
        self.source = project / "vllm" / FILE
        self.source.parent.mkdir(parents=True)
        self.source.write_text("def example():\n    return 1\n")
        edited = self.build / "edited.py"
        edited.write_text(self.source.read_text().replace("return 1", "return 2"))
        compiled = self.build / "module.pyc"
        py_compile.compile(
            str(edited),
            cfile=str(compiled),
            doraise=True,
            invalidation_mode=py_compile.PycInvalidationMode.CHECKED_HASH,
        )
        decision = {
            "action": "edit",
            "diagnosis": "fixture",
            "rationale": "example",
            "file": FILE,
            "edits": [{"old": "return 1", "new": "return 2"}],
        }
        self.proposal = self.root / (LABEL + ".json")
        put(self.proposal, {"text": json.dumps(decision)})
        diff = self.build / "candidate.patch"
        diff.write_text("-    return 1\n+    return 2\n")
        self.meta = {
            "file": FILE,
            "base": "a" * 40,
            "commit": "b" * 40,
            "base_sha256": v._sha(self.source),
            "source_sha256": v._sha(edited),
            "compiled_sha256": v._sha(compiled),
            "response_sha256": v._sha(self.proposal),
            "patch_sha256": v._sha(diff),
        }
        put(self.build / "build.json", self.meta)
        for checker in ("extract", "judge"):
            path = self.root / (checker + ".py")
            path.write_text(f"raise AssertionError('must never run {checker}')\n")
            self.enterContext(patch.object(v, checker.upper() + "_SHA256", v._sha(path)))
        (self.root / "bin").mkdir()
        self.trace = {"input_sha256": v._digest(FIXTURES["requests"]), "output_tokens": 24}
        for key, value in {
            **FIXTURES,
            "queue-plan": {"trace": self.trace},
            "holdout": TOKENS,
        }.items():
            put(self.root / "bin" / (key + ".json"), value)
        self.b1, self.c, self.b2 = (
            self.trial(i, role, task)
            for i, (role, task) in enumerate(zip(v.ROLES, TASKS, strict=True))
        )

    def trial(self, index, role, task, *, pid=None, instance=None, run=None, command=None):
        folder = self.root / "scratch" / task
        folder.mkdir(parents=True, exist_ok=True)
        start = (1 + index * 1_000_000) * MS
        end = start + 500_000 * MS
        pid = pid or 100 + index
        instance = instance or f"engine-{index}"
        run = run or f"run-{task}"
        command = command or ["serve", "fixture", "--concurrency", "4"]
        commit = self.meta["commit" if role == "c" else "base"]
        context = {
            "attempt_id": task,
            "run_id": run,
            "clock": "time.monotonic_ns",
            "unit": "ns",
            "workload_sha256": self.trace["input_sha256"],
            "framework_commit": commit,
            "deployment_sha256": v._digest({"argv": command}),
        }
        engine = {
            "role": "engine",
            "pid": pid,
            "instance": instance,
            "loaded": {"gpu_uuid": DEVICE, "vllm_sha": commit},
        }
        record = {"run_id": run, "unobserved": 0, "processes": [engine]}
        begin = {**record, "before_ns": start - 1, "after_ns": start}
        finish = {**record, "before_ns": end, "after_ns": end + 1}
        summary = {
            "attempt": task,
            "run": run,
            "context": context,
            "formal": False,
            "schema": "infer-live-trial/v1",
            "trial_only": True,
            "begin_sha256": v._digest(begin),
            "end_sha256": v._digest(finish),
            "processes": [
                {"role": r, "observed_both": True}
                for r in ("engine", "listener", "resource_tracker")
            ],
            "listener_instances": [f"listener-{index}"],
            "windows": [{"warmup": True}] * 3,
        }
        for i in range(5):
            window = make_window(start + i * 100_000 * MS, 9500 if role == "c" else 10000)
            window.update(run_id=run, workload_sha256=v._digest({**self.trace, "concurrency": 4}))
            put(folder / f"measure{i}.json", window)
            summary["windows"].append(
                {
                    key: value
                    for key, value in window.items()
                    if key not in ("ids", "matches", "raw")
                }
            )
        module = {
            "path": "/fixture/" + FILE,
            "sha256": self.meta["source_sha256" if role == "c" else "base_sha256"],
        }
        files = {
            "summary": summary,
            "run-context": context,
            "command": command,
            "process-begin": begin,
            "process-end": finish,
            "holdout": [TOKENS[i % 2] for i in range(8)],
            f"modules-{pid}": {"instance": instance, "modules": {MODULE: module}},
        }
        for name, value in files.items():
            put(folder / (name + ".json"), value)
        (folder / "lease").write_text(str(start - 2))
        put(folder / "clean", {"code": 0, "time_ns": end + 2, "start": 12, "post": 13})
        (self.root / (task + ".control")).write_text(
            f"{DEVICE[:12]} acquired MiB 12\n{DEVICE[:12]} released\n"
        )
        return folder

    def assess(self, **kwargs):
        return dimensions.assess(self.root, LABEL, *TASKS, DEVICE, **kwargs)

    def unbound(self, **kwargs):
        with self.assertRaisesRegex(ValueError, "unbound dimension evidence"):
            self.assess(**kwargs)

    def test_real_files_reproduce_each_role_digest_and_never_issue_verdict(self):
        result = self.assess()
        self.assertFalse(result["formal"] or result["acceptance_eligible"])
        self.assertNotIn("status", result)
        self.assertNotIn(PRIVATE, json.dumps(result))
        self.assertEqual(result["retest"], [])
        self.assertTrue(all(s["status"] == "PASS" for s in result["dimensions"].values()))
        for role, task in zip(v.ROLES, TASKS, strict=True):
            folder = self.root / "scratch" / task
            files = [*folder.iterdir(), self.root / (task + ".control")]
            expected = v._digest({str(p.relative_to(self.root)): v._sha(p) for p in files})
            self.assertEqual(result["task_sha256"][role], expected)
        self.assertEqual(
            result["evidence_sha256"],
            v._digest([result["binding_sha256"], result["task_sha256"], result["dimensions"]]),
        )
        self.assertEqual(result, self.assess())
        other = self.root.with_name("other")
        shutil.copytree(self.root, other)
        copied = dimensions.assess(other, LABEL, *TASKS, DEVICE)
        self.assertNotEqual(result["binding_sha256"], copied["binding_sha256"])
        self.assertFalse((self.root / ("proof-" + LABEL)).exists())

    def test_missing_score_fields_affect_only_their_own_dimension(self):
        baseline = self.assess()
        for name, remove in (
            ("correctness", lambda w: w.pop("matched")),
            ("correctness", lambda w: w.pop("ids")),
            ("throughput", lambda w: w["metrics"].pop("output_tok_s")),
            ("throughput", lambda w: w.pop("end_ns")),
            ("latency", lambda w: w["raw"]["requests"][0].pop("events")),
        ):
            with self.subTest(name=name), altered(self.c / "measure0.json", remove):
                result = self.assess()
                self.assertEqual(result["retest"], [name])
                self.assertEqual(dimension_queue.plan(result), {"c": [name]})
                self.assertEqual(result["binding_sha256"], baseline["binding_sha256"])
                self.assertNotEqual(result["task_sha256"]["c"], baseline["task_sha256"]["c"])
                for other in set(dimensions.KEYS) - {name}:
                    self.assertEqual(result["dimensions"][other], baseline["dimensions"][other])
        (self.b2 / "holdout.json").unlink()
        self.assertEqual(dimension_queue.plan(self.assess()), {"b2": ["correctness"]})
        (self.c / "measure2.json").unlink()
        self.assertEqual(
            dimension_queue.plan(self.assess()), {"c": list(dimensions.KEYS), "b2": ["correctness"]}
        )

    def test_late_supplement_follows_rollback_and_only_updates_missing_axis(self):
        (self.c / "holdout.json").unlink()
        original = self.assess()
        requested = dimension_queue.plan(original)
        fresh = self.trial(3, "c", REPLAY)
        replacements = {"c": REPLAY}
        supplemental = self.assess(replacements=replacements)
        supplemental["requested"] = requested
        self.assertEqual(supplemental["retest"], [])
        merged = dimension_queue.merge(original, supplemental, requested)
        self.assertTrue(merged["ready_for_judge"])
        for name in dimensions.KEYS:
            source = supplemental if name == "correctness" else original
            self.assertEqual(merged["sources"][name], source["evidence_sha256"])
        (fresh / "lease").write_text(str(v._load(self.b2 / "clean")["time_ns"]))
        self.unbound(replacements=replacements)

    def test_checkout_and_site_pins_are_rechecked_before_a_real_ticket_is_consumed(self):
        (self.c / "holdout.json").unlink()
        work = self.root.parent / "review"
        work.mkdir()
        dimension_queue.enqueue(work, self.assess())
        checkout = self.root / ("checkout-" + LABEL)
        source = checkout / FILE
        source.parent.mkdir(parents=True)
        source.write_bytes(self.source.read_bytes())
        for name in ("run", "trial", "tracing"):
            (self.root / "bin" / (name + ".py")).write_text("raise AssertionError\n")
        files = [*self.root.glob("*.py"), *(self.root / "bin").iterdir()]
        inputs = {str(p.relative_to(self.root)): v._sha(p) for p in files}
        observation = self.root / "F1"
        observation.mkdir()
        put(observation / "observation.json", {"baseline": TASKS[0], "inputs": inputs})
        calls = []

        def launch(root, task, checked):
            calls.append((root, task, checked))
            self.trial(3, "c", task)

        arguments = (work, self.root, LABEL, TASKS, DEVICE)
        with self.assertRaises(ValueError):
            retest.consume(*arguments, "F1", run=launch)
        source.write_bytes((self.build / "edited.py").read_bytes())
        with (
            altered(
                observation / "observation.json",
                lambda o: o["inputs"].update({"bin/run.py": "0" * 64}),
            ),
            self.assertRaises(ValueError),
        ):
            retest.consume(*arguments, "F1", run=launch)
        self.assertEqual(calls, [])
        self.assertFalse((work / "retest-started.json").exists())
        with redirect_stdout(StringIO()):
            merged = retest.consume(*arguments, "F1", run=launch)
        self.assertEqual(merged, retest.replay(*arguments))
        self.assertEqual(calls, [(self.root, REPLAY, checkout)])
        with self.assertRaises(ValueError):
            retest.consume(*arguments, "F1", run=launch)
        self.assertEqual(len(calls), 1)

    def test_foreign_tasks_labels_rollback_or_supplement_cannot_claim_candidate(self):
        foreign = "c9200002r1"
        other = "UC" + foreign.upper()
        self.trial(1, "c", other)
        self.trial(3, "c", "UDC" + foreign.upper())
        for tasks in (
            (TASKS[0], other, TASKS[2]),
            (TASKS[0], TASKS[2], TASKS[1]),
            (TASKS[0], TASKS[1], "UR" + foreign.upper()),
        ):
            with self.subTest(tasks=tasks), self.assertRaises(ValueError):
                dimensions.assess(self.root, LABEL, *tasks, DEVICE)
        self.unbound(replacements={"c": "UDC" + foreign.upper()})
        self.unbound(replacements={"b1": REPLAY})
        shutil.rmtree(self.c)
        shutil.copytree(self.root / "scratch" / other, self.c)
        self.unbound()

    def test_distinct_process_run_and_deployment_even_for_internally_consistent_records(self):
        for changes in (
            {"pid": 100},
            {"instance": "engine-0"},
            {"run": "run-" + TASKS[0]},
            {"command": ["other"]},
        ):
            with self.subTest(changes=changes):
                self.trial(1, "c", TASKS[1], **changes)
                self.unbound()

    def test_engine_identity_and_device_must_survive_even_rehashed_summary(self):
        for change in (
            lambda engine: engine.update(instance="swapped"),
            lambda engine: engine.update(pid=52),
            lambda engine: engine["loaded"].update(gpu_uuid=DEVICE[:-1] + "1"),
            lambda engine: engine["loaded"].update(vllm_sha=self.meta["base"]),
        ):
            with (
                altered(
                    self.c / "process-end.json",
                    lambda data, change=change: change(data["processes"][0]),
                ) as end,
                altered(
                    self.c / "summary.json", lambda data: data.update(end_sha256=v._digest(end))
                ),
            ):
                self.unbound()
        for change in (
            lambda data: data.update(instance="other"),
            lambda data: data["modules"][MODULE].update(sha256=self.meta["base_sha256"]),
            lambda data: data["modules"][MODULE].update(path="/unrelated.py"),
        ):
            with altered(self.c / "modules-101.json", change):
                self.unbound()

    def test_missing_or_out_of_order_release_rejects_all_axes(self):
        for bad in (
            {"code": 1},
            {"code": False},
            {"start": 500},
            {"post": 500},
            {"time_ns": int((self.c / "lease").read_text()) + 1},
        ):
            with (
                self.subTest(clean=bad),
                altered(self.c / "clean", lambda clean, bad=bad: clean.update(bad)),
            ):
                self.unbound()
        with altered(
            self.b1 / "clean",
            lambda clean: clean.update(time_ns=int((self.c / "lease").read_text())),
        ):
            self.unbound()
        control = self.root / (TASKS[1] + ".control")
        acquired, released = control.read_text().splitlines()
        for lines in ([acquired], [released, acquired], [acquired, released, released]):
            control.write_text("\n".join(lines) + "\n")
            self.unbound()

    def test_present_but_inconsistent_fields_are_never_queued_as_missing(self):
        for name, change in (
            ("measure0.json", lambda w: w.update(run_id="other")),
            ("measure0.json", lambda w: w.update(workload_sha256="f" * 64)),
            ("measure0.json", lambda w: w.update(matched=0)),
            ("measure0.json", lambda w: w.update(start_ns=w["start_ns"] + 1)),
            ("measure0.json", lambda w: w["metrics"].update(output_tok_s=1)),
            ("measure0.json", lambda w: w.pop("concurrency")),
            ("summary.json", lambda w: w.update(begin_sha256="a" * 64)),
            ("summary.json", lambda w: w["windows"].pop()),
            ("command.json", lambda cmd: cmd.append("--other")),
        ):
            with self.subTest(name=name), altered(self.c / name, change):
                self.unbound()
        measure = self.c / "measure0.json"
        measure.unlink()
        measure.symlink_to(self.c / "absent.json")
        self.unbound()

    def test_replay_binds_proposal_source_compiled_bytes_and_checker_pins(self):
        for path in (
            self.source,
            self.build / "edited.py",
            self.build / "module.pyc",
            self.build / "candidate.patch",
            self.root / "extract.py",
            self.root / "judge.py",
        ):
            data = path.read_bytes()
            with self.subTest(file=path.name):
                path.write_bytes(data + b" ")
                self.unbound()
                path.write_bytes(data)
        with (
            altered(
                self.proposal, lambda d: d.update(text=d["text"].replace("return 2", "return 3"))
            ),
            altered(
                self.build / "build.json", lambda d: d.update(response_sha256=v._sha(self.proposal))
            ),
        ):
            self.unbound()

    def test_change_during_scoring_aborts_even_when_scores_unaffected(self):
        score = dimension_metrics.evaluate

        def change(*args, **kwargs):
            result = score(*args, **kwargs)
            with (self.c / "measure0.json").open("ab") as stream:
                stream.write(b" ")
            return result

        with patch.object(dimension_metrics, "evaluate", side_effect=change) as scorer:
            self.unbound()
            scorer.assert_called_once()
