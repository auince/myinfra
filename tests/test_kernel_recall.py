"""Closed council replay with fresh observations. No model, checkout, or accelerator."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework.pilots.kernel_loop import council, recall
from agent_framework.pilots.kernel_loop.coordinator import Ledger
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.layers import LAYERS, annotate
from agent_framework.pilots.kernel_loop.observe import save, sha
from agent_framework.pilots.kernel_loop.planner import load


def change(path, **fields):
    path.write_text(json.dumps(dict(load(path), **fields)))


class Recall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.folder = self.root / "C2"
        self.folder.mkdir()
        self.site = Site(self.root / "sites" / "one", "device-a", "F2", "UBF2")
        self.other = Site(self.root / "sites" / "two", "device-b", "F2", "UBF2")
        self.sites = [self.site, self.other]
        self.name = "vllm/v1/worker/test.py"
        src = self.root / "vllm" / self.name
        src.parent.mkdir(parents=True)
        src.write_text("x=1")
        self.index = {self.name: sha(src)}
        self.key = "c200001r1"
        self.work = self.folder / "C200001"
        self.proof = self.other.root / ("proof-" + self.key)
        self.build = self.other.root / ("build-" + self.key)
        self.enterContext(
            patch.object(recall, "inspect_baseline", return_value=dict(status="READY", tps=100))
        )
        self.replay = self.enterContext(
            patch.object(
                council,
                "replay",
                side_effect=lambda root, key: load(root / ("proof-" + key) / "verdict.json"),
            )
        )
        records = []
        for site in self.sites:
            site.root.mkdir(parents=True)
            (site.root / "judge.py").write_text("never run")
            for name in ("F1", "F2"):
                folder = site.root / name
                folder.mkdir()
                save(folder / "profile.json", dict(name=name, device=site.device))
                profile = sha(folder / "profile.json")
                save(
                    folder / "observation.json",
                    dict(
                        baseline="UB" + name,
                        profile_sha256=profile,
                        inputs={"judge.py": sha(site.root / "judge.py")},
                    ),
                )
                self.context(site, "UB" + name)
                if name == "F1":
                    records.append(
                        dict(
                            observation=name,
                            baseline="UBF1",
                            throughput=100,
                            device=site.device,
                            profile_sha256=profile,
                        )
                    )
        save(self.folder / "sites.json", records)

    def context(self, site, task):
        folder = site.root / "scratch" / task
        folder.mkdir(parents=True)
        save(
            folder / "run-context.json",
            dict(
                attempt_id=task,
                run_id=task + "-run",
                target="fixture",
                workload_sha256="inputs",
                framework_commit="base",
            ),
        )
        return folder

    def measured(self):
        self.proof.mkdir()
        self.build.mkdir()
        decision = dict(
            action="edit",
            diagnosis="diagnosis",
            rationale="rationale",
            file=self.name,
            edits=[dict(old="1", new="2")],
        )
        req = self.work / "round1-call2"
        req.mkdir()
        reply = dict(text=json.dumps(decision))
        save(req / "proposal.json", reply)
        save(self.other.root / (self.key + ".json"), reply)
        response = sha(req / "proposal.json")
        save(
            self.work / "decision1.json",
            dict(request=req.name, response_sha256=response, decision=decision),
        )
        (self.build / "edited.py").write_text("x=2")
        (self.build / "candidate.patch").write_text("example")
        source = sha(self.build / "edited.py")
        base = self.index[self.name]
        save(
            self.build / "build.json",
            dict(
                source_sha256=source,
                base_sha256=base,
                base="base",
                commit="candidate",
                file=self.name,
                patch_sha256=sha(self.build / "candidate.patch"),
                response_sha256=response,
            ),
        )
        save(
            self.proof / "plan.json",
            dict(
                judge_sha256=recall.JUDGE_SHA256,
                candidate_sha256=source,
                base_sha256=base,
                workload_sha256="work",
                gpu_uuid=self.other.device,
            ),
        )
        for role, task in zip(
            ("b1", "c", "b2"), ("UBF1", "UCC200001R1", "URC200001R1"), strict=True
        ):
            folder = (
                self.other.root / "scratch" / task
                if role == "b1"
                else self.context(self.other, task)
            )
            text = source if role == "c" else base
            save(
                self.proof / (role + ".json"),
                dict(
                    gpu_uuid=self.other.device,
                    source_sha256=text,
                    loaded_sha256=text,
                    run_id=task + "-run",
                    workload_sha256="work",
                    commit="candidate" if role == "c" else "base",
                    raw_sha256={"run-context.json": sha(folder / "run-context.json")},
                ),
            )
        perf = dict(baseline_tps=100, candidate_tps=101, speedup=1.01, threshold=1.02)
        save(
            self.proof / "verdict.json",
            dict(
                status="REJECT",
                **perf,
                formal=False,
                acceptance_eligible=False,
                reasons=["noise-adjusted threshold"],
                judge_sha256=recall.JUDGE_SHA256,
                evidence_sha256={
                    k: sha(self.proof / (k + ".json")) for k in ("plan", "b1", "c", "b2")
                },
            ),
        )
        result = dict(
            status="REJECT",
            turn=1,
            label=self.key,
            launched=True,
            reasons=["insufficient_speedup"],
            source_sha256=source,
            **perf,
        )
        save(self.work / "outcome.json", result)
        return decision, council.checked_trial(self.other.root, result)

    def seal(self, *, layered=True, legacy=False, fast_reject=False, start_layer=None):
        action = dict(
            action="brainstorm", count=2, parents=["root"], reason="test", instructions="assign"
        )
        director = self.folder / "director1"
        director.mkdir()
        with Ledger(self.folder / "tree.db", "C2", limits={"calls": 10 + len(LAYERS)}) as ledger:
            shared = dict(principle="baseline", summary="baseline", files=[], optimizer="myinfra")
            ledger.add("root", parents=[], **shared)
            ledger.finish("root", status="BASELINE", metrics={"tps": 100})
            ledger.import_trial(
                "l1r1",
                parents=["root"],
                **shared,
                status="BUILD_REJECT",
                metrics={},
                reasons=["unsupported import"],
                review=None,
            )
            settings = {} if start_layer is None else {"start_layer": start_layer}
            snapshot = council.overview(
                ledger, {"pct": {}}, 2, 2, 1, self.index if layered else None, **settings
            )
            save(director / "snapshot.json", snapshot)
            save(director / "proposal.json", dict(text=json.dumps(action)))
            ledger.decide("d1-1", action)
            for i in ([2, 1] if fast_reject else [1, 2]):
                work = self.folder / f"C2{i:05d}"
                work.mkdir()
                key = work.name.lower() + "r1"
                brief = dict(action, worker=i)
                if layered:
                    brief["stage"] = snapshot["stage"]
                save(work / "lineage.json", dict(brief=brief, inputs=[]))
                if i == 1:
                    decision, result = self.measured()
                else:
                    decision = dict(diagnosis="CANARY", rationale="CANARY")
                    row = dict(status="BUILD_REJECT", reasons=["unsupported import"])
                    if fast_reject:
                        decision["file"] = self.name
                        row = dict(
                            status="REJECT",
                            fast_rejected=True,
                            label=key,
                            launched=True,
                            turn=1,
                            reasons=["fast_reject_insufficient_speedup"],
                            baseline_tps=100,
                            candidate_tps=98,
                            speedup=0.98,
                        )
                    save(work / "outcome.json", row)
                    result = council.checked_trial(self.other.root, row)
                ledger.add(
                    key,
                    parents=["root"],
                    decision_id="d1-1",
                    optimizer="worker-" + key,
                    **council.description(decision),
                )
                council._finish_trial(ledger, key, result)
            data = ledger.snapshot()
        if layered:
            data = dict(annotate(data, **settings), **settings)
        if legacy:
            for n in data["nodes"]:
                del n["outcome_seq"]
        save(
            self.folder / "summary.json",
            dict(data, termination="budget", used=2, memory={"enabled": True}),
        )
        save(
            self.folder / "journal.jsonl", dict(event="director.finished", jobs=2, reason="budget")
        )
        self.replay.reset_mock()

    def read(self):
        return recall.read_council(self.folder, list(reversed(self.sites)), self.index)

    def test_legacy_budget_is_final_and_device_order_is_not_identity(self):
        self.seal(legacy=True)
        self.assertNotIn("start_layer", load(self.folder / "summary.json"))
        db = self.folder / "tree.db"
        before = sha(db)
        data, patches = self.read()
        self.replay.assert_called_once_with(self.other.root, self.key)
        self.assertEqual(sha(db), before)
        self.assertEqual(data["termination"], "budget")
        self.assertEqual(list(patches), [self.key])
        failed = next(n for n in data["nodes"] if n["status"] == "BUILD_REJECT")
        self.assertEqual(failed["reasons"], ["unsupported import"])
        self.assertNotIn("CANARY", json.dumps(data))
        self.assertEqual([n["layer"] for n in data["nodes"]], ["logic", "logic"])
        self.assertEqual(self.other.first, "UBF2")

    def test_replay_from_hardware_checks_the_start_layer(self):
        self.seal(start_layer="hardware")
        data, patches = self.read()
        self.assertEqual(list(patches), [self.key])
        self.assertEqual(data["start_layer"], "hardware")
        self.assertEqual([n["layer"] for n in data["nodes"]], ["hardware", "hardware"])
        summary = self.folder / "summary.json"
        original = load(summary)
        del original["start_layer"]
        summary.write_text(json.dumps(original))
        self.assertEqual(self.read()[0]["start_layer"], "hardware")
        for layer in ("logic", "unknown", None):
            with self.subTest(layer=layer):
                change(summary, start_layer=layer)
                with self.assertRaisesRegex(ValueError, "invalid council history"):
                    self.read()

    def test_run_preserves_start_layer_after_advancing(self):
        fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()

        def complete(config, prompt, out):
            if out.name != "director1":
                return fixture.complete(config, prompt, out)
            # The fixture's worker file is eligible only in the next of these two layers.
            advance = dict(
                action="advance", parents=[], count=0, reason="empty scope",
                instructions="", evidence=["scope"],
            )
            text = json.dumps(advance)
            save(out / "proposal.json", {"text": text})
            return text

        with patch.object(council, "complete", side_effect=complete), redirect_stdout(StringIO()):
            result = council.run(
                fixture.path, [fixture.site], fixture.root / "cfg", [], 1, 1,
                memory=False, start_layer="operator",
            )
        self.assertEqual(result, "budget")
        for name in ("epoch1.json", "epoch2.json", "summary.json"):
            self.assertEqual(load(fixture.path / name)["start_layer"], "operator")
        data, _ = fixture.replay()
        self.assertEqual(data["current_layer"], "hardware")
        self.assertEqual([d["layer"] for d in data["decisions"]], ["operator", "hardware"])

    def test_flat_recall(self):
        self.seal(layered=False)
        data, _ = self.read()
        self.assertEqual(data["nodes"][0]["layer"], "flat")
        self.assertEqual(data["decisions"][0]["layer"], "flat")

    def test_fast_reject_needs_no_rollback_or_patch_but_ordinary_reject_still_does(self):
        self.seal(fast_reject=True)
        data, patches = self.read()
        self.replay.assert_called_once_with(self.other.root, self.key)
        self.assertEqual(list(patches), [self.key])
        self.assertEqual(
            data["nodes"][0]["review"], dict(status="REJECT", fast_rejected=True, replayed=False)
        )
        outcome = self.folder / "C200002/outcome.json"
        change(outcome, fast_rejected=False)
        with self.assertRaises(ValueError):
            self.read()
        change(outcome, fast_rejected=True)
        (self.proof / "verdict.json").unlink()
        with self.assertRaises(ValueError):
            self.read()

    def test_reject_drift_without_disclosing_local_contents(self):
        self.seal()
        for path, values in [
            (self.folder / "summary.json", dict(used=1)),
            (self.folder / "journal.jsonl", dict(reason="director")),
            (self.folder / "director1/proposal.json", dict(text="CANARY")),
            (self.other.root / "F1/profile.json", dict(name="drift")),
            (
                self.other.root / "scratch/UBF2/run-context.json",
                dict(workload_sha256="new workload"),
            ),
            (
                self.other.root / "scratch/URC200001R1/run-context.json",
                dict(attempt_id="wrong run"),
            ),
            (self.build / "build.json", dict(base_sha256="wrong source")),
            (self.work / "outcome.json", dict(reasons=["CANARY"])),
            (self.work / "decision1.json", dict(request="../other")),
            (self.work / "round1-call2/proposal.json", dict(text="CANARY")),
            (self.proof / "plan.json", dict(gpu_uuid=self.site.device)),
            (self.proof / "verdict.json", dict(reasons=["altered"])),
        ]:
            with self.subTest(path=path):
                content = path.read_bytes()
                change(path, **values)
                with self.assertRaisesRegex(ValueError, "^invalid council history$"):
                    self.read()
                path.write_bytes(content)
        (self.site.root / self.proof.name).mkdir()
        with self.assertRaises(ValueError):
            self.read()

    def test_missing_ledger_is_not_created(self):
        with self.assertRaises(ValueError):
            self.read()
        self.assertFalse((self.folder / "tree.db").exists())
