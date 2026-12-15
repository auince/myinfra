"""Offline regression checks for checkpoint, early-stop and retry evidence."""

import json
import unittest
from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
from io import StringIO
from itertools import chain, repeat
from unittest.mock import patch

import test_kernel_adaptive as adaptive
import test_kernel_learning as accounting
import test_kernel_recall as archived

from agent_framework.pilots.kernel_loop import continuity, council, learning, recall
from agent_framework.pilots.kernel_loop.observe import save, sha
from agent_framework.pilots.kernel_loop.planner import load
from agent_framework.pilots.kernel_loop.resilience import load_checkpoint, save_checkpoint


def events(folder):
    return list(map(json.loads, (folder / "journal.jsonl").read_text().splitlines()))


def write_events(folder, rows):
    (folder / "journal.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class CouncilReview(unittest.TestCase):
    def fixture(self, cls):
        case = cls()
        self.addCleanup(case.doCleanups)
        case.setUp()
        return case

    def run_tree(self, f, budget=2, **options):
        def complete(config, prompt, out):
            digest = sha256(prompt.encode()).hexdigest()
            save(out / "request.json", dict(model="fixture", prompt_sha256=digest))
            return f.complete(config, prompt, out)

        self.enterContext(patch.object(learning, "catalog", return_value=f.index))
        with patch.object(council, "complete", side_effect=complete), redirect_stdout(StringIO()):
            return council.run(f.path, [f.site], f.root / "cfg", [], 1, budget, **options)

    def checkpoint(self, f, stage="hardware", parents=None):
        prev = f.root / "previous"
        prev.mkdir()
        save_checkpoint(
            prev, epoch=3, stage=stage, used=3, budget=5, parents=parents or {},
            termination="director_failed",
        )
        return prev

    def test_resumed_epochs_replay_learn_and_report_from_four(self):
        f = self.fixture(adaptive.AdaptiveCouncil)
        self.assertEqual(self.run_tree(f, 5, resume_from=self.checkpoint(f)), "budget")
        for name in ("summary.json", "director4/snapshot.json"):
            row = load(f.path / name)
            self.assertEqual(row["start_epoch"], 4)
            self.assertEqual(row["start_layer"], "hardware")
            self.assertEqual(row["resumed_from"], "hardware")
        self.assertEqual(f.replay()[0]["used"], 2)
        report = learning.report(f.root, [f.site])
        self.assertEqual(report["excluded"], {})
        self.assertEqual(
            [(w["epoch"], w["layer"]) for w in report["waves"]],
            [(4, "hardware"), (5, "hardware")],
        )
        self.assertEqual([r["epoch"] for r in continuity.report(f.path)["batches"]], [4, 5])

        # Legacy runs supplied only previous_epoch and the snapshot's stage.
        for name in ("summary.json", "director4/snapshot.json"):
            path = f.path / name
            row = load(path)
            for key in ("start_epoch", "start_layer", "resumed_from"):
                row.pop(key)
            path.write_text(json.dumps(row))
        rows = events(f.path)
        resume = next(r for r in rows if r["event"] == "director.resumed")
        for key in ("start_epoch", "start_layer", "resumed_from"):
            resume.pop(key)
        write_events(f.path, rows)
        self.assertEqual(f.replay()[0]["start_epoch"], 4)
        self.assertEqual(len(learning.report(f.root, [f.site])["waves"]), 2)
        last = next(r for r in rows if r["event"] == "director.request" and r["epoch"] == 5)
        last["epoch"] = 6
        write_events(f.path, rows)
        with self.assertRaises(ValueError):
            f.replay()
        self.assertFalse(learning.report(f.root, [f.site])["waves"])
        last["epoch"] = 5
        write_events(f.path, rows)
        (f.path / "epoch4.json").unlink()
        with self.assertRaises(ValueError):
            f.replay()

    def test_explicit_logic_overrides_checkpoint_and_conflicts_fail(self):
        f = self.fixture(adaptive.AdaptiveCouncil)
        self.run_tree(f, 1, resume_from=self.checkpoint(f), start_layer="logic")
        self.assertEqual(f.replay()[0]["start_layer"], "logic")
        opening = f.path / "director4/snapshot.json"
        self.assertEqual(load(opening)["resumed_from"], "hardware")
        for path, change in (
            (opening, dict(start_epoch=3)),
            (opening, dict(resumed_from="logic")),
            (f.path / "summary.json", dict(start_epoch=5)),
            (f.path / "summary.json", dict(start_epoch=True)),
        ):
            with self.subTest(change=change):
                original = path.read_bytes()
                archived.change(path, **change)
                with self.assertRaises(ValueError):
                    f.replay()
                path.write_bytes(original)

    def test_invalid_stage_and_missing_parent_fail_before_consulting(self):
        for args, pattern in (
            (dict(stage="unknown"), "checkpoint stage"),
            (dict(parents={"c700001r1": {}}), "checkpoint parent evidence for c700001r1"),
        ):
            with self.subTest(args=args):
                f = self.fixture(adaptive.AdaptiveCouncil)
                with self.assertRaisesRegex(ValueError, pattern):
                    self.run_tree(f, resume_from=self.checkpoint(f, **args))
                self.assertFalse(f.directors)

    def test_resume_rechecks_parent_and_binds_its_patch_to_the_child(self):
        f = self.fixture(archived.Recall)
        f.seal(start_layer="hardware")
        # An interrupted writer can have a committed ledger without a summary.
        (f.folder / "summary.json").unlink()
        save_checkpoint(f.folder, epoch=1, stage="hardware", used=2, budget=3, parents={f.key: {}})
        for site in f.sites:
            profile = site.root / "F2/profile.json"
            archived.change(profile, pct={})
            archived.change(site.root / "F2/observation.json", profile_sha256=sha(profile))
        self.enterContext(patch.object(council, "catalog", return_value=f.index))
        baseline = dict(status="READY", tps=100)
        self.enterContext(patch.object(council, "inspect_baseline", return_value=baseline))
        error = council.PreflightError("static validation failed")
        self.enterContext(patch.object(council, "propose", side_effect=error))

        def complete(config, prompt, out):
            action = dict(
                action="continue", parents=[f.key], count=1, reason="test", instructions="try"
            )
            text = json.dumps(action)
            save(out / "proposal.json", {"text": text})
            return text

        self.enterContext(patch.object(council, "complete", side_effect=complete))
        self.enterContext(redirect_stdout(StringIO()))

        def resume(name):
            return council.run(
                f.root / name, f.sites, f.root / "cfg", [], 1, 1,
                resume_from=f.folder, memory=False,
            )

        self.assertEqual(resume("C3"), "budget")
        f.replay.assert_called_once_with(f.other.root, f.key)
        dest = f.root / "C3"
        self.assertEqual(load_checkpoint(dest)["parent_ids"], [f.key])
        data, patches = recall.read_council(dest, f.sites, f.index)
        self.assertEqual([n["parents"] for n in data["nodes"]], [[f.key]])
        self.assertFalse(patches)
        lineage = dest / "C300001/lineage.json"
        self.assertEqual(load(lineage)["inputs"], [sha(f.build / "candidate.patch")])
        archived.change(lineage, inputs=["0" * 64])
        with self.assertRaises(ValueError):
            recall.read_council(dest, f.sites, f.index)
        (f.build / "candidate.patch").write_text("changed")
        with self.assertRaisesRegex(ValueError, "checkpoint parent evidence"):
            resume("C4")

    def test_stagnation_is_published_and_replayed_only_after_sealed_epochs(self):
        f = self.fixture(adaptive.AdaptiveCouncil)
        result = self.run_tree(f, 4, max_stagnant_epochs=2, resume_from=self.checkpoint(f))
        self.assertEqual(result, "stagnation")
        self.assertTrue(list((f.root / ".council-memory").glob("*/C8.json")))
        self.assertEqual(f.replay()[0]["termination"], "stagnation")
        self.assertEqual(len(learning.report(f.root, [f.site])["waves"]), 2)
        rows = events(f.path)
        stop = next(r for r in rows if r["event"] == "director.early_stop")
        for change in (
            dict(epoch=4), dict(stagnant_epochs=1), dict(reason="operator"), dict(event="missing")
        ):
            with self.subTest(change=change):
                write_events(f.path, [dict(r, **change) if r is stop else r for r in rows])
                with self.assertRaises(ValueError):
                    f.replay()
                self.assertFalse(learning.report(f.root, [f.site])["waves"])
        work = next(r for r in rows if r["event"] == "node.finished")
        write_events(f.path, [*rows[:-1], work, rows[-1]])
        with self.assertRaises(ValueError):
            f.replay()
        write_events(f.path, rows)
        archived.change(f.path / "checkpoint.json", termination="operator")
        with self.assertRaises(ValueError):
            f.replay()
        archived.change(f.path / "checkpoint.json", termination="stagnation")
        (f.path / "epoch4.json").unlink()
        with self.assertRaises(ValueError):
            f.replay()

    def test_interrupted_run_is_excluded_from_learning_and_publication(self):
        f = self.fixture(adaptive.AdaptiveCouncil)
        f.failed.add("director5")
        self.assertEqual(self.run_tree(f, resume_from=self.checkpoint(f)), "director_failed")
        self.assertFalse(list((f.root / ".council-memory").glob("*/C8.json")))
        self.assertEqual(f.replay()[0]["used"], 1)  # Read-only audit of the completed prefix.
        with self.assertRaises(ValueError):
            recall._sealed(f.path)
        self.assertFalse(learning.report(f.root, [f.site])["waves"])

    def test_legacy_start_layer_validates_transitions_and_checkpoint_after_advance(self):
        f = self.fixture(adaptive.AdaptiveCouncil)
        original = f.complete

        def advance(config, prompt, out):
            if out.name != "director1":
                return original(config, prompt, out)
            action = dict(action="advance", parents=[], count=0, reason="empty",
                          instructions="", evidence=["scope"])
            text = json.dumps(action)
            save(out / "proposal.json", {"text": text})
            return text

        with patch.object(f, "complete", side_effect=advance):
            self.run_tree(f, 1, start_layer="operator", director_retries=1)
        self.assertEqual(load_checkpoint(f.path)["stage"], "hardware")
        for name in ("summary.json", "director1/snapshot.json"):
            path = f.path / name
            data = load(path)
            del data["start_layer"]
            path.write_text(json.dumps(data))
        self.assertEqual(f.replay()[0]["start_layer"], "operator")
        changes = (("director1", "bad"), ("director1", "logic"), ("director2", "operator"))
        for name, layer in changes:
            with self.subTest(name=name, layer=layer):
                path = f.path / name / "snapshot.json"
                original = path.read_bytes()
                archived.change(path, stage=dict(load(path)["stage"], key=layer))
                with self.assertRaises(ValueError):
                    f.replay()
                path.write_bytes(original)

    def test_wait_then_paid_retry_counts_one_consultation_and_two_calls(self):
        f = self.fixture(adaptive.AdaptiveCouncil)
        original = f.complete

        def invalid_once(config, prompt, out):
            if out.name == "director1" and not (f.path / "failed-director1-val1").exists():
                save(out / "proposal.json", {"text": "[]"})
                return "[]"
            return original(config, prompt, out)

        slots = chain([council.CapacityTimeout()], repeat(nullcontext()))
        with (
            patch.object(council, "capacity", side_effect=slots),
            patch.object(f, "complete", side_effect=invalid_once),
        ):
            self.run_tree(
                f, 1, director_retries=1, director_validation_retries=1, _sleep=lambda _: None
            )
        report = continuity.report(f.path)
        self.assertEqual(report["feedback"]["consultations"], 1)
        (wave,) = learning.report(f.root, [f.site])["waves"]
        self.assertEqual(wave["api"]["director_calls"], 2)
        rows = events(f.path)
        last = next(i for i, r in enumerate(rows) if r["event"] == "director.validation_retry")
        partial = [(r["ts_ns"], r) for r in rows[: last + 1]]
        self.assertEqual(continuity._feedback(partial, partial[-1][0])["consultations"], 0)

    def test_legacy_wait_only_retry_requires_one_unambiguous_director_receipt(self):
        f = self.fixture(accounting.Learning)
        folder = f.tree("C8")
        f.tree("C9", refs=["C8"])
        rows = events(folder)
        i = next(i for i, row in enumerate(rows) if row["event"] == "api.start")
        retry = dict(
            event="director.retry", epoch=1, attempt=1, reason="CapacityTimeout",
            ts_ns=rows[i]["ts_ns"],
        )
        rows.insert(i, retry)
        write_events(folder, rows)
        self.assertEqual(len(f.report()["waves"]), 2)
        start, end = rows[i + 1 : i + 3]
        for window in (
            [dict(retry, reason="TransportError"), start, end],
            [start, end, retry],
            [retry, start, start, end],
            [retry, start, end, end],
        ):
            write_events(folder, rows[:i] + window + rows[i + 3 :])
            self.assertFalse(f.report()["waves"])
        write_events(folder, rows)
        costs = f.states["C8"][0]["costs"]
        costs["calls"] += 1
        self.assertFalse(f.report()["waves"])
        costs["calls"] -= 1
        failed = folder / "failed-director1-1"
        failed.mkdir()
        save(failed / "role.json", dict(role="director", request="director1"))
        self.assertFalse(f.report()["waves"])
