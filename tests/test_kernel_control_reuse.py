"""Reproduce missing token timestamps and stock b2 reconciliation using synthetic files."""

import shutil
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import test_kernel_dimension_binding as binding

from agent_framework.pilots.kernel_loop import (
    dimension_queue,
    dimension_report,
    dimensions,
    recall,
    recovery,
    retest,
)
from agent_framework.pilots.kernel_loop import verifier as v
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import SiteUnsafe, event

DEVICE, LABEL, IDS = binding.DEVICE, binding.LABEL, binding.TASKS
NEXT = "c9200002r1"
UDL = "UDL" + LABEL.upper()
UX = "UX" + NEXT.upper()


def bind_target(folder):
    ctx = {**v._load(folder / "run-context.json"), "target": "fixture"}
    summary = {**v._load(folder / "summary.json"), "context": ctx}
    binding.put(folder / "run-context.json", ctx)
    binding.put(folder / "summary.json", summary)


def coalesce(folder):
    path = folder / "measure0.json"
    row = v._load(path)
    events = row["raw"]["requests"][0]["events"]
    events.pop(0)
    events[0]["count"] = 2
    row["metrics"]["coalesced_requests"] = 1
    binding.put(path, row)
    summary = v._load(folder / "summary.json")
    summary["windows"][3]["metrics"] = row["metrics"]
    binding.put(folder / "summary.json", summary)


class ControlReuse(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(
            patch("subprocess.Popen", side_effect=AssertionError("unexpected process"))
        )
        self.f = binding.DimensionBinding()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.root = self.f.root
        self.base = self.f.meta["base"]
        self.site = Site(self.root, DEVICE, "F1", IDS[-1])
        self.tree = self.root.parents[1] / "C92"
        self.previous = self.tree / LABEL[:-2].upper()
        self.work = self.tree / NEXT[:-2].upper()
        self.previous.mkdir(parents=True)
        self.work.mkdir()
        self.launch = Mock(side_effect=AssertionError("unexpected UX"))
        binding.put(
            self.tree / "sites.json", [{"device": DEVICE, "baseline": IDS[0], "observation": "F1"}]
        )
        for name in ("run", "trial", "tracing"):
            (self.root / "bin" / (name + ".py")).write_text("raise AssertionError\n")
        paths = [*self.root.glob("*.py"), *(self.root / "bin").iterdir()]
        inputs = {str(p.relative_to(self.root)): v._sha(p) for p in paths}
        (self.root / "F1").mkdir()
        binding.put(self.root / "F1" / "observation.json", {"inputs": inputs, "baseline": IDS[0]})
        checkout = self.root / ("checkout-" + LABEL) / binding.FILE
        checkout.parent.mkdir(parents=True)
        checkout.write_bytes((self.f.build / "edited.py").read_bytes())
        shutil.copytree(self.f.build, self.root / ("build-" + NEXT))
        shutil.copyfile(self.f.proposal, self.root / (NEXT + ".json"))
        event(self.tree, "device.start", device=DEVICE, node=LABEL)
        event(self.previous, "verifier.start", ids=IDS, turn=1)
        bind_target(self.f.b2)
        coalesce(self.f.b2)
        coalesce(self.f.c)
        original = self.f.assess()
        jobs = dimension_queue.enqueue(self.previous, original)
        self.assertEqual(jobs, {"c": ["latency"], "b2": ["latency"]})
        self.assertEqual(v.inspect_baseline(self.root, IDS[2])["status"], "INVALID")

    def complete(self, *, missing=False):
        def fake_trial(root, task, checkout=None):
            self.assertEqual(root, self.root)
            if checkout is not None:
                self.assertEqual(task, binding.REPLAY)
                self.f.trial(3, "c", task)
            else:
                self.assertEqual(task, UDL)
                self.udl = self.f.trial(4, "b2", task)
                bind_target(self.udl)
                if missing:
                    coalesce(self.udl)

        merged = retest.consume(self.previous, self.root, LABEL, IDS, DEVICE, "F1", run=fake_trial)
        event(self.tree, "device.end", device=DEVICE, node=LABEL)
        event(self.tree, "device.start", device=DEVICE, node=NEXT)
        return merged

    def recover(self):
        return recovery.recover(
            self.site, self.work, NEXT, self.base, v.inspect_baseline, self.launch
        )

    def replay(self, proof):
        controls = {self.root: IDS[2]}
        row = {"status": "INVALID", "recovery": proof}
        site = recall._recover_control([self.site], controls, row, NEXT, self.work)
        self.assertEqual(site, self.root)
        return controls[self.root]

    def test_reuse_is_next_first_only_and_replays_without_prior_outcome(self):
        merged = self.complete()
        self.assertEqual(merged["dimensions"]["latency"]["status"], "PASS")
        before = (self.previous / "dimensions-final.json").read_bytes()
        proof = self.recover()
        self.launch.assert_not_called()
        self.assertEqual(self.site.first, UDL)
        self.assertEqual(proof["prior"], IDS[-1])
        self.assertEqual(proof["task"], UDL)
        self.assertEqual(proof["donor_sha256"], merged["supplemental_task_sha256"]["b2"])
        self.assertEqual(self.replay(proof), UDL)
        self.assertFalse((self.previous / "outcome.json").exists())
        self.assertFalse((self.root / (UX + ".control")).exists())
        self.assertEqual(before, (self.previous / "dimensions-final.json").read_bytes())
        current = (UDL, "UC" + NEXT.upper(), "UR" + NEXT.upper())
        self.f.trial(5, "c", current[1])
        self.f.trial(6, "b2", current[2])
        result = dimensions.assess(self.root, NEXT, *current, DEVICE)
        self.assertEqual(result["task_sha256"]["b1"], proof["donor_sha256"])
        event(self.work, "verifier.start", ids=current, turn=1)
        event(self.tree, "device.end", device=DEVICE, node=NEXT)
        binding.put(self.work / "outcome.json", {"status": "REJECT", "recovery": proof})
        active = list(dimension_report.iter_trials(self.tree, [self.root]))
        self.assertEqual([t[3] for t in active], [IDS, current])
        self.assertEqual(v.inspect_baseline(self.root, IDS[2])["status"], "INVALID")
        with self.assertRaises(ValueError):
            self.replay({**proof, "donor_sha256": "f" * 64})
        (self.udl / "lease").write_text("1")
        with self.assertRaises(ValueError):
            self.replay(proof)
        self.assertEqual(len(list(dimension_report.iter_trials(self.tree, [self.root]))), 1)

    def test_carry_over_after_failed_candidate_has_no_second_choice_or_recursion(self):
        self.complete()
        proof = self.recover()
        binding.put(self.work / "outcome.json", {"status": "INVALID", "recovery": proof})
        event(self.tree, "device.end", device=DEVICE, node=NEXT)
        later = self.tree / "C9200003"
        later.mkdir()
        with patch.object(retest, "replay", wraps=retest.replay) as replay:
            self.assertIsNone(
                recovery.recover(
                    self.site, later, "c9200003r1", self.base, v.inspect_baseline, self.launch
                )
            )
        replay.assert_called_once_with(self.previous, self.root, LABEL, IDS, DEVICE)
        self.assertEqual(self.site.first, UDL)
        self.launch.assert_not_called()

    def test_invalid_or_missing_supplement_still_requires_ux(self):
        self.complete(missing=True)
        self.assertEqual(v.inspect_baseline(self.root, UDL)["status"], "INVALID")
        self.launch.side_effect = lambda root, task: bind_target(self.f.trial(5, "b1", task))
        proof = self.recover()
        self.launch.assert_called_once_with(self.root, UX)
        self.assertEqual(self.replay(proof), UX)
        self.assertNotIn("kind", proof)

    def test_legacy_ux_can_coexist_with_ready_udl(self):
        self.complete()
        bind_target(self.f.trial(5, "b1", UX))
        event(self.work, "control.recovery.ready", prior=IDS[2], task=UX)
        proof = recovery.receipt(self.site, IDS[2], NEXT, self.base, v.inspect_baseline)
        self.assertEqual(self.replay(proof), UX)
        self.assertNotIn("kind", proof)

    def test_tampering_never_becomes_silent_ux_fallback(self):
        self.complete()
        for path in (
            self.previous / "dimension-retest.json",
            self.previous / "retest-started.json",
            self.previous / "dimensions-final.json",
            self.previous / "supplemental.json",
            self.previous / "journal.jsonl",
            self.root / (UDL + ".control"),
            self.udl / "run-context.json",
            self.udl / "measure4.json",
        ):
            with self.subTest(file=path.name):
                data = path.read_bytes()
                path.write_text("{}")
                with self.assertRaises(SiteUnsafe):
                    self.recover()
                self.assertTrue((self.root / "PAUSED.json").is_file())
                self.assertEqual(self.site.first, IDS[-1])
                self.launch.assert_not_called()
                (self.root / "PAUSED.json").unlink()
                path.write_bytes(data)

    def test_claimed_but_deleted_supplement_pauses(self):
        self.complete()
        shutil.rmtree(self.udl)
        (self.root / (UDL + ".control")).unlink()
        with self.assertRaises(SiteUnsafe):
            self.recover()
        self.launch.assert_not_called()

    def test_same_tree_only_and_valid_ur_never_refreshed(self):
        self.complete()
        reader = Mock(return_value={"status": "READY"})
        self.assertIsNone(
            recovery.recover(self.site, self.work, NEXT, self.base, reader, self.launch)
        )
        reader.assert_called_once_with(self.root, IDS[-1])
        self.launch.assert_not_called()
        for task in ("UDL" + NEXT.upper(), "UDLC9400001R1", "UDC" + LABEL.upper(), UDL[:-1] + "2"):
            self.assertFalse(recovery.supplemental_first(task, NEXT))
        self.assertTrue(recovery.supplemental_first("UDLC123400001R1", "c123400002r1"))

    def test_rebind_after_replay_and_reject_late_raw_change(self):
        self.complete()
        replay = retest.replay

        def replace_after_replay(*args):
            merged = replay(*args)
            binding.put(self.udl / "unbound.json", {})
            return merged

        with (
            patch.object(retest, "replay", side_effect=replace_after_replay),
            self.assertRaises(SiteUnsafe),
        ):
            self.recover()
        self.launch.assert_not_called()

    def test_legacy_and_supplement_receipts_never_mix(self):
        self.complete()
        proof = self.recover()
        bind_target(self.f.trial(5, "b1", UX))
        with self.assertRaises(ValueError):
            self.replay(proof)
