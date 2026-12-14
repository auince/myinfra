"""Offline identity reconstruction and aggregate-only diagnostics over council journals."""

import hashlib
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import call, patch

from agent_framework.pilots.kernel_loop import dimension_queue, dimensions, retest
from agent_framework.pilots.kernel_loop import dimension_report as dr
from agent_framework.pilots.kernel_loop.dispatch import Site

A = "GPU-12345678-aaaa-bbbb-cccc-111111111111"
B = "GPU-87654321-aaaa-bbbb-cccc-222222222222"
PRIVATE = "private-fixture"


def event(folder, ts, name, **fields):
    with (folder / "journal.jsonl").open("a") as stream:
        print(json.dumps(dict(event=name, ts_ns=ts, **fields)), file=stream)


def outcome(correctness="PASS", throughput="REJECT", latency="MISSING"):
    dimensions = {}
    for key, status in zip(
        ("correctness", "throughput", "latency"), (correctness, throughput, latency), strict=True
    ):
        dimensions[key] = {
            "status": status,
            "reasons": [PRIVATE],
            "metrics": {"value": 1.0},
            "missing_roles": ["c"] if status == "MISSING" else [],
        }
    return {
        "formal": False,
        "acceptance_eligible": False,
        "dimensions": dimensions,
        "evidence_sha256": "1" * 64,
        "binding_sha256": "2" * 64,
        "task_sha256": {"b1": "3" * 64, "c": "4" * 64, "b2": "5" * 64},
        "retest": [name for name, row in dimensions.items() if row["status"] == "MISSING"],
    }


def task(site, name, device):
    (site / "scratch" / name).mkdir(parents=True, exist_ok=True)
    (site / (name + ".control")).write_text(
        f"log {PRIVATE}\n{device[:12]} acquired MiB 14\ntrace\n{device[:12]} released\n"
    )


def snapshot(folder):
    return {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file()}


class DimensionReport(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.run = self.home / "C10"
        self.left, self.right = [self.home / (PRIVATE + suffix) for suffix in ("left", "right")]
        self.sites = [self.right, self.left]
        for folder in (self.run, *self.sites):
            folder.mkdir()
        for site, device in [(self.left, A), (self.right, B)]:
            task(site, "UBF5", device)
        self.registry = self.run / "sites.json"
        self.registry.write_text(json.dumps([{"device": d, "baseline": "UBF5"} for d in (A, B)]))
        self.assess = self.enterContext(patch.object(dr, "_assess", return_value=outcome()))
        self.enterContext(
            patch("subprocess.Popen", side_effect=AssertionError("unexpected launch"))
        )

    def job(
        self,
        index,
        *,
        device=A,
        first="UBF5",
        frozen="INVALID",
        verify=True,
        closed=True,
        begin=None,
        recover=None,
    ):
        work = self.run / f"C10{index:05d}"
        work.mkdir()
        label = work.name.lower() + "r1"
        site = self.left if device == A else self.right
        ids = (first, "UC" + label.upper(), "UR" + label.upper())
        when = index * 20 if begin is None else begin
        event(self.run, when, "device.start", node=label, device=device)
        if recover is not None:
            fresh = "UX" + label.upper()
            task(site, fresh, device)
            event(work, when + 1, "control.recovery.ready", task=fresh, prior=recover)
        task(site, ids[1], device)
        event(work, when + 2, "candidate.start", task=ids[1], turn=1)
        if verify:
            task(site, ids[2], device)
            event(work, when + 4, "rollback.start", task=ids[2], turn=1)
            event(work, when + 6, "verifier.start", ids=ids, turn=1)
        if closed:
            event(self.run, when + 8, "device.end", node=label, device=device)
            if frozen:
                (work / "outcome.json").write_text(json.dumps({"label": label, "status": frozen}))
        return site, work, label, ids, device

    def test_independent_dimensions_only_missing_retested(self):
        a = self.job(1)
        b = self.job(2, device=B, frozen="PASS", begin=21)
        c = self.job(3, first=a[3][2], frozen="REJECT")
        self.job(4, verify=False)
        self.job(5, closed=False, device=B)
        self.assertEqual(list(dr.iter_trials(self.run, self.sites)), [a, b, c])
        self.assess.assert_not_called()
        self.assess.side_effect = [
            outcome(),
            outcome("INVALID", "MISSING", "REJECT"),
            outcome("REJECT", "PASS", "PASS"),
        ]
        before = snapshot(self.home)
        result = dr.report(self.run, self.sites)
        self.assertEqual(snapshot(self.home), before)
        self.assertEqual(
            self.assess.call_args_list,
            [call(site, key, *ids, dev) for site, _, key, ids, dev in (a, b, c)],
        )
        self.assertEqual(result["state"], "unsealed")
        self.assertEqual(result["unmatched"], {"missing_verifier": 1})
        self.assertEqual(
            result["jobs"],
            {"closed": 4, "unfinished": 1, "identified": 3, "assessed": 3, "unmatched": 1},
        )
        self.assertEqual(result["frozen"], {"PASS": 1, "REJECT": 1, "INVALID": 1, "UNKNOWN": 0})
        self.assertEqual(
            result["dimensions"]["correctness"],
            {"measured": 2, "passed": 1, "rejected": 1, "invalid": 1, "missing": 0},
        )
        for name in ("throughput", "latency"):
            self.assertEqual(
                result["dimensions"][name],
                {"measured": 2, "passed": 1, "rejected": 1, "invalid": 0, "missing": 1},
            )
        self.assertEqual(result["retest"], {"correctness": 0, "throughput": 1, "latency": 1})
        self.assertFalse(result["formal"] or result["acceptance_eligible"])
        self.assert_public(json.dumps(result))

    def assert_public(self, serialized):
        for item in (str(self.home), PRIVATE, A[:12], B[:12], "C10", "c10", "UBF5"):
            self.assertNotIn(item, serialized)

    def test_recovery_survives_failed_candidate_and_absent_registry(self):
        self.registry.unlink()
        a = self.job(1, frozen=None)
        self.job(2, first=a[3][2], recover=a[3][2], verify=False)
        c = self.job(3, first="UXC1000002R1")
        d = self.job(4, first="UXC1000004R1", recover=c[3][2])
        sites = [Site(self.left, A, "F5", "later-rollbacks-irrelevant")]
        self.assertEqual(list(dr.iter_trials(self.run, sites)), [a, c, d])
        self.assertEqual(dr.report(self.run, sites)["frozen"]["UNKNOWN"], 1)

    def test_prior_must_match_latest_same_device_control(self):
        a = self.job(1)
        b = self.job(2, device=B)
        self.job(3, first=b[3][2])
        self.job(4, first="UBF5", device=B)
        self.assertEqual(list(dr.iter_trials(self.run, self.sites)), [a, b])
        self.assertEqual(dr.report(self.run, self.sites)["unmatched"], {"unbound_prior": 2})

    def test_prior_rollback_unique_across_sites_even_with_shared_observation(self):
        a = self.job(1)
        self.job(2, first=a[3][2])
        task(self.right, a[3][2], B)
        self.assertEqual(dr.report(self.run, self.sites)["unmatched"], {"ambiguous_task": 2})
        self.assess.assert_not_called()

    def test_site_must_be_unique_and_device_bound(self):
        site, _, _, ids, _ = self.job(1)
        bad = [Site(site, B, "F5", "UBF5")]
        self.assertEqual(dr.report(self.run, bad)["unmatched"], {"unbound_site": 1})
        task(self.right, ids[1], B)
        self.assertEqual(dr.report(self.run, self.sites)["unmatched"], {"ambiguous_task": 1})
        (site / (ids[1] + ".control")).unlink()
        (site / "scratch" / ids[1]).rmdir()
        self.assertEqual(dr.report(self.run, self.sites)["unmatched"], {"unbound_site": 1})
        self.assess.assert_not_called()

    def test_missing_linked_reversed_and_wrong_device_controls(self):
        site, _, _, ids, _ = self.job(1)
        path = site / (ids[2] + ".control")
        for text in (
            f"{B[:12]} acquired MiB 14\n{B[:12]} released\n",
            f"{A[:12]} released\n{A[:12]} acquired MiB 14\n",
            f"{A[:12]} acquired MiB 14\n",
            path.read_text() * 2,
        ):
            path.write_text(text)
            self.assertEqual(
                dr.report(self.run, self.sites)["unmatched"], {"invalid_device_control": 1}
            )
        path.unlink()
        self.assertEqual(list(dr.iter_trials(self.run, self.sites)), [])
        path.symlink_to(site / (ids[1] + ".control"))
        self.assertEqual(list(dr.iter_trials(self.run, self.sites)), [])
        self.assess.assert_not_called()

    def test_tampered_marker_label_and_outcome(self):
        _, work, label, ids, _ = self.job(1)
        path = work / "journal.jsonl"
        original = path.read_text()
        for text in (
            original.replace(ids[1], "../" + PRIVATE),
            original.replace(json.dumps(list(ids)), json.dumps([ids[0], ids[2], ids[1]])),
            original.replace('"turn": 1', '"turn": true'),
            original.replace('"ts_ns": 26', '"ts_ns": 52'),
            original.replace('"ts_ns": 26', '"ts_ns": 23'),
            original.replace('"ids":', '"ids": [], "ids":'),
            original + original,
        ):
            path.write_text(text)
            self.assertEqual(list(dr.iter_trials(self.run, self.sites)), [])
        path.write_text(original)
        (work / "outcome.json").write_text(json.dumps({"label": PRIVATE}))
        self.assertEqual(dr.report(self.run, self.sites)["unmatched"], {"unbound_outcome": 1})
        root_log = self.run / "journal.jsonl"
        root_log.write_text(root_log.read_text().replace(label, "../" + PRIVATE))
        self.assertEqual(dr.report(self.run, self.sites)["unmatched"], {"invalid_node": 1})
        self.assess.assert_not_called()

    def test_device_collision_and_unclosed_records(self):
        self.job(1)
        self.registry.write_text(json.dumps([{"device": A}, {"device": A[:12] + "-other"}]))
        self.assertEqual(dr.report(self.run, self.sites)["unmatched"], {"ambiguous_device": 1})
        self.registry.unlink()
        self.job(2, begin=22)
        self.job(3, device=B, closed=False)
        event(self.run, 70, "director.finished")
        self.job(4)
        result = dr.report(self.run, self.sites)
        self.assertEqual(result["state"], "finished")
        self.assertEqual(result["unmatched"], {"device_overlap": 2})
        self.assertEqual(result["jobs"]["unfinished"], 1)
        self.assertEqual(result["issues"], {"missing_device_end": 1})
        self.assess.assert_not_called()

    def test_assessment_failure_or_illegal_retest_does_not_trigger_work(self):
        a = self.job(1)
        b = self.job(2, first=a[3][2])
        self.job(3, first=b[3][2])
        self.assess.side_effect = [
            ValueError(PRIVATE),
            {**outcome(), "retest": ["throughput"]},
            {**outcome(), "formal": True},
        ]
        data = dr.report(self.run, self.sites)
        self.assert_public(json.dumps(data))
        self.assertEqual(data["issues"], {"assessment_unavailable": 3})
        self.assertEqual(data["jobs"]["assessed"], 0)
        self.assertEqual(sum(data["retest"].values()), 0)

    def test_cli_exclusive_private_export_outside_history(self):
        _, work, _, _, _ = self.job(1)
        event(self.run, 35, "director.finished")
        dest = self.home / "export"
        argv = ["report", self.run, "--site", self.left, "--site", self.right, "--output", dest]
        stdout = StringIO()
        with patch("sys.argv", list(map(str, argv))), redirect_stdout(stdout):
            dr.main()
        self.assert_public(stdout.getvalue())
        self.assertEqual(
            json.loads(stdout.getvalue()), json.loads((dest / "summary.json").read_bytes())
        )
        self.assertEqual(
            json.loads((dest / (work.name + ".json")).read_bytes()),
            {"frozen": "INVALID", "assessment": outcome()},
        )
        self.assertEqual(dest.stat().st_mode & 0o777, 0o700)
        for p in dest.iterdir():
            self.assertEqual(p.stat().st_mode & 0o777, 0o600)
        alias = self.home / "linked"
        alias.symlink_to(self.left, target_is_directory=True)
        before = snapshot(self.home)
        for target in (dest, self.run / "new", alias / "new", self.right / "new"):
            with self.assertRaises((ValueError, FileExistsError)):
                dr.report(self.run, self.sites, output=target)
        self.assertEqual(before, snapshot(self.home))
        errors = StringIO()
        with (
            patch("sys.argv", list(map(str, argv))),
            redirect_stderr(errors),
            self.assertRaises(SystemExit),
        ):
            dr.main()
        self.assert_public(errors.getvalue())
        self.assess.assert_called_once()

    def supplemental(self, folder, *, result="PASS", original=None):
        """Produce real queue records. Only simulated read-only role measurements are stubbed."""
        base = original or outcome()
        self.assess.return_value = base
        folder.mkdir(parents=True, exist_ok=True)
        jobs = dimension_queue.enqueue(folder, base)
        ticket = folder / "dimension-retest.json"
        claim = {
            "requested": jobs,
            "ticket_sha256": hashlib.sha256(ticket.read_bytes()).hexdigest(),
        }
        (folder / "retest-started.json").write_text(json.dumps(claim))
        extra = outcome("REJECT", "PASS", result)
        extra["evidence_sha256"] = "6" * 64
        extra["requested"] = jobs
        for role in jobs:
            extra["task_sha256"][role] = "7" * 64
        merged = dimension_queue.merge(base, extra, jobs)
        (folder / "supplemental.json").write_text(json.dumps(extra))
        (folder / "dimensions-final.json").write_text(json.dumps(merged))
        reader = self.enterContext(patch.object(dimensions, "assess"))
        reader.side_effect = lambda *args, replacements=None: extra if replacements else base
        return merged

    def test_inline_real_replay_and_preserve_unrelated_first_results(self):
        site, work, key, ids, dev = self.job(1)
        merged = self.supplemental(work)
        before = snapshot(self.run)
        dest = self.home / "private-output"
        with patch.object(retest, "replay", wraps=retest.replay) as replay:
            result = dr.report(self.run, self.sites, output=dest)
            replay.assert_called_once_with(work, site, key, ids, dev)
        self.assertEqual(before, snapshot(self.run))
        self.assert_public(json.dumps(result))
        self.assertEqual(result["frozen"]["INVALID"], 1)
        self.assertEqual(result["dimensions"]["latency"]["missing"], 1)
        self.assertEqual(result["retest"]["latency"], 1)
        after = result["after_retest"]
        self.assertEqual(after["replayed"], 1)
        self.assertEqual(after["roles"], 1)
        self.assertEqual(after["issues"], {})
        self.assertEqual(after["dimensions"]["correctness"]["passed"], 1)
        self.assertEqual(after["dimensions"]["throughput"]["rejected"], 1)
        self.assertEqual(after["dimensions"]["latency"]["passed"], 1)
        self.assertEqual(after["dimensions"]["latency"]["missing"], 0)
        saved = json.loads((dest / (work.name + ".json")).read_bytes())
        self.assertEqual(saved["assessment"], outcome())
        self.assertEqual(saved["after_retest"], merged)

    def test_external_cli_partial_replay_and_role_coalescing(self):
        site, work, key, ids, dev = self.job(1)
        supplements = self.home / PRIVATE
        folder = supplements / self.run.name / work.name
        base = outcome("PASS", "MISSING", "MISSING")
        base["dimensions"]["latency"]["missing_roles"] = ["c", "b2"]
        self.supplemental(folder, result="MISSING", original=base)
        before = snapshot(self.home)
        argv = [
            "report",
            self.run,
            "--site",
            self.left,
            "--site",
            self.right,
            "--supplements",
            supplements,
        ]
        stdout = StringIO()
        with (
            patch.object(retest, "replay", wraps=retest.replay) as replay,
            patch("sys.argv", list(map(str, argv))),
            redirect_stdout(stdout),
        ):
            dr.main()
            replay.assert_called_once_with(folder, site, key, ids, dev)
        self.assert_public(stdout.getvalue())
        data = json.loads(stdout.getvalue())
        after = data["after_retest"]
        self.assertEqual(after["roles"], 2)
        self.assertEqual(after["replayed"], 1)
        self.assertEqual(after["retested"], {"latency": 1, "throughput": 1, "correctness": 0})
        self.assertEqual(after["unresolved"], {"latency": 1, "throughput": 0, "correctness": 0})
        self.assertEqual(after["dimensions"]["throughput"]["measured"], 1)
        self.assertEqual(after["dimensions"]["latency"]["missing"], 1)
        self.assertEqual(data["dimensions"]["throughput"]["measured"], 0)
        self.assertEqual(snapshot(self.home), before)
        with self.assertRaises(ValueError):
            dr.report(self.run, self.sites, supplements=supplements, output=supplements / "new")
        with (
            patch("sys.argv", list(map(str, argv + argv[-2:]))),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit),
        ):
            dr.main()

    def test_tamper_any_record_or_stale_original_falls_back_to_first(self):
        work = self.job(1)[1]
        self.supplemental(work)
        for name in (
            "dimensions.json",
            "dimension-retest.json",
            "supplemental.json",
            "dimensions-final.json",
            "retest-started.json",
        ):
            path = work / name
            original = path.read_bytes()
            path.write_text(json.dumps({"private": PRIVATE}))
            before = snapshot(self.home)
            result = dr.report(self.run, self.sites)
            self.assertEqual(result["after_retest"]["dimensions"], result["dimensions"])
            self.assertEqual(result["after_retest"]["replayed"], 0)
            self.assertEqual(result["after_retest"]["unverified"], 1)
            self.assert_public(json.dumps(result))
            self.assertEqual(snapshot(self.home), before)
            path.write_bytes(original)
        self.assess.return_value = {**outcome(), "evidence_sha256": "f" * 64}
        after = dr.report(self.run, self.sites)["after_retest"]
        self.assertEqual(after["issues"], {"unbound_supplement": 1})
        self.assertEqual(after["dimensions"]["latency"]["missing"], 1)

    def test_source_conflict_links_and_incomplete_backfill(self):
        work = self.job(1)[1]
        supplements = self.home / PRIVATE
        folder = supplements / self.run.name / work.name
        self.supplemental(folder)
        target = folder / "dimensions-final.json"
        inline = work / target.name

        def rejected(code):
            with patch.object(retest, "replay") as replay:
                data = dr.report(self.run, self.sites, supplements=supplements)
            replay.assert_not_called()
            self.assertEqual(data["after_retest"]["issues"], {code: 1})
            self.assertEqual(data["after_retest"]["dimensions"], data["dimensions"])

        inline.write_bytes(target.read_bytes())
        rejected("supplement_conflict")
        inline.unlink()
        real = self.home / "other"
        target.rename(real)
        target.symlink_to(real)
        rejected("unsafe_supplement")
        target.unlink()
        target.hardlink_to(real)
        rejected("unsafe_supplement")
        target.unlink()
        rejected("incomplete_supplement")
        renamed = folder.rename(self.home / "elsewhere")
        folder.symlink_to(renamed, target_is_directory=True)
        rejected("unsafe_supplement")
        alias = self.home / "linked"
        alias.symlink_to(supplements, target_is_directory=True)
        with self.assertRaises(ValueError):
            dr.report(self.run, self.sites, supplements=alias)

    def test_duplicate_replayed_evidence_and_orphan_supplements(self):
        a = self.job(1)
        b = self.job(2, first=a[3][2])
        orphan = self.job(3, first=b[3][2], closed=False)
        for trial in (a, b, orphan):
            self.supplemental(trial[1])
        data = dr.report(self.run, self.sites)
        after = data["after_retest"]
        self.assertEqual(after["issues"], {"duplicate_supplement": 1, "unmatched_supplement": 1})
        self.assertEqual(after["replayed"], 1)
        self.assertEqual(after["dimensions"]["latency"]["passed"], 1)
        self.assertEqual(after["dimensions"]["latency"]["missing"], 1)
