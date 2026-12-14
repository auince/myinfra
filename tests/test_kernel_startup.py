"""Offline startup reporting. Journal wall clocks and task monotonic clocks differ."""

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import startup

NS = 1_000_000_000
A = "GPU-12345678-aaaa-bbbb-cccc-111111111111"
B = "GPU-87654321-aaaa-bbbb-cccc-222222222222"
CANDIDATE = "UCC1000001R1"
PRIVATE = "fixture-private"


def write(path, value):
    path.write_text(json.dumps(value))


def change(path, **kwargs):
    write(path, {**json.loads(path.read_bytes()), **kwargs})


class Startup(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / "C10"
        self.left = self.home / (PRIVATE + "-first")
        self.right = self.home / (PRIVATE + "-second")
        for d in (self.root, self.left, self.right):
            d.mkdir()
        self.folder = self.left / "scratch" / CANDIDATE
        self.mem = self.left / (CANDIDATE + ".mem")
        self.control = self.left / (CANDIDATE + ".control")
        self.registry = self.root / "sites.json"
        write(self.registry, [{"device": B}, {"device": A}])
        self.event(1, "director.request")

    def event(self, second, name, **ctx):
        row = {"ts_ns": second * NS, "event": name, **ctx}
        with (self.root / "journal.jsonl").open("a") as stream:
            print(json.dumps(row), file=stream)

    def job(self, n=1, *, device=A, wall=None, closed=True):
        start = wall if wall is not None else n * 600
        ident = {"node": f"c10{n:05d}r1", "device": device}
        self.event(start, "device.start", **ident)
        if closed:
            self.event(start + 500, "device.end", **ident)

    def trial(self, n=1, *, site=None, device=A, rollback=False, scale=1, start=None):
        site = site or self.left
        task = ("UR" if rollback else "UC") + f"C10{n:05d}R1"
        folder = site / "scratch" / task
        folder.mkdir(parents=True)
        t = ((10000 + 500 * n + 180 * rollback) if start is None else start) * NS
        before = NS * scale
        run = PRIVATE + task
        context = {"attempt_id": task, "run_id": run}
        write(folder / "run-context.json", {**context, "clock": "time.monotonic_ns", "unit": "ns"})
        (folder / "lease").write_text(str(t) + "\n")
        for idx, (role, offset) in enumerate([("spawn_import", 3), ("api", 1)]):
            write(
                folder / f"loaded-{idx}.json",
                {**context, "role": role, "time_ns": t + offset * before},
            )
        write(folder / "process-begin.json", {**context, "before_ns": t + 6 * before})
        write(folder / "warm0.json", {"run_id": run, "start_ns": t + 10 * before})
        write(
            folder / "measure0.json",
            {"run_id": run, "start_ns": t + 15 * before, "padding": PRIVATE * 100},
        )
        write(folder / "measure4.json", {"run_id": run, "end_ns": t + 21 * before})
        write(folder / "process-end.json", {**context, "after_ns": t + 28 * before})
        write(folder / "clean", {"code": 0, "time_ns": t + 36 * before, "start": 14, "post": 14})
        (site / (task + ".control")).write_text(
            f"framework {PRIVATE}\n{device[:12]} acquired MiB 14\nlog\n{device[:12]} released\n"
        )
        (site / (task + ".mem")).write_text(
            f"{t - 1} 9000 99\n{t + before} 500 0\n{t + 2 * before} 501 0\n"
            f"{t + 3 * before} 500 1\n{t + 36 * before} 7000 80\n"
        )
        return t

    def report(self, **options):
        out = startup.report(self.root, sites=[self.right, self.left], **options)
        raw = json.dumps(out, allow_nan=False)
        for secret in (PRIVATE, str(self.home), A[:12], B[:12], CANDIDATE, "c1000001r1"):
            self.assertNotIn(secret, raw)
        for role in ("candidate", "rollback"):
            row = out[role]
            self.assertEqual(row["recorded"] + sum(row["missing"].values()), out["jobs"]["closed"])
            for field in startup._SPANS:
                self.assertEqual(row[field]["count"], row["recorded"])
        return out

    def test_wall_clock_selects_jobs_only_and_monotonic_spans_sum(self):
        self.job()
        self.trial()
        self.trial(rollback=True)
        self.job(2, device=B)
        self.trial(2, site=self.right, device=B, scale=3)
        self.trial(2, site=self.right, device=B, rollback=True)
        self.event(2000, "director.finished")
        out = self.report()
        self.assertEqual(out["state"], "finished")
        self.assertEqual(out["jobs"], {"closed": 2, "unfinished": 0, "paired": 2})
        self.assertEqual(out["issues"], {})
        for role, scale in (("candidate", 2), ("rollback", 1)):
            rec = out[role]
            self.assertEqual(rec["recorded"], 2)
            self.assertEqual(rec["samples_missing"], {})
            for duration, field in enumerate(
                (
                    "lease_to_api_s",
                    "api_to_spawn_import_s",
                    "spawn_import_to_process_begin_s",
                    "process_begin_to_warm0_s",
                    "warm0_to_measure0_s",
                    "measure0_to_measure4_end_s",
                    "measure4_end_to_process_end_s",
                    "process_end_to_clean_s",
                ),
                1,
            ):
                self.assertEqual(rec[field]["median"], duration * scale)
            self.assertEqual(rec["lease_to_clean_s"]["median"], 36 * scale)
            self.assertEqual(rec["lease_to_measure0_s"]["median"], 15 * scale)
            self.assertEqual(rec["lease_to_warm0_s"]["median"], 10 * scale)
            self.assertEqual(rec["first_over_500_mib_s"]["median"], 2 * scale)
            self.assertEqual(rec["first_nonzero_s"]["median"], 3 * scale)
        self.assertEqual(out["candidate"]["lease_to_measure0_s"]["p95"], 45)

    def test_open_job_not_counted_even_with_all_files_present(self):
        self.job()
        self.trial()
        self.trial(rollback=True)
        out = self.report(now_ns=900 * NS)
        self.assertEqual(out["state"], "unsealed")
        self.assertEqual(out["jobs"], {"closed": 0, "unfinished": 1, "paired": 0})
        self.assertIsNone(out["candidate"]["lease_to_clean_s"]["median"])
        self.assertEqual(out["rollback"]["missing"], {})

    def test_absent_rollback_keeps_complete_candidate(self):
        self.job()
        self.trial()
        out = self.report()
        self.assertEqual(out["candidate"]["recorded"], 1)
        self.assertEqual(out["rollback"]["missing"], {"missing_task": 1})
        self.assertIsNone(out["rollback"]["lease_to_api_s"]["p95"])

    def test_thresholds_are_strict_and_window_is_half_open(self):
        self.job()
        t = self.trial()
        self.mem.write_text(f"{t - 1} 800 12\n{t} 500 0\n{t + 36 * NS} 999 5\n")
        out = self.report()["candidate"]
        self.assertEqual(out["samples_missing"], {"first_over_500_mib_s": 1, "first_nonzero_s": 1})
        self.assertIsNone(out["first_over_500_mib_s"]["median"])
        self.assertIsNone(out["first_nonzero_s"]["p95"])
        self.mem.write_text(f"{t} 501 0\n")
        out = self.report()["candidate"]
        self.assertEqual(out["first_over_500_mib_s"]["median"], 0)
        self.assertIsNone(out["first_nonzero_s"]["median"])

    def test_missing_or_malformed_samples_do_not_impute_zero_or_break_timings(self):
        self.job()
        t = self.trial()
        self.mem.unlink()
        for line in (
            None,
            "",
            f"{t + 1} 701 8\n{t} 700 10",
            f"{t} 100 101",
            f"{t} 600 N/A",
            f"{t + NS} 600 1\n{t + NS} 600 0",
        ):
            if line is not None:
                self.mem.write_text(line)
            with self.subTest(line=line):
                row = self.report()["candidate"]
                self.assertEqual(row["recorded"], 1)
                self.assertEqual(row["samples_missing"], {"unavailable": 1})
                self.assertIsNone(row["first_nonzero_s"]["median"])

    def test_missing_reordered_misbound_or_duplicate_records_exclude_whole_phase(self):
        self.job()
        t = self.trial()
        self.trial(rollback=True)
        for name, fields in (
            ("run-context.json", {"clock": "wall"}),
            ("run-context.json", {"attempt_id": PRIVATE}),
            ("loaded-0.json", {"role": "api"}),
            ("loaded-0.json", {"attempt_id": PRIVATE}),
            ("loaded-1.json", {"time_ns": t - 1}),
            ("loaded-0.json", {"time_ns": True}),
            ("process-begin.json", {"before_ns": t + 15 * NS}),
            ("process-end.json", {"attempt_id": PRIVATE}),
            ("warm0.json", {"run_id": PRIVATE}),
            ("measure0.json", {"start_ns": t + 22 * NS}),
            ("measure4.json", {"run_id": PRIVATE}),
            ("clean", {"code": False}),
            ("clean", {"code": 2}),
            ("clean", {"post": 500}),
        ):
            p = self.folder / name
            original = p.read_bytes()
            change(p, **fields)
            with self.subTest(name=name, fields=fields):
                out = self.report()
                self.assertEqual(out["candidate"]["recorded"], 0)
                self.assertEqual(out["rollback"]["recorded"], 1)
            p.write_bytes(original)
        for name, body in (("lease", b"12_34"), ("warm0.json", b'{"x":1,"x":2}'), ("clean", None)):
            p = self.folder / name
            original = p.read_bytes()
            if body is None:
                p.unlink()
            else:
                p.write_bytes(body)
            self.assertEqual(self.report()["candidate"]["recorded"], 0)
            p.write_bytes(original)

    def test_colliding_device_prefix_or_changed_lease_denied(self):
        self.job()
        self.trial()
        for line in (
            f"{B[:12]} acquired MiB 14\n{B[:12]} released",
            f"{A[:12]} released\n{A[:12]} acquired MiB 14",
            f"{A[:12]} acquired MiB 14\n{A[:12]} released\n{A[:12]} released",
        ):
            self.control.write_text(line)
            self.assertEqual(self.report()["candidate"]["missing"], {"invalid_device_control": 1})
        self.control.write_text(f"{A[:12]} acquired MiB 14\n{A[:12]} released")
        write(self.registry, [{"device": A}, {"device": A[:12] + B[12:]}])
        self.assertEqual(self.report()["candidate"]["missing"], {"ambiguous_device": 1})
        write(self.registry, [{"device": B}])
        self.assertEqual(self.report()["candidate"]["missing"], {"unknown_device": 1})

    def test_multiple_sites_cannot_claim_the_same_task_or_split_a_pair(self):
        self.job()
        self.trial()
        self.trial(rollback=True, site=self.right)
        out = self.report()
        for role in ("candidate", "rollback"):
            self.assertEqual(out[role]["missing"], {"inconsistent_pair": 1})
        self.trial(site=self.right)
        self.assertEqual(self.report()["candidate"]["missing"], {"ambiguous_task": 1})

    def test_same_card_overlap_and_node_replay_cannot_count_twice(self):
        self.job()
        self.trial()
        self.job(wall=1500)
        self.assertEqual(self.report()["candidate"]["missing"], {"duplicate_node": 2})
        self.job(2, wall=1600)
        self.trial(2)
        self.assertEqual(self.report()["candidate"]["recorded"], 0)

    def test_rollback_must_follow_confirmed_release(self):
        self.job()
        t = self.trial()
        self.trial(rollback=True, start=t // NS + 35)
        self.assertEqual(self.report()["jobs"]["paired"], 0)
        self.assertEqual(self.report()["rollback"]["missing"], {"inconsistent_pair": 1})

    def test_untrusted_task_and_linked_file(self):
        self.event(3, "device.start", device=A, node="../" + PRIVATE)
        self.event(7, "device.end", device=A, node="../" + PRIVATE)
        self.job()
        self.trial()
        p = self.folder / "loaded-0.json"
        target = p.rename(self.home / PRIVATE)
        p.symlink_to(target)
        out = self.report()
        self.assertEqual(out["candidate"]["missing"], {"invalid_node": 1, "unavailable": 1})

    def test_cli_is_read_only_and_never_echoes_identifiers(self):
        self.job()
        self.trial()
        self.trial(rollback=True)

        def inventory():
            return {p: p.read_bytes() for p in self.home.rglob("*") if p.is_file()}

        before = inventory()
        argv = ["startup", str(self.root), "--site", str(self.left), "--site", str(self.right)]
        with (
            patch("sys.argv", argv),
            patch("subprocess.Popen", side_effect=AssertionError),
            redirect_stdout(StringIO()) as stdout,
        ):
            startup.main()
        self.assertEqual(json.loads(stdout.getvalue()), self.report())
        self.assertEqual(before, inventory())
        with (
            patch("sys.argv", argv + ["--site", str(self.left)]),
            redirect_stderr(StringIO()) as error,
            self.assertRaises(SystemExit),
        ):
            startup.main()
        self.assertNotIn(PRIVATE, error.getvalue())
        self.assertNotIn(str(self.home), error.getvalue())


if __name__ == "__main__":
    unittest.main()
