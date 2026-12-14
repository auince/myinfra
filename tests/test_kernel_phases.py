"""Synthetic wall-clock intervals and independent GPU timelines. No device needed."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import timezone
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop.phases import main, report

NS = 1_000_000_000


class PhaseTimings(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "C6"
        self.root.mkdir()
        self.samples = self.root.parent / "C6-gpu.csv"
        self.samples.touch()
        (self.root / "sites.json").write_text(
            json.dumps([dict(device="secret-A"), dict(device="secret-B")])
        )
        self.event(0, "director.request")

    def event(self, t, kind, folder=None, **fields):
        path = folder or self.root
        path.mkdir(exist_ok=True)
        with (path / "journal.jsonl").open("a") as stream:
            print(json.dumps(dict(ts_ns=int(t * NS), event=kind, **fields)), file=stream)

    def job(self, name="C600001", turn=1, dev="secret-A", offset=0, complete=True):
        node = f"{name.lower()}r{turn}"
        self.event(offset, "device.start", device=dev, node=node)
        for t, kind in [(1, "candidate.start"), (5, "rollback.start"), (8, "verifier.start")]:
            self.event(t + offset, kind, self.root / name, turn=turn, task="secret-task")
        if complete:
            self.event(offset + 9, "device.end", device=dev, node=node)

    def gpu(self, *rows):
        with self.samples.open("a") as stream:
            for t, index, util in rows:
                print(f"1970/01/01 00:00:{t:06.3f}, {index}, {util}, 10", file=stream)

    def read(self, **kwargs):
        return report(self.root, zone=timezone.utc, indices=[1, 0], samples=self.samples, **kwargs)

    def test_card_binding_is_independent_of_site_order_and_job_duration(self):
        self.job()
        self.job("C600002", dev="secret-B", offset=0.5)
        self.gpu(
            (0, 1, 100),
            (1, 1, 0),
            (2, 1, 100),
            (5, 1, 0),
            (6.5, 1, 30),
            (1.75, 0, 99),
            (5.75, 0, 1),
            (1, 2, 100),
            (5, 2, 100),
        )
        self.event(10, "director.finished")
        data = self.read()
        self.assertEqual(data["issues"], {})
        self.assertEqual(data["state"], "finished")
        self.assertNotIn("secret", json.dumps(data))
        self.assertEqual(data["candidate"]["duration_s"]["mean"], 4)
        self.assertEqual(data["rollback"]["duration_s"]["mean"], 3)
        self.assertEqual(data["verifier"]["duration_s"]["mean"], 1)
        self.assertEqual(data["jobs"]["duration_s"]["total"], 18)
        self.assertEqual(
            data["candidate"]["first_nonzero_s"],
            dict(count=2, min=0.25, mean=0.625, median=0.625, p95=1, max=1, total=1.25),
        )
        self.assertEqual(data["rollback"]["first_nonzero_s"]["median"], 0.875)

    def test_unsealed_only_counts_closed_phases_at_a_cutoff(self):
        self.job()
        self.event(10, "director.finished")
        self.gpu((1, 1, 100), (5, 1, 10))
        data = self.read(now_ns=6 * NS)
        self.assertEqual(data["state"], "unsealed")
        self.assertEqual(data["jobs"]["unfinished"], 1)
        self.assertEqual(data["candidate"]["duration_s"]["count"], 1)
        self.assertEqual(data["rollback"]["unfinished"], 1)
        self.assertIsNone(data["rollback"]["duration_s"]["mean"])
        self.assertIsNone(data["rollback"]["first_nonzero_s"]["mean"])
        self.assertEqual(data["issues"], {})

    def test_sample_gaps_and_all_zero_are_censored_and_durations_retained(self):
        self.job()
        self.job(turn=2, offset=10)
        self.gpu((1, 1, 0), (3.5, 1, 100), (5, 1, 0), (7, 1, 0), (8, 1, 100), (15, 1, 100))
        data = self.read()
        self.assertEqual(data["candidate"]["missing"], dict(sample_gap=1, no_samples=1))
        self.assertEqual(data["candidate"]["duration_s"]["count"], 2)
        self.assertEqual(data["candidate"]["first_nonzero_s"]["count"], 0)
        self.assertEqual(data["rollback"]["missing"], dict(all_zero=1))
        self.assertEqual(data["rollback"]["first_nonzero_s"]["count"], 1)
        self.assertEqual(data["rollback"]["first_nonzero_s"]["mean"], 0)

    def test_missing_mapping_never_falls_back_to_site_position(self):
        self.job()
        self.gpu((1, 0, 100), (5, 0, 100))
        data = report(self.root, zone=timezone.utc, samples=self.samples)
        self.assertEqual(data["candidate"]["missing"], dict(unmapped_device=1))
        for indices in ([1], [0, 0], [-1, 1], [True, 0]):
            with self.subTest(indices=indices), self.assertRaises(ValueError):
                report(self.root, indices=indices)

    def test_alias_archive_cli_and_half_open_boundaries(self):
        self.event(0, "device.start", device="card-0", node="a")
        self.event(8, "device.end", device="card-0", node="a")
        self.event(9, "director.finished")
        markers = [
            dict(node="a", event=f"{phase}.start", ts_ns=t * NS)
            for phase, t in (("candidate", 1), ("rollback", 3), ("verifier", 7))
        ]
        (self.root / "timing.json").write_text(json.dumps(markers[::-1]))
        self.gpu((3, 0, 100), (7, 0, 100))
        with (
            StringIO() as out,
            redirect_stdout(out),
            patch(
                "sys.argv",
                ["phases", str(self.root), "--samples", str(self.samples), "--timezone", "UTC"],
            ),
        ):
            main()
            data = json.loads(out.getvalue())
        self.assertEqual(data["candidate"]["missing"], dict(no_samples=1))
        self.assertEqual(data["rollback"]["first_nonzero_s"]["median"], 0)
        self.assertEqual(data["jobs"]["duration_s"]["mean"], 8)

    def test_overlap_same_device_prevents_attribution(self):
        self.job()
        self.job("C600002", offset=1)
        self.gpu((2, 1, 100), (6, 1, 100))
        data = self.read()
        self.assertEqual(data["candidate"]["missing"], dict(device_overlap=2))
        self.assertEqual(data["issues"], dict(device_overlap=1))

    def test_malformed_and_conflicting_samples_do_not_create_fake_zeros(self):
        self.job()
        self.gpu((1, 1, 0), (1, 1, 100), (4, 1, "[N/A]"), (5, 1, 100))
        with (self.root / "journal.jsonl").open("a") as stream:
            stream.write('{"ts_ns":')
        data = self.read()
        self.assertEqual(data["candidate"]["missing"], dict(conflicting_samples=1))
        self.assertEqual(data["issues"], dict(invalid_samples=1, invalid_log_rows=1))
        self.assertEqual(data["rollback"]["first_nonzero_s"]["count"], 1)

    def test_incomplete_launch_and_missing_end_are_distinct_from_valid_measurements(self):
        self.event(0, "device.start", device="secret-A", node="c600001r1")
        self.event(1, "candidate.start", self.root / "C600001", turn=1)
        self.event(2, "device.end", device="secret-A", node="c600001r1")
        self.job("C600002", complete=False, offset=3)
        self.event(7, "director.finished")
        data = self.read()
        self.assertEqual(data["issues"], dict(incomplete_phase=1, missing_device_end=1))
        self.assertEqual(data["candidate"]["duration_s"]["count"], 0)
        self.assertEqual(data["jobs"]["unfinished"], 1)
        self.assertEqual(data["candidate"]["unfinished"], 1)

    def test_repeat_measurements_do_not_mix_with_neighboring_jobs(self):
        self.job()
        self.job(offset=10)
        self.gpu((1, 1, 100), (11, 1, 0), (12, 1, 90), (15, 1, 0), (16, 1, 100))
        data = self.read()
        self.assertEqual(data["candidate"]["first_nonzero_s"]["median"], 0.5)
        self.assertEqual(data["rollback"]["first_nonzero_s"]["count"], 1)
        self.assertEqual(data["rollback"]["missing"], dict(no_samples=1))
        self.assertEqual(data["issues"], {})
