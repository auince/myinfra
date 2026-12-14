"""Offline, process-independent council references. Never read a real site or execute a trial."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import library, recall
from agent_framework.pilots.kernel_loop.dispatch import Site
from agent_framework.pilots.kernel_loop.observe import save, sha


class CouncilLibrary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.enterContext(redirect_stdout(StringIO()))
        self.replay = self.enterContext(
            patch.object(recall, "read_council", side_effect=self.record)
        )
        self.sites = [Site(self.root / host, host, "F1", "B1") for host in ("A", "B")]
        for site in self.sites:
            (site.root / "bin").mkdir(parents=True)
            for name in ("run.py", "server.py"):
                (site.root / "bin" / name).write_text("host")
            for name in ("B1", "B2"):
                context = site.root / "scratch" / name
                context.mkdir(parents=True)
                save(
                    context / "run-context.json",
                    dict(
                        framework_commit="a" * 40,
                        workload_sha256="b" * 64,
                        deployment_sha256="c" * 64,
                        attempt_id=name,
                    ),
                )
        self.inputs = {"bin/trial.py": "d" * 64}
        self.index = {"vllm/model_executor/models/model.py": "e" * 64}
        self.scope = library.scope_key(self.sites, self.inputs, self.index, True)

    @staticmethod
    def record(folder, sites, index):
        return {"run_id": folder.name}, {folder.name: {"diff": "PRIVATE_PATCH"}}

    def open(self, name, recall_ids=(), **changes):
        dest = self.root / name
        dest.mkdir(mode=0o700, exist_ok=True)
        options = dict(sites=self.sites, inputs=self.inputs, index=self.index, layered=True)
        return library.Library(dest, recall=recall_ids, **{**options, **changes})

    def origin(self, name="C1", *, legacy=False, **policy):
        folder = self.root / name
        folder.mkdir(mode=0o700, exist_ok=True)
        summary = dict(current_layer="logic")
        if not legacy:
            summary["memory"] = {"scope": self.scope, "enabled": True, **policy}
        save(folder / "summary.json", summary)
        save(folder / "sites.json", [{"device": "PRIVATE_DEVICE"}])
        (folder / "tree.db").write_bytes(b"PRIVATE_LEDGER")
        return folder

    def publish(self, name="C1"):
        folder = self.origin(name)
        source = self.open(name)
        source.publish(folder)
        return source.path / f"{name}.json"

    def test_restart_replays_originals_and_index_contains_only_ids_and_digests(self):
        ref = self.publish()
        origin = self.root / "C1"
        record = json.loads(ref.read_text())
        self.assertEqual(
            record,
            dict(
                version=1,
                run="C1",
                scope=self.scope,
                hashes={
                    name: sha(origin / name) for name in ("summary.json", "sites.json", "tree.db")
                },
            ),
        )
        self.assertEqual(ref.stat().st_mode & 0o077, 0)
        self.assertEqual(ref.parent.stat().st_mode & 0o077, 0)
        new = self.open("C2")
        self.replay.assert_called_once_with(origin, self.sites, self.index)
        self.assertEqual(new.sources, [self.record(origin, self.sites, self.index)])
        self.assertEqual(new.ignored, 0)
        self.assertNotIn("PRIVATE_", (new.dest / "journal.jsonl").read_text())
        new.publish(origin)
        self.assertEqual(list(new.path.iterdir()), [ref])
        ref.unlink()
        self.assertEqual(self.open("C3").sources, [])
        self.assertEqual(self.replay.call_count, 1)

    def test_legacy_run_requires_first_explicit_recall_and_matching_mode(self):
        self.origin(legacy=True)
        self.assertEqual(self.open("C2").sources, [])
        with self.assertRaises(ValueError):
            self.open("C3", ["C1"], layered=False)
        imported = self.open("C4", ["C1"])
        self.assertEqual(len(imported.sources), 1)
        self.assertEqual(self.open("C5").sources, imported.sources)
        self.assertEqual(self.open("C6", ["C1"]).sources, imported.sources)
        self.assertEqual(self.replay.call_count, 3)

    def test_scope_rejects_changed_workload_software_device_and_host(self):
        self.publish()
        fresh = [replace(s, first="B2", observation="F2") for s in reversed(self.sites)]
        self.assertEqual(len(self.open("C2", sites=fresh).sources), 1)
        self.replay.reset_mock()
        for changes in (
            dict(inputs={"bin/trial.py": "0" * 64}),
            dict(index={"vllm/model_executor/models/model.py": "0" * 64}),
            dict(sites=[self.sites[0]]),
            dict(sites=[replace(self.sites[0], device="D"), self.sites[1]]),
            dict(layered=False),
        ):
            with self.subTest(changes=changes):
                self.assertEqual(self.open("C3", **changes).sources, [])
                with self.assertRaises(ValueError):
                    self.open("C4", ["C1"], **changes)
        root = self.sites[0].root
        ctx = root / "scratch/B1/run-context.json"
        original = json.loads(ctx.read_bytes())
        for key in ("framework_commit", "workload_sha256", "deployment_sha256"):
            ctx.write_text(json.dumps({**original, key: "new"}))
            self.assertEqual(self.open("C5").sources, [])
        ctx.write_text(json.dumps(original))
        (root / "bin/server.py").write_text("different host")
        self.assertEqual(self.open("C6").sources, [])
        self.replay.assert_not_called()

    def test_disabled_or_foreign_memory_cannot_be_republished_or_imported(self):
        target = self.open("C9")
        for i, policy in enumerate((dict(enabled=False), dict(enabled=1), dict(scope="1" * 64)), 1):
            source = self.origin(f"C{i}", **policy)
            with self.assertRaises(ValueError):
                target.publish(source)
            with self.assertRaises(ValueError):
                self.open("C8", [source.name])
        self.assertEqual(list(target.path.iterdir()), [])
        self.replay.assert_not_called()

    def test_corrupt_automatic_sources_are_skipped_but_explicit_requests_fail(self):
        valid = self.publish()
        self.origin("C2")
        source = self.root / "C2"
        dest = self.open("C3")
        dest.publish(source)
        self.replay.reset_mock()
        for name in ("summary.json", "sites.json", "tree.db"):
            p = source / name
            original = p.read_bytes()
            p.write_bytes(original + b" ")
            with self.subTest(changed=name):
                auto = self.open("C4")
                self.assertEqual(
                    ([x["run_id"] for x, _ in auto.sources], auto.ignored), (["C1"], 1)
                )
                with self.assertRaises(ValueError):
                    self.open("C5", ["C2"])
                with self.assertRaises(ValueError):
                    dest.publish(source)
            p.write_bytes(original)
        (source / "summary.json").write_text('{"current_layer":"logic","memory":null}')
        self.assertEqual(self.open("C6").ignored, 1)
        self.assertTrue(valid.is_file())
        self.assertTrue(all(call.args[0].name == "C1" for call in self.replay.call_args_list))

    def test_reference_tamper_and_symlinks_fail_closed(self):
        ref = self.publish()
        original = ref.read_bytes()
        fake = self.root / "outside.json"
        fake.write_bytes(original)
        for content in (b"{}", b"bad", b" " * 4100 + original, None):
            ref.unlink()
            if content is None:
                ref.symlink_to(fake)
            else:
                ref.write_bytes(content)
            self.assertEqual(self.open("C2").ignored, 1)
            with self.assertRaises(ValueError):
                self.open("C3", ["C1"])
        ref.unlink()
        ref.write_bytes(original)
        tree = self.root / "C1/tree.db"
        moved = self.root / "outside.db"
        tree.rename(moved)
        tree.symlink_to(moved)
        self.assertEqual(self.open("C4").ignored, 1)
        self.replay.assert_not_called()

    def test_private_storage_and_source_permissions(self):
        base = self.root / ".council-memory"
        other = self.root / "other"
        other.mkdir(mode=0o700)
        base.symlink_to(other, target_is_directory=True)
        with self.assertRaises(PermissionError):
            self.open("C2")
        base.unlink()
        base.mkdir(mode=0o700)
        base.chmod(0o755)
        with self.assertRaises(PermissionError):
            self.open("C2")
        base.chmod(0o700)
        ref = self.publish()
        ref.parent.chmod(0o770)
        with self.assertRaises(PermissionError):
            self.open("C3")
        ref.parent.chmod(0o700)
        (self.root / "C1").chmod(0o755)
        self.assertEqual(self.open("C4").ignored, 1)
        self.replay.assert_not_called()

    def test_duplicate_self_out_of_bounds_and_escape_rejected(self):
        for bad in (
            ["C1", "C1"],
            ["C9"],
            ["../C1"],
            ["C12345"],
            ["c1"],
            ["/C1"],
            [f"C{i}" for i in range(library.MAX_RUNS + 1)],
        ):
            with self.subTest(ids=bad), self.assertRaises(ValueError):
                self.open("C9", bad)
        self.replay.assert_not_called()

    def test_explicit_recall_counts_toward_limit_and_precedes_recent_entries(self):
        count = library.MAX_RUNS + 2
        for i in range(count):
            path = self.publish(f"C{i}")
            os.utime(path, (1000 + i, 1000 + i))
        result = self.open("C99", ["C0"])
        ids = [state["run_id"] for state, _ in result.sources]
        self.assertEqual(ids, ["C0"] + [f"C{i}" for i in range(count - 1, 2, -1)])

    def test_replay_rejects_changed_source_and_never_indexes_failed_import(self):
        source = self.origin(legacy=True)
        self.replay.side_effect = ValueError("private trial information")
        with self.assertRaisesRegex(ValueError, "could not be verified"):
            self.open("C2", ["C1"])
        self.assertEqual(self.open("C3").sources, [])

        def mutate(folder, sites, index):
            (folder / "tree.db").write_bytes(b"changed during replay")
            return self.record(folder, sites, index)

        self.replay.side_effect = mutate
        with self.assertRaises(ValueError):
            self.open("C4", [source.name])
        self.assertEqual(self.open("C5").sources, [])

    def test_revocation_during_replay_is_not_undone_by_a_late_reader(self):
        ref = self.publish()

        def revoke(folder, sites, index):
            ref.unlink()
            return self.record(folder, sites, index)

        self.replay.side_effect = revoke
        new = self.open("C2")
        self.assertEqual((new.sources, new.ignored), ([], 1))
        self.assertFalse(ref.exists())
        self.assertEqual(self.open("C3").sources, [])
        self.assertEqual(self.replay.call_count, 1)
