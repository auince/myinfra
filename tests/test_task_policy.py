"""Pure diagnostics, mock inventory and isolated local resource tests for #14."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback
import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from agent_framework.harness import task_policy as policy
from agent_framework.harness import workspace


def inventory(profile, *, busy=False, minors=(3, 2, 1, 0)):
    def query(*args):
        if "-q" not in args:
            return profile["devices"][int(args[2])]["uuid"]
        uuid = args[-1]
        index = next(d["index"] for d in profile["devices"] if d["uuid"] == uuid)
        processes = "<process_info><type>C+G</type></process_info>" if busy else ""
        return (f"<log><gpu><uuid>{uuid}</uuid><minor_number>{minors[index]}</minor_number>"
                f"<processes>{processes}</processes></gpu></log>")
    return query


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.profile = policy.load_profile()

    def test_b0_projection_is_separate_and_needs_external_metadata(self):
        # Synthetic metadata for checking the wire shape. No lease or registration.
        metadata = dict(runner="bwrap_local", protected_resources=["synthetic-reservation"],
                        capabilities={"bwrap": True}, inventory_ref="sample@one",
                        lease_policy_ref="sample-policy@one")
        original = json.dumps(self.profile)
        with self.assertRaises(PermissionError):
            policy.project_b0_site(self.profile, metadata)
        for key in metadata:
            incomplete = {k: v for k, v in metadata.items() if k != key}
            with self.assertRaises(PermissionError):
                policy.project_b0_site(self.profile, incomplete, validate_site_profile=dict)
        validate = Mock(side_effect=dict)
        snapshot = policy.project_b0_site(self.profile, metadata, validate_site_profile=validate)
        validate.assert_called_once()
        self.assertEqual(snapshot["site_ref"], snapshot["site_id"] + "@" + snapshot["revision"])
        self.assertEqual([d["uuid"] for d in snapshot["devices"]],
                         [d["uuid"] for d in self.profile["devices"]])
        self.assertFalse({"repos", "cuda_home", "conda_env", "ccache_dir"} & snapshot.keys())
        with self.assertRaises(PermissionError):
            policy.load_profile(snapshot)
        snapshot["devices"].clear()
        snapshot["capabilities"].clear()
        self.assertEqual(metadata["capabilities"], {"bwrap": True})
        self.assertEqual(original, json.dumps(self.profile))

    def test_diagnostic_only_mapping_no_grant_for_idle_or_overrides(self):
        reader = inventory(self.profile)
        for indices, minors in (("0", [3]), ("0,1", [3, 2]), ("1,0", [2, 3])):
            observed = workspace.resolve_gpu_devices(self.profile, indices, host_cmd_fn=reader)
            self.assertEqual([d["minor_number"] for d in observed], minors)
        with self.assertRaises(PermissionError):
            workspace.resolve_gpu_devices(self.profile, 0)
        for indices, override in (("0,1,2,3", True), ("2", False), ("3", True), ("4", False)):
            with self.assertRaises(PermissionError):
                workspace.resolve_gpu_devices(self.profile, indices, allow_protected=override,
                                              host_cmd_fn=reader)
        self.profile["devices"][2]["protected"] = False
        with self.assertRaises(PermissionError):
            workspace.resolve_gpu_devices(self.profile, 2, host_cmd_fn=reader)

    def test_busy_wrong_uuid_duplicate_minor_or_index(self):
        for reader in (inventory(self.profile, busy=True), inventory(self.profile, minors=(3, 3)),
                       Mock(return_value="GPU-mismatch")):
            with self.assertRaises(RuntimeError):
                workspace.resolve_gpu_devices(self.profile, "0,1", host_cmd_fn=reader)
        for indices in ("", "0,0", "a", "-1", True):
            with self.assertRaises(ValueError):
                policy.parse_gpu_indices(indices)

    def test_health_does_not_authorize_or_select_by_prefix(self):
        fresh = self.base / ".a0-release.fresh"
        fresh.mkdir(mode=0o700)
        for busy in (True, False):
            result = workspace.check_site_health(
                self.profile, release_root=self.base, host_cmd_fn=inventory(self.profile, busy=busy),
                disk_usage_fn=lambda _: (0, 0, 0))
            self.assertFalse(result["healthy"])
            self.assertEqual([g["active"] for g in result["protected_gpus"]], [busy, busy])
            self.assertTrue(result["disks"])
            self.assertFalse(any(d["ok"] for d in result["disks"].values()))
            self.assertEqual(result["stale_releases"], [])
            self.assertEqual(result["removed_releases"], [])
        with self.assertRaises(PermissionError):
            workspace.check_site_health(self.profile, release_root=self.base, cleanup_stale_releases=True)
        self.assertTrue(fresh.is_dir())

    def test_lock_contention_child_process_and_partial_rollback(self):
        # This child only opens the test directory's lock. It never queries processes or devices.
        child = """
from agent_framework.harness.task_policy import local_locks
from pathlib import Path
import sys
try:
    with local_locks(Path(sys.argv[1]), ['b']):
        sys.exit(1)
except BlockingIOError:
    sys.exit(0)
"""
        with policy.local_locks(self.base, ["b"]):
            result = subprocess.run([sys.executable, "-B", "-S", "-c", child, str(self.base)],
                                    env={"HOME": str(self.base), "TMPDIR": str(self.base)},
                                    capture_output=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)
            with self.assertRaises(BlockingIOError), policy.local_locks(self.base, ["b", "a"]):
                self.fail("Duplicate allocation")
            with policy.local_locks(self.base, ["a", "c"]):
                pass
        with self.assertRaises(RuntimeError), policy.local_locks(self.base, ["a", "b"]):
            raise RuntimeError("interrupted")
        with policy.local_locks(self.base, ["b", "a"]):
            pass

    def test_expiry_needs_ownership_exact_resource_and_uncontended_lock(self):
        sample = self.base / "sample"
        sample.mkdir(mode=0o700)
        info = sample.stat()
        record = policy.ReleaseRecord("job", os.geteuid(), info.st_dev, info.st_ino, 10)
        for mismatch in (dict(job_id="other"), dict(owner_uid=info.st_uid + 1),
                         dict(inode=info.st_ino + 1), dict(expires_at=11), dict(expires_at=0)):
            with self.assertRaises(PermissionError), policy.expired_sample(
                self.base, sample, replace(record, **mismatch), now=10, job_id="job"
            ):
                self.fail("Invalid cleanup candidate")
        with policy.local_locks(self.base, ["job"]):
            with self.assertRaises(BlockingIOError), policy.expired_sample(
                self.base, sample, record, now=10, job_id="job"
            ):
                self.fail("Active resource")
        alias = self.base / "alias"
        alias.symlink_to(sample)
        with self.assertRaises(PermissionError), policy.expired_sample(
            self.base, alias, record, now=10, job_id="job"
        ):
            self.fail("Aliased resource")
        with policy.expired_sample(self.base, sample, record, now=10, job_id="job") as approved:
            self.assertEqual(approved, sample)
            approved.rmdir()  # This test owns this empty temporary sample.
        self.assertFalse(sample.exists())

    def test_validation_never_returns_or_echoes_sensitive_values(self):
        marker = "SYNTHETIC_" + uuid4().hex
        source = self.base / ".env"
        workspace._write_new(source, "OPENAI_API_KEY=" + marker)
        check = Mock(return_value=True)
        opts = dict(engine="codex", source_root=self.base, check_ignored=check)
        self.assertEqual(workspace.read_strict_env_file(source, **opts), ("OPENAI_API_KEY",))
        check.assert_called_once_with(source)
        for text in ('OPENAI_API_KEY="' + marker, f"{marker}=oops", "OTHER=" + marker,
                     "OPENAI_API_KEY=" + marker + "\nOPENAI_API_KEY=b", "HOME=" + marker,
                     "ANTHROPIC_API_KEY=" + marker, "OPENAI_API_KEY=a\0" + marker):
            source.write_text(text)
            try:
                workspace.read_strict_env_file(source, **opts)
            except policy.StrictEnvError:
                self.assertNotIn(marker, traceback.format_exc())
            else:
                self.fail("Malformed entry accepted")

    def test_credentials_require_verified_source_mode_owner_and_no_aliases(self):
        source = self.base / ".env"
        opts = dict(engine="api", source_root=self.base, check_ignored=lambda _: True)
        payload = "OPENAI_API_KEY=synthetic"
        with os.fdopen(os.open(source, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700), "w") as fh:
            fh.write(payload)
        with self.assertRaises(policy.StrictEnvError):
            workspace.read_strict_env_file(source, **opts)
        source.rename(self.base / "wrong")
        source.symlink_to(self.base / "wrong")
        with self.assertRaises(policy.StrictEnvError):
            workspace.read_strict_env_file(source, **opts)
        source.unlink()
        workspace._write_new(source, payload)
        for extra in (dict(check_ignored=None), dict(check_ignored=lambda _: False),
                      dict(source_root=None)):
            with self.assertRaises(policy.StrictEnvError):
                workspace.read_strict_env_file(source, **{**opts, **extra})
        with patch.object(os, "geteuid", return_value=os.geteuid() + 1):
            with self.assertRaises(policy.StrictEnvError):
                workspace.read_strict_env_file(source, **opts)
        os.link(source, self.base / "copy")
        with self.assertRaises(policy.StrictEnvError):
            workspace.read_strict_env_file(source, **opts)
