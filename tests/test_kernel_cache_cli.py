"""Offline coverage for council build selection and L40 launcher bindings."""

import os
import shlex
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import test_kernel_adaptive as fixtures

from agent_framework.pilots.kernel_loop import council


class KernelCacheCLI(unittest.TestCase):
    def exercise(self, cached):
        real_prebuild = council.prebuild
        fixture = fixtures.AdaptiveCouncil()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        cache_dir = fixture.root / "cache" if cached else None
        with (
            patch.object(council, "prebuild", real_prebuild),
            patch.object(council, "wait_to_clone"),
            patch.object(council, "ContentAddressedBuildCache",
                         wraps=council.ContentAddressedBuildCache) as constructor,
            patch.object(council, "prepare", side_effect=ValueError("offline")) as plain,
            patch.object(council, "prepare_with_cache", side_effect=ValueError("offline")) as shared,
            redirect_stdout(StringIO()),
        ):
            council.run(fixture.path, [fixture.site], fixture.root / "cfg", [], 1, 2,
                        memory=False, build_cache_dir=cache_dir)
        return cache_dir, constructor, plain, shared

    def test_council_uses_prepare_with_cache_when_build_cache_dir_set(self):
        cache_dir, constructor, plain, shared = self.exercise(True)
        constructor.assert_called_once_with(cache_dir)
        plain.assert_not_called()
        self.assertEqual(shared.call_count, 2)
        cache = shared.call_args.kwargs["build_cache"]
        self.assertIsInstance(cache, council.ContentAddressedBuildCache)
        self.assertIs(shared.call_args_list[0].kwargs["build_cache"], cache)

    def test_council_default_none_preserves_prepare(self):
        _, constructor, plain, shared = self.exercise(False)
        constructor.assert_not_called()
        shared.assert_not_called()
        self.assertEqual(plain.call_count, 2)
        for call in plain.call_args_list:
            self.assertEqual(len(call.args), 6)
            self.assertEqual(call.kwargs, {})

    def test_continuous_script_syntax_and_dry_run(self):
        script = Path(__file__).resolve().parents[1] / "scripts/run_continuous_l40.sh"
        subprocess.run(["bash", "-n", script], check=True)
        root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="."))).resolve()
        bindings = {}
        for i in (2, 1):
            site = root / "sites" / f"site {3-i}"
            site.mkdir(parents=True)
            uuid = f"GPU-00000000-0000-0000-0000-{i:012d}"
            (site / "UNSYSF1.control").write_text(f"device={uuid}\n")
            (site / "PAUSED.json").touch()
            bindings[site] = uuid
        env = dict(PATH=os.environ["PATH"], MYINFRA_SPRINT_DIR=str(root),
                   MYINFRA_BUILD_CACHE="shared cache", MYINFRA_MAX_STAGNANT="4")
        args = shlex.split(subprocess.check_output(
            [script, "--dry-run"], env=env, text=True, timeout=2,
        ))
        for site, uuid in bindings.items():
            self.assertEqual(args[args.index(str(site)) + 1], uuid)
            self.assertTrue((site / "PAUSED.json").exists())
        for flag, value in [("--budget", "48"), ("--director-retries", "3"),
                            ("--build-cache-dir", "shared cache"), ("--max-stagnant-epochs", "4")]:
            self.assertEqual(args[args.index(flag) + 1], value)
