"""Offline coverage for council build selection and L40 launcher bindings."""

import json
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
from agent_framework.pilots.kernel_loop.observe import sha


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


class ContinuousL40Tests(unittest.TestCase):
    script = Path(__file__).resolve().parents[1] / "scripts/run_continuous_l40.sh"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(dir="."))).resolve()
        self.bindings = {}
        for i in (2, 1):
            site = self.root / "sites" / f"site {3-i}"
            site.mkdir(parents=True)
            uuid = f"GPU-00000000-0000-0000-0000-{i:012d}"
            (site / "UNSYSF1.control").write_text(f"device={uuid}\n")
            (site / "PAUSED.json").touch()
            self.bindings[site] = uuid

    def dry_run(self, **overrides):
        env = dict(PATH=os.environ["PATH"], MYINFRA_SPRINT_DIR=str(self.root), **overrides)
        return shlex.split(subprocess.check_output(
            [self.script, "--dry-run"], env=env, text=True, timeout=2,
        ))

    def test_continuous_defaults(self):
        args = self.dry_run()
        self.assertEqual(args[3], council.__name__)
        for flag in ("--auto-preflight", "--monitor-report", "--build-cache-dir",
                     "--adaptive", "--low-water", "--prefetch"):
            self.assertEqual(args.count(flag), 1, flag)
        with patch("sys.argv", args[3:]), patch("os.umask"), patch.object(council, "run") as run:
            council.main()
        options = run.call_args.kwargs
        self.assertEqual(options["build_cache_dir"], self.root / "build-cache")
        self.assertFalse(options["build_cache_dir"].exists())
        self.assertEqual(options["lookahead"], 16)
        self.assertEqual(options["max_files"], 1)
        self.assertIsNone(options["nsys"])
        weights = Path("/data/ycj/projects/ckpts/Qwen3-4B")
        self.assertEqual(options["warm_weights_dir"], weights if weights.is_dir() else None)

    def test_continuous_script_syntax_and_dry_run(self):
        subprocess.run(["bash", "-n", self.script], check=True)
        args = self.dry_run(MYINFRA_BUILD_CACHE="shared cache", MYINFRA_MAX_STAGNANT="4",
                            MYINFRA_AUTO_PREFLIGHT="0", MYINFRA_NSYS_ID="N4")
        self.assertNotIn("--auto-preflight", args)
        self.assertEqual(args[args.index("--nsys") + 1], "N4")
        for site, uuid in self.bindings.items():
            self.assertEqual(args[args.index(str(site)) + 1], uuid)
            self.assertTrue((site / "PAUSED.json").exists())
        for flag, value in [("--budget", "48"), ("--director-retries", "3"),
                            ("--build-cache-dir", "shared cache"), ("--max-stagnant-epochs", "4")]:
            self.assertEqual(args[args.index(flag) + 1], value)

    def test_multi_file_requires_bundle_support_on_every_site(self):
        for site, expected in zip(self.bindings, ("1", "3")):
            launcher = site / "bin/run.py"
            launcher.parent.mkdir()
            launcher.write_text("pass\n")
            (site / "bundle-release.json").write_text(json.dumps(
                {"version": 1, "launcher": sha(launcher)}
            ))
            args = self.dry_run()
            self.assertEqual(args[args.index("--max-files") + 1], expected)
