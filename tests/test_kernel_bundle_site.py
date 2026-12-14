"""Exercise rendered multi-file launchers with synthetic files, Git and no GPU."""

import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from agent_framework.pilots.kernel_loop import (
    bundle_site,
    coldstart,
    fastsite,
    materialize,
)
from agent_framework.pilots.kernel_loop.observe import sha

CORE = "vllm/v1/core/example.py"
SAMPLE = "vllm/v1/sample/example.py"
WORKER = "vllm/v1/worker/example.py"
ENGINE = "vllm/v1/engine/example.py"
SAFE = (CORE, SAMPLE, WORKER)
CPUS = [1, 2, 3, 4]
TOPOLOGY = """
    GPU0 GPU1 CPU Affinity NUMA Affinity GPU NUMA ID
GPU0   X SYS 0-4,16-19 0 N/A
GPU1 SYS   X 5-9,20-23 1 N/A
"""
# Mimic the original site's anchors. Both previous renderer stages are real.
LAUNCH = """import json, os, sys
from pathlib import Path
root=Path.cwd()
site=dict(gpu_index=1)
if candidate:
    diff=host_cmd('git','-C',str(vsrc),'diff','--name-only',v['commit'],'HEAD')
    overlays=['--ro-bind',str(vsrc/diff),str(pkg/diff)]
print('framework',sha,flush=True)
if True:
    args+=overlays
"""


def write(path, data):
    path.write_text(json.dumps(data))


def read(path):
    return json.loads(path.read_bytes())


def host_cmd(*args):
    return subprocess.check_output(
        args,
        text=True,
        timeout=15,
        env={
            "PATH": os.defpath,
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
    ).strip()


def launcher(cache, pin):
    return fastsite.guarded_launcher(coldstart.render(LAUNCH, cache, pin), {})


class SiteTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / "site"
        self.cache = self.home / "cache"

    def test_disjoint_topology_intersected_with_host_and_embedded_in_launchers(self):
        with patch.object(
            os, "sched_getaffinity", return_value=set(range(1, 9)), create=True
        ):
            groups = [
                bundle_site._affinity(f"site(gpu_index={i})", TOPOLOGY) for i in (0, 1)
            ]
            self.assertEqual(groups, [CPUS, [5, 6, 7, 8]])
            self.assertTrue(set(groups[0]).isdisjoint(groups[1]))
            for group in groups:
                rendered = bundle_site.render(launcher(self.cache, "f" * 64), group)
                self.assertIn(f"_local_cpus={group!r}", rendered)
            with self.assertRaisesRegex(ValueError, "insufficient CPU"):
                bundle_site._affinity(
                    "site(gpu_index=0)", TOPOLOGY.replace("0-4,16-19", "0-3")
                )

    def test_unsupported_launcher_or_malformed_set_rejected(self):
        source = launcher(self.cache, "f" * 64)
        for group in ([], [1, 0], [3, 3], [-1], [False]):
            with self.subTest(group=group), self.assertRaisesRegex(ValueError, "CPU"):
                bundle_site.render(source, group)
        for anchor in ("root=Path.cwd()", "overlays=['--ro-bind'", "    if changed:"):
            with self.subTest(anchor=anchor), self.assertRaises(ValueError):
                bundle_site.render(source.replace(anchor, ""), CPUS)

    def prepare_site(self):
        for child in ("bin", "F1", "scratch", "src"):
            (self.root / child).mkdir(parents=True)
        for name in (
            "checked.json",
            "judge.py",
            "extract.py",
            "src/helper.py",
            *("bin/" + name for name in fastsite._CONTROLS + fastsite._SUPPORT),
        ):
            (self.root / name).write_bytes(b"fixture")
        pins = {
            str(p.relative_to(self.root)): sha(p)
            for p in self.root.rglob("*")
            if p.is_file()
        }
        run = self.root / "bin/run.py"
        run.write_text(launcher(self.cache, "f" * 64))
        write(
            self.root / "runtime-release.json",
            {"immutable": pins, "launcher": sha(run)},
        )
        write(
            self.root / "F1/observation.json",
            {"baseline": "UBF1", "inputs": {**pins, "bin/run.py": sha(run)}},
        )
        (self.root / "scratch/old").write_text("unrelated")
        self.enterContext(patch.object(fastsite, "JUDGE_SHA256", pins["judge.py"]))
        self.enterContext(patch.object(fastsite, "EXTRACT_SHA256", pins["extract.py"]))
        return pins

    def test_cli_refuses_to_share_cpu_sets_across_sites(self):
        self.prepare_site()
        target = self.home / "conflict"
        argv = [
            "bundle_site",
            "--observation",
            "F1",
            "--site",
            str(self.root),
            str(self.home / "one"),
            "--site",
            str(self.root),
            str(target),
        ]
        with (
            patch.object(subprocess, "check_output", return_value=TOPOLOGY),
            patch.object(
                os, "sched_getaffinity", return_value=set(range(1, 9)), create=True
            ),
            patch.object(os, "umask"),
            patch.object(sys, "argv", argv),
            patch.dict(sys.modules),
            self.assertRaisesRegex(ValueError, "overlapping CPU sets"),
        ):
            del sys.modules[bundle_site.__name__]
            runpy.run_module(bundle_site.__name__, run_name="__main__")
        self.assertFalse(target.exists())

    def test_publish_only_immutable_inputs_and_require_pinned_launcher(self):
        pins = self.prepare_site()
        dest = self.home / "derived"
        bundle_site.install(self.root, dest, "F1", CPUS)
        self.assertTrue(bundle_site.capable(dest))
        self.assertEqual(read(dest / "bundle-release.json")["cpus"], CPUS)
        self.assertEqual(list((dest / "scratch").iterdir()), [])
        self.assertFalse((dest / "F1").exists())
        self.assertEqual(sha(dest / "src/helper.py"), pins["src/helper.py"])
        with self.assertRaises(ValueError):
            bundle_site.install(self.root, dest, "F1", CPUS)
        (dest / "bin/run.py").write_text("changed")
        self.assertFalse(bundle_site.capable(dest))
        (self.root / "src/helper.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "site file changed"):
            bundle_site.install(self.root, self.home / "other", "F1", CPUS)
        self.assertFalse((self.home / "other").exists())
        self.assertFalse(list(self.home.glob(".atomic-*")))


class RenderedTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.root = self.home / "site"
        self.root.mkdir()
        self.source = self.home / "source"
        self.checkout = self.root / "checkout-c11r1"
        self.build = self.root / "build-c11r1"
        self.meta = self.build / "build.json"
        self.receipt = self.root / "URC11R1.restore.json"
        self.ve = self.home / "venv"
        (self.ve / "bin").mkdir(parents=True)
        (self.ve / "bin/python").symlink_to(sys.executable)
        self.pkg = self.ve / "site-packages"
        self.desc = self.home / "deployment.json"
        self.cache = self.home / "cache"
        self.cache.mkdir(mode=0o700)
        self.prefix = self.cache / "pyc"
        self.prefix.mkdir()
        self.index = {}
        for n, key in enumerate((*SAFE, ENGINE, coldstart._REGISTRY, coldstart._QWEN)):
            for directory in (self.source, self.pkg):
                path = directory / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"def compute(x):\n    return x + {n}\n")
            self.index[key] = sha(self.source / key)
        git = (
            "git",
            "-C",
            str(self.source),
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@localhost",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgSign=false",
        )
        host_cmd(*git, "init", "-q")
        host_cmd(*git, "add", "vllm")
        host_cmd(*git, "commit", "-qm", "original")
        self.base = host_cmd(*git, "rev-parse", "HEAD")
        host_cmd(
            *git, "clone", "--no-hardlinks", "-q", str(self.source), str(self.checkout)
        )
        write(
            self.desc,
            {"packages": {"vllm": {"files": self.index, "commit": self.base}}},
        )
        write(self.root / "checked.json", read(self.desc))
        self.enterContext(redirect_stdout(StringIO()))

    def build_files(self, names=SAFE):
        changes = [
            {"file": name, "edits": [{"old": "return x +", "new": "return x -"}]}
            for name in names
        ]
        if len(names) == 1:
            return materialize.materialize(self.checkout, changes[0], self.build)
        return materialize.materialize_many(
            self.checkout, changes, self.build, index=self.index
        )

    def launch(self, *, stock=False, available=CPUS, task=None):
        # Include any deliberately seeded stale bytecode in the pinned manifest.
        # A failure must come from checking each member, not a stale cache digest.
        manifest = self.cache / "manifest.json"
        write(
            manifest,
            {
                "runtime": coldstart._runtime(self.ve, self.pkg, self.desc, self.root),
                "pyc_sha256": coldstart._tree(self.prefix),
                "count": len(list(self.prefix.rglob("*.pyc"))),
                "skipped": 0,
                "info_filename": coldstart._INFO,
                "modelinfo": {"fixture": True},
            },
        )
        script = bundle_site.render(launcher(self.cache, sha(manifest)), CPUS)
        checkout = self.source if stock else self.checkout
        scope = {
            "v": {"path": str(self.source), "commit": self.base},
            "vsrc": checkout,
            "ve": self.ve,
            "pkg": self.pkg,
            "desc": self.desc,
            "task": task or ("URC11R1" if stock else "UCC11R1"),
            "work": self.root / "scratch" / ("rollback" if stock else "candidate"),
            "candidate": not stock,
            "host_cmd": host_cmd,
            "args": [],
            "env": {},
            "overlays": [],
            "sha": host_cmd("git", "-C", str(checkout), "rev-parse", "HEAD"),
        }
        with (
            patch.object(Path, "cwd", return_value=self.root),
            patch.object(
                sys,
                "argv",
                ["run.py", "task", "site"] + ([] if stock else ["candidate"]),
            ),
            patch.object(
                os, "sched_getaffinity", return_value=set(available), create=True
            ),
            patch.object(os, "sched_setaffinity", create=True) as setter,
        ):
            run = self.root / "rendered.py"
            run.write_text(script)
            scope = runpy.run_path(str(run), init_globals=scope)
            setter.assert_called_once_with(0, CPUS)
        return scope

    def test_three_read_only_mounts_and_rollback_bound_to_all_git_blobs(self):
        meta = self.build_files(SAFE[::-1])
        for row in meta["files"]:
            self.assertEqual(
                sha(self.build / "compiled" / (row["file"] + "c")),
                row["compiled_sha256"],
            )
        candidate = self.launch()
        expected = []
        for name in SAFE:
            expected.extend(
                ["--ro-bind", str(self.checkout / name), str(self.pkg / name)]
            )
        cache_args = ["--ro-bind", str(self.prefix), "/myinfra-ro-pyc"]
        self.assertEqual(candidate["args"], expected + cache_args)
        self.assertEqual(candidate["env"]["PYTHONPYCACHEPREFIX"], "/myinfra-ro-pyc")
        self.assertEqual(
            read(candidate["work"] / "vllm/modelinfos" / coldstart._INFO),
            {"fixture": True},
        )
        self.assertFalse(self.receipt.exists())
        rollback = self.launch(stock=True)
        self.assertEqual(rollback["args"], cache_args)
        rec = read(self.receipt)
        self.assertEqual(rec["base"], self.base)
        self.assertEqual(rec["sha256"], meta["base_sha256"])
        self.assertIs(rec["overlay"], False)
        with self.assertRaises(FileExistsError):
            self.launch(stock=True)
        self.assertEqual(
            host_cmd("git", "-C", str(self.source), "status", "--porcelain"), ""
        )

    def test_single_file_remains_compatible(self):
        meta = self.build_files([WORKER])
        self.assertNotIn("files", meta)
        self.assertEqual(
            self.launch()["overlays"],
            ["--ro-bind", str(self.checkout / WORKER), str(self.pkg / WORKER)],
        )
        self.launch(stock=True)
        self.assertEqual(read(self.receipt)["sha256"], meta["base_sha256"])

    def test_missing_cpu_or_rollback_with_candidate_never_produces_receipt(self):
        self.build_files()
        with self.assertRaisesRegex(ValueError, "CPU topology"):
            self.launch(available=CPUS[:-1])
        with self.assertRaisesRegex(ValueError, "rollback cannot use"):
            self.launch(task="URC11R1")
        self.assertFalse(self.receipt.exists())

    def test_last_member_unrestored_in_either_tree(self):
        self.build_files()
        for tree in (self.source, self.pkg):
            path = tree / WORKER
            body = path.read_bytes()
            path.write_bytes((self.checkout / WORKER).read_bytes())
            with (
                self.subTest(tree=tree.name),
                self.assertRaisesRegex(ValueError, "not restored"),
            ):
                self.launch(stock=True)
            self.assertFalse(self.receipt.exists())
            path.write_bytes(body)

    def test_candidate_and_rollback_reject_unbound_build_metadata(self):
        meta = self.build_files()
        meta["files"][1]["base"] = self.base
        write(self.meta, meta)
        for stock in (False, True):
            with (
                self.subTest(stock=stock),
                self.assertRaisesRegex(ValueError, "manifest member"),
            ):
                self.launch(stock=stock)
        del meta["files"][1]["base"]
        write(self.meta, meta)
        saved = self.meta.rename(self.root / "external.json")
        self.meta.symlink_to(saved)
        for stock in (False, True):
            with (
                self.subTest(stock=stock),
                self.assertRaisesRegex(ValueError, "linked"),
            ):
                self.launch(stock=stock)
        self.assertFalse(self.receipt.exists())

    def test_git_change_omitted_even_with_self_consistent_manifest(self):
        meta = self.build_files()
        meta["files"].pop()
        for key in ("base_sha256", "source_sha256", "compiled_sha256"):
            meta[key] = materialize.bundle_sha256(meta["files"], key)
        write(self.meta, meta)
        with self.assertRaisesRegex(ValueError, "Git bundle differs"):
            self.launch()

    def test_commits_digests_and_installed_source_must_be_bound(self):
        meta = self.build_files()
        for key in (
            "base",
            "commit",
            "base_sha256",
            "source_sha256",
            "compiled_sha256",
        ):
            write(self.meta, {**meta, key: "0" * len(meta[key])})
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.launch()
        write(self.meta, meta)
        for tree in (self.checkout, self.source, self.pkg):
            p = tree / SAMPLE
            body = p.read_bytes()
            p.write_bytes((tree / CORE).read_bytes())
            with self.subTest(tree=tree.name), self.assertRaises(ValueError):
                self.launch()
            p.write_bytes(body)
        installed = read(self.desc)
        installed["packages"]["vllm"]["files"][SAMPLE] = "0" * 64
        write(self.desc, installed)
        with self.assertRaisesRegex(ValueError, "changed deployment"):
            self.launch()

    def test_last_member_must_not_have_cached_bytecode_even_if_manifest_matches(self):
        self.build_files()
        self.assertEqual(coldstart._compile((self.pkg / WORKER, self.prefix)), 1)
        with self.assertRaisesRegex(ValueError, "cached bytecode"):
            self.launch()

    def test_registry_seed_requires_every_changed_module_to_be_eligible(self):
        self.build_files([CORE, ENGINE])
        scope = self.launch()
        self.assertEqual(scope["members"], [CORE, ENGINE])
        self.assertFalse((scope["work"] / "vllm/modelinfos").exists())
        rollback = self.launch(stock=True)
        self.assertTrue(
            (rollback["work"] / "vllm/modelinfos" / coldstart._INFO).exists()
        )


if __name__ == "__main__":
    unittest.main()
