"""Exporter tests use only disposable Git objects, including in shallow CI checkouts."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from integration.local_bundle import bundle


class LocalBundleTest(unittest.TestCase):
    @classmethod
    def fixture_git(cls, *args, data=b""):
        # The fixture's private index constructs unrelated sibling commits without checkouts.
        env = {**bundle.OFFLINE, "GIT_INDEX_FILE": str(cls.tmp / "fixture-index")}
        return subprocess.check_output(
            ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@local.invalid", *args],
            cwd=cls.repo, input=data, env=env,
        ).decode().strip()

    @classmethod
    def commit(cls, parent, changes):
        cls.fixture_git("read-tree", parent or "--empty")
        index = []
        for path, content in changes.items():
            if content is None:
                mode, oid = "0", "0" * 40
            else:
                mode, data = content if isinstance(content, tuple) else ("100644", content)
                oid = cls.fixture_git("hash-object", "-w", "--stdin", data=data)
            index.append(f"{mode} {oid}\t{path}\n")
        cls.fixture_git("update-index", "--index-info", data="".join(index).encode())
        tree = cls.fixture_git("write-tree")
        parents = ["-p", parent] if parent else []
        return cls.fixture_git("commit-tree", tree, *parents, "-m", "fixture")

    @classmethod
    def setUpClass(cls):
        sandbox = tempfile.TemporaryDirectory()
        cls.addClassCleanup(sandbox.cleanup)
        cls.tmp = Path(sandbox.name).resolve()
        cls.repo = cls.tmp / "source"
        cls.repo.mkdir()
        cls.fixture_git("init", "--quiet", "--template=", ".")
        cls.fork = cls.commit(None, {"original": ("100755", b"base\x00")})
        cls.base = cls.commit(cls.fork, {"registry": b"registry"})
        cls.early = "agent_framework/pilots/vllm_baseline/early"
        first = cls.commit(cls.base, {cls.early: b"early"})
        cls.lock = json.loads(Path(bundle.__file__).with_name("versions.json").read_bytes())
        cls.lock["base"] = cls.base
        cls.lock["independent_base"] = cls.fork
        cls.commits = {}
        for name, scope in bundle.SCOPES.items():
            files = {s + "__main__.py" if s.endswith("/") else s: name.encode() for s in scope}
            if name == "measurements":
                files[scope[0] + "__init__.py"] = name.encode()
            for required in bundle.REQUIRED.get(name, ()):
                files[scope[0] + required] = name.encode()
            parent = cls.fork if name in bundle.INDEPENDENT else cls.base
            if name == "vllm":
                parent = first
            cls.commits[name] = cls.commit(parent, files)
            cls.lock["modules"][name] = cls.commits[name]
        cls.lock["pending"] = [k for k, v in cls.lock["modules"].items() if v is None]
        cls.entry = cls.commit(cls.base, {
            "integration/local_bundle/bundle.py": Path(bundle.__file__).read_bytes(),
            "integration/local_bundle/versions.json": bundle.encode(cls.lock),
        })

    def setUp(self):
        self.versions = bundle.read_versions(self.repo, self.entry, {})
        self.enterContext(patch.object(tempfile, "tempdir", str(self.tmp)))

    def test_cli_fails_closed_on_nonfixed_input_and_failed_checks(self):
        def invoke(*args):
            return subprocess.run(
                [sys.executable, "-I", "-S", "-B", bundle.__file__, "--entry", self.entry, *args],
                cwd=self.repo, env={**bundle.OFFLINE, "TMPDIR": str(self.tmp)},
                text=True, capture_output=True,
            )

        rejected = invoke("--measurements", "HEAD")
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("measurements: cannot replace a locked commit", rejected.stderr)
        self.assertEqual(rejected.stdout, "")
        self.assertIn("explicit --variant", invoke("--read-only-parent", str(self.tmp)).stderr)
        self.assertIn("separate writable export",
                      invoke("--read-only-parent", str(self.tmp), "--check").stderr)
        for digest in ("", "0" * 63, "A" * 64, "0" * 64):
            with self.subTest(digest=digest):
                result = invoke("--expect-manifest-sha256", digest, "--check")
                self.assertEqual(result.returncode, 2)
                self.assertIn("manifest SHA-256", result.stderr)
                self.assertNotIn("local check failed", result.stderr)
                self.assertEqual(result.stdout, "")
        # The fixture contains inert file markers and no A0 package.
        failed = invoke("--check")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("local check failed: unittest, a0", failed.stderr)
        run = Path(failed.stdout.strip()).parent
        self.assertTrue(run.is_relative_to(self.tmp))
        for name in ("manifest.json", "unittest.log", "a0.log", "skills.log"):
            self.assertTrue((run / name).is_file())

    def test_manifest_pin_binds_versions_and_modes_even_for_identical_content(self):
        def digest(versions):
            root = bundle.export(self.repo, versions)
            return hashlib.sha256((root.parent / "manifest.json").read_bytes()).hexdigest()

        expected = digest(self.versions)
        copy = bundle.export(self.repo, self.versions, expect_manifest_sha256=expected)
        self.assertEqual(hashlib.sha256((copy.parent / "manifest.json").read_bytes()).hexdigest(),
                         expected)
        # A commit with the same tree must still fail the external version lock.
        original = self.versions["modules"]["vllm"]
        for changes in ({}, {self.early: ("100755", b"early")}):
            changed = deepcopy(self.versions)
            changed["modules"]["vllm"] = self.commit(original, changes)
            with self.assertRaisesRegex(bundle.BundleError, "manifest SHA-256 mismatch"):
                bundle.export(self.repo, changed, expect_manifest_sha256=expected)

    def test_read_only_copy_is_locked_and_distinct_from_state_and_development(self):
        development = bundle.export(self.repo, self.versions)
        manifest = (development.parent / "manifest.json").read_bytes()
        digest = hashlib.sha256(manifest).hexdigest()
        parent = Path(tempfile.mkdtemp(dir=self.tmp))

        def release(directory):
            return bundle.export(self.repo, self.versions, read_only_parent=directory,
                                 expect_manifest_sha256=digest)

        with self.assertRaisesRegex(bundle.BundleError, "requires --expect-manifest"):
            bundle.export(self.repo, self.versions, read_only_parent=parent)
        with patch.dict(self.versions, {"pending": ["agent_tools"]}):
            with self.assertRaisesRegex(bundle.BundleError, "complete module and test pins"):
                release(parent)
        parent.chmod(0o755)
        with self.assertRaisesRegex(bundle.BundleError, "private parent"):
            release(parent)
        parent.chmod(0o700)
        alias = parent.with_suffix(".alias")
        alias.symlink_to(parent, target_is_directory=True)
        with self.assertRaisesRegex(bundle.BundleError, "private parent"):
            release(alias)
        root = release(parent)
        self.assertEqual((root.parent / "manifest.json").read_bytes(), manifest)
        self.assertEqual(set(p.name for p in root.parent.iterdir()), {"src", "manifest.json"})
        self.assertFalse(any(p.stat().st_mode & 0o222 for p in parent.rglob("*")))
        self.assertTrue((root / "original").stat().st_mode & 0o100)
        self.assertEqual(bundle.git(root, "status", "--porcelain", "--ignored"), b"")
        (development.parent / "state/ledger").write_bytes(b"private")
        (development / self.early).write_bytes(b"changed")
        self.assertEqual((root / self.early).read_bytes(), b"early")
        with self.assertRaisesRegex(bundle.BundleError, "private parent"):
            release(parent)

    def test_parallel_exports_match_and_ignore_workspace_and_old_state(self):
        source = self.repo / "original"
        source.write_bytes(b"local edits")
        index = self.repo / ".git/index"
        index.write_bytes(b"untouched")
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(lambda _: bundle.export(self.repo, self.versions), range(2))
        self.assertNotEqual(a.parent, b.parent)
        self.assertEqual(a.parent.stat().st_mode & 0o077, 0)
        (a.parent / "state/ledger").write_bytes(b"other attempt")
        (a / self.early).write_bytes(b"changed")
        self.assertFalse((b.parent / "state/ledger").exists())
        self.assertEqual((b / self.early).read_bytes(), b"early")
        self.assertEqual((b / "original").read_bytes(), b"base\x00")
        self.assertTrue((b / "original").stat().st_mode & 0o111)
        self.assertEqual(source.read_bytes(), b"local edits")
        self.assertEqual(index.read_bytes(), b"untouched")
        self.assertEqual((a.parent / "manifest.json").read_bytes(),
                         (b.parent / "manifest.json").read_bytes())
        manifest = json.loads((b.parent / "manifest.json").read_bytes())
        self.assertEqual(manifest["versions"]["entry"], self.entry)
        self.assertEqual(manifest["files"][self.early]["owner"], "vllm")
        self.assertEqual(manifest["files"]["original"]["owner"], "base")
        for path, row in manifest["files"].items():
            self.assertEqual(row["sha256"], hashlib.sha256((b / path).read_bytes()).hexdigest())
        self.assertEqual(bundle.git(b, "rev-parse", "HEAD").decode().strip(),
                         manifest["local_snapshot"]["commit"])
        self.assertEqual(bundle.git(b, "status", "--porcelain"), b"")
        self.assertFalse((b / ".git/objects/info/alternates").exists())
        self.assertFalse((b / "integration").exists())
        self.assertEqual(bundle.git(b, "rev-list", "--count", "HEAD"), b"1\n")
        self.assertEqual(manifest["pilot_objects"], [self.commits[k] for k in ("vllm", "grpo")])
        for commit in manifest["pilot_objects"]:
            self.assertEqual(bundle.tree(b, commit), bundle.tree(self.repo, commit))
        with self.assertRaises(bundle.BundleError):
            bundle.require_commit(b, "parent", self.base)

    def test_only_explicit_pending_items_are_excluded(self):
        lock = deepcopy(self.lock)
        lock["modules"]["agent_tools"] = None
        path = "integration/local_bundle/versions.json"
        sha = self.commit(self.entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, "pending list"):
            bundle.read_versions(self.repo, sha, {})
        lock["pending"] = ["agent_tools"]
        sha = self.commit(self.entry, {path: bundle.encode(lock)})
        versions = bundle.read_versions(self.repo, sha, {})
        _, owners = bundle.plan(self.repo, versions)
        self.assertNotIn("agent_tools", owners.values())
        with self.assertRaisesRegex(bundle.BundleError, "locked commit"):
            bundle.read_versions(self.repo, sha, {"agent_tools": self.commits["agent_tools"]})
        lock["modules"]["bench"] = None
        lock["pending"].append("bench")
        sha = self.commit(self.entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, "measurements requires.*bench"):
            bundle.read_versions(self.repo, sha, {})
        lock["modules"]["bench"] = self.commits["bench"]
        lock["modules"]["optimizer_tools"] = None
        lock["pending"] = ["agent_tools", "optimizer_tools"]
        sha = self.commit(self.entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, "external requires.*optimizer_tools"):
            bundle.read_versions(self.repo, sha, {})
        for name in ("source_revisions", "vllm", "grpo"):
            with self.subTest(name=name):
                lock = deepcopy(self.lock)
                lock["modules"][name] = lock["modules"]["measurements"] = None
                lock["pending"] = [name, "measurements"]
                sha = self.commit(self.entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, f"source_runtime requires.*{name}"):
                    bundle.read_versions(self.repo, sha, {})

    def test_all_modules_required_and_pins_cannot_be_replaced(self):
        expected = {name: self.commits[name] for name in bundle.ADAPTERS}
        versions = bundle.read_versions(self.repo, self.entry, expected)
        _, owners = bundle.plan(self.repo, versions)
        self.assertEqual(set(owners.values()), {"base", *self.commits})
        self.assertEqual(owners["agents/api-optimizer/package-lock.json"], "api_agent")
        with self.assertRaisesRegex(bundle.BundleError, "locked commit"):
            bundle.read_versions(self.repo, self.entry, {"agent_tools": self.entry})
        versions["modules"]["agent_tools"] = None
        with self.assertRaisesRegex(bundle.BundleError, "agent_tools: expected a full"):
            bundle.plan(self.repo, versions)

    def comparison_fixture(self):
        lock = deepcopy(self.lock)
        for group, modules in bundle.EXTRA_FILES.items():
            for name, paths in modules.items():
                parent = self.commits.get(name, self.fork)
                if group == "tree":
                    source = {"api_agent": "confirmed", "agent_tools": "inspector",
                              "optimizer_tools": "search"}.get(name)
                    if source:
                        parent = lock["comparisons"][source][name]
                if group == "search":
                    source = "wiring" if name == "agent_tools" else "host"
                    parent = lock["comparisons"][source][name]
                if group == "rollback":
                    parent = lock["comparisons"]["search"][name]
                if group == "confirmed":
                    source = "rollback" if name == "agent_tools" else "host"
                    parent = lock["comparisons"][source][name]
                if group == "inspector" and name == "agent_tools":
                    parent = lock["comparisons"]["confirmed"][name]
                if group == "sync" and name != "experience":
                    source = {"agent_tools": "diagnostic", "api_agent": "diagnostic",
                              "optimization_tree": "pause", "optimizer_tools": "loop"}[name]
                    parent = lock["comparisons"][source][name]
                if group == "diagnostic":
                    source = "loop" if name == "api_agent" else "pause"
                    parent = lock["comparisons"][source][name]
                if group == "pause":
                    parent = lock["comparisons"]["loop"][name]
                if group == "loop":
                    parent = lock["comparisons"]["tree"][name]
                lock["comparisons"][group][name] = self.commit(
                    parent, {file: group.encode() for file in paths})
        return lock

    def test_comparisons_are_explicit_and_do_not_change_primary(self):
        path = "integration/local_bundle/versions.json"
        lock = self.comparison_fixture()
        commit = self.commit(self.entry, {path: bundle.encode(lock)})
        for variant, changed in (
            ("profile-search", {"api_agent", "optimizer_tools", "agent_tools"}),
            ("grant-count", {"api_agent", "optimizer_tools", "agent_tools"}),
            ("grant-select", {"api_agent", "optimizer_tools", "agent_tools", "experience"}),
            ("host-selection", {"api_agent", "optimizer_tools", "experience"}),
            ("host", {"api_agent", "optimizer_tools"}),
            ("primary", set()),
        ):
            with self.subTest(variant=variant):
                versions = bundle.read_versions(self.repo, commit, {}, variant)
                self.assertEqual(versions["variant"], variant)
                self.assertEqual({k for k, sha in versions["modules"].items()
                                  if sha != self.commits[k]}, changed)
                _, owners = bundle.plan(self.repo, versions)
                self.assertEqual("tests/test_optimizer_tools_host.py" in owners, bool(changed))
                self.assertEqual("tests/test_experience_selection.py" in owners,
                                 "experience" in changed)
                self.assertEqual(owners.get("agent_framework/integration/agent_tools/__init__.py"),
                                 "agent_tools" if "agent_tools" in changed else None)
                self.assertEqual("tests/test_integration_agent_tools_host.py" in owners,
                                 variant == "profile-search")
                search = "tests/test_integration_agent_tools_search.py"
                self.assertEqual(owners.get(search), "agent_tools" if variant == "profile-search" else None)
                if variant == "profile-search":
                    self.assertEqual(owners["tests/test_source_runtime.py"], "source_runtime")
                    self.assertEqual(owners["tests/test_optimizer_tools_host.py"], "optimizer_tools")
                    self.assertEqual(versions["modules"]["experience"], self.commits["experience"])
                    for name, sha in lock["comparisons"]["search"].items():
                        self.assertEqual(versions["modules"][name], sha)
                    pins = versions["modules"]
                    pins["agent_tools"] = self.commit(pins["agent_tools"], {search: None})
                    with self.assertRaisesRegex(bundle.BundleError, "missing required paths.*" + search):
                        bundle.plan(self.repo, versions)
        self.assertEqual(bundle.read_versions(self.repo, commit, {})["modules"], self.commits)
        with self.assertRaisesRegex(bundle.BundleError, "unknown comparison"):
            bundle.read_versions(self.repo, commit, {}, "latest")
        for name in ("api_agent", "optimizer_tools"):
            bad = deepcopy(lock)
            bad["comparisons"]["host"][name] = self.commits[name]
            commit = self.commit(self.entry, {path: bundle.encode(bad)})
            with self.assertRaisesRegex(bundle.BundleError, "missing required paths"):
                bundle.plan(self.repo, bundle.read_versions(self.repo, commit, {}, "host"))
        lock["comparisons"]["host"]["bench"] = self.commits["bench"]
        commit = self.commit(self.entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, "unexpected comparison modules"):
            bundle.read_versions(self.repo, commit, {}, "host")

    def test_edit_rollback_cannot_reuse_search_or_omit_its_tests(self):
        # Only inert markers in this test's temporary object store.
        path = "integration/local_bundle/versions.json"
        lock = self.comparison_fixture()
        groups = lock["comparisons"]
        groups.pop("rollback", None)
        previous = groups["search"]["agent_tools"]

        def select(expected=None):
            entry = self.commit(self.entry, {path: bundle.encode(lock)})
            return bundle.read_versions(self.repo, entry, expected or {}, "edit-rollback")

        with self.assertRaisesRegex(bundle.BundleError, "edit-rollback unavailable"):
            select({"agent_tools": previous})
        marker = bundle.ROLLBACK_TEST
        with patch.dict(bundle.EXTRA_FILES, rollback={"agent_tools": (marker,)}):
            for bad in (previous, self.commits["agent_tools"], "HEAD", None):
                groups["rollback"] = {"agent_tools": bad}
                with self.subTest(bad=bad), self.assertRaises(bundle.BundleError):
                    select()
            changed = self.commit(previous, {"tests/test_integration_agent_tools.py": b"new"})
            groups["rollback"] = {"agent_tools": changed}
            with self.assertRaisesRegex(bundle.BundleError, "missing required paths.*" + marker):
                bundle.plan(self.repo, select())
            approved = self.commit(previous, {marker: b"fixture"})
            groups["rollback"] = {"agent_tools": approved}
            with self.assertRaisesRegex(bundle.BundleError, "cannot replace a locked commit"):
                select({"agent_tools": previous})
            versions = select({"agent_tools": approved})
            search = bundle.read_versions(self.repo, versions["entry"], {}, "profile-search")
            self.assertEqual(versions["modules"], {**search["modules"], "agent_tools": approved})
            self.assertEqual(bundle.plan(self.repo, versions)[1][marker], "agent_tools")
            self.assertNotIn(marker, bundle.plan(self.repo, search)[1])
            groups["rollback"]["optimizer_tools"] = self.commits["optimizer_tools"]
            with self.assertRaisesRegex(bundle.BundleError, "unexpected comparison"):
                select()

    def test_rollback_lock_requires_the_dedicated_test(self):
        lock = self.comparison_fixture()
        entry = self.commit(self.entry, {"integration/local_bundle/versions.json": bundle.encode(lock)})
        search = bundle.read_versions(self.repo, entry, {}, "profile-search")
        versions = bundle.read_versions(self.repo, entry, {}, "edit-rollback", require_rollback_test=True)
        self.assertEqual(versions["modules"], {**search["modules"], **lock["comparisons"]["rollback"]})
        self.assertNotIn("pending_tests", search)
        self.assertNotIn("pending_tests", versions)
        _, owners = bundle.plan(self.repo, versions)
        self.assertEqual(owners[bundle.ROLLBACK_TEST], "agent_tools")
        self.assertEqual(owners["tests/test_integration_agent_tools_search.py"], "agent_tools")
        self.assertNotIn(bundle.ROLLBACK_TEST, bundle.plan(self.repo, search)[1])
        with patch.dict(bundle.EXTRA_FILES, rollback={"agent_tools": ()}):
            with self.assertRaisesRegex(bundle.BundleError, "missing required test"):
                bundle.read_versions(self.repo, entry, {}, "edit-rollback", require_rollback_test=True)
        with self.assertRaisesRegex(bundle.BundleError, "requires --variant edit-rollback"):
            bundle.read_versions(self.repo, entry, {}, "profile-search", require_rollback_test=True)

    def test_confirmed_requires_both_increments_and_preserves_rollback(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        pins = lock["comparisons"]["confirmed"]
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        old = bundle.read_versions(self.repo, entry, {}, "edit-rollback", require_rollback_test=True)
        variant = "edit-rollback-confirmed"
        current = bundle.read_versions(self.repo, entry, {}, variant, require_rollback_test=True)
        self.assertEqual(set(pins), {"api_agent", "agent_tools"})
        self.assertEqual(current["modules"], {**old["modules"], **pins})
        self.assertEqual(bundle.plan(self.repo, current)[1][bundle.ROLLBACK_TEST], "agent_tools")
        with self.assertRaisesRegex(bundle.BundleError, "cannot replace a locked commit"):
            bundle.read_versions(self.repo, entry, {"agent_tools": old["modules"]["agent_tools"]}, variant)
        for name in pins:
            previous = old["modules"][name]
            with self.subTest(name=name), patch.dict(pins, {name: previous}):
                mixed = self.commit(entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, "requires updated " + name):
                    bundle.read_versions(self.repo, mixed, {}, variant)
        host_only = self.commit(old["modules"]["agent_tools"], {
            "agent_framework/integration/agent_tools/local.py": b"host reader"})
        pins["agent_tools"] = host_only
        partial = self.commit(entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, bundle.ROLLBACK_TEST):
            bundle.read_versions(self.repo, partial, {}, variant)
        self.assertEqual(bundle.read_versions(self.repo, partial, {}, "edit-rollback")["modules"],
                         old["modules"])

    def test_time_inspector_requires_both_pins_and_keeps_previous_files(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        pins = lock["comparisons"]["inspector"]
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        index = self.repo / ".git/index"
        index.write_bytes(b"not a Git index")
        previous = bundle.read_versions(self.repo, entry, {}, "edit-rollback-confirmed")
        current = bundle.read_versions(self.repo, entry, pins, "time-inspector")
        self.assertEqual(set(pins), {"agent_tools", "measurements"})
        self.assertEqual(current["modules"], {**previous["modules"], **pins})
        old = bundle.plan(self.repo, previous)[1]
        owners = bundle.plan(self.repo, current)[1]
        self.assertEqual(index.read_bytes(), b"not a Git index")
        self.assertEqual(owners, {
            **old,
            "agent_framework/integration/measurements/validation.py": "measurements",
            "agent_framework/integration/agent_tools/inspector.py": "agent_tools",
        })
        for name in pins:
            prior = previous["modules"][name]
            with self.subTest(name=name), self.assertRaisesRegex(bundle.BundleError, "cannot replace"):
                bundle.read_versions(self.repo, entry, {name: prior}, "time-inspector")
            with patch.dict(pins, {name: prior}):
                mixed = self.commit(entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, "requires updated " + name):
                    bundle.read_versions(self.repo, mixed, {}, "time-inspector")

    def test_tree_has_private_scope_and_requires_all_five_updates(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        pins = lock["comparisons"]["tree"]
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        previous = bundle.read_versions(self.repo, entry, {}, "time-inspector")
        selected = bundle.read_versions(self.repo, entry, {}, "optimization-tree")
        self.assertEqual(selected["modules"], {**previous["modules"], **pins})
        self.assertNotIn("tree_files_sha256", previous)
        self.assertNotIn("optimization_tree", previous["modules"])
        owners = bundle.plan(self.repo, selected)[1]
        self.assertEqual(owners["agent_framework/optimization_tree/tree-examples.json"], "optimization_tree")
        self.assertEqual(owners["tests/test_integration_agent_tools_tree.py"], "agent_tools")
        self.assertEqual(owners["agents/api-optimizer/test/tree-loopback.js"], "api_agent")
        self.assertEqual(owners["tests/test_optimizer_tools_tree.py"], "optimizer_tools")
        for module in pins:
            with self.subTest(module=module), patch.dict(pins, {module: previous["modules"].get(module, self.fork)}):
                mixed = self.commit(entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, "requires updated " + module):
                    bundle.read_versions(self.repo, mixed, {}, "optimization-tree")
        with patch.dict(pins, {"optimization_tree": self.commit(self.base, {
                file: b"test" for file in bundle.EXTRA_FILES["tree"]["optimization_tree"]})}):
            wrong = self.commit(entry, {path: bundle.encode(lock)})
            with self.assertRaisesRegex(bundle.BundleError, "unique common ancestor"):
                bundle.plan(self.repo, bundle.read_versions(self.repo, wrong, {}, "optimization-tree"))
        lock["tree_files_sha256"].pop("optimizer_tools")
        incomplete = self.commit(entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, "all five"):
            bundle.read_versions(self.repo, incomplete, {}, "optimization-tree")

    def test_tree_checks_cumulative_files_and_preflight_separately(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        selected = bundle.read_versions(self.repo, entry, {}, "optimization-tree")
        files, owners = bundle.plan(self.repo, selected)
        for key in lock["tree_files_sha256"]:
            digest = hashlib.sha256()
            for item in sorted(Path(p) for p in owners if owners[p] == key):
                raw = bundle.git(self.repo, "cat-file", "blob", files[str(item)][1])
                digest.update(str(item).encode() + b"\0" + hashlib.sha256(raw).digest())
            lock["tree_files_sha256"][key] = digest.hexdigest()
        entry = self.commit(entry, {path: bundle.encode(lock)})
        selected = bundle.read_versions(self.repo, entry, {}, "optimization-tree")
        root = bundle.export(self.repo, selected)
        self.assertTrue((root / "tests/test_optimization_tree.py").is_file())
        current = selected["modules"]["optimizer_tools"]
        selected["modules"]["optimizer_tools"] = self.commit(
            current, {"tests/test_optimizer_tools_tree.py": b"altered"})
        with self.assertRaisesRegex(bundle.BundleError, "cumulative file mismatch: optimizer_tools"):
            bundle.export(self.repo, selected)
        selected["modules"]["optimizer_tools"] = current
        pins = {**selected["modules"], "base": selected["base"]}
        sources = {**bundle.SEARCH_SOURCES, "optimization_tree": "optimization_tree"}
        report = {"profile": "optimization-tree", "ok": False, "error": {"code": "unavailable"},
                  "modules": {k: {"pin": pins[v], "files": "match"} for k, v in sources.items()}}
        self.assertEqual(len(report["modules"]), 13)
        bundle.check_search_sources(report, selected)
        report["modules"]["optimization_tree"]["files"] = "mismatch"
        with self.assertRaisesRegex(bundle.BundleError, "mismatch: optimization_tree"):
            bundle.check_search_sources(report, selected)
        del report["modules"]["optimization_tree"]
        with self.assertRaisesRegex(bundle.BundleError, "unexpected optimization-tree"):
            bundle.check_search_sources(report, selected)

    def test_continuous_lock_is_explicit_and_rejects_mixed_sources(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        old = bundle.read_versions(self.repo, entry, {}, "optimization-tree")
        self.assertNotIn("loop_inventory_sha256", old)
        self.assertNotIn("projection", old)
        with self.assertRaisesRegex(bundle.BundleError, "requires --projection"):
            bundle.read_versions(self.repo, entry, {}, bundle.LOOP)
        with self.assertRaisesRegex(bundle.BundleError, "requires continuous-loop"):
            bundle.read_versions(self.repo, entry, {}, "optimization-tree", projection="entry")
        pins = lock["comparisons"]["loop"]
        for key in pins:
            with self.subTest(key=key), patch.dict(pins, {key: old["modules"][key]}):
                wrong = self.commit(entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, "requires updated " + key):
                    bundle.read_versions(self.repo, wrong, {}, bundle.LOOP, projection="runtime")
        selected = bundle.read_versions(self.repo, entry, {}, bundle.LOOP, projection="entry")
        self.assertEqual(selected["modules"], {**old["modules"], **pins})
        with self.assertRaisesRegex(bundle.BundleError, "cumulative inventory"):
            bundle.export(self.repo, selected)
        selected["modules"]["agent_tools"] = self.commit(pins["agent_tools"], {bundle.LOOP_TEST: None})
        with self.assertRaisesRegex(bundle.BundleError, "missing required paths"):
            bundle.plan(self.repo, selected)

    def test_pause_requires_both_new_sources_and_separate_inventory(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        old = bundle.read_versions(self.repo, entry, {}, bundle.LOOP, projection="entry")
        selected = bundle.read_versions(self.repo, entry, {}, bundle.PAUSE, projection="entry")
        pins = lock["comparisons"]["pause"]
        self.assertEqual(selected["modules"], {**old["modules"], **pins})
        self.assertNotIn("pause_inventory_sha256", old)
        self.assertNotEqual(selected["loop_inventory_sha256"], old["loop_inventory_sha256"])
        for key in pins:
            with self.subTest(key=key), patch.dict(pins, {key: old["modules"][key]}):
                mixed = self.commit(entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, "requires updated " + key):
                    bundle.read_versions(self.repo, mixed, {}, bundle.PAUSE, projection="runtime")
        del lock["pause_inventory_sha256"]
        incomplete = self.commit(entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, "three distinct inventory pins"):
            bundle.read_versions(self.repo, incomplete, {}, bundle.PAUSE, projection="entry")

    def test_diagnostic_cannot_reuse_pause_host_or_controller(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        old = bundle.read_versions(self.repo, entry, {}, bundle.PAUSE, projection="runtime")
        new = bundle.read_versions(self.repo, entry, {}, bundle.DIAGNOSTIC, projection="runtime")
        pins = lock["comparisons"]["diagnostic"]
        self.assertEqual(set(pins), {"api_agent", "agent_tools"})
        self.assertEqual(new["modules"], {**old["modules"], **pins})
        self.assertEqual(old["loop_inventory_sha256"], lock["pause_inventory_sha256"])
        self.assertEqual(new["loop_inventory_sha256"], lock["diagnostic_inventory_sha256"])
        self.assertNotIn("diagnostic_inventory_sha256", old)
        for key in pins:
            with self.subTest(key=key), patch.dict(pins, {key: old["modules"][key]}):
                mixed = self.commit(entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, "requires updated " + key):
                    bundle.read_versions(self.repo, mixed, {}, bundle.DIAGNOSTIC, projection="entry")
        del lock["diagnostic_inventory_sha256"]["entry"]
        incomplete = self.commit(entry, {path: bundle.encode(lock)})
        with self.assertRaisesRegex(bundle.BundleError, "three distinct inventory pins"):
            bundle.read_versions(self.repo, incomplete, {}, bundle.DIAGNOSTIC, projection="runtime")

    def test_sync_checks_all_five_new_commits_and_separate_inventories(self):
        lock = self.comparison_fixture()
        path = "integration/local_bundle/versions.json"
        entry = self.commit(self.entry, {path: bundle.encode(lock)})
        old = bundle.read_versions(self.repo, entry, {}, bundle.DIAGNOSTIC, projection="entry")
        new = bundle.read_versions(self.repo, entry, {}, bundle.SYNC, projection="entry")
        pins = lock["comparisons"]["sync"]
        self.assertEqual(set(pins), {"api_agent", "agent_tools", "optimization_tree",
                                     "optimizer_tools", "experience"})
        self.assertEqual(new["modules"], {**old["modules"], **pins})
        self.assertEqual(old["loop_inventory_sha256"], lock["diagnostic_inventory_sha256"])
        self.assertNotIn("sync_inventory_sha256", old)
        self.assertEqual(new["loop_inventory_sha256"], lock["sync_inventory_sha256"])
        for key in pins:
            with self.subTest(key=key), patch.dict(pins, {key: old["modules"][key]}):
                mixed = self.commit(entry, {path: bundle.encode(lock)})
                with self.assertRaisesRegex(bundle.BundleError, "requires updated " + key):
                    bundle.read_versions(self.repo, mixed, {}, bundle.SYNC, projection="runtime")
        # An untrusted inventory cannot grant an approved export.
        with self.assertRaisesRegex(bundle.BundleError, "cumulative inventory"):
            bundle.export(self.repo, new)

    def test_loop_projections_differ_only_by_dedicated_tests(self):
        api = "agents/api-optimizer/"
        allowed = {api + s for s in ("test/fixture.js", "test/loop-script.js", "test/loop-loopback.js")}
        for name in (*allowed, api + "test/tree-loopback.js", api + "test/loop-service.js"):
            self.assertFalse(bundle.loop_path(name, "api_agent", "runtime"))
            self.assertEqual(bundle.loop_path(name, "api_agent", "entry"), name in allowed)
        for kind in ("entry", "runtime"):
            self.assertTrue(bundle.loop_path(api + "src/continuous.js", "api_agent", kind))
            self.assertEqual(bundle.loop_path(bundle.LOOP_TEST, "agent_tools", kind), kind == "entry")
            self.assertFalse(bundle.loop_path("tests/test_optimizer_tools_loop.py", "optimizer_tools", kind))

    def test_loop_runtime_excludes_offline_host_and_unknown_files(self):
        host = "agent_framework/integration/agent_tools/"
        for name in ("__main__.py", "_tree_cpu.py", "_tree_review.py", "inspector.py", "tree.py"):
            self.assertFalse(bundle.loop_path(host + name, "agent_tools", "runtime"))
            self.assertTrue(bundle.loop_path(host + name, "agent_tools", "entry"))
        for kind in ("entry", "runtime"):
            self.assertTrue(bundle.loop_path(host + "_shared.py", "agent_tools", kind))
            for name in ("other.py", "other/loop.py", "../loop.py"):
                self.assertFalse(bundle.loop_path(host + name, "agent_tools", kind))

    def test_profile_is_confined_to_the_requested_check(self):
        key = "MYINFRA_AGENT_TOOLS_PROFILE"
        with patch.dict(os.environ, {key: "untrusted"}):
            for name in bundle.VARIANTS:
                env = bundle.check_environment(self.repo, name)
                enabled = name in ("grant-count", "grant-select", "profile-search", "edit-rollback",
                                   "edit-rollback-confirmed", "time-inspector", "optimization-tree",
                                   "continuous-loop", "continuous-pause", "continuous-diagnostic",
                                   "continuous-20261214")
                self.assertEqual(env.get(key), name if enabled else None)
                self.assertEqual(os.environ[key], "untrusted")
                self.assertNotIn(key, bundle.OFFLINE)

    def test_profile_search_checks_pin_and_file_status_independently(self):
        self.versions["variant"] = "profile-search"
        pins = {**self.commits, "base": self.base}
        report = {"profile": "profile-search", "ok": False, "error": {"code": "unavailable"},
                  "modules": {k: {"pin": pins[name], "files": "match"}
                              for k, name in bundle.SEARCH_SOURCES.items()}}
        self.assertEqual(len(report["modules"]), 12)
        bundle.check_search_sources(report, self.versions)
        rollback = {**self.versions, "variant": "edit-rollback"}
        with self.assertRaisesRegex(bundle.BundleError, "blocked edit-rollback"):
            bundle.check_search_sources(report, rollback)
        bundle.check_search_sources({**report, "profile": "edit-rollback"}, rollback)
        for field, value in (("profile", "grant-count"), ("ok", True), ("error", None)):
            with self.assertRaisesRegex(bundle.BundleError, "blocked profile-search"):
                bundle.check_search_sources({**report, field: value}, self.versions)
        for field, value in (("pin", self.base), ("files", "mismatch")):
            bad = deepcopy(report)
            bad["modules"]["mcp_service"][field] = value
            with self.assertRaisesRegex(bundle.BundleError, "mcp_service"):
                bundle.check_search_sources(bad, self.versions)
        del report["modules"]["kernel"]
        with self.assertRaisesRegex(bundle.BundleError, "unexpected profile-search sources"):
            bundle.check_search_sources(report, self.versions)

    def test_missing_dependencies_and_out_of_scope_changes(self):
        for name, changes, error in (
            ("api_agent", {"agents/api-optimizer/package-lock.json": None}, "missing required"),
            ("api_agent", {"agents/api-optimizer/src/node_modules/x": b""}, "forbidden"),
            ("api_agent", {"agents/another/cli.js": b""}, "outside approved scope"),
            ("source_runtime", {"tests/test_source_runtime_adapters.py": None}, "missing required"),
            ("source_runtime", {"tests/test_source_runtime_git.py": None}, "missing required"),
            ("source_runtime", {"tests/test_source_runtime_submodules.py": None}, "missing required"),
            ("source_runtime", {"agent_framework/source_runtime/snapshot.py": None},
             "missing module file"),
            ("optimizer_tools", {"agent_framework/optimizer_tools/requirements.txt": None},
             "missing module file"),
            ("optimizer_tools", {"tests/test_optimizer_tools_retest.py": None}, "missing required"),
            ("agent_tools", {"tests/test_integration_agent_tools_mcp.py": None}, "missing required"),
            ("agent_tools", {"tests/test_integration_agent_tools_knowledge.py": None},
             "missing required"),
            ("agent_tools", {"agent_framework/integration/__init__.py": b""}, "outside approved"),
            ("numerics", {"tests/numerics_examples.py": None}, "missing required"),
            ("numerics", {"registry": b"other"}, "conflict at registry"),
            ("numerics", {"original": b"rewrite"}, "rewrite of base path"),
            ("task_isolation", {"scripts/publish-l40": b"other"}, "outside approved"),
            ("profile", {"skills/index.json": None}, "missing required"),
            ("profile", {"skills/extra/SKILL.md": b""}, "outside approved"),
            ("experience", {"tests/test_experience_replay.py": None}, "missing required"),
            ("external", {"tests/external_case.py": None}, "missing required"),
            ("external", {"agent_framework/harness/integrity.py": b"rewrite"}, "outside approved"),
        ):
            with self.subTest(changes=changes):
                versions = deepcopy(self.versions)
                versions["modules"][name] = self.commit(self.commits[name], changes)
                with self.assertRaisesRegex(bundle.BundleError, error):
                    bundle.plan(self.repo, versions)

    def test_numeric_fork_does_not_replace_registry_or_relax_other_pins(self):
        _, owners = bundle.plan(self.repo, self.versions)
        self.assertEqual(owners["registry"], "base")
        self.assertEqual(owners["agent_framework/numerics/adapter.py"], "numerics")
        for module, sha, message in (("numerics", self.base, "unique common ancestor"),
                                     ("source_runtime", self.commits["numerics"], "ancestry")):
            with self.subTest(module=module):
                versions = deepcopy(self.versions)
                versions["modules"][module] = sha
                with self.assertRaisesRegex(bundle.BundleError, message):
                    bundle.plan(self.repo, versions)

    def test_reject_missing_symbolic_short_wrong_type_and_unrelated_versions(self):
        tree = self.fixture_git("rev-parse", self.base + "^{tree}")
        unrelated = self.commit(None, {"unrelated": b"x"})
        for sha, error in ((None, "full"), ("HEAD", "full"), (self.base[:12], "full"),
                           ("f" * 40, "missing"), (tree, "not a commit"), (unrelated, "ancestor")):
            with self.subTest(sha=sha), self.assertRaisesRegex(bundle.BundleError, error):
                bundle.require_commit(self.repo, "module", sha, self.base)
        with self.assertRaisesRegex(bundle.BundleError, "differs"):
            altered = self.commit(self.entry, {"integration/local_bundle/bundle.py": b"altered"})
            bundle.read_versions(self.repo, altered, {})

    def test_no_rewrite_delete_escape_links_or_conflict(self):
        for changes, message in (
            ({"original": None}, "deletion or rewrite.*original"),
            ({"original": b"base\x00"}, "deletion or rewrite.*original"),  # mode only
            ({"original": b"changed"}, "deletion or rewrite.*original"),
            ({"agent_framework/integration/__init__.py": b""}, "outside approved scope"),
            ({"tests/test_bench_timing.py.extra": b""}, "outside approved scope"),
            ({"tests/test_bench_timing.py": ("120000", b"../original")}, "120000"),
            ({self.early: b"conflicting"}, "conflict.*early.*vllm.*bench"),
            ({"tests/test_bench_timing.py": None}, "missing required paths"),
        ):
            with self.subTest(changes=changes):
                versions = deepcopy(self.versions)
                versions["modules"]["bench"] = self.commit(self.commits["bench"], changes)
                with self.assertRaisesRegex(bundle.BundleError, message):
                    bundle.export(self.repo, versions)

    def test_unsafe_and_alias_paths(self):
        for path in ("../x", "x/./b", "a//b", "/tmp/x", "a\\b", "x/.Git/config", "x\ny"):
            with self.subTest(path=path), self.assertRaises(bundle.BundleError):
                bundle.safe_path(path)
        for left, right in (("x", "x/a"), ("A/b", "a/b"), ("É/a", "E\u0301/b")):
            with self.subTest(left=left), self.assertRaisesRegex(bundle.BundleError, "conflict"):
                bundle.check_collisions({left: "first", right: "second"})

    def test_no_output_below_source(self):
        with patch.object(tempfile, "tempdir", str(self.repo)):
            with self.assertRaisesRegex(bundle.BundleError, "outside the source"):
                bundle.export(self.repo, self.versions)

    def test_source_protection_restores_permissions_even_on_failure(self):
        root = self.tmp / "protection"
        (root / "agent_framework").mkdir(parents=True)
        (root / "skills").mkdir()
        (root / "tests").mkdir()
        (root / ".git").mkdir()
        before = {p: p.stat().st_mode for p in (root, *root.iterdir())}
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with bundle.protected_source(root):
                for path in (root, root / "agent_framework", root / "tests"):
                    self.assertEqual(path.stat().st_mode & 0o222, 0)
                for path in (root / ".git", root / "skills"):
                    self.assertEqual(path.stat().st_mode, before[path])
                raise RuntimeError("interrupted")
        self.assertEqual(before, {p: p.stat().st_mode for p in before})
