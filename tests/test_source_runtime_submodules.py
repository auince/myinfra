"""Offline gitlink fixtures. The optional integration loads only the pinned first-party resolver."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.source_runtime import Project, create_backend
from agent_framework.source_runtime.build import _install
from agent_framework.source_runtime.snapshot import snapshot
from test_source_runtime import PEP517, build_verify, context, fixture, git, process


SOURCE_REVISION = "039258517832fce8ff1ad61fc93a5d20c9cdae7b"
OUTER = "vendor/calc"
INNER = OUTER + "/vendor/calc"


def _source_backend(tmp):
    """Export the exact audited revision to the fixture, never enter another checkout."""
    package = tmp / "pinned_revisions"
    package.mkdir()
    repo = Path(__file__).resolve().parents[1]
    env = {"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"}
    command = ["git", "--no-replace-objects", "-C", str(repo)]
    if subprocess.run([*command, "cat-file", "-e", SOURCE_REVISION], env=env,
                      stderr=subprocess.DEVNULL).returncode:
        raise unittest.SkipTest("pinned source_revisions commit absent in this checkout")
    for name in ("__init__", "git", "checkout", "store", "policy"):
        source = SOURCE_REVISION + ":agent_framework/source_revisions/" + name + ".py"
        (package / (name + ".py")).write_bytes(subprocess.check_output(
            [*command, "show", source], env=env))
    spec = importlib.util.spec_from_file_location("_pinned_revisions", package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.create_backend


def _save(repo):
    git(repo, "add", ".")
    git(repo, "commit", "-m", "local fixture")


def _add(parent, child):
    git(parent, "-c", "protocol.allow=never", "-c", "protocol.file.allow=always",
        "submodule", "add", "-q", str(child), OUTER)


def _binding(repo, path):
    return {"path": path, "commit": git(repo, "rev-parse", "HEAD"),
            "tree": git(repo, "rev-parse", "HEAD^{tree}")}


class SubmoduleTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name).resolve()
        leaf, parent, self.repo = (self.tmp / name for name in ("leaf", "parent", "package"))
        for repo, value in ((leaf, "13"), (parent, "7")):
            repo.mkdir()
            git(repo, "init")
            (repo / "number").write_text(value)
        (parent / "fixed.py").write_text("LOCKED = 1\n")
        _save(leaf)
        _add(parent, leaf)
        _save(parent)
        fixture(self.repo)
        _add(self.repo, parent)
        git(self.repo, "-c", "protocol.allow=never", "-c", "protocol.file.allow=always",
            "submodule", "update", "--init", "--recursive", "--no-fetch")
        # Require both locked inputs in the actual wheel build. The names deliberately repeat.
        (self.repo / "vendor/calc.txt").write_text("ordinary sibling")
        (self.repo / "ordinary").mkdir()
        (self.repo / "ordinary/number").write_text("13")  # Same tree as the leaf, but 040000.
        (self.repo / "init.py").write_text("def exercise(): return [1, OUTER, INNER]\n")
        (self.repo / "backend.py").write_text(PEP517.replace(
            'Path("init.py").read_bytes()',
            f'Path("init.py").read_text().replace("OUTER", Path("{OUTER}/number").read_text())'
            f'.replace("INNER", Path("{INNER}/number").read_text()).encode()'))
        _save(self.repo)
        self.links = [_binding(self.repo / name, name) for name in (OUTER, INNER)]
        self.export = self.tmp / "export"
        shutil.copytree(self.repo, self.export, ignore=shutil.ignore_patterns(".git"), symlinks=True)
        self.info = {**_binding(self.repo, str(self.export)), "repo_id": "tiny", "submodules": self.links}
        self.ctx = context(self.tmp, {"test": [self.info]}, {"tiny": Project("tiny", "1.0")})
        self.policy = replace(self.ctx["runtime"]["policy"],
                              exported_trees={self.info["commit"]: self.info["tree"]})
        self.ctx["runtime"]["policy"] = self.policy

    def _snapshot(self):
        return snapshot(self.ctx["resolve_revision"], "test", self.policy, self.tmp / "runtime")

    def test_expanded_tree_matches_gitlinks(self):
        self.assertEqual(self._snapshot()["tiny"]["submodules"],
                         {item["path"]: item["commit"] for item in self.links})
        self.info["path"] = str(self.repo)
        self.assertEqual(self._snapshot()["tiny"]["submodule_trees"],
                         {item["path"]: item["tree"] for item in self.links})
        del self.info["submodules"]
        with self.assertRaises(ValueError):
            self._snapshot()  # A nested .git file alone is not authority.

    def test_no_missing_extra_or_forged_binding(self):
        outer, inner = self.links
        invalid = [
            [], [outer], [inner], [outer, inner, inner], [outer, inner, dict(inner, path="absent")],
            [outer, dict(inner, commit=outer["commit"])],
            [outer, dict(inner, commit="e" * 40)], [outer, dict(inner, tree=outer["tree"])],
            [outer, dict(inner, commit="abc")], [outer, dict(inner, tree="0" * 40)],
            [outer, inner, dict(inner, path="ordinary")],
        ]
        for name in ("./calc", "foo/../calc", "/absolute", "vendor//calc", "v\\.git", ".git/a"):
            invalid.append([outer, inner, dict(inner, path=name)])
        for index, bindings in enumerate(invalid):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.info["submodules"] = bindings
                self._snapshot()
        del self.info["submodules"]
        with self.assertRaises(ValueError):
            self._snapshot()  # Tracked .gitmodules cannot establish a binding.
        reply = create_backend(self.ctx).call("env_build", {
            "request_id": "client", "revision_id": "test", "submodules": self.links})
        self.assertEqual(reply["error"]["code"], "invalid_arguments")

    def test_expanded_tree_substitution(self):
        leaf = self.export / INNER
        for extra in ("untracked", "stale.so", ".git"):
            path = leaf / extra
            path.write_text("extra")
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self._snapshot()
            path.unlink()
        number = leaf / "number"
        number.unlink()
        with self.assertRaises(ValueError):
            self._snapshot()
        number.write_text("7")  # Copied from same-named parent.
        with self.assertRaises(ValueError):
            self._snapshot()
        number.unlink()
        number.hardlink_to(self.export / "ordinary/number")
        with self.assertRaises(ValueError):
            self._snapshot()
        number.unlink()
        leaf.rmdir()
        leaf.symlink_to(self.export / "ordinary")
        with self.assertRaises(ValueError):
            self._snapshot()

    def test_even_committed_link_must_stay_in_its_own_tree(self):
        leaf = self.repo / INNER
        (leaf / "alias").symlink_to("../../number")
        for repo in (leaf, self.repo / OUTER, self.repo):
            _save(repo)
        self.info.update(_binding(self.repo, str(self.repo)),
                         submodules=[_binding(self.repo / p, p) for p in (OUTER, INNER)])
        self.policy = replace(self.policy, reviewed=({"tiny": self.info["commit"]},))
        with self.assertRaisesRegex(ValueError, "escaping link"):
            self._snapshot()

    def test_recheck_staging_before_build(self):
        original = shutil.copytree
        altered = []

        def corrupt(src, dest, *args, **kwargs):
            result = original(src, dest, *args, **kwargs)
            if Path(dest).name == "tiny":
                (Path(dest) / INNER / "number").write_text("14")
                altered.append(True)
            return result

        backend = create_backend(self.ctx)
        with (patch("shutil.copytree", side_effect=corrupt),
              patch("agent_framework.source_runtime.build.pip_archive") as pip):
            result = backend.call("env_build", {"request_id": "copy", "revision_id": "test"})
            pip.assert_not_called()
        self.assertEqual(altered, [True])
        self.assertEqual(result["error"]["code"], "unavailable")

    def test_reject_wheel_if_build_changed_nested_input(self):
        def change_after_build(operation, *args, **kwargs):
            self.assertEqual(operation, "wheel")
            (Path(args[-1]) / INNER / "number").write_text("14")

        with self.assertRaisesRegex(ValueError, "expanded submodule"):
            _install(self.policy.projects["tiny"], self._snapshot()["tiny"], self.export,
                     self.tmp / "stage", self.tmp / "build", change_after_build, {})

    def test_pinned_resolver_plain_and_single_gitlink(self):
        ordinary, single = self.tmp / "plain", self.tmp / "single"
        fixture(ordinary, "plain")
        fixture(single)
        _add(single, self.tmp / "leaf")
        (single / "init.py").write_text("def exercise(): return NUMBER\n")
        (single / "backend.py").write_text(PEP517.replace(
            'Path("init.py").read_bytes()',
            f'Path("init.py").read_text().replace("NUMBER", Path("{OUTER}/number").read_text()).encode()'))
        repos = {}
        pins = {}
        for key, repo in (("plain", ordinary), ("tiny", single)):
            _save(repo)
            commit = git(repo, "rev-parse", "HEAD")
            repos[key] = {"commit": commit, "path": str(repo)}
            pins[commit] = git(repo, "rev-parse", "HEAD^{tree}")
        with patch.dict(sys.modules):
            source = _source_backend(self.tmp)({**self.ctx, "repos": repos})
            revision = source.call("source_status", {})["data"]["revision_id"]
            resolved = source.resolve_revision(revision)["repos"]
            self.assertEqual([item["submodules"] for item in resolved],
                             [[], [_binding(single / OUTER, OUTER)]])
            policy = replace(self.policy, projects={name: Project(name, "1.0") for name in repos},
                             reviewed=({k: v["commit"] for k, v in repos.items()},), exported_trees=pins)
            backend = create_backend({**self.ctx, "resolve_revision": source.resolve_revision,
                                      "runtime": {"policy": policy}})
            with process(backend, build_verify(backend, revision)) as job:
                self.assertEqual(job.run(), 13)
                self.assertEqual(set(job.evidence()["packages"]), set(repos))

    def test_pinned_resolver_build_edit_rollback(self):
        with patch.dict(sys.modules):
            factory = _source_backend(self.tmp)
            source = factory({**self.ctx, "repos": {
                "tiny": {"path": str(self.repo), "commit": self.info["commit"]}}})
            baseline = source.call("source_status", {})["data"]
            first = baseline["revision_id"]
            resolved = source.resolve_revision(first)["repos"][0]
            self.assertEqual(resolved["submodules"], self.links)
            self.assertFalse(any(Path(resolved["path"]).rglob(".git")))
            self.assertEqual(Path(resolved["path"]).stat().st_mode & 0o777, 0o555)
            blocked = source.call("source_apply", {
                "request_id": "forbidden", "repo_id": "tiny", "expected_revision_id": first,
                "patch": f"--- a/{OUTER}/fixed.py\n+++ b/{OUTER}/fixed.py\n"
                         "@@ -1 +1 @@\n-LOCKED = 1\n+LOCKED = 2\n"})
            self.assertFalse(blocked["ok"])
            self.assertEqual(source.call("source_status", {})["data"]["revision_id"], first)
            change = {"request_id": "edit", "repo_id": "tiny", "expected_revision_id": first,
                      "patch": "--- a/init.py\n+++ b/init.py\n@@ -1 +1 @@\n"
                               "-def exercise(): return [1, OUTER, INNER]\n"
                               "+def exercise(): return [5, OUTER, INNER]\n"}
            changed = source.call("source_apply", change)["data"]
            restored = source.call("source_rollback", {
                "request_id": "undo", "expected_revision_id": changed["revision_id"],
                "target_revision_id": first})["data"]
            # Review only this fixture's known top-level commits and corresponding Git trees.
            records = (baseline, changed, restored)
            infos = [record["repos"][0] for record in records]
            for item in infos:
                self.assertEqual(set(item), {"repo_id", "commit", "tree"})
            self.assertEqual(infos[0]["tree"], infos[2]["tree"])
            self.assertEqual(len({item["commit"] for item in infos}), 3)
            policy = replace(self.policy, reviewed=tuple({"tiny": item["commit"]} for item in infos),
                             exported_trees={item["commit"]: item["tree"] for item in infos})
            backend = create_backend({**self.ctx, "resolve_revision": source.resolve_revision,
                                      "runtime": {"policy": policy}})
            seen, results, builds = set(), [], set()
            for record in records:
                data = build_verify(backend, record["revision_id"])
                builds.add(data["build_id"])
                self.assertEqual(set(data), {"revision_id", "build_id", "verified", "proof_id"})
                with process(backend, data) as job:
                    results.append(job.run())
                    seen.add(job.evidence()["pid"])
            self.assertEqual(results, [[1, 7, 13], [5, 7, 13], [1, 7, 13]])
            self.assertEqual((len(seen), len(builds)), (3, 3))

            def wrong_commit(revision):
                doc = source.resolve_revision(revision)
                doc["repos"][0]["submodules"][1]["commit"] = "e" * 40
                return doc

            # Even intact bytes must not validate against a different parent gitlink.
            malformed = create_backend({**self.ctx, "resolve_revision": wrong_commit,
                                        "runtime": {"policy": policy}})
            result = malformed.call("env_build", {"request_id": "wrong-link", "revision_id": first})
            self.assertEqual(result["error"]["code"], "unavailable")
            self.assertNotIn("vendor", json.dumps(result))

            def missing_binding(revision):
                doc = source.resolve_revision(revision)
                doc["repos"][0]["submodules"].pop()
                return doc

            missing = create_backend({**self.ctx, "resolve_revision": missing_binding,
                                      "runtime": {"policy": policy}})
            result = missing.call("env_build", {"request_id": "missing-link", "revision_id": first})
            self.assertEqual(result["error"]["code"], "unavailable")

            # Mutate only the disposable resolver's private fixture, then restore it.
            number = Path(resolved["path"]) / INNER / "number"
            number.chmod(0o644)
            number.write_text("14")
            number.chmod(0o444)
            result = backend.call("env_build", {"request_id": "dirty", "revision_id": first})
            self.assertEqual(result["error"]["code"], "unavailable")
            number.chmod(0o644)
            number.write_text("13")
            number.chmod(0o444)
            # A pristine export alone must not validate a fresh or previously published build.
            private = source.store.repo("tiny")
            self.assertTrue(private.resolve().is_relative_to(self.tmp))
            leaf = self.links[-1]["commit"]
            index = next(path for path in (private / "objects/pack").glob("*.idx")
                         if leaf in git(private, "verify-pack", "-v", str(path)))
            pack = index.with_suffix(".pack")
            index.rename(self.tmp / index.name)
            pack.rename(self.tmp / pack.name)
            self.assertEqual(number.read_text(), "13")
            for request in ("missing-object", "b" + first):
                result = backend.call("env_build", {"request_id": request, "revision_id": first})
                self.assertEqual(result["error"]["code"], "unavailable")
            (self.tmp / pack.name).rename(pack)
            (self.tmp / index.name).rename(index)
            self.assertIn(build_verify(backend, first)["build_id"], builds)
