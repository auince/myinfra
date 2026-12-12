"""Offline gitlink fixtures. The optional integration loads only the pinned first-party resolver."""

from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.source_runtime import Project, create_backend
from agent_framework.source_runtime.snapshot import snapshot
from test_source_runtime import PEP517, build_verify, context, fixture, git, process


SOURCE_REVISION = "b929be3cf92f56c7c7ace7e2276291f68ad7e37f"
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
    import sys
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
        _save(leaf)
        _add(parent, leaf)
        _save(parent)
        fixture(self.repo)
        _add(self.repo, parent)
        git(self.repo, "-c", "protocol.allow=never", "-c", "protocol.file.allow=always",
            "submodule", "update", "--init", "--recursive", "--no-fetch")
        # Require both locked inputs in the actual wheel build. The names deliberately repeat.
        (self.repo / "vendor/calc.txt").write_text("ordinary sibling")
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

    def test_pinned_resolver_build_edit_rollback(self):
        import sys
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
