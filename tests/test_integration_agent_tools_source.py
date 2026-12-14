"""Real, fixed-version Git → wheel → live process exercise. No external inputs."""

from dataclasses import replace
from hashlib import sha1, sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from agent_framework.integration.agent_tools import preflight
from agent_framework.integration.agent_tools.local import bind_runtime, check_cold_start
from agent_framework.integration.agent_tools.observations import unavailable
from agent_framework.schemas import canonical_digest


# This package and its three complete source trees are the only approved inputs.
_PYPROJECT = """[build-system]
requires = []
build-backend = "builder"
backend-path = ["."]
"""
_BUILDER = r'''import base64
import hashlib
from pathlib import Path
import subprocess
import sys
import sysconfig
from zipfile import ZipFile


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    native = Path("_value" + sysconfig.get_config_var("EXT_SUFFIX"))
    flags = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else []
    subprocess.run(["cc", "-shared", "-fPIC", *flags, "-I" + sysconfig.get_path("include"),
                    "micro/value.c", "-o", str(native)], check=True)
    platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    tag = "cp311-cp311-" + platform
    wheel = "micro-1.0-" + tag + ".whl"
    info = "micro-1.0.dist-info/"
    files = {
        "micro/__init__.py": Path("micro/__init__.py").read_bytes(),
        "micro/" + native.name: native.read_bytes(),
        info + "METADATA": b"Metadata-Version: 2.1\nName: micro\nVersion: 1.0\n",
        info + "WHEEL": f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n".encode(),
    }
    rows = []
    with ZipFile(Path(wheel_directory, wheel), "w") as out:
        for name, data in files.items():
            out.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            rows.append(f"{name},sha256={digest},{len(data)}\n")
        out.writestr(info + "RECORD", "".join(rows) + info + "RECORD,,\n")
    return wheel
'''
_PYTHON = """import os
from . import _value

def exercise():
    return {"pid": os.getpid(), "output": [FIRST, _value.value()]}
"""
_NATIVE = """#include <Python.h>
static PyObject *value(PyObject *self, PyObject *args) { return PyLong_FromLong(SECOND); }
static PyMethodDef methods[] = {{"value", value, METH_NOARGS, NULL}, {NULL}};
static struct PyModuleDef mod = {PyModuleDef_HEAD_INIT, "_value", NULL, -1, methods};
PyMODINIT_FUNC PyInit__value(void) { return PyModule_Create(&mod); }
"""
_OUTPUTS = ([2, 3], [5, 3], [5, 7], [5, 3], [2, 3])


def files(step):
    first, second = _OUTPUTS[step]
    return {"pyproject.toml": _PYPROJECT, "builder.py": _BUILDER,
            "micro/__init__.py": _PYTHON.replace("FIRST", str(first)),
            "micro/value.c": _NATIVE.replace("SECOND", str(second))}


def git(repo, *args):
    env = {"PATH": os.defpath, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1", "GIT_NO_REPLACE_OBJECTS": "1",
           "GIT_AUTHOR_DATE": "1700000000 +0000", "GIT_COMMITTER_DATE": "1700000000 +0000"}
    return subprocess.check_output(
        ["git", "-c", "user.name=Exercise", "-c", "user.email=exercise@localhost",
         "-c", "core.hooksPath=/dev/null", *args], cwd=repo, env=env, stderr=subprocess.DEVNULL,
        timeout=15,
    )


def seed(repo, depth=0):
    """Compute reviewed trees with Git *before* invoking either backend. Leave V0 clean."""
    repo.mkdir()
    git(repo, "init", "--template=", ".")
    (repo / "micro").mkdir()

    def dependency(parent, remaining):
        child = parent / "lib"
        child.mkdir()
        git(child, "init", "--template=", ".")
        if remaining > 1:
            dependency(child, remaining - 1)
        (child / "value.py").write_text(f"VALUE = {remaining + 2}\n")
        git(child, "add", "value.py")
        git(child, "commit", "-m", "Local dependency")
        commit = git(child, "rev-parse", "HEAD").decode().strip()
        git(parent, "update-index", "--add", "--cacheinfo", f"160000,{commit},lib")

    if depth:
        dependency(repo, depth)
    trees = {}
    for step in (2, 1, 0):
        for name, text in files(step).items():
            (repo / name).write_text(text, encoding="utf-8")
        git(repo, "add", ".")
        trees[step] = git(repo, "write-tree").decode().strip()
    git(repo, "commit", "-m", "Reviewed package")
    return git(repo, "rev-parse", "HEAD").decode().strip(), [trees[i] for i in (0, 1, 2, 1, 0)]


def patch(step):
    from difflib import unified_diff
    name = "micro/__init__.py" if step == 1 else "micro/value.c"
    return "".join(unified_diff(files(step - 1)[name].splitlines(True),
                                files(step)[name].splitlines(True), "a/" + name, "b/" + name))


def pins_ready():
    modules = preflight()["modules"]
    return all(modules[name]["files"] == "match" for name in ("source_revisions", "source_runtime"))


def check_public(value):
    """Public responses can contain repo-relative paths but never host paths or file URIs."""
    if isinstance(value, (list, tuple)):
        for item in value:
            check_public(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            check_public(key)
            check_public(item)
    elif isinstance(value, str) and (value.startswith("/") or "file://" in value):
        raise ValueError("Private path appeared in public evidence")


@unittest.skipUnless(pins_ready(), "Requires pinned source_revisions and source_runtime exports")
class SourceRuntimeTests(unittest.TestCase):
    def call(self, backend, tool, *, error=None, **arguments):
        result = backend.call(tool, arguments)
        check_public(result)
        self.assertNotIn('"submodules"', json.dumps(result))
        self.assertNotIn('"submodule_trees"', json.dumps(result))
        self.assertNotIn(str(self.root), json.dumps(result))
        if error:
            self.assertFalse(result["ok"])
            self.assertEqual(result["error"]["code"], error)
            return result["error"]["code"]
        self.assertTrue(result["ok"], tool)
        return result["data"]

    def approve(self, status, step, parent):
        # Read the retained raw object independently of resolve_revision. No timestamp,
        # commit or tree from the resolver is used as the source of approval.
        info, = status["repos"]
        self.assertEqual(info["repo_id"], "micro")
        self.assertRegex(info["commit"], r"^[0-9a-f]{40}$")
        raw = git(self.state / "revisions/store/git/micro",
                  "cat-file", "commit", "refs/myinfra/" + info["commit"])
        commit = sha1(f"commit {len(raw)}\0".encode() + raw).hexdigest()
        self.assertEqual(commit, info["commit"])
        headers = raw.split(b"\n\n", 1)[0].decode().splitlines()
        self.assertEqual(headers[0], "tree " + self.trees[step])
        self.assertEqual([h for h in headers if h.startswith("parent ")],
                         ["parent " + parent] if parent else [])
        self.assertEqual(info["tree"], self.trees[step])
        if not step:
            self.assertEqual(commit, self.initial)
        resolved = self.source.resolve_revision(status["revision_id"])
        self.assertEqual(resolved["repos"][0]["submodules"], self.modules)
        checkout = Path(resolved["repos"][0]["path"])
        self.assertTrue(checkout.is_absolute() and checkout.is_relative_to(self.state / "revisions"))
        self.assertFalse((checkout / ".git").exists())
        self.assertEqual({p.relative_to(checkout).as_posix(): p.read_text()
                          for p in checkout.rglob("*") if p.is_file()}, {**files(step), **self.extra})
        return commit, checkout

    def check_wrong_owner(self, backend, trusted, status, job, observed):
        # Same policy and attempt, different channel owner. This is the same
        # live-handle lookup used by the pinned runtime's grpo_projection.
        reopened = bind_runtime(trusted, status)
        with self.assertRaisesRegex(ValueError, "no live execution"):
            reopened._evidence(job)
        changed = job.evidence()
        changed["pid"] = os.getpid()
        self.assertNotEqual(changed["pid"], observed["pid"])
        self.assertEqual(job.evidence(), observed)
        for pid in (changed["pid"], observed["pid"]):
            with self.assertRaisesRegex(ValueError, "no live execution"):
                backend._evidence(pid)

    def check_old_extension(self, backend, revision, binding, old):
        # A sixth, disposable build keeps the five history entries intact.
        built = self.call(backend, "env_build", request_id="negative-build", revision_id=revision)
        proof = self.call(backend, "env_verify", request_id="negative-proof", **built)
        args = (revision, built["build_id"], proof["proof_id"], "trainer:0", binding)
        with backend.process(*args) as job:
            job.run()
            native = job.evidence()["packages"]["micro"]["modules"]["micro._value"]
            dest = Path(native["path"])
            self.assertTrue(dest.is_relative_to(self.state / "runtime"))
            self.assertNotEqual(sha256(old).hexdigest(), native["sha256"])
            replacement = self.root / "earlier-extension"
            replacement.write_bytes(old)
            replacement.chmod(dest.stat().st_mode & 0o777)
            os.replace(replacement, dest)
            with self.assertRaisesRegex(ValueError, "build changed"):
                job.evidence()
        with self.assertRaisesRegex(ValueError, "build changed"), backend.process(*args):
            self.fail("A stale extension reached the child")
        return self.call(backend, "env_verify", request_id="stale", **built, error="unavailable")

    def test_gitlink_faults(self):
        from agent_framework import source_revisions, source_runtime
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        repo, state = self.root / "repo", self.root / "state"
        commit, trees = seed(repo, 2)
        policy = source_runtime.TrustedLocal(
            projects={"micro": source_runtime.Project("micro", "1.0", native=("micro._value",))},
            reviewed=({"micro": commit},), exported_trees={commit: trees[0]},
        )
        context = dict(task_id="gitlink", run_id="local", attempt_id="isolated", state_dir=str(state),
                       repos={"micro": {"path": str(repo), "commit": commit}}, runtime={"policy": policy})
        source = source_revisions.create_backend(context)
        status = self.call(source, "source_status")
        revision = status["revision_id"]
        with self.assertRaisesRegex(ValueError, "gitlink"):
            bind_runtime(context, status)
        # Only negative cases perturb real resolver output. None is approved for execution.
        for fault in ("missing", "nested", "commit", "tree", "outer_tree", "bytes"):
            def broken(rev):
                doc = source.resolve_revision(rev)
                item, = doc["repos"]
                modules = item["submodules"]
                if fault == "missing":
                    del item["submodules"]
                elif fault == "nested":
                    modules.pop()
                elif fault == "outer_tree":
                    item["tree"] = "a" * 40
                elif fault == "bytes":
                    file = Path(item["path"]) / "lib/lib/value.py"
                    file.chmod(0o600)
                    file.write_text("VALUE = 4\n")
                    file.chmod(0o400)
                else:
                    modules[0][fault] = "a" * 40
                return doc
            with self.subTest(fault=fault):
                backend = source_runtime.create_backend({**context, "resolve_revision": broken})
                self.call(backend, "env_build", request_id=fault, revision_id=revision, error="unavailable")

    def test_writable_or_modified_export_is_rejected_by_the_real_resolver(self):
        from agent_framework import source_revisions

        with tempfile.TemporaryDirectory() as tmp:
            self.root = Path(tmp).resolve()
            repo = self.root / "repo"
            initial, _ = seed(repo)
            source = source_revisions.create_backend(dict(
                task_id="tamper", run_id="local", attempt_id="isolated",
                state_dir=str(self.root / "state"), repos={"micro": dict(path=str(repo), commit=initial)},
            ))
            revision = self.call(source, "source_status")["revision_id"]
            checkout = Path(source.resolve_revision(revision)["repos"][0]["path"])
            target = checkout / "micro/value.c"
            target.chmod(0o644)
            for changed in (False, True):
                if changed:
                    target.write_text(files(2)["micro/value.c"])
                    target.chmod(0o444)
                with self.assertRaises(source_revisions.SourceError) as caught:
                    source.resolve_revision(revision)
                self.assertEqual(caught.exception.code, "dirty_workspace")
                self.assertNotIn(str(self.root), str(caught.exception))
            self.assertEqual(git(repo, "status", "--porcelain"), b"")

    def test_five_fresh_native_builds(self):
        self.exercise(0)

    def test_single_gitlink(self):
        self.exercise(1)

    def test_nested_gitlinks(self):
        self.exercise(2)

    def exercise(self, depth):
        from agent_framework import source_revisions, source_runtime
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.state = self.root / "attempt"
        self.state.mkdir(mode=0o700)
        seed_dir = self.root / "seed"
        self.initial, self.trees = seed(seed_dir, depth)
        self.modules, self.extra = [], {}
        for level in range(1, depth + 1):
            name = "/".join(["lib"] * level)
            folder = seed_dir / name
            commit, tree = git(folder, "rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines()
            self.modules.append(dict(path=name, commit=commit, tree=tree))
            self.extra[name + "/value.py"] = f"VALUE = {depth - level + 3}\n"
        approved = {entry["commit"]: entry["tree"] for entry in self.modules}
        identity = dict(task_id=f"micro-{depth}", run_id="local", attempt_id="isolated")
        context = dict(**identity, state_dir=str(self.state),
                       repos={"micro": dict(path=str(seed_dir), commit=self.initial,
                                            source_roots=["micro"])})
        check_cold_start(context)
        self.source = source_revisions.create_backend(context)
        status = self.call(self.source, "source_status")
        steps, pids, rejected = [], set(), {}
        binding = canonical_digest({"exercise": "micro", **identity})
        for step, expected in enumerate(_OUTPUTS):
            if step:
                request = dict(request_id=f"change-{step}", expected_revision_id=status["revision_id"])
                if step <= 2:
                    tool = "source_apply"
                    request.update(repo_id="micro", patch=patch(step))
                else:
                    tool = "source_rollback"
                    request.update(target_revision_id=steps[4 - step]["revision_id"])
                status = self.call(self.source, tool, **request)
                self.source = source_revisions.create_backend(context)
                self.assertEqual(self.call(self.source, tool, **request), status)
                if step == 1:
                    rejected["same_id_new_patch"] = self.call(
                        self.source, tool, **{**request, "patch": patch(2)}, error="request_conflict")
                    rejected["stale_parent"] = self.call(
                        self.source, tool, **{**request, "request_id": "stale-source"},
                        error="revision_conflict")
                self.assertEqual(status["parent_revision_id"], steps[-1]["revision_id"])
                self.assertEqual(status["target_revision_id"], request.get("target_revision_id"))
                self.assertEqual(self.call(self.source, "source_status"), status)

            revision = status["revision_id"]
            commit, checkout = self.approve(status, step, steps[-1]["commit"] if step else None)
            read = dict(repo_id="micro", revision_id=revision)
            entries = self.call(self.source, "source_list", **read, path="micro")["entries"]
            self.assertEqual({e["name"] for e in entries}, {"__init__.py", "value.c"})
            for entry in entries:
                text = self.call(self.source, "source_read", **read, path=entry["path"])["content"]
                self.assertEqual(text, files(step)[entry["path"]])
            self.call(self.source, "source_read", **read, path=".git/config", error="path_denied")
            policy = source_runtime.TrustedLocal(
                projects={"micro": source_runtime.Project("micro", "1.0", native=("micro._value",))},
                reviewed=({"micro": commit},), exported_trees={commit: self.trees[step], **approved},
                entrypoints={"trainer": "micro:exercise"},
            )
            trusted = {**context, "runtime": {"policy": policy}}
            if not step:
                missing = {**context, "runtime": {"policy": replace(policy, exported_trees=approved)}}
                with self.assertRaisesRegex(ValueError, "independent"):
                    bind_runtime(missing, status)
                unapproved = source_runtime.create_backend(
                    {**missing, "resolve_revision": self.source.resolve_revision})
                rejected["no_export_approval"] = self.call(
                    unapproved, "env_build", request_id="no-pin", revision_id=revision,
                    error="unavailable")
            backend = bind_runtime(trusted, status)
            build = dict(request_id=f"build-{step}", revision_id=revision)
            built = self.call(backend, "env_build", **build)
            self.assertEqual(built["revision_id"], revision)
            checked = self.call(backend, "env_verify", request_id=f"verify-{step}", **built)
            self.assertIs(checked["verified"], True)
            build_id, proof = built["build_id"], checked["proof_id"]
            self.assertEqual((checked["revision_id"], checked["build_id"]), (revision, build_id))
            if not step:
                self.assertEqual(self.call(bind_runtime(trusted, status), "env_build", **build), built)
                rejected["runtime_id_reuse"] = self.call(
                    backend, "env_verify", request_id=build["request_id"], **built, error="conflict")
                other = {**trusted, "task_id": "different"}
                rejected["wrong_source_task"] = self.call(
                    source_revisions.create_backend(other), "source_status", error="unavailable")
                rejected["wrong_runtime_task"] = self.call(
                    source_runtime.create_backend({**other, "resolve_revision": self.source.resolve_revision}),
                    "env_verify", request_id="other-task", **built, error="unavailable")
            elif step == 1:
                rejected["wrong_revision"] = self.call(
                    backend, "env_verify", request_id="other-revision", build_id=build_id,
                    revision_id=steps[0]["revision_id"], error="unavailable")
                with self.assertRaisesRegex(ValueError, "unverified build"), backend.process(
                        revision, build_id, steps[0]["proof_id"], "trainer:0", binding):
                    self.fail("A different build's proof reached the child")
            manifest = backend.inspect(revision, build_id)
            package = manifest["packages"]["micro"]
            self.assertEqual((package["commit"], package["tree"]), (commit, self.trees[step]))
            copy = Path(package["source_root"])
            self.assertTrue(copy.is_relative_to(self.state / "runtime"))
            for name, text in {**files(step), **self.extra}.items():
                self.assertFalse((copy / name).samefile(checkout / name))
                self.assertEqual((copy / name).read_text(), text)
            args = (revision, build_id, proof, "trainer:0", binding)
            with backend.process(*args) as job:
                with self.assertRaises(ValueError):
                    job.evidence()
                result = job.run()
                observed = job.evidence()
                self.assertEqual(result["output"], expected)
                self.assertEqual(result["pid"], observed["pid"])
                if not step:
                    self.check_wrong_owner(backend, trusted, status, job, observed)
                self.assertNotIn(observed["pid"], pids)
                pids.add(observed["pid"])
                self.assertTrue({**identity, "revision_id": revision, "build_id": build_id,
                                 "proof_id": proof, "slot": "trainer:0",
                                 "binding_sha256": binding}.items() <= observed.items())
                modules = observed["packages"]["micro"]["modules"]
                native = modules["micro._value"]
                self.assertTrue(native["native"])
                self.assertEqual(observed["images"][native["path"]], native["sha256"])
                if step == 2:
                    previous_extension = Path(native["path"]).read_bytes()
                self.assertEqual(modules["micro"]["sha256"],
                                 sha256(files(step)["micro/__init__.py"].encode()).hexdigest())
                steps.append(dict(step=step, revision_id=revision, commit=commit, tree=self.trees[step],
                                  parent_revision_id=status["parent_revision_id"],
                                  target_revision_id=status["target_revision_id"],
                                  build_id=build_id, proof_id=proof, output=result["output"],
                                  process_sha256=canonical_digest(observed),
                                  before_sha256=observed["before_sha256"],
                                  after_sha256=observed["after_sha256"],
                                  native_sha256=native["sha256"], wheel_sha256=package["wheel_sha256"]))
            with self.assertRaises(ValueError):
                job.evidence()
            self.assertEqual(self.approve(status, step, steps[-2]["commit"] if step else None),
                             (commit, checkout))
        for key in ("revision_id", "commit", "build_id", "proof_id", "process_sha256"):
            self.assertEqual(len({step[key] for step in steps}), 5)
        rejected["old_extension"] = self.check_old_extension(
            backend, revision, binding, previous_extension)
        for item in steps:
            historical = self.source.resolve_revision(item["revision_id"])
            self.assertEqual(historical["repos"][0]["commit"], item["commit"])
        self.assertEqual(self.call(self.source, "source_status"), status)
        for folder in (seed_dir, *(seed_dir / mod["path"] for mod in self.modules)):
            self.assertEqual(git(folder, "status", "--porcelain"), b"")
        self.report = {"kind": "local_exercise", "steps": steps, "formal_measurement": False,
                       "scope": identity, "binding_sha256": binding, "slot": "trainer:0",
                       "distinct_processes": len(pids), "depth": depth,
                       "rejected": rejected, "mcp_tested": False, "agent_tested": False}
        check_public(self.report)
        self.assertNotIn(str(self.root), json.dumps(self.report))


if __name__ == "__main__":
    reports = []
    for name in ("test_five_fresh_native_builds", "test_single_gitlink", "test_nested_gitlinks"):
        test = SourceRuntimeTests(name)
        result = test.run()
        if not result.wasSuccessful() or result.skipped:
            print(json.dumps(unavailable("Pinned local exercise unavailable or verification failed")))
            raise SystemExit(2)
        reports.append(test.report)
    print(json.dumps({**reports[0], "gitlink_exercises": reports[1:]}, sort_keys=True))
