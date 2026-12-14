"""Real offline installs of tiny, reviewed PEP 517 fixtures. No external project is executed."""

from dataclasses import replace
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sysconfig
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.source_runtime import PILOT, Project, TrustedLocal, Wheel, create_backend
from agent_framework.source_runtime.policy import digest
from agent_framework.source_runtime.backend import Job


# Self-contained backend so the tests work with an empty wheelhouse and no network.
PEP517 = r'''
import base64, hashlib, os, subprocess, sys, sysconfig, zipfile
from pathlib import Path

def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    name = Path("name").read_text()
    files = {f"{name}/__init__.py": Path("init.py").read_bytes()}
    tag = "py3-none-any"
    if Path("native.c").exists():
        ext = ("_C_stable_libtorch" if name == "vllm" else "_C") + sysconfig.get_config_var("EXT_SUFFIX")
        flags = ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
        subprocess.run([os.environ["CC"], "-fPIC", *flags, "-I" + sysconfig.get_path("include"),
                        "native.c", "-o", ext], check=True)
        files[name + "/" + ext] = Path(ext).read_bytes()
        platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        tag = "cp%d%d-none-%s" % (*sys.version_info[:2], platform)
    info = name + "-1.0.dist-info/"
    files[info+"WHEEL"] = f"Wheel-Version: 1.0\nGenerator: fixture\nRoot-Is-Purelib: true\nTag: {tag}\n".encode()
    files[info+"METADATA"] = f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n".encode()
    record = ""
    for key, value in files.items():
        checksum = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).decode().rstrip("=")
        record += f"{key},sha256={checksum},{len(value)}\n"
    files[info+"RECORD"] = (record + info + "RECORD,,\n").encode()
    filename = f"{name}-1.0-{tag}.whl"
    with zipfile.ZipFile(Path(wheel_directory) / filename, "w") as wheel:
        for key, value in files.items():
            wheel.writestr(key, value)
    return filename
'''
NATIVE = r'''
#include <Python.h>
static PyObject *answer(PyObject *self, PyObject *args) {return PyLong_FromLong(VALUE);}
static PyMethodDef methods[] = {{"answer", answer, METH_NOARGS, NULL}, {NULL}};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_C", NULL, -1, methods};
PyMODINIT_FUNC PyInit__C(void) {return PyModule_Create(&module);}
'''


def workspace_module(name, *, package=False):
    """Only an absent sibling is optional. A broken or foreign implementation fails."""
    base = Path(__file__).resolve().parents[1] / "agent_framework"
    path = base.joinpath(*name.split("."))
    expected = path / "__init__.py" if package else path.with_suffix(".py")
    if not expected.exists():
        raise unittest.SkipTest(f"optional worktree module agent_framework.{name} absent")
    if expected.resolve(strict=True) != expected:
        raise AssertionError("linked worktree module")
    module = import_module(f"agent_framework.{name}")
    if Path(module.__file__).resolve(strict=True) != expected:
        raise AssertionError("foreign worktree module")
    return module


def git(root, *args):
    env = {"PATH": os.defpath, "HOME": os.devnull, "XDG_CONFIG_HOME": os.devnull,
           "GIT_ALLOW_PROTOCOL": "file", "GIT_TERMINAL_PROMPT": "0",
           "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull}
    raw = subprocess.check_output(
        ["git", "-c", "user.name=fixture", "-c", "user.email=test@example.invalid",
         "-c", "core.hooksPath=/dev/null", *args],
        env=env, cwd=root, stderr=subprocess.DEVNULL, input=b"", timeout=30,
    )
    if args[0] == "rev-parse" and not re.fullmatch(rb"[0-9a-f]{40}([0-9a-f]{24})?\n", raw):
        raise AssertionError("expected exactly one full Git object ID")
    return raw.decode().strip()


def fixture(root, name="tiny", *, sha256=False):
    root.mkdir()
    git(root, "init", "--template=", *(["--object-format=sha256"] if sha256 else []))
    (root / "pyproject.toml").write_text(
        '[build-system]\nrequires=[]\nbuild-backend="backend"\nbackend-path=["."]\n')
    (root / "backend.py").write_text(PEP517)
    (root / "name").write_text(name)
    (root / "init.py").write_text("def exercise(): return 1\n")


def commit(root, copy, repo="tiny"):
    git(root, "add", ".")
    git(root, "commit", "-m", "fixture")
    shutil.copytree(root, copy)
    return {"repo_id": repo, "commit": git(root, "rev-parse", "HEAD"),
            "tree": git(root, "rev-parse", "HEAD^{tree}"), "path": str(copy)}


def context(root, revisions, projects, entries=None):
    def resolve(revision):
        return {"revision_id": revision, "repos": revisions[revision]}

    reviewed = tuple({r["repo_id"]: r["commit"] for r in repos} for repos in revisions.values())
    policy = TrustedLocal(projects, reviewed, entrypoints=entries or {"inference": "tiny:exercise"})
    return {"task_id": "task", "run_id": "run", "attempt_id": "attempt",
            "state_dir": str(root / "state"), "resolve_revision": resolve, "runtime": {"policy": policy}}


def build_verify(backend, revision):
    reply = backend.call("env_build", {"request_id": "b" + revision, "revision_id": revision})
    if not reply["ok"]:
        raise AssertionError(reply)
    result = backend.call("env_verify", {"request_id": "v" + revision, **reply["data"]})
    if not result["ok"]:
        raise AssertionError(result)
    return result["data"]


def process(backend, data):
    return backend.process(data["revision_id"], data["build_id"], data["proof_id"],
                           "inference:0", "a" * 64, target="local")


class SourceRuntimeTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.repo = self.root / "git"
        fixture(self.repo)

    def test_no_implicit_trust_or_parameter_overrides(self):
        revisions = {"ok": [commit(self.repo, self.root / "source")]}
        ctx = context(self.root, revisions, {"tiny": Project("tiny", "1.0")})
        args = {"request_id": "r", "revision_id": "ok"}
        for runtime in ({}, {"policy": True}, {"policy": TrustedLocal({"tiny": Project("tiny", "1.0")}, ())}):
            backend = create_backend({**ctx, "runtime": runtime})
            with patch("subprocess.run", side_effect=AssertionError) as invoked:
                self.assertEqual(backend.call("env_build", args)["error"]["code"], "unavailable")
                invoked.assert_not_called()
        backend = create_backend(ctx)
        for override in ("path", "task_id", "proof_id", "policy", "command", "caller", "commit"):
            result = backend.call("env_build", {**args, override: "bad"})
            self.assertEqual(result["error"]["code"], "invalid_arguments")
        for tool in ("bench_run", "profile_run", "check_run"):
            self.assertEqual(backend.call(tool, {})["error"]["code"], "unavailable")

    def test_git_validation(self):
        item = commit(self.repo, self.root / "source")
        for index, bad in enumerate(({"commit": ""}, {"tree": "a" * 40}, {"commit": "b" * 40},
                                     {"path": "relative"}, {"path": str(self.root / "absent")})):
            revisions = {"bad": [{**item, **bad}]}
            ctx = context(self.root, revisions, {"tiny": Project("tiny", "1.0")})
            response = create_backend(ctx).call("env_build", {"request_id": f"bad{index}", "revision_id": "bad"})
            self.assertEqual(response["error"]["code"], "unavailable")
            self.assertNotIn(str(self.root), json.dumps(response))
        for filename in ("init.py", "stale.so"):
            (self.root / "source" / filename).write_text("not the commit")
            ctx = context(self.root, {"dirty": [item]}, {"tiny": Project("tiny", "1.0")})
            self.assertFalse(create_backend(ctx).call(
                "env_build", {"request_id": filename, "revision_id": "dirty"})["ok"])
            if filename == "init.py":
                shutil.copyfile(self.repo / filename, self.root / "source" / filename)

    def test_lock_rejects_wrong_order_and_binary_substitution(self):
        commits = {name: "1" * 40 for name in PILOT}
        with self.assertRaises(ValueError):
            TrustedLocal(PILOT, (commits,)).check(commits)
        projects = {name: replace(p, version="1.0") for name, p in PILOT.items()}
        policy = TrustedLocal(projects, (commits,))
        policy.check(commits)
        with self.assertRaises(ValueError):
            replace(policy, projects=dict(reversed(list(projects.items())))).check(commits)
        for name in ("vllm", "torch", "trl", "other"):
            path = self.root / (name + "-1-py3-none-any.whl")
            path.write_bytes(b"untrusted")
            sha = digest(path) if name != "other" else "0" * 64
            with self.assertRaises(ValueError):
                replace(policy, dependencies=(Wheel(str(path), sha),)).check(commits)

    def test_wrong_origin_changed_toolchain_and_forged_registry(self):
        (self.repo / "init.py").write_text(
            "import pathlib\ndef exercise():\n"
            "    global __file__\n"
            "    __file__ = __spec__.origin = pathlib.__file__\n"
            "    return 42\n")
        ctx = context(self.root, {"test": [commit(self.repo, self.root / "copy")]},
                      {"tiny": Project("tiny", "1.0")})
        backend = create_backend(ctx)
        data = build_verify(backend, "test")
        request = {"request_id": "new", "revision_id": "test", "build_id": data["build_id"]}
        changed = {"policy": replace(ctx["runtime"]["policy"], max_jobs=4)}
        self.assertFalse(create_backend({**ctx, "runtime": changed}).call("env_verify", request)["ok"])
        with process(backend, data) as job:
            with self.assertRaises(ValueError):
                job.run()
            with self.assertRaises(ValueError):
                job.evidence()
        manifest = backend.inspect("test", data["build_id"])
        pth = Path(manifest["site"]) / "editable.pth"
        pth.write_text(str(self.repo))
        with self.assertRaises(ValueError):
            with process(backend, data):
                self.fail()
        pth.unlink()
        index_path = self.root / "state/runtime/index"
        index = json.loads(index_path.read_bytes())
        index["data"]["proofs"][data["proof_id"]]["pid"] = 0
        index_path.write_text(json.dumps(index))
        self.assertFalse(backend.call("env_verify", dict(request, request_id="new2"))["ok"])

    def test_real_process_and_publication(self):
        item = commit(self.repo, self.root / "clean")
        (self.repo / "backend.py").write_text("raise RuntimeError('trusted build failure')\n")
        broken = commit(self.repo, self.root / "bad")
        revisions = {"r1": [item], "r2": [broken]}
        ctx = context(self.root, revisions, {"tiny": Project("tiny", "1.0")})
        backend = create_backend(ctx)
        with patch.dict(os.environ, {"PYTHONPATH": str(self.repo), "VLLM_USE_PRECOMPILED": "1"}):
            data = build_verify(backend, "r1")
        self.assertIs(data["verified"], True)
        self.assertFalse(backend.call("env_build", {"request_id": "fail", "revision_id": "r2"})["ok"])
        self.assertEqual(backend.call("env_build", {"request_id": "fail", "revision_id": "r1"})
                         ["error"]["code"], "conflict")
        backend = create_backend(ctx)
        self.assertEqual(build_verify(backend, "r1"), data)
        conflict = backend.call("env_build", {"request_id": "br1", "revision_id": "r2"})
        self.assertEqual(conflict["error"]["code"], "conflict")
        verify = {"build_id": data["build_id"], "revision_id": "r1", "request_id": "fresh"}
        wrong = create_backend({**ctx, "attempt_id": "different"})
        self.assertFalse(wrong.call("env_verify", verify)["ok"])
        self.assertFalse(backend.call("env_verify", {**verify, "revision_id": "r2"})["ok"])
        with self.assertRaises((KeyError, ValueError)):
            with process(backend, {**data, "proof_id": "f" * 64}):
                self.fail()
        with self.assertRaises(ValueError):
            Job(backend).evidence()
        with process(backend, data) as job:
            with self.assertRaises(ValueError):
                job.evidence()
            self.assertEqual(job.run(), 1)
            evidence = job.evidence()
            self.assertEqual(job.run(), 1)
            self.assertNotEqual(job.evidence()["after_sha256"], evidence["after_sha256"])
            self.assertNotEqual(evidence["pid"], os.getpid())
            self.assertEqual(evidence["slot"], "inference:0")
            evidence["pid"] = 0
            self.assertNotEqual(job.evidence()["pid"], 0)
            module = Path(job.evidence()["packages"]["tiny"]["modules"]["tiny"]["path"])
            self.assertTrue(module.is_relative_to(self.root / "state"))
            self.assertNotIn("PYTHONPATH", json.dumps(evidence))
            module.write_text("def exercise(): return 2\n")
            with self.assertRaises(ValueError):
                job.run()
            self.assertFalse(backend.call("env_verify", verify)["ok"])
        with self.assertRaises(ValueError):
            job.evidence()

    @unittest.skipUnless(shutil.which("cc", path=os.defpath)
                         and (Path(sysconfig.get_path("include")) / "Python.h").exists(),
                         "no C compiler or Python.h")
    def test_native_five_versions(self):
        revisions = {}
        for index, (python, native) in enumerate([(1, 2), (7, 2), (7, 9), (7, 2), (1, 2)]):
            (self.repo / "init.py").write_text(
                f"from . import _C\ndef exercise(): return [{python}, _C.answer()]\n")
            (self.repo / "native.c").write_text(NATIVE.replace("VALUE", str(native)))
            revisions[str(index)] = [commit(self.repo, self.root / str(index))]
        ctx = context(self.root, revisions, {"tiny": Project("tiny", "1.0", native=("tiny._C",))})
        backend = create_backend(ctx)
        pids, builds, results, extensions = set(), set(), [], []
        for revision in revisions:
            data = build_verify(backend, revision)
            builds.add(data["build_id"])
            with process(backend, data) as job:
                results.append(job.run())
                proof = job.evidence()
                pids.add(proof["pid"])
                loaded = proof["packages"]["tiny"]["modules"]["tiny._C"]
                self.assertIs(loaded["native"], True)
                path = Path(loaded["path"])
                self.assertEqual(digest(path), loaded["sha256"])
                self.assertEqual(proof["images"][str(path)], loaded["sha256"])
                extensions.append(path)
                if revision == "2":
                    self.assertNotEqual(digest(extensions[1]), digest(path))
                    shutil.copyfile(extensions[1], path)
                    with self.assertRaises(ValueError):
                        job.evidence()
                    with self.assertRaises(ValueError):
                        with process(backend, data):
                            self.fail()
        self.assertEqual(len(pids), 5)
        self.assertEqual(len(builds), 5)
        self.assertEqual(results, [[1, 2], [7, 2], [7, 9], [7, 2], [1, 2]])
