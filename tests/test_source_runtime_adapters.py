"""Tiny local packages with pilot import names. No models, service or site credentials."""

from contextlib import ExitStack
import importlib
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agent_framework.schemas import canonical_digest
from agent_framework.source_runtime import Project, create_backend
from agent_framework.source_runtime.adapters import (
    deployment_fields, grpo_projection, inference_projection, source_lock,
)
from test_source_runtime import NATIVE, build_verify, commit, context, fixture


def _consumer(root, commit_id, name, files):
    """Load only the pinned validators into a disposable Python package."""
    repo = Path(__file__).resolve().parents[1]
    dest = root / "agent_framework" / "pilots" / name
    dest.mkdir(parents=True)
    for file in [*["pilots/" + name + "/" + f + ".py" for f in files], "sites/l40-frp.json"]:
        path = root / "agent_framework" / file
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(subprocess.check_output(
            ["git", "--no-replace-objects", "show", commit_id + ":agent_framework/" + file],
            cwd=repo, env={"PATH": os.defpath, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"},
            stderr=subprocess.DEVNULL))
    module = "_source_test_" + name
    spec = importlib.util.spec_from_file_location(module, dest / "__init__.py")
    sys.modules[module] = importlib.util.module_from_spec(spec)
    return importlib.import_module(module + "." + files[-1])


@unittest.skipUnless(shutil.which("cc", path=os.defpath)
                     and (Path(sysconfig.get_path("include")) / "Python.h").exists(),
                     "no C compiler or Python.h")
class AdapterTest(unittest.TestCase):
    def test_projections_from_live_processes(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        projects = {"torch": Project("torch", "1.0", native=("torch._C",)),
                    "vllm": Project("vllm", "1.0", native=("vllm._C_stable_libtorch",)),
                    "trl": Project("trl", "1.0")}
        repos = []
        for name in projects:
            src = root / name
            fixture(src, name)
            if name == "vllm":
                tools = src / "tools"
                tools.mkdir()
                (tools / "use_existing_torch.py").write_text(
                    'import torch\nopen("prepared", "w").close()\n')
                (src / "native.c").write_text(NATIVE.replace("VALUE", "20")
                                             .replace('"_C"', '"_C_stable_libtorch"')
                                             .replace("PyInit__C", "PyInit__C_stable_libtorch"))
                (src / "init.py").write_text("from . import _C_stable_libtorch as ext\n"
                                             "def exercise(): return ext.answer()\n")
            if name == "torch":
                (src / "native.c").write_text(NATIVE.replace("VALUE", "11"))
            repos.append(commit(src, root / ("checkout-" + name), name))
        entries = {"inference": "vllm:exercise", "trainer": "trl:exercise", "rollout": "vllm:exercise"}
        ctx = context(root, {"demo": repos}, projects, entries)
        backend = create_backend(ctx)
        proof = build_verify(backend, "demo")
        ids = ("demo", proof["build_id"])
        manifest = backend.inspect(*ids)
        self.assertFalse((Path(manifest["packages"]["vllm"]["source_root"]) / "prepared").exists())
        dep = deployment_fields(manifest)
        workload = {"task_profile": {"deployment": dep}}
        frozen = {"workload": workload, "mode": "service", "workload_sha256": canonical_digest(workload)}
        target = "fixture-only"
        with backend.process(*ids, proof["proof_id"], "inference:0", frozen["workload_sha256"],
                             target=target) as service:
            with self.assertRaises(ValueError):
                inference_projection(backend, service, *ids, frozen, target)
            self.assertEqual(service.run(), 20)
            projection = inference_projection(backend, service, *ids, frozen, target)
            self.assertEqual(projection["kind"], "local_exercise")
            self.assertNotIn("attestation", projection)
            source = projection["source_proof"]
            self.assertEqual(source["evidence_sha256"], canonical_digest(service.evidence()))
            with self.assertRaises(ValueError):
                inference_projection(backend, service, *ids, frozen, "other")
            with self.assertRaises(ValueError):
                inference_projection(create_backend(ctx), service, *ids, frozen, target)
        with self.assertRaises(ValueError):
            inference_projection(backend, service, *ids, frozen, target)

        slots = {"trainer:0": ["torch", "trl"], "rollout:0": list(projects)}
        lock = source_lock(manifest, slots)
        inputs = {"source_lock": lock, "params": {"trainer_dp_size": 1},
                  "sha256": {"rollout_build": dep["build_sha256"]}}
        plan = {"spec": {"task_profile": {"inputs": inputs}}, "data_kind": "replay",
                "git_commits": {r["repo_id"]: r["commit"] for r in repos}}
        with ExitStack() as stack:
            jobs = {slot: stack.enter_context(backend.process(
                *ids, proof["proof_id"], slot, canonical_digest(plan))) for slot in slots}
            self.assertEqual(jobs["trainer:0"].run(), 1)
            with self.assertRaises(ValueError):
                grpo_projection(backend, jobs, *ids, plan)
            self.assertEqual(jobs["rollout:0"].run(), 20)
            receipts = grpo_projection(backend, jobs, *ids, plan)["receipts"]
            self.assertEqual(set(receipts), slots.keys())
            for wrong in ({}, {slot: jobs["trainer:0"] for slot in slots}):
                with self.assertRaises(ValueError):
                    grpo_projection(backend, wrong, *ids, plan)
            with self.assertRaises(ValueError):
                grpo_projection(backend, jobs, *ids, {**plan, "arm": "other"})
            with self.assertRaises(ValueError):
                grpo_projection(backend, jobs, *ids, {**plan, "data_kind": "simulated"})

        with self.subTest("local B0 consumer snapshots"), patch.dict(sys.modules):
            try:
                vllm = _consumer(root, "b2f78060ace165bfcdbfba270d521f82067e313f",
                                 "vllm_baseline", ("freeze", "binding"))
                grpo = _consumer(root, "d14482db4fb81a6e438e95d3cb7bc2b91653f7ad",
                                 "grpo_baseline", ("config", "provenance"))
            except subprocess.CalledProcessError:
                self.skipTest("optional B0 commits absent from checkout")
            # In-memory mock only. No site record, file or authorizing API is produced.
            site_stub = {"task_id": "task", "target": target, "deployment": dep,
                         "service_process_sha256": source["packages"]["torch"]["service_process_sha256"],
                         "workload_sha256": frozen["workload_sha256"], "exclusive": True,
                         "bwrap": True, "worker_start": "spawn", "source_proof_sha256": canonical_digest(source)}
            with patch.object(vllm, "load", side_effect={"site": site_stub, "source": source}.__getitem__):
                binding = vllm.bind_source(frozen, target, "task", "site", "source")
                binding.check()
                with self.assertRaises(ValueError):
                    vllm.bind_source(frozen, target, "another-task", "site", "source")
            self.assertEqual(grpo.bind_processes(plan, "run", "attempt", receipts),
                             canonical_digest(receipts))
            with self.assertRaises(ValueError):
                grpo.bind_processes(plan, "run", "another-attempt", receipts)
