"""Regression tests for environment discovery, candidate authority and frozen sampling."""

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
from types import SimpleNamespace
from unittest.mock import patch
import venv

import pytest

from agent_framework.pilots import source_overlay, worker_launch
from agent_framework.pilots.adapters.open_eval import Food, Retrieval, Serving, SFT
from agent_framework.pilots.eval_pipelines import grpo_pipeline
from agent_framework.pilots.grpo_loop import bench_driver, evaluator, loop as grpo_loop
from agent_framework.pilots.grpo_loop.adapter import GrpoAdapter
from agent_framework.pilots.kernel_loop.materialize import _guard
from agent_framework.pilots.transformers_loop.adapter import TransformersAdapter
from agent_framework.pilots.vision_pilot.adapter import YoloAdapter
from agent_framework.pilots.worker_launch import discover_environment_packages, extract_pipeline_env_overrides

# Load the native modules before driver tests temporarily replace sys.modules.
# NumPy and PyTorch cannot reinitialize after a mock restores the module table.
if find_spec("torch") is not None:
    import torch
else:
    torch = None


def package(root, name, content=""):
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "__init__.py").write_text(content)
    return directory


@pytest.fixture
def probe_venv(tmp_path):
    env = tmp_path.resolve() / "venv"
    venv.EnvBuilder(symlinks=True).create(env)
    python = str(env / "bin/python")
    site = Path(sysconfig.get_paths(vars={"base": str(env), "platbase": str(env)})["purelib"])
    return python, site


def test_environment_discovery_skips_code_links_stdlib_and_namespaces(tmp_path, monkeypatch, probe_venv):
    base = tmp_path.resolve()
    python, site = probe_venv
    marker = base / "ran"
    code = f"import pathlib; pathlib.Path({str(marker)!r}).touch()\n"
    normal = package(site, "arbitrary_ml", code)
    editable = package(base / "src", "editable_ml", code)
    package(base, "cwd_only")
    monkeypatch.setenv("PYTHONPATH", str(base))
    for name in ("agent_framework", "myinfra_native", "_pipeline", "_private", "judge", "JudgeOutput",
                 "_myinfra_judge_helper", "tests", "a-b", "excluded", "other", "json"):
        package(site, name)
    (site / "vllm").mkdir()
    (site / "alias").symlink_to(normal, target_is_directory=True)
    (site / "bad_init").mkdir()
    (site / "bad_init/__init__.py").symlink_to(normal / "__init__.py")
    linked = package(base / "other_src", "linked")
    (base / "linked_src").symlink_to(linked.parent, target_is_directory=True)
    (site / "editable.pth").write_text(
        code + "import\tpathlib; raise RuntimeError()\n# comment\n"
        + f"{sysconfig.get_paths()['stdlib']}\n{base / 'linked_src'}\n"
        + f"{os.path.relpath(editable.parent, site)}\n"
        + f"/\n{Path.home()}\n/etc\n/var\n/tmp\n/root\n/dev\n/proc\n/sys\n"
    )
    expected = {"arbitrary_ml": normal, "editable_ml": editable}
    with patch.object(worker_launch, "run_probe", wraps=worker_launch.run_probe) as probe:
        found = discover_environment_packages(python, exclude=["other", "excluded"], work_dir=base)
        assert found == expected
        found.clear()
        assert discover_environment_packages(python, exclude=("excluded", "other")) == expected
        assert probe.call_count == 1
        assert probe.call_args.kwargs["timeout"] == 30
        assert "PYTHONPATH" not in probe.call_args.kwargs["env"]
        assert set(discover_environment_packages(python)) == {*expected, "excluded", "other"}
        assert probe.call_count == 2
    assert not marker.exists()
    assert discover_environment_packages(str(base / "missing")) == {}


def editable_metadata(site, dist, project, names=None, editable=True):
    info = site / f"{dist}-1.0.dist-info"
    info.mkdir()
    (info / "direct_url.json").write_text(json.dumps({
        "url": project.as_uri(), "dir_info": {"editable": editable},
    }))
    if names is not None:
        (info / "top_level.txt").write_text("\n".join(names))
    return info


def test_editable_finder_is_static_and_does_not_grant_siblings(tmp_path, probe_venv):
    python, site = probe_venv
    base = tmp_path.resolve()
    marker = base / "executed"
    code = f"import pathlib; pathlib.Path({str(marker)!r}).touch()\n"
    vllm = package(base / "MyInfra/vllm", "vllm", code)
    unrelated = package(vllm.parent, "unrelated")
    other = package(base / "src", "other", code)
    (site / "vllm").mkdir()  # A stale namespace must not mask a real editable.
    (site / "__editable__.vllm.pth").write_text(code + "import __editable___vllm_finder\n")
    (site / "__editable___vllm_finder.py").write_text(
        code + f"MAPPING: dict[str, str] = {{'vllm': {str(vllm)!r}}}\n")
    (site / "__editable___other_finder.py").write_text(
        f"MAPPING = {{'other': {str(other / '__init__.py')!r}}}\n")
    (site / "__editable___dynamic.py").write_text(
        f"import pathlib\nMAPPING = pathlib.Path({str(marker)!r}).touch()\n")
    (site / "__editable___broken.py").write_text("MAPPING = {")
    linked = base / "linked.py"
    linked.write_text(f"MAPPING = {{'unrelated': {str(unrelated)!r}}}\n")
    (site / "__editable___link_finder.py").symlink_to(linked)
    editable_metadata(site, "vllm", vllm.parent, ["vllm"])
    with (patch.object(worker_launch, "run_probe", wraps=worker_launch.run_probe) as probe,
          patch.object(worker_launch, "discover_installed_package") as fallback):
        assert discover_environment_packages(python) == {"vllm": vllm, "other": other}
        assert probe.call_args.args[0][1:5] == ["-I", "-B", "-S", "-c"]
        fallback.assert_not_called()
    assert not marker.exists()


def test_direct_url_fallback_finds_only_editable_packages_without_running_code(tmp_path, probe_venv):
    python, site = probe_venv
    base = tmp_path.resolve()
    marker = base / "executed"
    code = f"import pathlib; pathlib.Path({str(marker)!r}).touch()\n"
    (site / "arbitrary.pth").write_text(code)
    project = base / "editable checkout"
    pkg = package(project / "src", "custom_import", code)
    normalized = package(project, "another_pkg", code)
    (site / "vllm").mkdir()
    editable_metadata(site, "distribution", project, [
        "custom_import", "vllm", "excluded", "_private", "judgeX", "agent_framework", "json", "a.b",
    ])
    editable_metadata(site, "another-pkg", project)
    editable_metadata(site, "normal", project, editable=False)
    editable_metadata(site, "truthy", project, editable=1)
    malformed = editable_metadata(site, "malformed", project)
    (malformed / "direct_url.json").write_text('{"url": 42, "dir_info": {"editable": true}}')
    linked = editable_metadata(site, "linked", project)
    (linked / "top_level.txt").symlink_to(base / "missing")
    with patch.object(worker_launch, "discover_installed_package",
                      wraps=worker_launch.discover_installed_package) as fallback:
        assert discover_environment_packages(python, exclude=["excluded"]) == {
            "custom_import": pkg, "another_pkg": normalized,
        }
        assert sorted(call.args[1] for call in fallback.call_args_list) == ["another_pkg", "custom_import", "vllm"]
    assert not marker.exists()


def test_editable_origins_reject_links_namespaces_and_forbidden_paths(tmp_path, probe_venv):
    python, site = probe_venv
    base = tmp_path.resolve()
    real = package(base / "checkout", "real")
    alias = base / "alias"
    alias.symlink_to(real, target_is_directory=True)
    linked = base / "linked"
    linked.mkdir()
    (linked / "__init__.py").symlink_to(real / "__init__.py")
    (base / "empty").mkdir()
    invalid = dict(alias=alias, linked=linked, empty=base / "empty", mismatch=real,
                   secret=package(base / ".ssh", "secret"), nested=package(base / "judge_data", "nested"))
    for name in ("excluded", "_private", "judgeHelper", "agent_framework", "myinfra_native",
                 "_pipeline", "_myinfra_judge_x", "json", "a-b"):
        invalid[name] = package(base / "src", name)
    mapping = {name: str(path) for name, path in invalid.items()}
    (site / "__editable___bad_finder.py").write_text(f"MAPPING = {mapping!r}")
    editable_metadata(site, "broken", base, invalid)
    with patch.object(worker_launch, "discover_installed_package",
                      side_effect=lambda _, name, **kw: invalid[name]) as fallback:
        assert discover_environment_packages(python, exclude=["excluded"]) == {}
        assert {call.args[1] for call in fallback.call_args_list} == {
            "alias", "linked", "empty", "mismatch", "secret", "nested",
        }


def test_all_adapters_exclude_primary_and_overlapping_roots(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    repo = package(base, "checkout")
    other = package(base / "site", "arbitrary_ml")
    nested = package(repo, "nested")
    reserved = package(base / "site", "requests")
    spec = SimpleNamespace(python_bin=sys.executable, source_root=repo, mode="grpo-trainer")
    calls = []

    def discover(python, *, exclude, work_dir=None):
        calls.append(exclude)
        return {"arbitrary_ml": other, "checkout": repo, "nested": nested, "requests": reserved}

    monkeypatch.setattr(worker_launch, "discover_environment_packages", discover)
    for adapter in (GrpoAdapter(), SFT(), Serving(), Retrieval(), Food(), YoloAdapter(), TransformersAdapter()):
        assert adapter.extra_packages(spec) == {"arbitrary_ml": other}
        assert calls[-1] == (adapter.package(spec),)
    calls.clear()
    for mode in ("synthetic", "kernel-bench"):
        spec.mode = mode
        assert GrpoAdapter().extra_packages(spec) == {}
    spec.mode = "grpo-trainer"
    mock = grpo_loop.GrpoExecutionAdapter(spec, base / "work", base, run_trial_fn=lambda _: None)
    assert mock.extra_packages(spec) == {}
    assert not calls


def test_runtime_mounts_are_not_repeated_for_each_package(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    runtime = base / "venv/lib"
    installed = [package(runtime / "site-packages", f"mod{i}") for i in range(150)]
    editable = package(base / "external", "editable")
    monkeypatch.setattr(worker_launch, "_runtime_dirs", lambda _: [runtime])
    work, overlay = base / "work", base / "overlay"
    work.mkdir()
    overlay.mkdir()
    mounts = worker_launch.companion_mounts(work, overlay, *installed, editable, python_bin=sys.executable)
    assert mounts == (editable,)
    cmd, _ = worker_launch.launch_command([sys.executable], work, {}, devices=(), readonly=mounts, restricted=True)
    assert cmd[0] == "bwrap"
    readonly = {Path(cmd[i + 1]) for i, arg in enumerate(cmd) if arg == "--ro-bind"}
    assert {runtime, editable} <= readonly
    assert readonly.isdisjoint(installed)
    assert editable.parent not in readonly
    editable.rename(base / "original")
    editable.symlink_to(base / "original", target_is_directory=True)
    with pytest.raises(ValueError, match="invalid installed companion"):
        worker_launch.companion_mounts(work, overlay, editable, python_bin=sys.executable)


def test_pipeline_environment_is_never_executed(tmp_path):
    pipeline = tmp_path / "hook.py"
    marker = tmp_path / "executed"
    code = f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
    values = {key: "1" for key in worker_launch.SAFE_CANDIDATE_ENV_ALLOWLIST}
    values["PYTORCH_CUDA_ALLOC_CONF"] = "x" * 256
    for declaration in (f"ENV_OVERRIDES = {values!r}", f"def env_overrides(): return {values!r}"):
        pipeline.write_text(code + declaration)
        assert extract_pipeline_env_overrides(pipeline) == values
    pipeline.write_text(code + "def other():\n    ENV_OVERRIDES = {'PATH': '/'}\n")
    assert extract_pipeline_env_overrides(pipeline) == {}
    assert not marker.exists()


@pytest.mark.parametrize("declaration", [
    "ENV_OVERRIDES = {'PYTHONPATH': 'x'}", "ENV_OVERRIDES = {'LD_PRELOAD': 'x'}",
    "ENV_OVERRIDES = {'CUDA_VISIBLE_DEVICES': '0'}", "ENV_OVERRIDES = {'OMP_NUM_THREADS': 3}",
    "ENV_OVERRIDES = {1: 'value'}", "ENV_OVERRIDES = []", "ENV_OVERRIDES = dict(OMP_NUM_THREADS='1')",
    "ENV_OVERRIDES = {'OMP_NUM_THREADS': str(4)}", "ENV_OVERRIDES = {**other}",
    "ENV_OVERRIDES = {'OMP_NUM_THREADS': '1', 'OMP_NUM_THREADS': '2'}",
    "def env_overrides(): return dynamic()", "def env_overrides(arg): return {}",
    "def env_overrides():\n    mutate()\n    return {}", "@decorator\ndef env_overrides(): return {}",
    "ENV_OVERRIDES = {}\nENV_OVERRIDES = {}",
    *[f"ENV_OVERRIDES = {{'NCCL_PROTO': {v!r}}}" for v in ("x" * 257, "x\0", "\r", "\n", "\t", "\x1f", "\x7f")],
])
def test_invalid_environment_rejected(tmp_path, declaration):
    pipeline = tmp_path / "hook.py"
    pipeline.write_text(declaration)
    with pytest.raises(ValueError):
        extract_pipeline_env_overrides(pipeline)


@pytest.mark.parametrize("grpo", [False, True])
def test_candidate_only_worker_environment(tmp_path, monkeypatch, grpo, probe_venv):
    base = tmp_path.resolve()
    repo, overlay = base / "checkout", base / "overlay"
    repo.mkdir()
    (overlay / "_pipeline").mkdir(parents=True)
    python, site = probe_venv
    vllm = package(base / "vllm", "vllm")
    shadowed = package(base / "src", "transformers")
    package(overlay, "transformers")
    mapping = {"vllm": str(vllm), "transformers": str(shadowed)}
    (site / "__editable___ml_finder.py").write_text(f"MAPPING = {mapping!r}\n")
    data, model = base / "data", base / "model"
    data.touch()
    model.touch()
    if grpo:
        driver = evaluator.run_trl_subprocess
        spec = evaluator.GrpoWorkloadSpec(str(model), str(data), str(repo), python,
                                         devices=("0",), mode="grpo-trainer")
        filename = "grpo_pipeline.py"
    else:
        adapter = SFT()
        driver = adapter.run_arm
        spec = adapter.spec_type(repo, data, model, python_bin=python)
        filename = adapter.pipeline_file
    hook = overlay / "_pipeline" / filename
    hook.write_text("raise RuntimeError('never import this')\n"
                    "ENV_OVERRIDES = {'OMP_NUM_THREADS': '5', 'TORCHINDUCTOR_MAX_AUTOTUNE': '1', "
                    "'PYTORCH_CUDA_ALLOC_CONF': 'max_split_size_mb:64'}\n")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("TORCHINDUCTOR_MAX_AUTOTUNE", raising=False)
    monkeypatch.setenv("MYINFRA_EXECUTION_MODE", "isolated")
    monkeypatch.setattr(worker_launch, "_gpu_inventory", lambda: [("GPU-abc", "0")])
    with patch.object(subprocess, "run", side_effect=StopIteration) as launch:
        for label, root in (("b1", None), ("c", overlay), ("b2", None), ("legacy", overlay)):
            if label == "legacy":
                hook.unlink()
            with pytest.raises(StopIteration):
                driver(spec, base / label, root)
            env = launch.call_args.kwargs["env"]
            cmd = launch.call_args.args[0]
            assert cmd[0] == "bwrap"
            readonly = {Path(cmd[i + 1]) for i, flag in enumerate(cmd) if flag == "--ro-bind"}
            paths = env["PYTHONPATH"].split(os.pathsep)
            assert paths[0] == str(root or repo)
            assert vllm in readonly and str(vllm.parent) in paths
            assert (shadowed in readonly) == (root is None)
            assert (str(shadowed.parent) in paths) == (root is None)
            assert readonly.isdisjoint({vllm.parent, shadowed.parent})
            if label == "c":
                assert cmd[cmd.index("--pipeline") + 1] == str(hook)
                assert env["OMP_NUM_THREADS"] == "5"
                assert env["TORCHINDUCTOR_MAX_AUTOTUNE"] == "1"
                assert env["PYTORCH_CUDA_ALLOC_CONF"] == "max_split_size_mb:64"
            else:
                assert "--pipeline" not in cmd
                assert env["OMP_NUM_THREADS"] == "2"
                assert "TORCHINDUCTOR_MAX_AUTOTUNE" not in env
                assert env["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        hook.write_text("ENV_OVERRIDES = {'PYTHONPATH': '/tmp'}\n")
        with pytest.raises(ValueError):
            driver(spec, base / "bad", overlay)
        assert launch.call_count == 4
    assert os.environ["OMP_NUM_THREADS"] == "2"


def test_environment_catalog_priority_and_lazy_kernel_edits(tmp_path, monkeypatch):
    repo = tmp_path.resolve() / "repo"
    (repo / "trl").mkdir(parents=True)
    (repo / "trl/__init__.py").touch()
    target = "trl/trainer.py"
    (repo / target).write_text("tile = 1\n")
    for i in range(165):
        (repo / f"trl/file{i}.py").touch()
    pipeline = "_pipeline/grpo_pipeline.py"
    hook = tmp_path.resolve() / "grpo_pipeline.py"
    hook.write_text("ENV_OVERRIDES = {}\n")
    options = dict(extra_sources={pipeline: hook})
    primary = source_overlay.SourceScope(repo, "trl", [target], restricted=False, **options)
    assert len(primary.package_files) == 160
    assert primary.package_files[:2] == [target, pipeline]

    packages = {}
    for name in [*(f"aaa{i}" for i in range(110)), "torch", "vllm", "transformers"]:
        root = packages[name] = tmp_path.resolve() / "site" / name
        root.mkdir(parents=True)
        (root / "__init__.py").touch()
        if name in {"torch", "vllm", "transformers"}:
            (root / "layers").mkdir()
            (root / "layers/attention.py").touch()
            for i in range(55):
                (root / f"file{i}.py").touch()
    options["extra_packages"] = packages
    scanned = []
    sample = source_overlay._environment_sample

    def record(name, root):
        scanned.append(name)
        yield from sample(name, root)

    monkeypatch.setattr(source_overlay, "_environment_sample", record)
    scope = source_overlay.SourceScope(repo, "trl", [target], restricted=False, **options)
    assert scope.package_files[:160] == primary.package_files
    assert len(set(scope.package_files)) == len(scope.package_files) == 280
    assert scope.package_files[160:163] == [f"{p}/layers/attention.py" for p in ("transformers", "vllm", "torch")]
    assert scanned == ["transformers", "vllm", "torch"]
    inputs = scope.optimizer_inputs(repo, {}, dict(focus="aaa99/__init__.py", hypothesis="", instructions=""))
    assert inputs["target_files"] == ["aaa99/__init__.py", target]
    assert inputs["environment_packages"] == sorted(packages)
    assert "aaa99/_myinfra_kernels/" in inputs["allowed_new_file_prefixes"]

    overlay = tmp_path / "candidate"
    additions = {f"aaa99/_myinfra_kernels/kernel{i}.py": "tile = 2\n" for i in range(14)}
    changes = {
        "aaa99/__init__.py": [dict(old="tile = 1", new="tile = 2")],
        pipeline: [dict(old="ENV_OVERRIDES = {}", new="ENV_OVERRIDES = {'OMP_NUM_THREADS': '4'}")],
    }
    (packages["aaa99"] / "__init__.py").write_text("tile = 1\n")
    patch = dict(name="tune", file_edits=changes, new_files=additions)
    source_overlay.apply_overlay(repo, patch, overlay, [target], package_name="trl", allow_package_edits=True, **options)
    assert {path.name for path in overlay.iterdir()} == {"trl", "_pipeline", "aaa99"}
    assert all((overlay / name).is_file() for name in additions)
    assert (overlay / "aaa99/__init__.py").read_text() == "tile = 2\n"
    assert (packages["aaa99"] / "__init__.py").read_text() == "tile = 1\n"
    assert "OMP_NUM_THREADS" in (overlay / pipeline).read_text()
    grpo_loop.GrpoLoopConfig(target_files=("aaa99/__init__.py",))
    additions["aaa98/_myinfra_kernels/extra.py"] = "tile = 3\n"
    with pytest.raises(ValueError, match="max_files=16"):
        grpo_loop._parse_proposal_payload(patch, repo, **options)


def test_compiler_and_graph_runtime_imports():
    modules = (
        "torch.fx", "torch.fx.passes", "torch._inductor.config", "torch._dynamo.config",
        "torch.library", "torch.ops", "torch.nested", "torch.autograd.graph", "torch.cuda.nvtx",
        "flashinfer", "triton.ops", "triton.testing", "cython", "numba",
    )
    for module in modules:
        _guard("", f"import {module}", allow_runtime_tuning=True)
        with pytest.raises(ValueError):
            _guard("", f"import {module}")
    _guard("", """import torch as t

@op("demo::scale", mutates_args=())
@t.compiler.disable
def fused(xs, graph):
    with capture(graph), t.autograd.graph.save_on_cpu():
        scale(xs, 2)
""", allow_runtime_tuning=True)


@pytest.mark.parametrize("operation", [
    "_foreach_add_", "_foreach_mul_", "library.custom_op", "library.register_fake",
    "cuda.graph", "_dynamo.mark_dynamic", "compiler.disable",
])
def test_runtime_calls_require_exact_import_origin(operation):
    code = f"import torch\ndef f(x): return torch.{operation}(x)"
    _guard("", code, allow_runtime_tuning=True, allowed_package="trl")
    with pytest.raises(ValueError):
        _guard("", code)
    with pytest.raises(ValueError):
        _guard(code, code.replace("f(x)", "f(torch, x)"), allow_runtime_tuning=True)
    with pytest.raises(ValueError):
        _guard("", code.replace("import torch", "import numpy as torch"), allow_runtime_tuning=True)


CUSTOM_OP_SOURCE = """import torch
@torch.library.custom_op("demo::scale", mutates_args=())
def my_op(x): return x * 2
"""


@pytest.mark.parametrize("registration", [
    "@my_op.register_fake\ndef fake(x): return x",
    "def fake(x): return x\nmy_op.register_fake(fake)",
])
def test_custom_op_register_fake(registration):
    code = CUSTOM_OP_SOURCE + registration
    _guard("", code, allow_runtime_tuning=True)
    # An unchanged registration must lose its grant when the decorator changes.
    with pytest.raises(ValueError) as exc:
        _guard(code, code.replace("torch.library.custom_op", "wrapper"), allow_runtime_tuning=True)
    assert exc.value.token == "register_fake"


def test_custom_op_register_fake_resolves_enclosing_scope_and_import_alias():
    _guard("", """from torch.library import custom_op as op
def install():
    @op
    def my_op(x): return x
    def register(fn):
        my_op.register_fake(fn)
""", allow_runtime_tuning=True)


@pytest.mark.parametrize("code", [
    "@obj.register_fake\ndef fake(x): return x",
    "obj.register_fake(fn)",
    "obj.my_op.register_fake(fn)",
    "def plain(x): return x\nplain.register_fake(fn)",
    "def register(my_op): my_op.register_fake(fn)",
    "my_op = obj\nmy_op.register_fake(fn)",
    "def my_op(x): return x\nmy_op.register_fake(fn)",
    "alias = my_op.register_fake",
])
def test_register_fake_requires_unambiguous_custom_op(code):
    with pytest.raises(ValueError) as exc:
        _guard("", CUSTOM_OP_SOURCE + code, allow_runtime_tuning=True)
    assert exc.value.token == "register_fake"


@pytest.mark.parametrize("code", [
    "from torch import _foreach_add_ as add\ndef f(add): add(x)",
    "from torch.cuda import graph\ndef f(graph): graph(x)",
    "from torch.library import custom_op as op\nop = f\nop(x)",
    "from math import _foreach_mul_", "torch.nn._foreach_add_(x)",
    "alias = torch.cuda.graph", "getattr(torch, '_foreach_add_')",
    "import os", "import subprocess", "from torch.fx import sys", "torch.ops.load_library(path)",
])
def test_runtime_authority_rejects_ambiguous_or_forbidden_operations(code):
    with pytest.raises(ValueError):
        _guard("", f"import torch\n{code}", allow_runtime_tuning=True)


@pytest.mark.skipif(torch is None, reason="requires PyTorch")
@pytest.mark.parametrize("options", [
    {"temperature": 0.0}, {"temperature": -1.0}, {"temperature": 0.7},
    {"top_k": 2}, {"top_p": 0.6}, {"top_k": 3, "top_p": 0.9, "temperature": 1.5},
])
def test_deterministic_sample_from_logits(options):
    logits = torch.tensor([[2.0, 3.0, 1.0, -1.0]]).repeat(64, 1)
    sample = bench_driver.deterministic_sample_from_logits
    before = torch.random.get_rng_state()
    ids = sample(logits, torch.Generator().manual_seed(13), **options)
    assert torch.equal(ids, sample(logits, torch.Generator().manual_seed(13), **options))
    assert torch.equal(before, torch.random.get_rng_state())
    assert ids.shape == (64,)
    if options.get("temperature", 1.0) <= 0 or options.get("top_p") == 0.6:
        assert torch.equal(ids, logits.argmax(dim=-1))
    if options.get("top_k") == 2:
        assert set(ids.tolist()) == {0, 1}
    if options == {"temperature": 0.7}:
        expected = torch.multinomial((logits / 0.7).softmax(-1), 1, generator=torch.Generator().manual_seed(13))
        assert torch.equal(ids, expected.squeeze(-1))


@pytest.mark.skipif(torch is None, reason="requires PyTorch")
def test_external_rollout_samples_active_rows_and_protects_workload():
    args = SimpleNamespace(pipeline=None, seed=17, max_completion_length=2)
    trainer = SimpleNamespace(
        accelerator=SimpleNamespace(device="cpu", process_index=0), args=args,
        model=SimpleNamespace(config=SimpleNamespace(vocab_size=3)), rollout_func=None,
        temperature=1.0, top_p=1.0, top_k=1, eos_token_ids=[2],
        _tokenize_prompts=lambda prompts: ([[7], [4, 5]], None, {}),
    )
    seen = []

    def logits(prefixes):
        seen.append(prefixes)
        return torch.tensor([[0., 1., 2.] if row == (7,) else [0., 2., 1.] for row in prefixes])

    def build(trainer, options):
        assert options.pipeline and options is not args
        return logits

    pipeline = SimpleNamespace(prepare_trainer=grpo_pipeline.prepare_trainer, build_rollout_logits_fn=build)
    bench_driver._prepare_grpo_trainer(trainer, args, pipeline, args)
    assert trainer.rollout_func is None
    args.pipeline = "candidate"
    bench_driver._prepare_grpo_trainer(trainer, args, grpo_pipeline, args)
    assert trainer.rollout_func is None
    bench_driver._prepare_grpo_trainer(trainer, args, pipeline, args)
    result = trainer.rollout_func(["a", "bb"], trainer)
    assert seen == [((7,), (4, 5)), ((4, 5, 1),)]
    assert result == dict(prompt_ids=[[7], [4, 5]], completion_ids=[[2], [1, 1]], logprobs=[[0.], [0., 0.]])
    pipeline.build_rollout_logits_fn = lambda t, a: lambda rows: torch.tensor([1, 2])
    bench_driver._prepare_grpo_trainer(trainer, args, pipeline, args)
    with pytest.raises(ValueError, match="rollout logits"):
        trainer.rollout_func(["a", "bb"], trainer)
    pipeline.build_rollout_logits_fn = lambda t, a: t.eos_token_ids.clear()
    with pytest.raises(ValueError, match="frozen GRPO workload"):
        bench_driver._prepare_grpo_trainer(trainer, args, pipeline, args)
