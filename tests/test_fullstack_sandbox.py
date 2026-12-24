"""Offline regression coverage for GRPO hooks and private multi-package overlays."""

import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent_framework.live_telemetry import LiveInspector
from agent_framework.pilots import source_overlay, unified_loop, worker_launch
from agent_framework.pilots.adapters.open_eval import SFT, Serving
from agent_framework.pilots.eval_pipelines import grpo_pipeline
from agent_framework.pilots.grpo_loop import adapter, bench_driver, evaluator, loop
from agent_framework.pilots.kernel_loop.materialize import _guard

TRAINER = "trl/trainer/grpo_trainer.py"
MODEL = "transformers/models/model.py"
ENGINE = "vllm/engine.py"
PIPELINE = "_pipeline/grpo_pipeline.py"
KERNEL = "transformers/_myinfra_kernels/fused.py"
INIT = "transformers/_myinfra_kernels/__init__.py"


def write(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def tree_hashes(root):
    return {p.relative_to(root): digest(p) for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def stack(tmp_path):
    host = tmp_path.resolve() / "host"
    repo, site = host / "checkout", host / "site"
    for directory in (repo / "trl", site / "transformers", site / "vllm"):
        write(directory / "__init__.py")
    write(repo / TRAINER, "tile = 1\n")
    write(site / MODEL, "def forward(x):\n    return x * 1\n")
    write(site / ENGINE, "chunk = 1\n")
    hook = write(host / "hooks/grpo_pipeline.py", Path(grpo_pipeline.__file__).read_text())
    packages = {name: site / name for name in ("transformers", "vllm")}
    return repo, dict(extra_sources={PIPELINE: hook}, extra_packages=packages)


def prepare_edit(code):
    original = inspect.getsource(grpo_pipeline.prepare_trainer)
    return dict(old=original, new=original.replace("return None", code))


def proposal():
    return dict(name="fuse", file_edits={
        TRAINER: [dict(old="tile = 1", new="tile = 2")],
        MODEL: [dict(old="return x * 1", new="from .._myinfra_kernels.fused import fused\n    return fused(x)")],
        PIPELINE: [prepare_edit("import torch\n    trainer.model = torch.compile(trainer.model)")],
    }, new_files={KERNEL: "def fused(x): return x"})


def apply(stack, dest, patch_data):
    repo, options = stack
    source_overlay.apply_overlay(repo, patch_data, dest, [TRAINER], package_name="trl",
                                 allow_package_edits=True, **options)


def test_discovery_uses_isolated_interpreter_and_ignores_cwd(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    write(tmp_path / "only_in_cwd/__init__.py", "raise RuntimeError()")
    discover = worker_launch.discover_installed_package
    assert discover(sys.executable, "json", tmp_path) == Path(json.__file__).resolve().parent
    assert discover(sys.executable, "only_in_cwd", tmp_path) is None
    with patch.object(subprocess, "check_output") as probe:
        for name in ("", "a.b", "../trl", "a-b", None):
            assert discover(sys.executable, name) is None
        probe.assert_not_called()
        probe.side_effect = subprocess.TimeoutExpired("probe", 30)
        assert discover(sys.executable, "trl") is None


def test_discovery_rejects_invalid_and_linked_origins(tmp_path):
    site = tmp_path.resolve() / "site"
    init = write(site / "trl/__init__.py", "raise RuntimeError()")
    alias = tmp_path / "alias"
    alias.symlink_to(site, target_is_directory=True)
    linked_package = site / "other/trl"
    linked_package.parent.mkdir()
    linked_package.symlink_to(init.parent, target_is_directory=True)
    linked_init = site / "third/trl/__init__.py"
    linked_init.parent.mkdir(parents=True)
    linked_init.symlink_to(init)
    with patch.object(subprocess, "check_output", return_value=f"{init}\n") as probe:
        assert worker_launch.discover_installed_package("python", "trl") == init.parent
        assert probe.call_args.args[0][1:4] == ["-I", "-B", "-c"]
        assert "PYTHONPATH" not in probe.call_args.kwargs["env"]
        for origin in ("", "trl/__init__.py", site / "missing/trl/__init__.py", write(site / "trl.py"),
                       write(site / "other/__init__.py"), f"{init}\n{init}", linked_init,
                       linked_package / "__init__.py", alias / "trl/__init__.py"):
            probe.return_value = str(origin)
            assert worker_launch.discover_installed_package("python", "trl") is None, origin


def test_catalog_keeps_primary_budget_and_balances_companions(stack):
    repo, options = stack
    for i in range(180):
        write(repo / f"trl/trainer/file{i:03}.py")
    for package in options["extra_packages"].values():
        for i in range(70):
            write(package / f"bulk/module{i:03}.py")
        for directory in ("attention", "models/qwen", "other/deep"):
            write(package / directory / "op.py")

    def scope(**kwargs):
        return source_overlay.SourceScope(repo, "trl", [TRAINER], restricted=False,
                                          extra_sources=options["extra_sources"], **kwargs)

    primary = scope(extra_packages={}).package_files
    assert primary == scope().package_files
    assert primary[:2] == [TRAINER, PIPELINE]
    assert len(set(primary)) == len(primary) == 160
    full = scope(extra_packages=options["extra_packages"])
    assert full.package_files[:160] == primary
    for package in ("transformers", "vllm"):
        names = [n for n in full.package_files if n.startswith(package + "/")]
        assert len(set(names)) == len(names) == 48
        for directory in ("attention", "models/qwen", "other/deep"):
            assert f"{package}/{directory}/op.py" in names[:6]
    branch = dict(focus=MODEL, instructions="inspect", hypothesis="fuse")
    inputs = full.optimizer_inputs(repo, {}, branch)
    assert inputs["target_files"] == [MODEL, TRAINER]
    assert inputs["extra_packages"] == ["transformers", "vllm"]
    assert inputs["allowed_new_file_prefixes"] == [
        f"{name}/_myinfra_kernels/" for name in ("trl", "transformers", "vllm")]
    restricted = source_overlay.SourceScope(repo, "trl", [TRAINER], restricted=True, **options)
    assert restricted.optimizer_inputs(repo, {}, branch) == dict(
        package_name="trl", package_files=[TRAINER], target_files=[TRAINER])


def test_lazy_copy_inheritance_merge_and_host_immutability(stack, tmp_path):
    repo, options = stack
    host = repo.parent
    before = tree_hashes(host)
    left, right, child, merged = (tmp_path / name for name in ("left", "right", "child", "merged"))
    apply(stack, left, proposal())
    assert (left / TRAINER).read_text() == "tile = 2\n"
    assert "return fused(x)" in (left / MODEL).read_text()
    assert "torch.compile" in (left / PIPELINE).read_text()
    assert (left / INIT).read_bytes() == b""
    assert (left / KERNEL).read_text() == proposal()["new_files"][KERNEL]
    assert not (left / "vllm").exists()
    assert not (left / "transformers/__init__.py").samefile(host / "site/transformers/__init__.py")
    source_overlay._write_overlay(left, child, "trl", options["extra_sources"], {TRAINER: "tile = 3\n"},
                                  extra_packages=options["extra_packages"])
    for name in (MODEL, PIPELINE, INIT, KERNEL):
        assert (child / name).read_bytes() == (left / name).read_bytes()
    assert not (child / "vllm").exists()
    assert (left / TRAINER).read_text() == "tile = 2\n"

    apply(stack, right, dict(name="chunk", file_edits={ENGINE: [dict(old="1", new="2")]}))
    assert not (right / "transformers").exists()
    source_overlay.merge_overlays(repo, left, right, merged, package_name="trl", **options)
    assert (merged / ENGINE).read_bytes() == (right / ENGINE).read_bytes()
    for name in (TRAINER, MODEL, PIPELINE, INIT, KERNEL):
        assert (merged / name).read_bytes() == (left / name).read_bytes()
    assert tree_hashes(host) == before


def test_sixteen_file_limit_includes_kernel_additions(stack, tmp_path):
    repo, options = stack
    additions = {f"transformers/_myinfra_kernels/k{i}.py": "tile = 4" for i in range(16)}
    change = dict(name="kernels", new_files=additions)
    apply(stack, tmp_path / "ok", change)
    additions["trl/_myinfra_kernels/last.py"] = "tile = 5"
    with pytest.raises(ValueError, match="max_files=16"):
        apply(stack, tmp_path / "bad", change)
    with pytest.raises(ValueError, match="max_files=16"):
        loop.apply_overlay(repo, loop.GrpoProposal(**change), tmp_path / "bad", **options)
    assert not (tmp_path / "bad").exists()


def test_multi_package_replay_patch_applies_to_exact_input(stack, tmp_path):
    repo, options = stack
    root = tmp_path / "A1"
    overlay = root / "overlay"
    change = proposal()
    apply(stack, overlay, change)
    write(root / "proposal.json", json.dumps(change))
    node = dict(node_id="A1", task_id="grpo", parent_ids=["base"], layer="L3", round=1, wave=1)
    unified_loop._write_replay_step(root, SimpleNamespace(source_root=repo), node, overlay, {"base": repo},
                                    change, "trl", **options)
    step = json.loads((root / "replay_step.json").read_bytes())
    assert step["schema"] == "myinfra-replay-step/v1"
    assert {k: step[k] for k in node} == node
    assert step["proposal_sha256"] == digest(root / "proposal.json")
    names = {TRAINER, MODEL, PIPELINE, INIT, KERNEL}
    assert step["modified_files"] == sorted(names)
    replay = shutil.copytree(repo, tmp_path / "replay")
    shutil.copytree(options["extra_packages"]["transformers"], replay / "transformers")
    write(replay / PIPELINE, options["extra_sources"][PIPELINE].read_text())
    assert step["files"] == {name: dict(before_sha256=digest(replay / name), after_sha256=digest(overlay / name))
                             for name in names}
    subprocess.run(["git", "apply", root / "patch.diff"], cwd=replay, check=True, capture_output=True)
    assert tree_hashes(replay) == tree_hashes(overlay)


def test_default_and_custom_grpo_hooks(stack, tmp_path):
    repo, options = stack
    args = SimpleNamespace(optim="adafactor", use_vllm=False)
    default = bench_driver._load_pipeline()
    assert default.runtime_options(args) == {}
    assert default.grpo_config_overrides(args) == {}
    assert default.prepare_trainer(None, args) is None
    runtime = dict(allow_tf32=True, deterministic=False, cudnn_benchmark=True, sdpa_backends=["flash", "math"])
    overrides = dict(optim="adamw_torch", torch_compile=True, use_vllm=True,
                     generation_kwargs=dict(use_cache=True, cache_implementation="static"))
    original = options["extra_sources"][PIPELINE].read_text()
    custom = original.replace("return {}", f"return {runtime!r}", 1).replace("return {}", f"return {overrides!r}")
    change = loop.GrpoProposal("tune", PIPELINE, [dict(old=original, new=custom)])
    path = loop.apply_overlay(repo, change, tmp_path / "custom", **options)
    candidate = bench_driver._load_pipeline(path)
    torch = MagicMock()
    assert bench_driver._apply_runtime_options(torch, candidate.runtime_options(args)) is False
    torch.use_deterministic_algorithms.assert_called_once_with(False)
    assert torch.backends.cuda.matmul.allow_tf32 is torch.backends.cudnn.allow_tf32 is True
    assert torch.backends.cudnn.benchmark is True
    torch.backends.cuda.enable_flash_sdp.assert_called_once_with(True)
    torch.backends.cuda.enable_math_sdp.assert_called_once_with(True)
    torch.backends.cuda.enable_mem_efficient_sdp.assert_called_once_with(False)
    assert bench_driver._validate_grpo_config_overrides(candidate.grpo_config_overrides(args)) == overrides


@pytest.mark.parametrize("options", [
    None, {"seed": 1}, {"allow_tf32": 1}, {"deterministic": "no"}, {"cudnn_benchmark": None},
    {"sdpa_backends": []}, {"sdpa_backends": ["other"]}, {"unknown": True},
])
def test_invalid_runtime_options_fail_before_changing_torch(options):
    torch = MagicMock()
    with pytest.raises(ValueError):
        bench_driver._apply_runtime_options(torch, options)
    torch.use_deterministic_algorithms.assert_not_called()


@pytest.mark.parametrize("key", [
    "max_steps", "per_device_train_batch_size", "gradient_accumulation_steps", "num_generations",
    "max_prompt_length", "max_completion_length", "beta", "seed", "data_seed", "temperature",
    "top_p", "reward_funcs", "model_init_kwargs", "fp16", "bf16", "learning_rate", "unknown_option",
])
def test_workload_and_unknown_keys_are_frozen(key):
    with pytest.raises(ValueError, match="frozen or unknown"):
        bench_driver._validate_grpo_config_overrides({"torch_compile": True, key: 1})


@pytest.mark.parametrize("key", [
    "max_new_tokens", "max_length", "min_new_tokens", "do_sample", "temperature", "top_p", "top_k",
    "num_return_sequences", "num_beams", "eos_token_id", "stopping_criteria", "logits_processor", "unknown",
])
def test_generation_options_do_not_change_sampling_or_lengths(key):
    with pytest.raises(ValueError, match="generation_kwargs"):
        bench_driver._validate_grpo_config_overrides({"generation_kwargs": {"use_cache": True, key: 1}})


def test_grpo_runtime_tuning_and_cross_package_imports(stack, tmp_path):
    repo, options = stack
    code = """import torch
    from torch.nn.attention import sdpa_kernel, SDPBackend
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.use_deterministic_algorithms(True)
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    with torch.backends.cuda.sdp_kernel(enable_flash=True), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        trainer.model = torch.compile(trainer.model)"""
    change = proposal()
    change["file_edits"][PIPELINE] = [prepare_edit(code)]
    imports = "from transformers.models.model import forward\nfrom vllm.engine import chunk\nimport torch._dynamo"
    change["file_edits"][TRAINER] = [dict(old="tile = 1", new=f"{imports}\ntile = 2")]
    dest = tmp_path / "grpo"
    loop.apply_overlay(repo, loop.GrpoProposal(**change), dest, **options)
    assert code in (dest / PIPELINE).read_text()
    assert imports in (dest / TRAINER).read_text()
    assert not (dest / "vllm").exists()
    with pytest.raises(ValueError, match="outside"):
        loop.GrpoExecutionAdapter.apply_proposal(repo, change, tmp_path / "restricted", [TRAINER],
                                                  allow_package_edits=False, **options)


@pytest.mark.parametrize("code", [
    "import os", "import sys", "import subprocess", "from transformers import judge_results",
    "import trl.JudgeHelper", "from vllm._myinfra_judge import result", "import agent_framework",
    "from ...outside import helper", "judge_score()", "getattr(torch, 'os')", "getattr(torch, 'compile')",
    "torch.use_deterministic_algorithms(False)", "from torch import use_deterministic_algorithms as change",
    "getattr(torch, 'use_deterministic_algorithms')", "torch.set_deterministic_debug_mode(0)",
    "torch._C._set_deterministic_algorithms(False)", "torch.cuda.Stream()", "torch.cuda.CUDAGraph()",
    "torch.cuda.empty_cache()", "torch.cuda.synchronize()", "other.backends.cuda.matmul.allow_tf32 = True",
    "torch.compile(model)", "torch.backends.cuda.matmul.allow_tf32 = True", "torch.backends.cuda.sdp_kernel()",
    "torch.nn.attention.sdpa_kernel(x)", "from torch.nn.attention import sdpa_kernel as kernel",
    "other.sdpa_kernel(x)",
])
def test_grpo_rejects_unapproved_operations_in_kernels(stack, tmp_path, code):
    repo, options = stack
    change = loop.GrpoProposal("invalid", new_files={KERNEL: f"import torch\n{code}\n"})
    with pytest.raises(ValueError):
        loop.apply_overlay(repo, change, tmp_path / "bad", **options)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("operation", [
    "torch.compile(model)", "torch.backends.cudnn.allow_tf32 = True",
    "torch.nn.attention.sdpa_kernel(x)", "torch.use_deterministic_algorithms(False)",
])
def test_grpo_package_files_cannot_override_pipeline_settings(stack, tmp_path, operation):
    repo, options = stack
    code = "import torch\n" + operation
    for name, anchor, replacement in ((TRAINER, "tile = 1", code),
                                      (MODEL, "return x * 1", "import torch\n    " + operation)):
        change = loop.GrpoProposal("bad", name, [dict(old=anchor, new=replacement)])
        with pytest.raises(ValueError, match="unsafe call target|unsupported symbol"):
            loop.apply_overlay(repo, change, tmp_path / "bad", **options)


def test_pipeline_permissions_cannot_be_used_from_other_paths():
    code = "import torch\ntorch.use_deterministic_algorithms(False)"
    for name in (TRAINER, MODEL, "_pipeline/../trl/hidden.py"):
        with pytest.raises(ValueError):
            _guard("", code, allow_runtime_tuning=True, is_pipeline=True, source_rel_path=name)
    for unsafe in ("import os", "import subprocess", "import sys", "import numpy as torch\ntorch.cuda.synchronize()"):
        with pytest.raises(ValueError):
            _guard("", unsafe, allow_runtime_tuning=True, is_pipeline=True, source_rel_path=PIPELINE)


def test_traversal_shadowing_and_symlinks_cannot_escape(stack, tmp_path):
    repo, options = stack
    transformers = options["extra_packages"]["transformers"]
    other = write(tmp_path / "private/data.py", "tile = 1\n")
    (transformers / "link.py").symlink_to(other)
    (repo / "trl/link").symlink_to(other.parent, target_is_directory=True)
    (transformers / "_myinfra_kernels").symlink_to(other.parent, target_is_directory=True)
    write(transformers / "judge_internal.py", "tile = 1\n")
    write(repo / "trl/judge/data.py", "tile = 1\n")
    for name in ("transformers/link.py", "trl/link/data.py", "transformers/judge_internal.py",
                 "trl/judge/data.py", "trl/../" + TRAINER, "_pipeline/../" + TRAINER, str(other)):
        with pytest.raises(ValueError):
            apply(stack, tmp_path / "bad", dict(name="bad", file_edits={name: [dict(old="1", new="2")]}))
    with pytest.raises(ValueError):
        apply(stack, tmp_path / "bad", dict(name="new", new_files={KERNEL: "tile = 2"}))
    with pytest.raises(ValueError):
        source_overlay._write_overlay(repo, tmp_path / "bad", "trl", {}, {"trl/link/data.py": "tile = 2"})
    alias = tmp_path / "alias"
    alias.symlink_to(other.parent, target_is_directory=True)
    with pytest.raises(ValueError):
        apply(stack, alias / "output", dict(name="bad", file_edits={TRAINER: [dict(old="1", new="2")]}))
    assert other.read_text() == "tile = 1\n"
    assert list(other.parent.iterdir()) == [other]
    for name in ("transformers/__init__.py", PIPELINE):
        shadow = write(repo / name, "raise RuntimeError()")
        with pytest.raises(ValueError, match="shadows"):
            source_overlay.SourceScope(repo, "trl", [TRAINER], restricted=False, **options)
        shadow.unlink()
        shadow.parent.rmdir()


def test_live_inspector_distinguishes_base_candidate_and_untouched_packages(stack, tmp_path):
    repo, options = stack
    run = tmp_path / "work"
    overlay = run / "A1/overlay"
    apply(stack, overlay, proposal())
    inspector = LiveInspector(repo, "trl", work_dir=run, **options)
    read = inspector.query_source_window
    assert "return x * 1" in read(MODEL, node_id="base", symbol="forward")["text"]
    assert "return fused(x)" in read(MODEL, node_id="A1", symbol="forward")["text"]
    assert "return x" in read(KERNEL, node_id="A1")["text"]
    assert "torch.compile" in read(PIPELINE, node_id="A1")["text"]
    assert read(ENGINE, node_id="A1")["text"] == read(ENGINE, node_id="base")["text"]
    (overlay / MODEL).unlink()
    with pytest.raises(ValueError):
        read(MODEL, node_id="A1")
    (overlay / MODEL).symlink_to(repo / TRAINER)
    with pytest.raises(ValueError):
        read(MODEL, node_id="A1")
    with pytest.raises(ValueError):
        LiveInspector(repo, "trl", allowed_files=[TRAINER], **options).query_source_window(MODEL)


def test_resume_grpo_parent_without_pipeline_or_companions(stack, tmp_path):
    repo, options = stack
    prev, work = tmp_path / "old", tmp_path / "new"
    legacy = shutil.copytree(repo, prev / "round_01/overlay")
    write(legacy / TRAINER, "tile = 8\n")

    def receipt(rate):
        return dict(status="PASS", speedup=rate, overall_speedup=rate, metric_basis="overall",
                    overall_valid=True, kernel="auto", device="cuda:0", correctness_ok=True, reasons=[])

    row = dict(task_id="grpo", node_id="A1", parent_id="base", parent_ids=["base"], artifact_root="round_01",
               round=1, wave=1, layer="L2", status="PASS", speedup=1.1, promoted=True, files=[TRAINER],
               stage1_screen=receipt(1.1), stage2_realistic=receipt(1.1), reasons=[])
    write(prev / "journal.jsonl", json.dumps(row) + "\n")
    original = tree_hashes(prev)
    spec = loop.GrpoWorkloadSpec("model", "train", str(repo), sys.executable, devices=("0",), mode="grpo-trainer")
    execution = loop.GrpoExecutionAdapter(spec, work, tmp_path)
    decision = dict(action="branch", parent_id="A1", reason="resume", branches=[
        dict(focus=MODEL, hypothesis="fuse", instructions="try")])
    change = proposal()
    change["file_edits"].pop(TRAINER)
    with (patch.object(adapter, "discover_companions", return_value=options["extra_packages"]),
          patch.object(execution, "baseline", return_value=None),
          patch.object(unified_loop, "complete_with_retry", return_value=json.dumps(decision)) as director,
          patch.object(loop, "complete_with_retry", return_value=json.dumps(change)) as optimizer):
        result = unified_loop.run_unified_loop(
            spec, work, tmp_path, adapter=execution, resume_from=prev, max_rounds=1, branches_per_wave=1,
            snapshot_fn=lambda *args, **kwargs: {}, measure_fn=lambda *args: receipt(1.3))
    assert result["resumed_from"]["best_node_id"] == "A1"
    assert result["best_node_id"] == "B1", result["history"][-1]
    plan = json.loads(director.call_args.args[1].splitlines()[-1])
    assert plan["environment_packages"] == ["transformers", "vllm"]
    context = json.loads(optimizer.call_args.args[1].splitlines()[-1])
    assert context["parent_id"] == "A1"
    assert context["extra_packages"] == ["transformers", "vllm"]
    assert context["environment_packages"] == plan["environment_packages"]
    assert context["sources"][TRAINER] == "tile = 8\n"
    assert "return x * 1" in context["sources"][MODEL]
    assert "def prepare_trainer" in context["sources"][PIPELINE]
    child = work / "round_02/overlay"
    assert (child / TRAINER).read_text() == "tile = 8\n"
    assert (child / INIT).is_file() and (child / KERNEL).is_file()
    assert "torch.compile" in (child / PIPELINE).read_text()
    assert not (child / "vllm").exists()
    assert tree_hashes(prev) == original


@pytest.mark.parametrize("task", ["grpo", "sft", "serving"])
def test_isolated_driver_mounts_only_untouched_packages_readonly(stack, tmp_path, task, monkeypatch):
    repo, options = stack
    packages = options["extra_packages"]
    transformers, vllm = packages["transformers"], packages["vllm"]
    model = write(tmp_path / "model.bin")
    data = write(tmp_path / "data.jsonl")
    overlay = tmp_path / "candidate"
    monkeypatch.setenv("MYINFRA_EXECUTION_MODE", "isolated")
    monkeypatch.setattr(worker_launch, "_gpu_inventory", lambda: [("GPU-abc", "0")])

    def discover(python, *, exclude, work_dir=None):
        return {name: root for name, root in packages.items() if name not in exclude}

    monkeypatch.setattr(worker_launch, "discover_environment_packages", discover)
    if task == "grpo":
        apply(stack, overlay, proposal())
        spec = evaluator.GrpoWorkloadSpec(str(model), str(data), str(repo), sys.executable,
                                          devices=("0",), mode="grpo-trainer", use_vllm=False)
        run = evaluator.run_trl_subprocess
    else:
        driver = SFT() if task == "sft" else Serving()
        write(repo / driver.default_targets[0])
        write(overlay / driver.default_targets[0])
        shutil.copytree(transformers, overlay / "transformers")
        spec = driver.spec_type(repo, data, model)
        run = driver.run_arm

    for arm, private in (("baseline", None), ("candidate-arm", overlay)):
        work = tmp_path / arm
        # Exercise the production launcher right up to the Linux process boundary.
        with patch.object(subprocess, "run", side_effect=StopIteration) as launch, pytest.raises(StopIteration):
            run(spec, work, private)
        cmd = launch.call_args.args[0]
        paths = launch.call_args.kwargs["env"]["PYTHONPATH"].split(os.pathsep)
        assert cmd[0] == "bwrap"
        assert {"--unshare-net", "--unshare-pid", "--unshare-ipc"} <= set(cmd)
        readonly = {Path(cmd[i + 1]) for i, flag in enumerate(cmd) if flag == "--ro-bind"}
        writable = {Path(cmd[i + 1]) for i, flag in enumerate(cmd) if flag == "--bind"}
        assert (private or repo) in readonly
        assert paths[0] == str(private or repo)
        assert (transformers in readonly) == (private is None)
        assert (vllm in readonly) == (task != "serving")
        assert transformers.parent not in readonly
        assert work in writable and writable.isdisjoint({repo, overlay, transformers, vllm, model, data})
        if task == "grpo":
            assert "--use-vllm" not in cmd
            assert ("--pipeline" in cmd) == (private is not None)
            if private:
                assert cmd[cmd.index("--pipeline") + 1] == str(private / PIPELINE)


def test_mount_rejects_worker_overlap_and_unsafe_private_package(stack, tmp_path):
    repo, options = stack
    work = tmp_path / "work"
    nested = write(work / "vllm/__init__.py").parent
    with pytest.raises(ValueError, match="writable worker"):
        worker_launch.companion_mounts(work, None, nested)
    with pytest.raises(ValueError, match="unsafe"):
        worker_launch.launch_command([sys.executable], work, {}, devices=(), readonly=[nested], restricted=True)
    package = options["extra_packages"]["transformers"]
    (repo / "transformers").symlink_to(package, target_is_directory=True)
    with pytest.raises(ValueError, match="companion overlay"):
        worker_launch.companion_mounts(work, repo, package)


def test_worker_accepts_legacy_overlay_but_rejects_linked_code(stack, tmp_path):
    repo, options = stack
    name = "grpo_pipeline.py"
    assert worker_launch.worker_overlay(repo, name) == (repo, None)
    alias = tmp_path / "overlay"
    alias.symlink_to(repo, target_is_directory=True)
    with pytest.raises(ValueError, match="overlay"):
        worker_launch.worker_overlay(alias, name)
    (repo / "_pipeline").mkdir()
    (repo / PIPELINE).symlink_to(options["extra_sources"][PIPELINE])
    with pytest.raises(ValueError, match="pipeline"):
        worker_launch.worker_overlay(repo, name)


def test_baseline_settings_are_preserved_but_cannot_be_repurposed():
    existing = "import torch\ntorch.backends.cuda.matmul.allow_tf32 = False\ntile = 1\n"
    options = dict(allowed_package="trl", source_rel_path=TRAINER, allow_runtime_tuning=True)
    _guard(existing, existing.replace("tile = 1", "tile = 2"), **options)
    with pytest.raises(ValueError, match="allow_tf32|unsupported symbol"):
        _guard(existing, existing.replace("False", "True"), **options)
    # Other pilots retain their established runtime permissions.
    _guard("", existing + "torch.compile(x)\ntorch.nn.attention.sdpa_kernel(x)",
           allowed_package="transformers", source_rel_path=MODEL, allow_runtime_tuning=True)
