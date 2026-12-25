"""CPU and mocked-device regressions for isolated builders and optional stage evidence."""

from contextlib import nullcontext
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import myinfra_native as native
from agent_framework import env_snapshot
from agent_framework.live_telemetry import LiveInspector
from agent_framework.pilots import worker_launch
from agent_framework.pilots.adapters.base import DriverAdapter
from agent_framework.pilots.adapters.open_eval import Serving, ServingWorkload, first_output_mismatch
from agent_framework.pilots.eval_drivers import profiler, vllm_serve_driver
from agent_framework.pilots.eval_drivers.common import driver_trace, training_stages
from agent_framework.pilots.grpo_loop import bench_driver as grpo_driver, evaluator as grpo
from agent_framework.pilots.kernel_loop.materialize import _guard
from agent_framework.pilots.stage_gate import validate_inspect_action


def test_stage_trace_accumulation_and_failure(tmp_path):
    trace = profiler.StageTracer()
    trace.record("eval_ms", 2)
    trace.set_meta("context", "test")
    with patch.object(profiler.time, "perf_counter", side_effect=[1, 2, 3, 4]):
        with pytest.raises(ArithmeticError):
            with trace.stage("outer_ms"), trace.stage("eval_ms"):
                raise ArithmeticError("private text")
    payload = trace.to_dict()
    assert payload == dict(context="test", outer_ms=3000, eval_ms=1002,
                           exception_stage="eval_ms", exception_type="ArithmeticError")
    path = profiler.write_stage_trace(tmp_path, payload)
    assert path == tmp_path / "stage_trace.json"
    assert json.loads(path.read_text()) == payload and path.stat().st_mode & 0o777 == 0o600
    with patch.object(profiler, "write_env_snapshot", side_effect=OSError):
        assert profiler.write_stage_trace(tmp_path, {}) == path
    assert json.loads(path.read_text()) == payload


def test_torch_profile_cpu_and_unavailable(monkeypatch):
    torch = pytest.importorskip("torch")
    result = profiler.profile_torch_step(lambda: torch.ones(16).sum().item(), "cpu", max_ops=3)
    assert 0 < len(result["top_cpu_ops"]) <= 3 and not result["top_cuda_ops"]
    assert result["top_cpu_ops"][0]["self_cpu_ms"] > 0
    assert result["sync_stalls"]["aten::_local_scalar_dense"]["count"] == 1
    assert result["host_or_launch_gap_pct"] + result["gpu_active_pct"] == 100
    assert profiler.profile_torch_step(lambda: 1 / 0, "cpu") == {}
    monkeypatch.setitem(sys.modules, "torch", None)
    assert profiler.profile_torch_step(lambda: None) == {}
    assert profiler.capture_memory_breakdown() == profiler.capture_memory_breakdown("cpu")


def test_cuda_profile_and_memory_estimates(monkeypatch):
    mib = 2**20
    cuda = Mock(is_available=lambda: True, memory_allocated=lambda _: 3 * mib,
                memory_reserved=lambda _: 4 * mib, max_memory_allocated=lambda _: 4 * mib,
                mem_get_info=lambda _: (6 * mib, 10 * mib))
    events = [
        SimpleNamespace(key="cudaStreamSynchronize", count=2, self_cpu_time_total=700, self_device_time_total=0),
        SimpleNamespace(key="aten::mm", count=1, self_cpu_time_total=20, self_device_time_total=4000),
        SimpleNamespace(key="aten::copy_", count=1, self_cpu_time_total=5, self_cuda_time_total=2000),
        SimpleNamespace(key="tiny", count=2, self_cpu_time_total=40, self_device_time_total=4),
    ]
    create = Mock(return_value=nullcontext(SimpleNamespace(key_averages=lambda: events)))
    api = SimpleNamespace(ProfilerActivity=SimpleNamespace(CPU="cpu", CUDA="cuda"), profile=create)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, profiler=api))
    assert profiler.capture_memory_breakdown(0) == dict(allocated_mib=3, reserved_mib=4, max_allocated_mib=4,
                                                       fragmentation_ratio=.25, free_mib=6, total_mib=10)
    cuda.synchronize.assert_not_called()
    with patch.object(profiler.time, "perf_counter", side_effect=[0, .001]):
        result = profiler.profile_torch_step(lambda: None, device="cuda:0")
    create.assert_called_once_with(activities=["cpu", "cuda"])
    assert result["gpu_active_pct"] == 100 and result["host_or_launch_gap_pct"] == 0
    assert [r["roofline_tag"] for r in result["top_cuda_ops"]] == ["compute_bound", "memory_bound", "launch_bound"]
    assert result["sync_stalls"]["cudaStreamSynchronize"] == {"count": 2, "ms": .7}
    assert result["top_cpu_ops"][0]["name"] == "cudaStreamSynchronize"


def test_stage_inspection_of_real_arm_layout(tmp_path):
    work = tmp_path.resolve()
    node = work / "round_01"
    stage = node / "stage2_realistic"
    op_profile = dict(top_cuda_ops=[dict(name="mm", roofline_tag="compute_bound")],
                      top_cpu_ops=[], sync_stalls={"cudaDeviceSynchronize": dict(count=1, ms=2)})
    profiler.write_stage_trace(work / "baseline_profile", dict(op_profile=op_profile))
    for folder in ("baseline", "candidate", "rollback"):
        profiler.write_stage_trace(stage / folder, dict(generate_ms=30, steps=[dict(step=1)],
                                   memory_breakdown_mib=dict(allocated_mib=4),
                                   exception_stage="generate" if folder == "candidate" else None))
    (stage / "candidate/driver_rank0.log").write_text("myinfra_native nvcc error in /secret/private\nfailed")
    (stage / "baseline/stderr.log").symlink_to(stage / "candidate/driver_rank0.log")
    info = dict(step=2, metric="loss_curve", b1=1., c=2., b2=1.)
    env_snapshot.write_env_snapshot(stage / "raw_verdict.json", dict(first_divergent_step=info))
    inspector = LiveInspector(work, "pkg", work_dir=work,
                              history_provider=lambda: [dict(node_id="A1", artifact_root=node.name)])
    response, = inspector.execute_queries([dict(tool="query_stage_breakdown", node_id="A1")])
    result = response["result"]
    assert result["stage"] == "stage2_realistic" and result["first_divergent_step"] == info
    assert result["arms"]["baseline_profile"]["op_profile"] == op_profile
    assert result["arms"]["c"]["exception_stage"] == "generate"
    assert "nvcc error" in result["arms"]["c"]["native_build_stderr_tail"]
    assert "native_build_stderr_tail" not in result["arms"]["b1"]
    assert "/secret" not in json.dumps(result)
    profile = inspector.query_memory_compute_profile("A1")
    assert set(profile["native_toolchains"]) == {"gcc", "g++", "nvcc", "rustc", "ninja"}
    assert profile["stage_trace"]["arms"]["b2"]["generate_ms"] == 30
    assert "steps" not in profile["stage_trace"]["arms"]["c"]
    assert inspector.query_stage_breakdown("base")["arms"]["baseline_profile"]["op_profile"] == op_profile


def test_inspect_package_scopes_and_links(tmp_path):
    base = tmp_path.resolve()
    repo, installed = base / "repo", base / "site/extension"
    for root in (repo / "primary", installed):
        (root / "layers").mkdir(parents=True)
        for file in ("__init__.py", "layers/ops.py", "layers/judge.py", "data.bin"):
            (root / file).touch()
        (root / "layers/escape.py").symlink_to(root / "__init__.py")
        (root / "redirect").symlink_to(root / "layers", target_is_directory=True)
    hook = base / "train.py"
    hook.touch()
    options = dict(extra_packages={"extension": installed}, extra_sources={"_pipeline/train.py": hook})
    inspector = LiveInspector(repo, "primary", **options)
    query = dict(tool="query_package_files", package="extension", prefix="layers/", pattern="*op*.py")
    assert inspector.execute_queries([query])[0]["result"]["files"] == ["extension/layers/ops.py"]
    assert inspector.query_package_files("primary")["files"] == ["primary/__init__.py", "primary/layers/ops.py"]
    assert inspector.query_package_files("extension", limit=1)["truncated"]
    assert inspector.query_package_files("_pipeline")["files"] == ["_pipeline/train.py"]
    scoped = LiveInspector(repo, "primary", allowed_files=["extension/layers/ops.py"], **options)
    assert scoped.query_package_files("extension")["files"] == ["extension/layers/ops.py"]
    assert not scoped.query_package_files("primary")["files"]
    for bad in (dict(package="../x"), dict(pattern="/tmp/*"), dict(prefix="../"), dict(limit=True),
                dict(limit=201), dict(limit=0), dict(node_id="A1")):
        with pytest.raises(ValueError):
            validate_inspect_action(dict(action="inspect", reason="test", queries=[dict(query, **bad)]))
    with pytest.raises(ValueError):
        inspector.query_package_files("agent_framework")
    installed.rename(base / "moved")
    installed.symlink_to(base / "moved", target_is_directory=True)
    with pytest.raises(ValueError):
        inspector.query_package_files("extension")


def test_stage_inspection_rejects_links_and_keeps_mismatch(tmp_path):
    work = tmp_path.resolve()
    node = work / "A1"
    trace = profiler.write_stage_trace(node / "c", {
        "diagnostic": dict(first_mismatch_request_id="7", first_mismatch_token_pos=0, expected_len=4, actual_len=4)
    })
    (node / "b1").symlink_to(node / "c", target_is_directory=True)
    (node / "b2").mkdir()
    (node / "b2/stage_trace.json").symlink_to(trace)
    inspector = LiveInspector(work, "pkg", work_dir=work)
    result = inspector.query_stage_breakdown("A1")
    assert set(result["arms"]) == {"c"}
    assert result["first_mismatch_request_id"] == "7"
    assert result["first_mismatch_token_pos"] == 0
    assert inspector.query_memory_compute_profile("A1")["stage_trace"]["expected_len"] == 4


def test_offline_rustup_and_cuda_mounts(tmp_path, monkeypatch):
    home = tmp_path.resolve()
    sysroot = home / ".rustup/toolchains/stable"
    proxy = home / ".cargo/bin/rustc"
    rustc = sysroot / "bin/rustc"
    cuda = home / "cuda"
    for path in (rustc, proxy, cuda / "bin/nvcc"):
        path.parent.mkdir(parents=True)
        path.touch(mode=0o700)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("MYINFRA_RUSTC_BIN", raising=False)
    monkeypatch.setattr(env_snapshot, "DEFAULT_CUDA_HOME", cuda)
    monkeypatch.setattr(worker_launch, "DEFAULT_CUDA_HOME", cuda)
    monkeypatch.setattr(worker_launch, "_runtime_dirs", lambda _: [])
    monkeypatch.setattr(env_snapshot.shutil, "which", lambda tool: None)
    sysroot_calls = []

    def probe(argv, **kwargs):
        if "--print" in argv:
            sysroot_calls.append(argv)
            assert kwargs["timeout"] == 5 and kwargs["env"]["RUSTUP_AUTO_INSTALL"] == "0"
            assert kwargs["env"]["RUSTUP_NO_UPDATE_CHECK"] == "1"
            return SimpleNamespace(stdout=str(sysroot) + "\n")
        return SimpleNamespace(stdout="rustc 1.90" if argv[0] == str(rustc) else "Cuda tools, release 12.8")

    monkeypatch.setattr(env_snapshot.subprocess, "run", probe)
    tools = env_snapshot.discover_native_toolchains()
    assert tools["rustc"] == dict(available=True, version="rustc 1.90")
    assert tools["nvcc"] == dict(available=True, version="12.8")
    assert tools["ninja"] == dict(available=False, version=None)
    env = {}
    cmd, _ = worker_launch.launch_command([sys.executable], home / "arm", env, devices=[], restricted=True)
    assert cmd[0] == "bwrap" and "--unshare-net" in cmd
    mounts = {Path(cmd[i+1]) for i, arg in enumerate(cmd) if arg == "--ro-bind"}
    assert {Path(__file__).resolve().parents[1] / "myinfra_native", sysroot, cuda} <= mounts
    assert mounts.isdisjoint((home, home / ".rustup", home / ".cargo"))
    assert env["MYINFRA_RUSTC_BIN"] == str(rustc) and env["CUDA_HOME"] == str(cuda)
    assert [tuple(c) for c in sysroot_calls] == [(str(proxy), "--print", "sysroot")]
    monkeypatch.setenv("MYINFRA_RUSTC_BIN", str(rustc))
    assert worker_launch.worker_environment()["MYINFRA_RUSTC_BIN"] == str(rustc)


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit"])
def test_symlinked_cuda_home_mount(tmp_path, monkeypatch, explicit):
    cuda = tmp_path.resolve() / "cuda-12.9"
    (cuda / "bin").mkdir(parents=True)
    (cuda / "bin/nvcc").touch(mode=0o700)
    link = tmp_path / "cuda"
    link.symlink_to(cuda, target_is_directory=True)
    monkeypatch.setattr(worker_launch, "DEFAULT_CUDA_HOME", tmp_path / "unused" if explicit else link)
    monkeypatch.setattr(worker_launch, "rust_toolchain", lambda _: None)
    env = {"CUDA_HOME": str(link)} if explicit else {}

    cmd, _ = worker_launch.launch_command([sys.executable], tmp_path / "arm", env, devices=[], restricted=True)
    mounts = {(cmd[i + 1], cmd[i + 2]) for i, arg in enumerate(cmd) if arg == "--ro-bind"}
    assert (str(cuda), str(cuda)) in mounts
    assert (str(cuda), str(link)) not in mounts
    assert env["CUDA_HOME"] == str(cuda)


@pytest.mark.parametrize("key", ["loss_curve", "grad_norms", "reward_curve", "cumulative_tokens"])
def test_grpo_first_divergent_step(key):
    spec = grpo.GrpoWorkloadSpec("", "", "", "", devices=(), mode="grpo-trainer", max_steps=3)
    baseline = grpo.GrpoMeasurement(100, 1, 10, 3, [1, 2, 3], 3, grad_norms=[1, 2, 3],
                                    reward_curve=[1, 2, 3], token_accounting={"cumulative_tokens": [1, 2, 3]})
    change = {key: [1, 1.5, 3]}
    if key == "cumulative_tokens":
        change = {"token_accounting": change}
    candidate = replace(baseline, tokens_per_s=120, **change)
    verdict = grpo.evaluate_grpo_bcb(spec, Mock(side_effect=[baseline, candidate, baseline]))
    assert verdict.first_divergent_step == dict(step=2, metric=key, b1=2, c=1.5, b2=2)
    assert verdict.status != "PASS"
    rollback = replace(baseline, reward_curve=[.5, 2, 3])
    verdict = grpo.evaluate_grpo_bcb(spec, Mock(side_effect=[baseline, candidate, rollback]))
    assert verdict.first_divergent_step == dict(step=1, metric="reward_curve", b1=1, c=1, b2=.5)
    assert grpo.evaluate_grpo_bcb(spec, lambda _: baseline).first_divergent_step is None


def test_grpo_traces_only_profile_baseline(tmp_path, monkeypatch):
    calls = []

    class Trainer:
        def __init__(self, **kwargs):
            self.model = SimpleNamespace(dtype="torch.float32")
            self.accelerator = SimpleNamespace(device="cuda:0", wait_for_everyone=lambda: None)
            self.state = SimpleNamespace(global_step=0, max_steps=2, log_history=[])

        def is_world_process_zero(self):
            return True

        def add_callback(self, callback):
            self.callback = callback

        def _generate_and_score_completions(self):
            self._calculate_rewards()

        def _calculate_rewards(self):
            calls.append(1)

        def training_step(self):
            self._generate_and_score_completions()

        def train(self):
            for step in (1, 2):
                self.callback.on_step_begin(None, self.state, None)
                self.training_step()
                self.state.global_step = step
                logs = dict(step=step, loss=1., grad_norm=.5, reward=.75, num_tokens=step * 10)
                self.state.log_history.append(logs)
                self.callback.on_log(None, self.state, None, logs)

    def profile(fn, device):
        try:
            fn()
        except Exception:
            return {}
        return dict(top_cpu_ops=[dict(name="aten::mm")])

    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    cuda = Mock(is_available=lambda: True, max_memory_allocated=lambda *args: 16 * 2**20)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, float32="torch.float32"))
    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(Dataset=SimpleNamespace(from_dict=dict)))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(TrainerCallback=object))
    monkeypatch.setitem(sys.modules, "trl", SimpleNamespace(GRPOConfig=SimpleNamespace, GRPOTrainer=Trainer,
                                                           __file__="trl.py"))
    monkeypatch.setattr(grpo_driver, "load_training_columns", lambda *args: {"prompt": ["text"]})
    profiler = Mock(side_effect=profile)
    monkeypatch.setattr(grpo_driver, "profile_torch_step", profiler)
    for arm in ("b1", "c", "b2", "baseline_profile"):
        args = grpo_driver.parse_args(["--mode", "grpo-trainer", "--out", str(tmp_path / arm / "metrics.json"),
                                       "--model-dir", "m", "--train-file", "t", "--dtype", "fp32", "--max-steps", "2"])
        result = grpo_driver.grpo_trainer(args)
        trace = json.loads((args.out.parent / "stage_trace.json").read_text())
        assert trace["steps"][0] == dict(step=1, loss=1., grad_norm=.5, reward=.75,
                                          step_wall_ms=1000 * result["step_wall_times_s"][0], peak_mem_mib=16.)
        assert trace["rollout_total_ms"] >= trace["reward_scoring_ms"] > 0
        assert trace["exception_stage"] is None
        assert ("op_profile" in trace) == (arm == "baseline_profile")
        assert profiler.call_count == int(arm == "baseline_profile")
    assert len(calls) == 8
    profiler.side_effect = lambda fn, device: {}
    grpo_driver.grpo_trainer(args)
    assert len(calls) == 10

    profiler.side_effect = profile
    monkeypatch.setattr(Trainer, "_calculate_rewards", Mock(side_effect=ValueError("scoring failed")))
    with pytest.raises(ValueError, match="scoring failed"):
        grpo_driver.grpo_trainer(args)
    trace = json.loads((args.out.parent / "stage_trace.json").read_text())
    assert trace["exception_stage"] == "reward_scoring_ms"
    Trainer._calculate_rewards.assert_called_once()


@pytest.mark.parametrize("different,status", [("c", "REJECT"), ("b2", "INVALID")])
def test_vllm_request_attribution(tmp_path, monkeypatch, different, status):
    serving = Serving()
    spec = ServingWorkload(tmp_path, tmp_path, tmp_path)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda _: None)))
    monkeypatch.setattr(vllm_serve_driver, "prompts", lambda root, tok, n: [[i] for i in range(n)])

    class FakeLogprob:
        def __init__(self, logprob):
            self.logprob = logprob

    class FakeEngine:
        def __init__(self, arm):
            self.arm = arm
            self.queue = []

        def add_request(self, key, prompt, params):
            self.queue.append((key, prompt["prompt_token_ids"]))

        def step(self):
            out = []
            for key, full in self.queue:
                lps = [None]
                for pos in range(1, len(full)):
                    tid = full[pos]
                    if self.arm == different and key.endswith("_0") and pos == 1:
                        lps.append({tid: FakeLogprob(-4.5), 99: FakeLogprob(-0.02),
                                    98: FakeLogprob(-3.8), 97: FakeLogprob(-4.2), 96: FakeLogprob(-4.4)})
                    else:
                        lps.append({tid: FakeLogprob(-0.05), 99: FakeLogprob(-3.5),
                                    98: FakeLogprob(-4.0), 97: FakeLogprob(-4.3), 96: FakeLogprob(-4.6)})
                out.append(SimpleNamespace(request_id=key, finished=True, prompt_logprobs=lps))
            self.queue.clear()
            return out

    monkeypatch.setattr(vllm_serve_driver, "build_engine", lambda pipeline, args: FakeEngine(args.out.parent.name))

    def replay(engine, params, prompts, limit):
        outputs = {str(i): [1, 2, 3] for i in reversed(range(len(prompts)))}
        if engine.arm == different and limit == 4:
            outputs["2"][1] = outputs["10"][0] = 9
        return outputs, (1.0 if engine.arm == "c" else 2.0), [5.] * len(prompts), [2.] * len(prompts)

    def run_arm(self, spec, work_dir, overlay, **kwargs):
        extra_cli = kwargs.get("extra_cli", ())
        ref = Path(extra_cli[extra_cli.index("--reference-outputs") + 1]) if "--reference-outputs" in extra_cli else None
        args = SimpleNamespace(device="cuda:0", stage=1, data=spec.data, model=spec.model,
                               out=work_dir / "metrics.json", reference_outputs=ref)
        row = vllm_serve_driver.run(args)
        assert "prefix" not in row["4"] and "digests" not in row["4"]
        return dict(row, device=args.device)

    monkeypatch.setattr(vllm_serve_driver, "replay", replay)
    monkeypatch.setattr(DriverAdapter, "run_arm", run_arm)
    arms = iter(("b1", "c", "b2"))
    result = serving.judge_bcb(spec, lambda overlay: serving.run_arm(
        spec, tmp_path / next(arms), overlay), "overlay")
    assert result["status"] == status and not result["correctness_ok"]
    if different == "c":
        assert "teacher_forcing_logprobs_regression" in result["reasons"]
    else:
        assert "unstable_baseline" in result["reasons"]
    assert result["diagnostic"]["kind"] == "teacher_forcing"
    assert result["diagnostic"]["expected_arm"] == "b1"
    assert result["diagnostic"]["actual_arm"] == different
    assert result["diagnostic"]["worst_token"]["request_id"] == "0"
    assert result["diagnostic"]["mean_kl"] > 0.01
    trace = json.loads((tmp_path / different / "stage_trace.json").read_text())
    assert trace["diagnostic"] == result["diagnostic"]
    assert trace["engine_init_s"] >= 0 and trace["prompt_tokenize_s"] >= 0
    assert trace["teacher_forcing_ms"] >= 0
    assert trace["by_concurrency"]["4"]["prefill_est_ms"] == 5
    assert trace["by_concurrency"]["4"]["decode_est_ms"] == 4
    assert trace["exception_stage"] is None and "memory_breakdown_mib" in trace
    sidecar = json.loads((tmp_path / different / "output_digests.json").read_text())
    assert sidecar["4"]["2"]["prefix"] == [1, 9, 3]


def test_vllm_prefix_boundary():
    def outputs(tokens):
        return vllm_serve_driver.output_digests({"0": tokens})

    assert first_output_mismatch(outputs([2, 3]), outputs([2]))["first_mismatch_token_pos"] == 1
    a, b = outputs([5] * 64 + [1]), outputs([5] * 64 + [2])
    assert len(a["0"]["prefix"]) < a["0"]["length"]
    assert first_output_mismatch(a, b)["first_mismatch_token_pos"] is None


def test_training_stage_timings_and_exception(tmp_path):
    torch = pytest.importorskip("torch")
    model = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(model.parameters(), lr=.01)
    args = SimpleNamespace(device="cpu", out=tmp_path / "metrics.json")
    original = torch.autograd.backward
    with pytest.raises(RuntimeError, match="deliberate"):
        with driver_trace(args) as trace:
            with training_stages(model, trace):
                model(torch.ones(2)).sum().backward()
                opt.step()
            with trace.stage("eval"):
                raise RuntimeError("deliberate")
    assert torch.autograd.backward is original
    data = json.loads((tmp_path / "stage_trace.json").read_text())
    assert data["exception_stage"] == "eval" and data["exception_type"] == "RuntimeError"
    assert data["load_s"] == 0 and "memory_breakdown_mib" in data
    assert all(data[key] > 0 for key in ("forward_s", "backward_s", "optim_s", "eval_s"))


def test_open_eval_startup_failure(tmp_path):
    output = tmp_path / "metrics.json"
    with pytest.raises(ModuleNotFoundError):
        vllm_serve_driver.main(["--out", str(output), "--model", ".", "--data", ".",
                                "--device", "cpu", "--package", "_missing_vllm_fixture_"])
    assert not output.exists()
    trace = json.loads((tmp_path / "stage_trace.json").read_text())
    assert trace["exception_stage"] == "package_import"


_CPP_ADD = 'extern "C" int add(int x, int y) { return x + y; }'
_RUST_ADD = '#[no_mangle] pub extern "C" fn add(x: i32, y: i32) -> i32 { x + y }'


def test_native_compute_proposals():
    cpp = """#include <omp.h>
#include <immintrin.h>
#include <array>
#include <numeric>
extern "C" void twice(float* x, int n) {
#pragma omp parallel for simd
    for (int i=0; i<n; ++i) x[i] *= 2;
}"""
    cuda = """#include <mma.h>
#include <cuda_fp8.h>
#include <cub/cub.cuh>
__global__ void add(float* x) { x[threadIdx.x] += 1; }"""
    rust = """use std::arch::x86_64::*;
#[no_mangle]
pub unsafe extern "C" fn twice(x: *mut f32, n: usize) {
    for v in std::slice::from_raw_parts_mut(x, n) { *v *= 2.0; }
}"""
    native.validate_cpp_source(cpp)
    native.validate_cpp_source(cuda)
    native.validate_rust_source(rust)
    _guard("", f"""import myinfra_native as nat
from myinfra_native import load_rust_cdylib as make, tensor_ptr
from torch.utils.cpp_extension import load_inline
src = {cpp!r}
rust = {rust!r}
a = nat.load_cpp_ext("cpu", cpp_sources=src, functions=["twice"],
    extra_cflags=["-Ofast", "-march=native", "-fopenmp", "-ffast-math", "-funroll-loops"])
b = nat.load_cpp_ext("gpu", cpp_sources=src, cuda_sources={cuda!r}, with_cuda=True,
    extra_cuda_cflags=["-arch=sm_89", "-gencode=arch=compute_89,code=sm_89", "--maxrregcount=64"])
c = make("rust", rust_source=rust)
d = load_inline("host", cpp_sources=[src], with_cuda=False)
f = c.bind("twice", ["f32_ptr", "usize"], "void")
def transform(x):
    f(tensor_ptr(x), x.numel())
""", allow_runtime_tuning=True)


@pytest.mark.parametrize("source", [
    "system(cmd);", "fopen(p,m);", "#include <unistd.h>", "#define A b", "cudaDeviceSynchronize();",
    "asm(0);", "_Pragma(x)", "dlopen(s);", "sy" + chr(92) + "\nstem(cmd);",
])
def test_reject_cpp_source_at_both_boundaries(source):
    with pytest.raises(ValueError):
        native.validate_cpp_source(source)
    with pytest.raises(ValueError):
        _guard("", f"import myinfra_native as n\nsrc = {source!r}\nn.load_cpp_ext('x', cpp_sources=src)")


@pytest.mark.parametrize("source", [
    "std::process::exit(1)", "use std::{fs, net};", "std::fs::read(path)", "std::net::TcpStream",
    "std::env::args()", "std::os::unix", "use std::arch::asm;", 'asm!("nop")', 'global_asm!("nop")',
    '#[link(name="c")]', '#[link_section=".init_array"]', 'extern "C" { fn f(); }',
    'include_bytes!("x")', 'include_str!("x")', "libc::getpid()", "dlopen()", 'Command::new("x")',
])
def test_reject_rust_source_at_both_boundaries(source):
    with pytest.raises(ValueError):
        native.validate_rust_source(source)
    with pytest.raises(ValueError):
        _guard("", f"from myinfra_native import load_rust_cdylib as build\nbuild('x', rust_source={source!r})")


@pytest.mark.parametrize("code", [
    "import ctypes", "import agent_framework", "from myinfra_native import _compile",
    "import myinfra_native as n\nn._compile([])", "import myinfra_native as n\nother = n.load_cpp_ext",
    "from myinfra_native import load_rust_cdylib as r\nr('x', rust_source=dynamic())",
    "from myinfra_native import load_cpp_ext\nsrc='ok'\ndef f(src): load_cpp_ext('x', cpp_sources=src)",
    "import myinfra_native as n\nn.load_cpp_ext('x', cpp_sources='ok', extra_cflags=['-include', 'f'])",
    "import myinfra_native as n\nn.load_rust_cdylib('x', rust_source='ok', opt_level=4)",
    "from torch.utils.cpp_extension import load_inline\nflags=['-O3']\n"
    "flags.append('-include')\nload_inline('x', cpp_sources='int x;', extra_cflags=flags)",
])
def test_reject_native_escape_or_dynamic_build(code):
    with pytest.raises(ValueError):
        _guard("", code, allow_runtime_tuning=True)


@pytest.mark.skipif(not (shutil.which("g++") or shutil.which("clang++")), reason="C++ compiler unavailable")
def test_cpp_build_bind_and_cache_without_ninja(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda exe: None if exe == "ninja" else which(exe))
    handle = native.load_cpp_ext("arith", cpp_sources=_CPP_ADD, functions=["add"])
    args = ["i32", "i32"]
    add = handle.bind("add", args, "i32")
    args.clear()
    assert add(11, 31) == 42
    assert not hasattr(add, "argtypes") and not hasattr(handle, "_handle")
    for name, args, result in (("add", ["void"], "i32"), ("add", [], "py_object"), ("system", [], "void")):
        with pytest.raises(ValueError):
            handle.bind(name, args, result)
    plain = native.load_cpp_ext("arith", cpp_sources="int add(int a, int b){return a-b;}", functions=["add"])
    assert plain.bind("add", ["i32", "i32"], "i32")(11, 3) == 8
    assert len(list((tmp_path / "myinfra_native_build").glob("arith_*"))) == 2
    monkeypatch.setattr(native, "_compile", lambda _: pytest.fail("cache miss"))
    native.load_cpp_ext("arith", cpp_sources=_CPP_ADD, functions=["add"])


def test_native_build_directory_rejects_links(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    (tmp_path / "myinfra_native_build").symlink_to(tmp_path, target_is_directory=True)
    monkeypatch.setenv("MYINFRA_RUSTC_BIN", "/toolchain/bin/rustc")
    with pytest.raises(ValueError, match="unsafe native build directory"):
        native.load_rust_cdylib("sum", rust_source=_RUST_ADD)


def test_tensor_ptr_and_c_abi(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    x = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    assert native.tensor_ptr(x) == x.data_ptr()
    with pytest.raises(ValueError):
        native.tensor_ptr(x.t())
    if shutil.which("g++") or shutil.which("clang++"):
        monkeypatch.setenv("TMPDIR", str(tmp_path))
        handle = native.load_cpp_ext("scale", cpp_sources='extern "C" void inc(float* x) { x[0] += 2; }')
        handle.bind("inc", ["f32_ptr"], "void")(native.tensor_ptr(x))
        assert x[0, 0].item() == 2
        with pytest.raises(ValueError):
            handle.bind("malloc", ["usize"], "u8_ptr")


def test_cuda_compile_and_link_argv(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("CUDA_HOME", "/usr/local/cuda")
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/g++" if cmd == "g++" else None)

    def compile_command(argv):
        commands.append(argv)
        if argv[0].endswith("nvcc"):
            assert "#include <cuda_runtime.h>" in Path(argv[-1]).read_text()
        Path(argv[argv.index("-o") + 1]).touch()

    monkeypatch.setattr(native, "_compile", compile_command)
    monkeypatch.setattr(native, "_Handle", lambda library, functions: library)
    result = native.load_cpp_ext("gpu", cpp_sources="", cuda_sources='extern "C" void launch() {}',
                                 functions=["launch"], extra_cuda_cflags=["-arch=sm_89"])
    assert result.is_file()
    nvcc, link = commands
    assert nvcc[:3] == ["/usr/local/cuda/bin/nvcc", "-c", "-O3"]
    assert "-arch=sm_89" in nvcc
    assert link[:4] == ["/usr/bin/g++", "-shared", "-fPIC", "-O3"]
    assert nvcc[nvcc.index("-o") + 1] in link and "-lcudart" in link


def test_rust_build_or_offline_argv(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    rustc = os.environ.get("MYINFRA_RUSTC_BIN") or shutil.which("rustc")
    if rustc:
        module = native.load_rust_cdylib("sum", rust_source=_RUST_ADD)
        assert module.bind("add", ["i32", "i32"], "i32")(4, 7) == 11
        return

    def check_argv(argv, **kwargs):
        src, lib = Path(argv[-1]), Path(argv[-2])
        assert argv == ["/toolchain/bin/rustc", "--edition", "2021", "--crate-type", "cdylib",
                        "-C", "opt-level=3", "-C", "target-cpu=native", "-o", str(lib), str(src)]
        assert src.read_text() == _RUST_ADD
        assert lib.is_relative_to(tmp_path / "myinfra_native_build")
        assert not kwargs.get("shell")
        raise StopIteration

    monkeypatch.setenv("MYINFRA_RUSTC_BIN", "/toolchain/bin/rustc")
    monkeypatch.setattr(subprocess, "run", check_argv)
    with pytest.raises(StopIteration):
        native.load_rust_cdylib("sum", rust_source=_RUST_ADD)
