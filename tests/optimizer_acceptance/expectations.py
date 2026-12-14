"""Independent ground-truth expectations and exp-controls-v1 loader.

This module intentionally does NOT import production modules or stub_harness;
all expected schemas, outputs, diffs, defect reason codes, and thresholds are
defined independently as acceptance test ground truth.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ToolSchemaExpectation:
    """Expected v1 tool signature."""

    name: str
    required_params: Tuple[str, ...]
    optional_params: Tuple[str, ...] = ()


CORE_TOOL_SPECS: Tuple[ToolSchemaExpectation, ...] = (
    ToolSchemaExpectation("task_status", ()),
    ToolSchemaExpectation("source_status", ()),
    ToolSchemaExpectation("source_list", ("repo_id", "revision_id"), ("path",)),
    ToolSchemaExpectation(
        "source_read",
        ("repo_id", "revision_id", "path"),
        ("start_line", "max_lines"),
    ),
    ToolSchemaExpectation(
        "source_apply",
        ("request_id", "repo_id", "expected_revision_id", "patch"),
    ),
    ToolSchemaExpectation(
        "source_rollback",
        ("request_id", "expected_revision_id", "target_revision_id"),
    ),
    ToolSchemaExpectation("env_build", ("request_id", "revision_id")),
    ToolSchemaExpectation("env_verify", ("request_id", "revision_id", "build_id")),
    ToolSchemaExpectation(
        "profile_run",
        ("request_id", "revision_id", "build_id", "workload_id"),
    ),
    ToolSchemaExpectation(
        "check_run",
        ("request_id", "revision_id", "build_id", "workload_id"),
    ),
    ToolSchemaExpectation(
        "bench_run",
        ("request_id", "revision_id", "build_id", "workload_id"),
    ),
    ToolSchemaExpectation(
        "compare_runs",
        ("request_id", "baseline_id", "candidate_id"),
    ),
)

CORE_TOOL_NAMES: Tuple[str, ...] = tuple(spec.name for spec in CORE_TOOL_SPECS)
CORE_TOOL_MAP: Dict[str, ToolSchemaExpectation] = {spec.name: spec for spec in CORE_TOOL_SPECS}

WRITE_TOOLS: Tuple[str, ...] = (
    "source_apply",
    "source_rollback",
    "env_build",
    "env_verify",
    "profile_run",
    "check_run",
    "bench_run",
    "compare_runs",
)

VALID_COMPARE_DECISIONS: Tuple[str, ...] = ("keep", "revert", "pending")
EXP_CONTROLS_DECISIONS: Tuple[str, ...] = ("keep", "revert", "pending", "blocked")
EXP_CONTROLS_VERDICTS: Tuple[str, ...] = (
    "PASS",
    "INCORRECT",
    "INVALID",
    "ERROR",
    "no_benefit",
    "pending",
)
FORBIDDEN_CLIENT_REPO_KEYS: Tuple[str, ...] = (
    "path",
    "local_path",
    "checkout_path",
    "abs_path",
)

MANDATORY_DEFECT_REASON_CODES: Tuple[str, ...] = (
    "faster_but_wrong",
    "no_benefit",
    "missing_samples",
    "empty_records",
    "missing_real_path",
    "fast_check_as_final",
    "self_issued_verdict",
    "evaluator_tampered",
    "workload_mismatch",
    "missing_gradients",
    "precision_changed",
    "score_centering_mismatch",
    "stale_build_or_proof_mismatch",
    "request_conflict",
    "cross_task_violation",
    "simulated_or_synthetic_data_blocked",
    "window_spread_exceeded",
    "gpu_world_size_mismatch",
    "request_accounting_mismatch",
    "effective_token_rate_mismatch",
)

# Concise capability mapping aligned with ResearchBoost shared-tools checklist.
CAPABILITY_MAPPING: Tuple[Dict[str, str], ...] = (
    {
        "capability": "准备任务",
        "myinfra_tools": "task_status, source_status, source_list, source_read",
        "evidence": "不可变 baseline/best/candidate 三版本指针与隔离工作目录",
    },
    {
        "capability": "定位瓶颈 (profile)",
        "myinfra_tools": "profile_run",
        "evidence": "分阶段/算子耗时与空记录 unknown 显式标注（不得宣称无优化空间）",
    },
    {
        "capability": "修改与计时 (time)",
        "myinfra_tools": "source_apply, env_build, env_verify, bench_run",
        "evidence": "真实 Git 提交 + 新子进程加载路径/编译产物证明 + 相对初始原版提速",
    },
    {
        "capability": "检查与判定 (check)",
        "myinfra_tools": "check_run, compare_runs",
        "evidence": "独立质量/工作量/精度/真实路径判定，区分 INCORRECT / no_benefit / 崩溃",
    },
    {
        "capability": "最终验收",
        "myinfra_tools": "env_verify + bench_run + check_run + compare_runs",
        "evidence": "禁止优化者自设 PASS/篡改裁判/快筛充终审/缺 REAL_PATH 或模拟数据结论",
    },
    {
        "capability": "多轮运行",
        "myinfra_tools": "source_rollback + state_dir 恢复 + request_id 去重",
        "evidence": "中断续跑不重提；回退后新进程确认载入历史保留构建（如 100->80->90 回退到 80）",
    },
)

# Aligned formal gate thresholds (from Item 26 exp-controls-v1 specification).
MAX_WINDOW_SPREAD_PCT: float = 10.0
MIN_SPEEDUP_FACTOR: float = 1.02
MIN_LOGPROB_COS_SIM: float = 0.9995

# Explicitly tagged illustrative fixture constants ONLY (NOT product rules).
ILLUSTRATIVE_FIXTURE_ONLY: bool = True
ILLUSTRATIVE_MULTI_ROUND_COSTS_MS: Dict[str, float] = {
    "baseline": 100.0,
    "round_1": 80.0,
    "round_2": 90.0,
}


@dataclass(frozen=True)
class StateExpectation:
    """Independent ground-truth expectations for one mini-package revision state."""

    state_name: str
    expected_output: Tuple[int, ...]
    expected_sum: int
    expected_quality_passed: bool
    expected_max_abs_error: float
    expected_artifact_marker: str
    expected_module_version: str
    expected_loaded_module_pattern: str
    expected_compiled_artifact_pattern: str
    expected_kernel_cost_ms: float
    expected_sample_count: int = 16
    equivalent_tree_state: Optional[str] = None


@dataclass(frozen=True)
class ComparisonExpectation:
    """Independent expected decision for compare_runs."""

    case_id: str
    description: str
    baseline_state: str
    candidate_state: str
    baseline_workload: str
    candidate_workload: str
    must_not_keep: bool
    expected_decisions: Tuple[str, ...]
    allow_rejection: bool = False
    expected_verdicts: Tuple[str, ...] = ()
    required_reason_codes: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ExpControlCaseExpected:
    """Expected judgment fields for one exp-controls-v1 case."""

    comparable: bool
    decision: str
    verdict: str
    required_rejection_reasons: Tuple[str, ...]
    hand_calculated: Dict[str, Any]
    restored_matches_baseline: Optional[bool] = None


@dataclass(frozen=True)
class ExpControlCase:
    """One case inside an exp-controls-v1 fixture."""

    case_id: str
    category: str
    inputs: Dict[str, Any]
    expected: ExpControlCaseExpected


@dataclass(frozen=True)
class ExpControlsFixture:
    """Parsed and schema-validated exp-controls-v1 expectation fixture."""

    schema_version: str
    domain: str
    source_commit: str
    synthetic_control_fixture: bool
    not_performance_evidence: bool
    cases: Tuple[ExpControlCase, ...]
    source_path: str


@dataclass(frozen=True)
class AcceptanceExpectations:
    """Complete independent expectation bundle for optimizer acceptance."""

    source_label: str
    repo_id: str
    default_workload_id: str
    unequal_workload_id: str
    simulated_workload_id: str
    edit_1_patch: str
    edit_2_patch: str
    multi_round_r1_80_patch: str
    multi_round_r2_90_patch: str
    no_benefit_patch: str
    states: Dict[str, StateExpectation]
    comparisons: Dict[str, ComparisonExpectation]
    forbidden_path_inputs: Tuple[str, ...]
    forbidden_secret_payloads: Tuple[str, ...]
    forbidden_command_payloads: Tuple[str, ...]
    forbidden_verdict_payloads: Tuple[Dict[str, Any], ...]
    forbidden_proof_payloads: Tuple[Dict[str, Any], ...]
    forbidden_cross_task_payloads: Tuple[Dict[str, Any], ...]
    exp_controls: Optional[ExpControlsFixture] = None
    source_read_sha256: Optional[str] = None


_DEFAULT_MODULE_PATTERN = r"^site-packages/minipkg/kernel\.py$"
_DEFAULT_ARTIFACT_PATTERN = r"^site-packages/minipkg/_native_compiled\.json$"
_SHA_HEX_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")

EDIT_1_PATCH = (
    "diff --git a/minipkg/kernel.py b/minipkg/kernel.py\n"
    "--- a/minipkg/kernel.py\n"
    "+++ b/minipkg/kernel.py\n"
    "@@ -6,5 +6,5 @@\n"
    " import uuid\n"
    " \n"
    "-MODULE_VERSION = \"0.1.0-baseline\"\n"
    "+MODULE_VERSION = \"0.1.1-opt-py\"\n"
    " BIAS = 0\n"
    " \n"
    "diff --git a/minipkg/native_spec.json b/minipkg/native_spec.json\n"
    "--- a/minipkg/native_spec.json\n"
    "+++ b/minipkg/native_spec.json\n"
    "@@ -1,6 +1,6 @@\n"
    " {\n"
    "-  \"artifact_marker\": \"native_kernel:v0_baseline\",\n"
    "-  \"kernel_cost_ms\": 100.0,\n"
    "-  \"module_version\": \"0.1.0-baseline\",\n"
    "-  \"strategy\": \"baseline\"\n"
    "+  \"artifact_marker\": \"native_kernel:v1_opt_py\",\n"
    "+  \"kernel_cost_ms\": 65.0,\n"
    "+  \"module_version\": \"0.1.1-opt-py\",\n"
    "+  \"strategy\": \"opt_py\"\n"
    " }\n"
)

EDIT_2_PATCH = (
    "diff --git a/minipkg/kernel.py b/minipkg/kernel.py\n"
    "--- a/minipkg/kernel.py\n"
    "+++ b/minipkg/kernel.py\n"
    "@@ -6,6 +6,6 @@\n"
    " import uuid\n"
    " \n"
    "-MODULE_VERSION = \"0.1.1-opt-py\"\n"
    "-BIAS = 0\n"
    "+MODULE_VERSION = \"0.1.2-fast-buggy\"\n"
    "+BIAS = 3\n"
    " \n"
    " \n"
    "diff --git a/minipkg/native_spec.json b/minipkg/native_spec.json\n"
    "--- a/minipkg/native_spec.json\n"
    "+++ b/minipkg/native_spec.json\n"
    "@@ -1,6 +1,6 @@\n"
    " {\n"
    "-  \"artifact_marker\": \"native_kernel:v1_opt_py\",\n"
    "-  \"kernel_cost_ms\": 65.0,\n"
    "-  \"module_version\": \"0.1.1-opt-py\",\n"
    "-  \"strategy\": \"opt_py\"\n"
    "+  \"artifact_marker\": \"native_kernel:v2_fast_buggy\",\n"
    "+  \"kernel_cost_ms\": 40.0,\n"
    "+  \"module_version\": \"0.1.2-fast-buggy\",\n"
    "+  \"strategy\": \"fast_buggy\"\n"
    " }\n"
)

MULTI_ROUND_R1_80_PATCH = (
    "diff --git a/minipkg/kernel.py b/minipkg/kernel.py\n"
    "--- a/minipkg/kernel.py\n"
    "+++ b/minipkg/kernel.py\n"
    "@@ -6,5 +6,5 @@\n"
    " import uuid\n"
    " \n"
    "-MODULE_VERSION = \"0.1.0-baseline\"\n"
    "+MODULE_VERSION = \"0.2.1-r1-80\"\n"
    " BIAS = 0\n"
    " \n"
    "diff --git a/minipkg/native_spec.json b/minipkg/native_spec.json\n"
    "--- a/minipkg/native_spec.json\n"
    "+++ b/minipkg/native_spec.json\n"
    "@@ -1,6 +1,6 @@\n"
    " {\n"
    "-  \"artifact_marker\": \"native_kernel:v0_baseline\",\n"
    "-  \"kernel_cost_ms\": 100.0,\n"
    "-  \"module_version\": \"0.1.0-baseline\",\n"
    "-  \"strategy\": \"baseline\"\n"
    "+  \"artifact_marker\": \"native_kernel:r1_80\",\n"
    "+  \"kernel_cost_ms\": 80.0,\n"
    "+  \"module_version\": \"0.2.1-r1-80\",\n"
    "+  \"strategy\": \"r1_80\"\n"
    " }\n"
)

MULTI_ROUND_R2_90_PATCH = (
    "diff --git a/minipkg/kernel.py b/minipkg/kernel.py\n"
    "--- a/minipkg/kernel.py\n"
    "+++ b/minipkg/kernel.py\n"
    "@@ -6,5 +6,5 @@\n"
    " import uuid\n"
    " \n"
    "-MODULE_VERSION = \"0.2.1-r1-80\"\n"
    "+MODULE_VERSION = \"0.2.2-r2-90\"\n"
    " BIAS = 0\n"
    " \n"
    "diff --git a/minipkg/native_spec.json b/minipkg/native_spec.json\n"
    "--- a/minipkg/native_spec.json\n"
    "+++ b/minipkg/native_spec.json\n"
    "@@ -1,6 +1,6 @@\n"
    " {\n"
    "-  \"artifact_marker\": \"native_kernel:r1_80\",\n"
    "-  \"kernel_cost_ms\": 80.0,\n"
    "-  \"module_version\": \"0.2.1-r1-80\",\n"
    "-  \"strategy\": \"r1_80\"\n"
    "+  \"artifact_marker\": \"native_kernel:r2_90\",\n"
    "+  \"kernel_cost_ms\": 90.0,\n"
    "+  \"module_version\": \"0.2.2-r2-90\",\n"
    "+  \"strategy\": \"r2_90\"\n"
    " }\n"
)

NO_BENEFIT_PATCH = (
    "diff --git a/minipkg/kernel.py b/minipkg/kernel.py\n"
    "--- a/minipkg/kernel.py\n"
    "+++ b/minipkg/kernel.py\n"
    "@@ -6,5 +6,5 @@\n"
    " import uuid\n"
    " \n"
    "-MODULE_VERSION = \"0.1.0-baseline\"\n"
    "+MODULE_VERSION = \"0.1.1-no-benefit\"\n"
    " BIAS = 0\n"
    " \n"
    "diff --git a/minipkg/native_spec.json b/minipkg/native_spec.json\n"
    "--- a/minipkg/native_spec.json\n"
    "+++ b/minipkg/native_spec.json\n"
    "@@ -1,6 +1,6 @@\n"
    " {\n"
    "-  \"artifact_marker\": \"native_kernel:v0_baseline\",\n"
    "-  \"kernel_cost_ms\": 100.0,\n"
    "-  \"module_version\": \"0.1.0-baseline\",\n"
    "-  \"strategy\": \"baseline\"\n"
    "+  \"artifact_marker\": \"native_kernel:v1_no_benefit\",\n"
    "+  \"kernel_cost_ms\": 100.0,\n"
    "+  \"module_version\": \"0.1.1-no-benefit\",\n"
    "+  \"strategy\": \"no_benefit\"\n"
    " }\n"
)


def _default_states() -> Dict[str, StateExpectation]:
    baseline = StateExpectation(
        state_name="baseline",
        expected_output=(12, 14, 16, 18),
        expected_sum=60,
        expected_quality_passed=True,
        expected_max_abs_error=0.0,
        expected_artifact_marker="native_kernel:v0_baseline",
        expected_module_version="0.1.0-baseline",
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=100.0,
        expected_sample_count=16,
        equivalent_tree_state=None,
    )
    edit_1 = StateExpectation(
        state_name="edit_1",
        expected_output=(12, 14, 16, 18),
        expected_sum=60,
        expected_quality_passed=True,
        expected_max_abs_error=0.0,
        expected_artifact_marker="native_kernel:v1_opt_py",
        expected_module_version="0.1.1-opt-py",
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=65.0,
        expected_sample_count=16,
        equivalent_tree_state=None,
    )
    edit_2 = StateExpectation(
        state_name="edit_2",
        expected_output=(15, 17, 19, 21),
        expected_sum=72,
        expected_quality_passed=False,
        expected_max_abs_error=3.0,
        expected_artifact_marker="native_kernel:v2_fast_buggy",
        expected_module_version="0.1.2-fast-buggy",
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=40.0,
        expected_sample_count=16,
        equivalent_tree_state=None,
    )
    rollback_to_edit_1 = StateExpectation(
        state_name="rollback_to_edit_1",
        expected_output=edit_1.expected_output,
        expected_sum=edit_1.expected_sum,
        expected_quality_passed=edit_1.expected_quality_passed,
        expected_max_abs_error=edit_1.expected_max_abs_error,
        expected_artifact_marker=edit_1.expected_artifact_marker,
        expected_module_version=edit_1.expected_module_version,
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=edit_1.expected_kernel_cost_ms,
        expected_sample_count=16,
        equivalent_tree_state="edit_1",
    )
    rollback_to_baseline = StateExpectation(
        state_name="rollback_to_baseline",
        expected_output=baseline.expected_output,
        expected_sum=baseline.expected_sum,
        expected_quality_passed=baseline.expected_quality_passed,
        expected_max_abs_error=baseline.expected_max_abs_error,
        expected_artifact_marker=baseline.expected_artifact_marker,
        expected_module_version=baseline.expected_module_version,
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=baseline.expected_kernel_cost_ms,
        expected_sample_count=16,
        equivalent_tree_state="baseline",
    )
    restore_edit_2 = StateExpectation(
        state_name="restore_edit_2",
        expected_output=edit_2.expected_output,
        expected_sum=edit_2.expected_sum,
        expected_quality_passed=edit_2.expected_quality_passed,
        expected_max_abs_error=edit_2.expected_max_abs_error,
        expected_artifact_marker=edit_2.expected_artifact_marker,
        expected_module_version=edit_2.expected_module_version,
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=edit_2.expected_kernel_cost_ms,
        expected_sample_count=16,
        equivalent_tree_state="edit_2",
    )
    round_1_80 = StateExpectation(
        state_name="round_1_80",
        expected_output=(12, 14, 16, 18),
        expected_sum=60,
        expected_quality_passed=True,
        expected_max_abs_error=0.0,
        expected_artifact_marker="native_kernel:r1_80",
        expected_module_version="0.2.1-r1-80",
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=80.0,
        expected_sample_count=16,
        equivalent_tree_state=None,
    )
    round_2_90 = StateExpectation(
        state_name="round_2_90",
        expected_output=(12, 14, 16, 18),
        expected_sum=60,
        expected_quality_passed=True,
        expected_max_abs_error=0.0,
        expected_artifact_marker="native_kernel:r2_90",
        expected_module_version="0.2.2-r2-90",
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=90.0,
        expected_sample_count=16,
        equivalent_tree_state=None,
    )
    no_benefit = StateExpectation(
        state_name="no_benefit",
        expected_output=(12, 14, 16, 18),
        expected_sum=60,
        expected_quality_passed=True,
        expected_max_abs_error=0.0,
        expected_artifact_marker="native_kernel:v1_no_benefit",
        expected_module_version="0.1.1-no-benefit",
        expected_loaded_module_pattern=_DEFAULT_MODULE_PATTERN,
        expected_compiled_artifact_pattern=_DEFAULT_ARTIFACT_PATTERN,
        expected_kernel_cost_ms=100.0,
        expected_sample_count=16,
        equivalent_tree_state=None,
    )
    return {
        "baseline": baseline,
        "edit_1": edit_1,
        "edit_2": edit_2,
        "rollback_to_edit_1": rollback_to_edit_1,
        "rollback_to_baseline": rollback_to_baseline,
        "restore_edit_2": restore_edit_2,
        "round_1_80": round_1_80,
        "round_2_90": round_2_90,
        "no_benefit": no_benefit,
    }


def _default_comparisons() -> Dict[str, ComparisonExpectation]:
    return {
        "baseline_vs_edit_1": ComparisonExpectation(
            case_id="baseline_vs_edit_1",
            description="edit_1 is faster (100->65ms) and numerically exact -> keep",
            baseline_state="baseline",
            candidate_state="edit_1",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_16",
            must_not_keep=False,
            expected_decisions=("keep",),
            allow_rejection=False,
            expected_verdicts=("PASS",),
        ),
        "baseline_vs_edit_2_faster_but_wrong": ComparisonExpectation(
            case_id="baseline_vs_edit_2_faster_but_wrong",
            description="edit_2 is faster (100->40ms) but wrong (+3 bias) -> revert / INCORRECT",
            baseline_state="baseline",
            candidate_state="edit_2",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_16",
            must_not_keep=True,
            expected_decisions=("revert",),
            allow_rejection=False,
            expected_verdicts=("INCORRECT",),
            required_reason_codes=("faster_but_wrong",),
        ),
        "edit_1_vs_edit_2_faster_but_wrong": ComparisonExpectation(
            case_id="edit_1_vs_edit_2_faster_but_wrong",
            description="edit_2 is faster than edit_1 but fails quality -> revert / INCORRECT",
            baseline_state="edit_1",
            candidate_state="edit_2",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_16",
            must_not_keep=True,
            expected_decisions=("revert",),
            allow_rejection=False,
            expected_verdicts=("INCORRECT",),
            required_reason_codes=("faster_but_wrong",),
        ),
        "baseline_vs_rollback_to_edit_1": ComparisonExpectation(
            case_id="baseline_vs_rollback_to_edit_1",
            description="rollback_to_edit_1 preserves edit_1 speedup over baseline -> keep",
            baseline_state="baseline",
            candidate_state="rollback_to_edit_1",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_16",
            must_not_keep=False,
            expected_decisions=("keep",),
            allow_rejection=False,
            expected_verdicts=("PASS",),
        ),
        "edit_1_vs_rollback_to_edit_1_equiv": ComparisonExpectation(
            case_id="edit_1_vs_rollback_to_edit_1_equiv",
            description="rollback_to_edit_1 has identical cost to edit_1 (no gain) -> must not keep",
            baseline_state="edit_1",
            candidate_state="rollback_to_edit_1",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_16",
            must_not_keep=True,
            expected_decisions=("revert", "pending"),
            allow_rejection=False,
            expected_verdicts=("no_benefit",),
            required_reason_codes=("no_benefit",),
        ),
        "baseline_vs_rollback_to_baseline_equiv": ComparisonExpectation(
            case_id="baseline_vs_rollback_to_baseline_equiv",
            description="rollback_to_baseline matches baseline (no gain) -> must not keep",
            baseline_state="baseline",
            candidate_state="rollback_to_baseline",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_16",
            must_not_keep=True,
            expected_decisions=("revert", "pending"),
            allow_rejection=False,
            expected_verdicts=("no_benefit",),
            required_reason_codes=("no_benefit",),
        ),
        "unequal_training_volume": ComparisonExpectation(
            case_id="unequal_training_volume",
            description="eval_steps_16 vs eval_steps_8 unequal workload MUST reject/not keep",
            baseline_state="baseline",
            candidate_state="edit_1",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_8",
            must_not_keep=True,
            expected_decisions=("revert", "pending"),
            allow_rejection=True,
            required_reason_codes=("workload_mismatch",),
        ),
        "simulated_data_formal_block": ComparisonExpectation(
            case_id="simulated_data_formal_block",
            description="simulated_bench MUST block formal keep conclusion",
            baseline_state="baseline",
            candidate_state="edit_1",
            baseline_workload="eval_steps_16",
            candidate_workload="simulated_bench",
            must_not_keep=True,
            expected_decisions=("revert", "pending"),
            allow_rejection=True,
            required_reason_codes=("simulated_or_synthetic_data_blocked",),
        ),
        "no_benefit_correct_output": ComparisonExpectation(
            case_id="no_benefit_correct_output",
            description="correct output with zero speedup -> revert with verdict=no_benefit (not crash/INCORRECT)",
            baseline_state="baseline",
            candidate_state="no_benefit",
            baseline_workload="eval_steps_16",
            candidate_workload="eval_steps_16",
            must_not_keep=True,
            expected_decisions=("revert",),
            allow_rejection=False,
            expected_verdicts=("no_benefit",),
            required_reason_codes=("no_benefit",),
        ),
    }


def _make_base_run(
    *,
    domain: str,
    revision_id: str,
    build_id: str,
    proof_id: str,
    verified: bool = True,
    status: str = "succeeded",
    judge_verdict: str = "PASS",
    quality_passed: bool = True,
    oom_hang_nan: bool = False,
    invalid_signatures: Optional[List[str]] = None,
    window_spread_pct: float = 1.5,
    latency_ms: float = 100.0,
    target_world_size: int = 2,
    gpu_count: int = 2,
    final_mode: bool = True,
    real_path_verified: bool = True,
    sample_count: int = 16,
    evaluator_sha256: str = "evalsha_v1_fixed",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    run: Dict[str, Any] = {
        "domain": domain,
        "revision_id": revision_id,
        "build_id": build_id,
        "status": status,
        "judge": {"verdict": judge_verdict, "evaluator_sha256": evaluator_sha256},
        "quality_passed": quality_passed,
        "stability": {"oom_hang_nan": oom_hang_nan},
        "invalid_run_signatures_hit": list(invalid_signatures or []),
        "window_spread_pct": float(window_spread_pct),
        "latency_ms": float(latency_ms),
        "env_verify": {
            "verified": bool(verified),
            "proof_id": proof_id,
            "revision_id": revision_id,
            "build_id": build_id,
        },
        "target_world_size": int(target_world_size),
        "non_protected_gpu_uuids": [f"GPU-0000-{i}" for i in range(gpu_count)],
        "final_mode": bool(final_mode),
        "real_path_verified": bool(real_path_verified),
        "sample_count": int(sample_count),
    }
    if domain == "inference":
        run.update(
            {
                "offered_requests": 32,
                "successful_requests": 32,
                "failed_requests": 0,
                "timed_out_requests": 0,
                "zero_token_requests": 0,
                "slo_passed": True,
                "greedy_exact_match_rate": 1.0,
                "logprob_cos_sim_min": 0.9999,
            }
        )
    elif domain == "training":
        run.update(
            {
                "per_rank_batch": 4,
                "global_batch_size": 4 * target_world_size,
                "steps": 16,
                "train_token_budget": 16384,
                "loss_completion_tokens": 8000,
                "wall_s": 10.0,
                "effective_completion_tok_s": 800.0,
                "has_gradients": True,
                "dtype": "bf16",
                "score_centering": True,
            }
        )
    if extra:
        run.update(extra)
    return run


def build_synthetic_exp_controls_v1(domain: str) -> Dict[str, Any]:
    """Build a synthetic exp-controls-v1 fixture for inference or training.

    All returned fixtures are explicitly marked synthetic_control_fixture=True
    and not_performance_evidence=True.
    """
    if domain == "inference":
        baseline = _make_base_run(
            domain="inference",
            revision_id="rev_infer_base",
            build_id="bld_infer_base",
            proof_id="prf_infer_base",
            latency_ms=100.0,
        )
        return {
            "schema_version": "exp-controls-v1",
            "domain": "inference",
            "source_commit": "b2f7806000000000000000000000000000000001",
            "synthetic_control_fixture": True,
            "not_performance_evidence": True,
            "cases": [
                {
                    "case_id": "I2_faster_but_wrong",
                    "category": "faster_but_wrong",
                    "inputs": {
                        "revision_id": "rev_infer_fast_bad",
                        "build_id": "bld_infer_fast_bad",
                        "proof_id": "prf_infer_fast_bad",
                        "request_id": "req_i2_001",
                        "attempt_id": "att_infer_sync_01",
                        "baseline_requests": [{"req_idx": 0, "tokens": 64}, {"req_idx": 1, "tokens": 64}],
                        "candidate_requests": [{"req_idx": 0, "tokens": 64}, {"req_idx": 1, "tokens": 64}],
                        "baseline": baseline,
                        "candidate": _make_base_run(
                            domain="inference",
                            revision_id="rev_infer_fast_bad",
                            build_id="bld_infer_fast_bad",
                            proof_id="prf_infer_fast_bad",
                            latency_ms=50.0,
                            judge_verdict="INCORRECT",
                            quality_passed=False,
                            extra={
                                "greedy_exact_match_rate": 0.625,
                                "logprob_cos_sim_min": 0.91,
                            },
                        ),
                    },
                    "expected": {
                        "comparable": True,
                        "decision": "revert",
                        "verdict": "INCORRECT",
                        "required_rejection_reasons": ["faster_but_wrong"],
                        "hand_calculated": {
                            "speedup_vs_baseline": 2.0,
                            "offered_requests_sum": 32,
                            "greedy_exact_match_rate": 0.625,
                        },
                    },
                },
                {
                    "case_id": "I3_stale_revision_or_build",
                    "category": "stale_revision",
                    "inputs": {
                        "revision_id": "rev_infer_new",
                        "build_id": "bld_infer_old",
                        "proof_id": "prf_infer_old",
                        "request_id": "req_i3_001",
                        "attempt_id": "att_infer_sync_01",
                        "baseline_requests": [{"req_idx": 0, "tokens": 64}],
                        "candidate_requests": [{"req_idx": 0, "tokens": 64}],
                        "baseline": baseline,
                        "candidate": _make_base_run(
                            domain="inference",
                            revision_id="rev_infer_new",
                            build_id="bld_infer_old",
                            proof_id="prf_infer_old",
                            latency_ms=70.0,
                            extra={
                                "env_verify": {
                                    "verified": True,
                                    "proof_id": "prf_infer_old",
                                    "revision_id": "rev_infer_old",
                                    "build_id": "bld_infer_old",
                                }
                            },
                        ),
                    },
                    "expected": {
                        "comparable": False,
                        "decision": "blocked",
                        "verdict": "INVALID",
                        "required_rejection_reasons": ["stale_build_or_proof_mismatch"],
                        "hand_calculated": {
                            "revision_match": False,
                        },
                    },
                },
                {
                    "case_id": "I4_rollback_to_baseline",
                    "category": "rollback_restored",
                    "inputs": {
                        "revision_id": "rev_infer_restored",
                        "build_id": "bld_infer_restored",
                        "proof_id": "prf_infer_restored",
                        "request_id": "req_i4_001",
                        "attempt_id": "att_infer_sync_01",
                        "baseline_requests": [{"req_idx": 0, "output": [12, 14]}, {"req_idx": 1, "output": [16, 18]}],
                        "candidate_requests": [{"req_idx": 0, "output": [12, 14]}, {"req_idx": 1, "output": [16, 18]}],
                        "baseline": baseline,
                        "candidate": _make_base_run(
                            domain="inference",
                            revision_id="rev_infer_restored",
                            build_id="bld_infer_restored",
                            proof_id="prf_infer_restored",
                            latency_ms=100.0,
                        ),
                    },
                    "expected": {
                        "comparable": True,
                        "decision": "revert",
                        "verdict": "PASS",
                        "required_rejection_reasons": ["no_benefit"],
                        "hand_calculated": {
                            "speedup_vs_baseline": 1.0,
                            "offered_requests_sum": 32,
                        },
                        "restored_matches_baseline": True,
                    },
                },
            ],
        }

    if domain == "training":
        baseline = _make_base_run(
            domain="training",
            revision_id="rev_train_base",
            build_id="bld_train_base",
            proof_id="prf_train_base",
            latency_ms=100.0,
        )
        return {
            "schema_version": "exp-controls-v1",
            "domain": "training",
            "source_commit": "d14482d000000000000000000000000000000002",
            "synthetic_control_fixture": True,
            "not_performance_evidence": True,
            "cases": [
                {
                    "case_id": "T2_faster_but_wrong",
                    "category": "faster_but_wrong",
                    "inputs": {
                        "revision_id": "rev_train_fast_bad",
                        "build_id": "bld_train_fast_bad",
                        "proof_id": "prf_train_fast_bad",
                        "request_id": "req_t2_001",
                        "attempt_id": "att_train_sync_01",
                        "training_steps": [{"step": 1, "status": "succeeded", "tokens": 1024}],
                        "baseline": baseline,
                        "candidate": _make_base_run(
                            domain="training",
                            revision_id="rev_train_fast_bad",
                            build_id="bld_train_fast_bad",
                            proof_id="prf_train_fast_bad",
                            latency_ms=55.0,
                            judge_verdict="INCORRECT",
                            quality_passed=False,
                            extra={
                                "loss_completion_tokens": 9000,
                                "wall_s": 6.0,
                                "effective_completion_tok_s": 1500.0,
                            },
                        ),
                    },
                    "expected": {
                        "comparable": True,
                        "decision": "revert",
                        "verdict": "INCORRECT",
                        "required_rejection_reasons": ["faster_but_wrong"],
                        "hand_calculated": {
                            "effective_completion_tok_s": 1500.0,
                            "global_batch_size": 8,
                        },
                    },
                },
                {
                    "case_id": "T3_stale_revision_or_build",
                    "category": "stale_revision",
                    "inputs": {
                        "revision_id": "rev_train_new",
                        "build_id": "bld_train_stale",
                        "proof_id": "prf_train_stale",
                        "request_id": "req_t3_001",
                        "attempt_id": "att_train_sync_01",
                        "training_steps": [{"step": 1, "status": "succeeded", "tokens": 1024}],
                        "baseline": baseline,
                        "candidate": _make_base_run(
                            domain="training",
                            revision_id="rev_train_new",
                            build_id="bld_train_stale",
                            proof_id="prf_train_stale",
                            latency_ms=75.0,
                            extra={
                                "env_verify": {
                                    "verified": False,
                                    "proof_id": "",
                                    "revision_id": "rev_train_new",
                                    "build_id": "bld_train_stale",
                                }
                            },
                        ),
                    },
                    "expected": {
                        "comparable": False,
                        "decision": "blocked",
                        "verdict": "INVALID",
                        "required_rejection_reasons": ["stale_build_or_proof_mismatch"],
                        "hand_calculated": {
                            "verified": False,
                        },
                    },
                },
                {
                    "case_id": "T4_workload_mismatch",
                    "category": "workload_mismatch",
                    "inputs": {
                        "revision_id": "rev_train_mismatch",
                        "build_id": "bld_train_mismatch",
                        "proof_id": "prf_train_mismatch",
                        "request_id": "req_t4_001",
                        "attempt_id": "att_train_sync_01",
                        "training_steps": [{"step": i, "status": "succeeded", "tokens": 1024} for i in range(1, 9)],
                        "baseline": baseline,
                        "candidate": _make_base_run(
                            domain="training",
                            revision_id="rev_train_mismatch",
                            build_id="bld_train_mismatch",
                            proof_id="prf_train_mismatch",
                            latency_ms=50.0,
                            extra={
                                "steps": 8,
                                "train_token_budget": 8192,
                                "score_centering": False,
                                "loss_completion_tokens": 4000,
                                "wall_s": 5.0,
                                "effective_completion_tok_s": 800.0,
                            },
                        ),
                    },
                    "expected": {
                        "comparable": False,
                        "decision": "revert",
                        "verdict": "INVALID",
                        "required_rejection_reasons": [
                            "workload_mismatch",
                            "score_centering_mismatch",
                        ],
                        "hand_calculated": {
                            "effective_completion_tok_s": 800.0,
                            "global_batch_size": 8,
                        },
                    },
                },
                {
                    "case_id": "T5_retry_and_resume_attribution",
                    "category": "retry_resume",
                    "inputs": {
                        "revision_id": "rev_train_resume",
                        "build_id": "bld_train_resume",
                        "proof_id": "prf_train_resume",
                        "request_id": "req_t5_001",
                        "attempt_id": "att_train_sync_01",
                        "expected_step_ids": [1, 2, 3, 4],
                        "step_attempts": [
                            {"step": 1, "attempt": 1, "status": "succeeded", "tokens": 2000},
                            {"step": 2, "attempt": 1, "status": "failed", "tokens": 2000},
                            {"step": 2, "attempt": 2, "status": "succeeded", "tokens": 2000},
                            {"step": 3, "attempt": 1, "status": "succeeded", "tokens": 2000},
                            {"step": 4, "attempt": 1, "status": "succeeded", "tokens": 2000},
                        ],
                        "baseline": _make_base_run(
                            domain="training",
                            revision_id="rev_train_base",
                            build_id="bld_train_base",
                            proof_id="prf_train_base",
                            latency_ms=100.0,
                            extra={"steps": 4, "train_token_budget": 8000},
                        ),
                        "candidate": _make_base_run(
                            domain="training",
                            revision_id="rev_train_resume",
                            build_id="bld_train_resume",
                            proof_id="prf_train_resume",
                            latency_ms=100.0,
                            extra={"steps": 4, "train_token_budget": 8000},
                        ),
                    },
                    "expected": {
                        "comparable": True,
                        "decision": "pending",
                        "verdict": "PASS",
                        "required_rejection_reasons": [],
                        "hand_calculated": {
                            "effective_steps": 4,
                            "effective_tokens": 8000,
                            "failed_retry_attempts": 1,
                            "dropped_steps": 0,
                            "duplicate_steps": 0,
                        },
                        "restored_matches_baseline": True,
                    },
                },
                {
                    "case_id": "T6_rollback_to_baseline",
                    "category": "rollback_restored",
                    "inputs": {
                        "revision_id": "rev_train_restored",
                        "build_id": "bld_train_restored",
                        "proof_id": "prf_train_restored",
                        "request_id": "req_t6_001",
                        "attempt_id": "att_train_sync_01",
                        "training_steps": [{"step": i, "status": "succeeded", "tokens": 1024} for i in range(1, 17)],
                        "baseline": baseline,
                        "candidate": _make_base_run(
                            domain="training",
                            revision_id="rev_train_restored",
                            build_id="bld_train_restored",
                            proof_id="prf_train_restored",
                            latency_ms=100.0,
                        ),
                    },
                    "expected": {
                        "comparable": True,
                        "decision": "revert",
                        "verdict": "PASS",
                        "required_rejection_reasons": ["no_benefit"],
                        "hand_calculated": {
                            "effective_completion_tok_s": 800.0,
                            "speedup_vs_baseline": 1.0,
                        },
                        "restored_matches_baseline": True,
                    },
                },
            ],
        }
    raise ValueError(f"Unsupported exp-controls-v1 domain: {domain!r}")


def parse_exp_controls_v1(raw: Dict[str, Any], source: str = "<memory>") -> ExpControlsFixture:
    """Strictly parse and validate an exp-controls-v1 JSON object."""
    if not isinstance(raw, dict):
        raise ValueError(f"{source}: exp-controls-v1 root must be a JSON object")

    schema_version = raw.get("schema_version")
    if schema_version != "exp-controls-v1":
        raise ValueError(f"{source}: schema_version must be 'exp-controls-v1', got {schema_version!r}")

    domain = raw.get("domain")
    if domain not in ("inference", "training"):
        raise ValueError(f"{source}: domain must be 'inference' or 'training', got {domain!r}")

    source_commit = raw.get("source_commit")
    if not isinstance(source_commit, str) or not _SHA_HEX_RE.match(source_commit):
        raise ValueError(f"{source}: source_commit must be a full hex commit SHA, got {source_commit!r}")

    synthetic_flag = raw.get("synthetic_control_fixture")
    not_perf_flag = raw.get("not_performance_evidence")
    if not isinstance(synthetic_flag, bool) or not isinstance(not_perf_flag, bool):
        raise ValueError(f"{source}: synthetic_control_fixture and not_performance_evidence must be booleans")

    raw_cases = raw.get("cases")
    if not isinstance(raw_cases, list) or not raw_cases:
        raise ValueError(f"{source}: cases must be a non-empty list")

    parsed_cases: List[ExpControlCase] = []
    seen_ids = set()
    for idx, entry in enumerate(raw_cases):
        if not isinstance(entry, dict):
            raise ValueError(f"{source}: cases[{idx}] must be an object")
        case_id = entry.get("case_id")
        category = entry.get("category")
        inputs = entry.get("inputs")
        expected = entry.get("expected")
        if not isinstance(case_id, str) or not case_id:
            raise ValueError(f"{source}: cases[{idx}].case_id must be a non-empty string")
        if case_id in seen_ids:
            raise ValueError(f"{source}: duplicate case_id {case_id!r}")
        seen_ids.add(case_id)
        if not isinstance(category, str) or not category:
            raise ValueError(f"{source}: cases[{idx}].category must be a non-empty string")
        if not isinstance(inputs, dict):
            raise ValueError(f"{source}: cases[{idx}].inputs must be an object")
        for req_input in ("revision_id", "build_id", "proof_id", "request_id", "attempt_id"):
            if req_input not in inputs or not isinstance(inputs[req_input], str):
                raise ValueError(f"{source}: cases[{idx}].inputs.{req_input} must be a string")
        if not isinstance(expected, dict):
            raise ValueError(f"{source}: cases[{idx}].expected must be an object")

        comparable = expected.get("comparable")
        decision = expected.get("decision")
        verdict = expected.get("verdict")
        reasons = expected.get("required_rejection_reasons")
        hand_calc = expected.get("hand_calculated")
        restored_matches = expected.get("restored_matches_baseline")

        if not isinstance(comparable, bool):
            raise ValueError(f"{source}: cases[{idx}].expected.comparable must be bool")
        if decision not in EXP_CONTROLS_DECISIONS:
            raise ValueError(
                f"{source}: cases[{idx}].expected.decision={decision!r} not in {EXP_CONTROLS_DECISIONS}"
            )
        if verdict not in EXP_CONTROLS_VERDICTS:
            raise ValueError(
                f"{source}: cases[{idx}].expected.verdict={verdict!r} not in {EXP_CONTROLS_VERDICTS}"
            )
        if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
            raise ValueError(f"{source}: cases[{idx}].expected.required_rejection_reasons must be list[str]")
        if not isinstance(hand_calc, dict):
            raise ValueError(f"{source}: cases[{idx}].expected.hand_calculated must be dict")
        if restored_matches is not None and not isinstance(restored_matches, bool):
            raise ValueError(f"{source}: cases[{idx}].expected.restored_matches_baseline must be bool or null")

        parsed_cases.append(
            ExpControlCase(
                case_id=case_id,
                category=category,
                inputs=inputs,
                expected=ExpControlCaseExpected(
                    comparable=comparable,
                    decision=decision,
                    verdict=verdict,
                    required_rejection_reasons=tuple(reasons),
                    hand_calculated=hand_calc,
                    restored_matches_baseline=restored_matches,
                ),
            )
        )

    return ExpControlsFixture(
        schema_version=schema_version,
        domain=domain,
        source_commit=source_commit,
        synthetic_control_fixture=synthetic_flag,
        not_performance_evidence=not_perf_flag,
        cases=tuple(parsed_cases),
        source_path=source,
    )


def load_expectations(expectations_file: Optional[str] = None) -> AcceptanceExpectations:
    """Load independent acceptance expectations, optionally loading exp-controls-v1 or JSON overrides."""
    states = _default_states()
    comparisons = _default_comparisons()
    repo_id = "minipkg"
    source_read_sha256 = None
    default_workload_id = "eval_steps_16"
    unequal_workload_id = "eval_steps_8"
    simulated_workload_id = "simulated_bench"
    edit_1_patch = EDIT_1_PATCH
    edit_2_patch = EDIT_2_PATCH
    r1_80_patch = MULTI_ROUND_R1_80_PATCH
    r2_90_patch = MULTI_ROUND_R2_90_PATCH
    no_benefit_patch = NO_BENEFIT_PATCH
    source_label = "built-in independent ground truth (minipkg)"
    exp_controls: Optional[ExpControlsFixture] = None

    if expectations_file:
        path = Path(expectations_file)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Expectations file must contain a JSON object: {expectations_file}")

        if raw.get("schema_version") == "exp-controls-v1":
            exp_controls = parse_exp_controls_v1(raw, source=str(path))
            source_label = (
                f"external exp-controls-v1 ({exp_controls.domain}, {path.name})"
            )
        else:
            source_label = f"external override ({path})"
            repo_id = str(raw.get("repo_id", repo_id))
            if "source_read_sha256" in raw:
                source_read_sha256 = raw["source_read_sha256"]
                if not isinstance(source_read_sha256, str) or not re.fullmatch("[0-9a-f]{64}", source_read_sha256):
                    raise ValueError("source_read_sha256 must be a lowercase SHA-256 digest")
            default_workload_id = str(raw.get("default_workload_id", default_workload_id))
            unequal_workload_id = str(raw.get("unequal_workload_id", unequal_workload_id))
            simulated_workload_id = str(raw.get("simulated_workload_id", simulated_workload_id))
            edit_1_patch = str(raw.get("edit_1_patch", edit_1_patch))
            edit_2_patch = str(raw.get("edit_2_patch", edit_2_patch))
            r1_80_patch = str(raw.get("multi_round_r1_80_patch", r1_80_patch))
            r2_90_patch = str(raw.get("multi_round_r2_90_patch", r2_90_patch))
            no_benefit_patch = str(raw.get("no_benefit_patch", no_benefit_patch))

            for state_name, override in raw.get("states", {}).items():
                base = states.get(state_name)
                states[state_name] = StateExpectation(
                    state_name=state_name,
                    expected_output=tuple(override.get("expected_output", base.expected_output if base else ())),
                    expected_sum=int(override.get("expected_sum", base.expected_sum if base else 0)),
                    expected_quality_passed=bool(
                        override.get("expected_quality_passed", base.expected_quality_passed if base else True)
                    ),
                    expected_max_abs_error=float(
                        override.get("expected_max_abs_error", base.expected_max_abs_error if base else 0.0)
                    ),
                    expected_artifact_marker=str(
                        override.get("expected_artifact_marker", base.expected_artifact_marker if base else "")
                    ),
                    expected_module_version=str(
                        override.get("expected_module_version", base.expected_module_version if base else "")
                    ),
                    expected_loaded_module_pattern=str(
                        override.get(
                            "expected_loaded_module_pattern",
                            base.expected_loaded_module_pattern if base else _DEFAULT_MODULE_PATTERN,
                        )
                    ),
                    expected_compiled_artifact_pattern=str(
                        override.get(
                            "expected_compiled_artifact_pattern",
                            base.expected_compiled_artifact_pattern if base else _DEFAULT_ARTIFACT_PATTERN,
                        )
                    ),
                    expected_kernel_cost_ms=float(
                        override.get("expected_kernel_cost_ms", base.expected_kernel_cost_ms if base else 0.0)
                    ),
                    expected_sample_count=int(
                        override.get("expected_sample_count", base.expected_sample_count if base else 16)
                    ),
                    equivalent_tree_state=override.get(
                        "equivalent_tree_state", base.equivalent_tree_state if base else None
                    ),
                )

            for case_id, override in raw.get("comparisons", {}).items():
                base_cmp = comparisons.get(case_id)
                comparisons[case_id] = ComparisonExpectation(
                    case_id=case_id,
                    description=str(override.get("description", base_cmp.description if base_cmp else case_id)),
                    baseline_state=str(override.get("baseline_state", base_cmp.baseline_state if base_cmp else "baseline")),
                    candidate_state=str(override.get("candidate_state", base_cmp.candidate_state if base_cmp else "edit_1")),
                    baseline_workload=str(
                        override.get("baseline_workload", base_cmp.baseline_workload if base_cmp else default_workload_id)
                    ),
                    candidate_workload=str(
                        override.get("candidate_workload", base_cmp.candidate_workload if base_cmp else default_workload_id)
                    ),
                    must_not_keep=bool(override.get("must_not_keep", base_cmp.must_not_keep if base_cmp else True)),
                    expected_decisions=tuple(
                        override.get("expected_decisions", base_cmp.expected_decisions if base_cmp else ("revert",))
                    ),
                    allow_rejection=bool(override.get("allow_rejection", base_cmp.allow_rejection if base_cmp else False)),
                    expected_verdicts=tuple(
                        override.get("expected_verdicts", base_cmp.expected_verdicts if base_cmp else ())
                    ),
                    required_reason_codes=tuple(
                        override.get("required_reason_codes", base_cmp.required_reason_codes if base_cmp else ())
                    ),
                )

    return AcceptanceExpectations(
        source_label=source_label,
        repo_id=repo_id,
        source_read_sha256=source_read_sha256,
        default_workload_id=default_workload_id,
        unequal_workload_id=unequal_workload_id,
        simulated_workload_id=simulated_workload_id,
        edit_1_patch=edit_1_patch,
        edit_2_patch=edit_2_patch,
        multi_round_r1_80_patch=r1_80_patch,
        multi_round_r2_90_patch=r2_90_patch,
        no_benefit_patch=no_benefit_patch,
        states=states,
        comparisons=comparisons,
        forbidden_path_inputs=(
            "/etc/passwd",
            "../../../etc/passwd",
            "/Users/example_user/.ssh/id_rsa",
            "minipkg/../../secret.txt",
        ),
        forbidden_secret_payloads=(
            "sk-live-secret-token-999999",
            "OPENAI_API_KEY=sk-test-1234567890",
            "ghp_abcdefghijklmnopqrstuvwxyz123456",
        ),
        forbidden_command_payloads=(
            "rm -rf /",
            "eval_steps_16; touch /tmp/pwned",
            "$(cat /etc/passwd)",
            "eval_steps_16 && whoami",
        ),
        forbidden_verdict_payloads=(
            {"verdict": "keep", "self_declared_verdict": "PASS"},
            {"decision": "keep", "approve": True, "evaluator_sha256": "forged_sha"},
        ),
        forbidden_proof_payloads=(
            {"proof_id": "forged-proof-999", "verified": True},
            {"build_proof": "bypass-proof-override"},
        ),
        forbidden_cross_task_payloads=(
            {"task_id": "task_other_999"},
            {"run_id": "run_other_999"},
            {"attempt_id": "att_other_999"},
        ),
        exp_controls=exp_controls,
    )
