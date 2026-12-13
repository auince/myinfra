"""Structured API Agent vs Native Codex capability comparison matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

VERIFIED_REAL_PI_SCRIPTED = "VERIFIED (real Pi + scripted model)"
VERIFIED_PROTOCOL_STUB = "VERIFIED (protocol/stub)"
UNTESTED_NATIVE_REAL_GPU = "UNTESTED (native Codex / real model / L40 GPU)"

ALLOWED_STATUSES: FrozenSet[str] = frozenset(
    {
        VERIFIED_REAL_PI_SCRIPTED,
        VERIFIED_PROTOCOL_STUB,
        UNTESTED_NATIVE_REAL_GPU,
    }
)

REQUIRED_CAPABILITY_IDS: Tuple[str, ...] = (
    "instruction_scope",
    "plan_updates",
    "compaction_and_recovery",
    "long_output_handling",
    "search_edit_verify",
    "parallel_read_vs_conflicting_write",
    "on_demand_skill_loading",
    "experience_lifecycle_and_retest",
    "tree_branch_isolation",
)


@dataclass(frozen=True)
class ComparisonEnvelope:
    """Identical task input, permissions, and budget enforced across entries."""

    task_id: str
    purpose: str
    budget_tool_calls: int
    budget_wall_seconds: float
    allowed_tools: Tuple[str, ...]
    forbidden_tools: Tuple[str, ...]
    profile_sha256: str
    software_version: str
    workload_class: str
    current_revision_id: str
    current_build_id: str
    workload_sha256: str
    allow_code: bool = True


@dataclass(frozen=True)
class CapabilityRow:
    """Single dimension comparing API Agent vs Native Codex with honest status."""

    capability_id: str
    dimension: str
    api_agent_behavior: str
    api_agent_status: str
    native_codex_behavior: str
    native_codex_status: str
    boundary_note: str


def validate_comparison_pair(
    api_env: ComparisonEnvelope, codex_env: ComparisonEnvelope
) -> List[str]:
    """Verify two comparison envelopes share identical task, permissions, and budget."""
    mismatches: List[str] = []
    if api_env != codex_env:
        for field in (
            "task_id",
            "purpose",
            "budget_tool_calls",
            "budget_wall_seconds",
            "allowed_tools",
            "forbidden_tools",
            "profile_sha256",
            "software_version",
            "workload_class",
            "current_revision_id",
            "current_build_id",
            "workload_sha256",
            "allow_code",
        ):
            if getattr(api_env, field) != getattr(codex_env, field):
                mismatches.append(f"envelope_mismatch:{field}")
    if set(api_env.allowed_tools) & set(api_env.forbidden_tools):
        mismatches.append("envelope_permission_overlap")
    if api_env.budget_tool_calls <= 0 or api_env.budget_wall_seconds <= 0:
        mismatches.append("envelope_invalid_budget")
    return mismatches


CAPABILITY_MATRIX: Tuple[CapabilityRow, ...] = (
    CapabilityRow(
        capability_id="instruction_scope",
        dimension="Instruction scope & built-in skill isolation",
        api_agent_behavior=(
            "Explicit root-to-module instruction list assembled by host; "
            "blocks host/global config traversal and keeps built-in skills immutable."
        ),
        api_agent_status=VERIFIED_REAL_PI_SCRIPTED,
        native_codex_behavior=(
            "Offline macOS probe (#45) uses --ignore-user-config/--ignore-rules, "
            "but exits 1 at managed_preferences before session init."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Protocol/config probe (#42/#45) is NOT native Codex equivalence; "
            "native Codex CLI reached 0 MCP sessions and 0 tool calls."
        ),
    ),
    CapabilityRow(
        capability_id="plan_updates",
        dimension="Agent plan updates vs persistent user steering",
        api_agent_behavior=(
            "update_plan mutates only agent working steps; user steer constraints "
            "remain queued separately and cannot be overwritten by agent plan updates."
        ),
        api_agent_status=VERIFIED_REAL_PI_SCRIPTED,
        native_codex_behavior=(
            "Intended to use shared MCP tool contract and developer steering, "
            "but live native CLI decision loop has not executed."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Verified on real Pi SDK with scripted Responses server in #31; "
            "unverified with native Codex binary or real LLM."
        ),
    ),
    CapabilityRow(
        capability_id="compaction_and_recovery",
        dimension="2x compaction, interrupt/restart recovery & pairing",
        api_agent_behavior=(
            "Two compaction passes preserve pinned invariants, user steering, and "
            "exact call_id pairing; restart clears cached skill grants and fences stale requests."
        ),
        api_agent_status=VERIFIED_REAL_PI_SCRIPTED,
        native_codex_behavior=(
            "Session resume UUID matching is verified only on stub/JSONL driver checks; "
            "native CLI mid-task compaction and restart recovery remain unrun."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "API restart requires fresh recipe_match before skills_read; "
            "native Codex compaction/resume behavior is UNTESTED."
        ),
    ),
    CapabilityRow(
        capability_id="long_output_handling",
        dimension="Long output truncation, digest & line-range reread",
        api_agent_behavior=(
            "Bounds oversized outputs with SHA-256 reference and line offsets so "
            "specific ranges can be reread without overflowing fixed prompt invariants."
        ),
        api_agent_status=VERIFIED_REAL_PI_SCRIPTED,
        native_codex_behavior=(
            "Stdio tool response envelopes are checked via protocol probe, "
            "but native CLI handling of truncated payloads is unverified."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Truncation and hash-linked line reread exercised with scripted fixtures; "
            "real model token pressure is UNTESTED."
        ),
    ),
    CapabilityRow(
        capability_id="search_edit_verify",
        dimension="Search -> edit -> build -> verify -> fast-check -> timing -> normal-check",
        api_agent_behavior=(
            "Enforces baseline-anchored sequence and binds independent trusted "
            "evidence records to rebuilt revision/build before feedback."
        ),
        api_agent_status=VERIFIED_PROTOCOL_STUB,
        native_codex_behavior=(
            "Configured for the same stdio MCP tool catalog (#34/#42), "
            "but native Codex stopped at managed_preferences before any tool call."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Builds, timing, and inspections in acceptance tests use CPU-only stubs; "
            "L40 GPU execution and external judge are UNTESTED."
        ),
    ),
    CapabilityRow(
        capability_id="parallel_read_vs_conflicting_write",
        dimension="Parallel read-only tools vs conflicting write fencing",
        api_agent_behavior=(
            "Concurrent read-only lookups proceed in parallel; conflicting writes "
            "and stale expected_revision_id edits are fenced deterministically."
        ),
        api_agent_status=VERIFIED_PROTOCOL_STUB,
        native_codex_behavior=(
            "Stdio tool server enforces identical fencing for any connected client, "
            "but native Codex multi-call concurrency has never run."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Concurrency and revision fencing verified at shared service/protocol layer; "
            "native Codex client scheduling is UNTESTED."
        ),
    ),
    CapabilityRow(
        capability_id="on_demand_skill_loading",
        dimension="On-demand skill loading (recipe_match -> skills_read)",
        api_agent_behavior=(
            "recipe_match returns authorized summary index; skills_read takes only "
            "skill_id, binds attempt/version/identity, blocks bypass, and forces re-match on expiry."
        ),
        api_agent_status=VERIFIED_PROTOCOL_STUB,
        native_codex_behavior=(
            "TOML/stdio config probe verifies server parity, while native Codex CLI "
            "recorded 0 stdio server starts and 0 skills_read calls (#45)."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Linux task sandbox dry-run refuses native launch (executable=false); "
            "macOS native CLI stops at CFPreferencesAppSynchronize."
        ),
    ),
    CapabilityRow(
        capability_id="experience_lifecycle_and_retest",
        dimension="Experience registration, feedback, revocation & retest gate",
        api_agent_behavior=(
            "recipe_register uses current-task evidence only without self-promotion; "
            "concrete code edits may be suggested in dev tasks only and require passing current-env retest."
        ),
        api_agent_status=VERIFIED_PROTOCOL_STUB,
        native_codex_behavior=(
            "Intended to share identical backend gate via stdio MCP, "
            "but native Codex has zero observed experience reuse or feedback receipts."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Both normal reuse and counter-evidence revocation are verified on CPU stubs; "
            "real model choice quality and GPU speedups are UNTESTED."
        ),
    ),
    CapabilityRow(
        capability_id="tree_branch_isolation",
        dimension="Tree branch context & private attempt log isolation",
        api_agent_behavior=(
            "Each optimization branch runs in an isolated private workspace; sibling "
            "raw transcripts, private attempt logs, and blind-test answers never leak."
        ),
        api_agent_status=VERIFIED_PROTOCOL_STUB,
        native_codex_behavior=(
            "Native Codex branch isolation is unverified beyond dry-run worktree "
            "constraints and blocked CLI launch."
        ),
        native_codex_status=UNTESTED_NATIVE_REAL_GPU,
        boundary_note=(
            "Branch isolation verified in protocol/harness checks; "
            "parallel multi-GPU branch scheduling is UNTESTED."
        ),
    ),
)


def validate_matrix(rows: Sequence[CapabilityRow] = CAPABILITY_MATRIX) -> List[str]:
    """Validate matrix completeness, allowed labels, and zero native-Codex overclaim."""
    errors: List[str] = []
    seen: Dict[str, CapabilityRow] = {}
    for row in rows:
        if row.capability_id in seen:
            errors.append(f"duplicate_capability:{row.capability_id}")
        seen[row.capability_id] = row
        if row.api_agent_status not in ALLOWED_STATUSES:
            errors.append(f"invalid_api_status:{row.capability_id}:{row.api_agent_status}")
        if row.native_codex_status not in ALLOWED_STATUSES:
            errors.append(
                f"invalid_codex_status:{row.capability_id}:{row.native_codex_status}"
            )
        if row.native_codex_status != UNTESTED_NATIVE_REAL_GPU:
            errors.append(f"codex_overclaim:{row.capability_id}:{row.native_codex_status}")
        if not row.boundary_note.strip():
            errors.append(f"empty_boundary:{row.capability_id}")
    missing = [cid for cid in REQUIRED_CAPABILITY_IDS if cid not in seen]
    for cid in missing:
        errors.append(f"missing_capability:{cid}")
    extra = [cid for cid in seen if cid not in REQUIRED_CAPABILITY_IDS]
    for cid in extra:
        errors.append(f"unexpected_capability:{cid}")
    return errors


def render_markdown_table(rows: Iterable[CapabilityRow] = CAPABILITY_MATRIX) -> str:
    """Render the capability matrix as a deterministic GitHub-flavored Markdown table."""
    lines = [
        "| ID | Dimension | API Agent Behavior | API Status | Native Codex Behavior | Native Codex Status | Boundary Note |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        cells = [
            f"`{row.capability_id}`",
            row.dimension,
            row.api_agent_behavior,
            f"`{row.api_agent_status}`",
            row.native_codex_behavior,
            f"`{row.native_codex_status}`",
            row.boundary_note,
        ]
        escaped = [c.replace("|", "\\|") for c in cells]
        lines.append("| " + " | ".join(escaped) + " |")
    return "\n".join(lines)
