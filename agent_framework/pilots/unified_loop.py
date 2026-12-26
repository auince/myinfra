"""Run-local Director planning and the shared source-overlay optimization loop."""

from __future__ import annotations

import ast
import difflib
import hashlib
import inspect
import json
import math
import os
import re
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from agent_framework.pilots.worker_launch import (
    SAFE_CANDIDATE_ENV_ALLOWLIST, isolated, seed_compile_cache,
)
from queue import Queue
from threading import Lock, RLock

from agent_framework import task_skills
from agent_framework.task_contract import assessment, task_context
from agent_framework.director_chat import ack_guidance, commit_guidance, clean_text, peek_guidance, run_populated, public_data
from agent_framework.env_snapshot import record_run_snapshot, update_run_workload, write_env_snapshot
from agent_framework.live_telemetry import LiveInspector, LiveRunTracker
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.multi_task_scheduler import run_experiment
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.redaction import PRIVATE_VALUE
from agent_framework.task_registry import get_adapter
from agent_framework.time_budget import TimeBudgetController, loop_budget

from .resume_state import validate_resume, load_history, restore_allocator, import_artifacts, copy_file, copy_tree, read_json
from .proposal_api import _Expired, _admit, complete_with_retry, parse_json_reply, provider_failure_limit, request_patch
from .qwen3_loop import transport
from .source_overlay import (
    SourceScope, _CORE_PACKAGES, _is_allowed_package_file, _judge_name, _source_path, _validate_extra_packages,
    apply_overlay, merge_overlays, preflight_overlay,
)
from .stage_gate import (
    LAYERS, normalize_layer, escalation_reason, failure_reason, request_decision, retry_suffix,
    validate_stop_evidence, confirmed_pass, beats_reference, abstention, branch_parents, evaluated, modified_files,
    resolve_parent_ids, screen_threshold, validate_director_plan, validate_inspect_action,
    validate_live_observe_decision, _VALID_INSPECT_TOOLS,
)
from .context_memory import ContextMemoryManager
from .unified_prompts import UNIFIED_DIRECTOR_PROMPT, UNIFIED_OPTIMIZER_PROMPT


class HardwareBusy(RuntimeError):
    """A lease was acquired, but the device check barred an actual trial."""


_SHORT_UNSTABLE_RETRY_MAX_S = 180.0


def _should_retry_unstable_stage1(result: dict, elapsed_s: float) -> bool:
    """Retry short Stage-1 trials once when baseline jitter caused unstable_baseline."""
    speedup = result.get("speedup")
    return (
        result.get("status") == "INVALID"
        and "unstable_baseline" in (result.get("reasons") or ())
        and elapsed_s <= _SHORT_UNSTABLE_RETRY_MAX_S
        and isinstance(speedup, (int, float))
        and not isinstance(speedup, bool)
        and speedup >= 1.0
    )


class InvalidReceipt(ValueError):
    """A fixed, non-sensitive diagnosis suitable for the Director."""


def planning_failure(task_id, history, wave, exc):
    provider = isinstance(exc, transport.TransportError)
    reason = "provider_failed" if provider else "director_failed"
    row = dict(task_id=task_id, wave=wave, round=len(history) + 1, node_id=None,
               status="INVALID", promoted=False, reasons=[reason], speedup=0.0,
               stage1_screen=None, stage2_realistic=None)
    if provider:
        fatal = transport.is_permanent_error(exc) or provider_failure_limit([*history, row])
    else:
        row["diagnostic"] = clean_text(str(exc))[:600]
        recent = [*history[-2:], row]
        fatal = len(recent) == 3 and all("director_failed" in r.get("reasons", []) for r in recent)
    return row, reason if fatal else None


class WavePlanner:
    """Keep immutable parents and one mailbox snapshot for a wave of siblings."""

    def __init__(self, config, traces, controller, retries):
        self.state_lock = RLock()
        self.config = config
        self.traces = traces
        self.controller = controller
        self.retries = retries
        self.catalog = task_skills.SkillCatalog()
        self.loaded = {}
        self.unknown = []
        self.pending = []
        self.guidance = []
        self.wave = 0
        self.parent = None
        self.same_parent_waves = 0
        self.last_promotion_wave = 0
        self.active_layer = None
        self.gpu_attempted_nodes = 0
        self.layers_tried = Counter()
        self.layers_passed = Counter()
        self.layers_evaluated = Counter()
        self.layers_near_miss = Counter()

    def layer_state(self):
        with self.state_lock:
            return dict(gpu_attempted_nodes=self.gpu_attempted_nodes, active_layer=self.active_layer,
                        layers_tried={layer: self.layers_tried[layer] for layer in LAYERS},
                        layers_passed={layer: self.layers_passed[layer] for layer in LAYERS},
                        layers_evaluated={layer: self.layers_evaluated[layer] for layer in LAYERS},
                        layers_near_miss={layer: self.layers_near_miss[layer] for layer in LAYERS},
                        unexplored_layers=[layer for layer in LAYERS if not self.layers_tried[layer]])

    def record_result(self, row, threshold):
        """Use the same completed-receipt accounting in serial and rolling execution."""
        with self.state_lock:
            if row.get("gpu_attempted"):
                self.gpu_attempted_nodes += 1
            if row.get("promoted"):
                self.last_promotion_wave = self.wave
            layer = row.get("layer")
            if not layer:
                return
            if row.get("gpu_attempted") or row.get("stage1_screen") is not None:
                self.layers_tried[layer] += 1
            if evaluated(row, "stage1_screen"):
                self.layers_evaluated[layer] += 1
            if row["status"] == "PASS":
                self.layers_passed[layer] += 1
            result = row.get("stage2_realistic") or row.get("stage1_screen")
            if (isinstance(result, dict) and result.get("status") == "REJECT"
                    and result.get("correctness_ok") is False
                    and isinstance(result.get("speedup"), (int, float))
                    and result["speedup"] >= threshold and result.get("reasons")):
                self.layers_near_miss[layer] += 1

    @property
    def stop_outcome(self):
        kind = self.plan_data.get("stop_kind")
        return kind if kind in ("blocked", "screened") else "director"

    @property
    def waves_since_promotion(self):
        with self.state_lock:
            return self.wave - self.last_promotion_wave

    def _consult(self, context, inspector, limit, check=None):
        live = check is not None
        if packages := context["workload"].get("environment_packages"):
            context["environment_packages"] = packages
        prefix = f"director_{self.wave:04d}"
        if live:
            prefix += f"_live_{check:02d}"
        results = context.setdefault("inspect_results", [])
        context.update(mode="live_observe" if live else "wave_plan",
                       available_inspect_tools=list(_VALID_INSPECT_TOOLS) if inspector else [])
        turn = context.get("inspect_turns_used", 0)
        while True:
            context["inspect_turns_remaining"] = max(0, limit - turn) if inspector else 0
            suffix = f"_turn_{turn + 1:02d}" if live else (f"_turn_{turn:02d}" if turn else "")
            skill_turn = context.get("skill_turn", 0)
            context["skill_turns_remaining"] = max(0, 3 - skill_turn)
            if skill_turn:
                suffix += f"_skills_{skill_turn:02d}"
            path = self.traces / (prefix + suffix + retry_suffix(context))
            prompt = UNIFIED_DIRECTOR_PROMPT + json.dumps(context, ensure_ascii=False, allow_nan=False)
            answer = complete_with_retry(self.config, prompt, path, self.controller, self.retries)
            plan = parse_json_reply(answer, allow_inspects=True)
            # A first-turn selection is provisional until the Director sees the bodies.
            if "director_skills" in plan or plan.get("action") == "load_skills":
                cards, issues = self.catalog.select(plan.get("director_skills"), "director")
                if (plan.get("action") == "load_skills" or cards != context["loaded_director_skills"]
                        or issues != context.get("skill_issues", {})):
                    if not context["skill_turns_remaining"]:
                        raise ValueError("skill selection budget exhausted")
                    context.update(loaded_director_skills=cards, skill_issues=issues,
                                   unknown_skills=list(issues), skill_turn=skill_turn + 1)
                    if plan.get("action") != "inspect":
                        continue
            if plan.get("action") != "inspect":
                plan.setdefault("director_skills", [*context["loaded_director_skills"],
                                                   *context.get("skill_issues", {})])
                return plan
            if not context["inspect_turns_remaining"]:
                raise ValueError("inspection budget exhausted")
            validate_inspect_action(plan)
            tracker = getattr(inspector, "live_tracker", None)
            if tracker:
                tracker.record_event("director_inspect", wave=self.wave, check_index=check,
                                     queries=plan["queries"], reason=plan["reason"])
            results.extend(inspector.execute_queries(plan["queries"]))
            turn += 1
            context["inspect_turns_used"] = turn

    def observe_inflight(self, *, task_id, check_index, inflight_runs, history, hardware, workload,
                         best_id, parents, slots, chain_best=False, package_files=None,
                         inspector=None, max_inspect_turns=3):
        context = dict(task_id=task_id, wave=self.wave, check_index=check_index, inflight_runs=inflight_runs,
                       history=history[-8:], hardware=hardware, workload=task_context(workload), best_node_id=best_id,
                       eligible_parents=[best_id] if chain_best else list(parents), branches_per_wave=slots,
                       layer_state=self.layer_state(), package_files=package_files or workload.get("package_files", []),
                       available_skills=self.catalog.describe(), loaded_director_skills=self.loaded)
        if getattr(self, "memory", None):
            context["history"], context["context_memory"] = self.memory.context("live_observe", history=history, layer=self.active_layer)
        if getattr(self, "prior_conversation_summary", None):
            context["prior_conversation_summary"] = self.prior_conversation_summary
        if self.controller:
            context["time_budget"] = self.controller.snapshot_dict()
        for attempt in (1, 2):
            try:
                plan = self._consult(context, inspector, max_inspect_turns, check_index)
                validate_live_observe_decision(plan, parents)
                break
            except (ValueError, TypeError, KeyError) as exc:
                if attempt == 2:
                    raise
                context.update(retry_feedback=clean_text(str(exc))[:600], attempt=attempt + 1)
        items = []
        if plan["action"] == "dispatch":
            items = [self._build_branch_meta_prompt(plan, branch) for branch in plan["branches"][:slots]]
        return plan, items

    def plan(self, *, task_id, history, hardware, workload, best_id, parents, slots, chain_best=False,
             package_files=None, inspector=None, max_inspect_turns=3, inflight_nodes=None,
             scheduler_pressure=None):
        with self.state_lock:
            self.gpu_attempted_nodes = max(
                self.gpu_attempted_nodes, sum(bool(r.get("gpu_attempted")) for r in history))
            recent = history[-12:]
            convergence = dict(waves_since_promotion=self.waves_since_promotion,
                               same_parent_waves=self.same_parent_waves,
                               recent_abstentions=sum("optimizer_abstained" in r.get("reasons", []) for r in recent),
                               total_rounds=len(history))
            self.wave += 1
            self.pending = []
            layers = self.layer_state()
        context = dict(task_id=task_id, round=len(history) + 1, wave=self.wave, branches_per_wave=slots,
                       hardware=hardware, workload=task_context(workload), history=recent, best_node_id=best_id,
                       convergence_state=convergence, layer_state=layers,
                       package_files=package_files or workload.get("package_files", []),
                       mergeable_pass_parents=[
                           dict(node_id=r["node_id"], files=r.get("modified_files", r.get("files", [])))
                           for r in history if r.get("status") == "PASS" and r.get("node_id") in parents
                           and not chain_best],
                       eligible_parents=[best_id] if chain_best else list(parents),
                       available_skills=self.catalog.describe(), loaded_director_skills=self.loaded,
                       unknown_skills=self.unknown, user_guidance=[])
        if getattr(self, "memory", None):
            context["history"], context["context_memory"] = self.memory.context("wave_plan", history=history, layer=self.active_layer)
        if getattr(self, "prior_conversation_summary", None):
            context["prior_conversation_summary"] = self.prior_conversation_summary
        if self.controller:
            context["time_budget"] = self.controller.snapshot_dict()
        if inflight_nodes:
            context["inflight_nodes"] = inflight_nodes
        if scheduler_pressure is not None:
            context["scheduler_pressure"] = scheduler_pressure
        with _guidance_lock:
            ids = peek_guidance(self.traces.parent, context)

        def consult(ctx):
            if self.config is None:
                # A local proposal callback can operate without an LLM director.
                branch = dict(focus="source", hypothesis="caller proposal", instructions="evaluate")
                return dict(action="branch", parent_id=best_id if chain_best else "base",
                            reason="local proposal callback", branches=[branch.copy() for _ in range(slots)])
            return self._consult(ctx, inspector, max_inspect_turns)

        def validate_stop(plan):
            validate_director_plan(plan, parents)
            validate_stop_evidence(plan, history)

        plan = request_decision(consult, context, history,
                                validate_stop=validate_stop,
                                validate_plan=lambda p: validate_director_plan(p, parents))
        loaded, issues = self.catalog.select(plan.get("director_skills", list(self.loaded)), "director")
        if self.config is not None:
            with _guidance_lock:
                ack_guidance(self.traces.parent, ids, context["round"], None)
        with self.state_lock:
            self.active_layer = normalize_layer(plan.get("layer"))
            self.loaded, self.unknown = loaded, list(issues)
            self.guidance = context["user_guidance"]
            self.parent_ids = ([best_id] if chain_best or plan["action"] == "stop"
                               else resolve_parent_ids(plan, parents))
            parent = self.parent_ids[0]
            self.same_parent_waves = self.same_parent_waves + 1 if parent == self.parent else 1
            self.parent = parent
            self.pending = plan["branches"][:slots]
            self.plan_data = plan
            return bool(self.pending)

    def take(self):
        """Return persistable metadata separately from private, transient prompt inputs."""
        return self._build_branch_meta_prompt(self.plan_data, self.pending.pop(0))

    def _build_branch_meta_prompt(self, plan, branch):
        loaded, missing = self.catalog.select(plan.get("director_skills", list(self.loaded)), "director")
        defaults = [*plan.get("optimizer_skills", []), *plan.get("skill_ids", [])]
        names = [*branch.get("skills", defaults), *branch.get("skill_ids", [])]
        bodies, issues = self.catalog.select(names, "optimizer")
        selected = dict(director_skills=list(loaded), optimizer_skills=list(bodies),
                        director_sha256=self.catalog.digests(loaded), optimizer_sha256=self.catalog.digests(bodies),
                        skill_issues={"director": missing, "optimizer": issues},
                        unknown_skills=list(dict.fromkeys([*missing, *issues])))
        layer = normalize_layer(branch.get("layer")) or normalize_layer(plan.get("layer"))
        with self.state_lock:
            self.active_layer = layer
        meta = dict(wave=self.wave, branch=branch, layer=layer, director_reason=plan["reason"], selected_skills=selected)
        prompt = dict(assigned_skills=bodies, unknown_skills=list(issues), skill_issues=issues,
                      user_guidance=self.guidance)
        # Include messages arriving while the Director was generating this wave.
        with _guidance_lock:
            peek_guidance(self.traces.parent, prompt)
        self.guidance = prompt["user_guidance"]
        return meta, prompt


def apply_proposal(source, proposal, overlay, targets, package, *, extra_sources=None, extra_packages=None,
                   allow_package_edits=False, apply_fn=None):
    if not isinstance(proposal, dict):
        raise ValueError("invalid proposal")
    patch = dict(proposal)
    for key in ("diagnosis", "rationale"):
        if not isinstance(patch.pop(key, ""), str):
            raise ValueError("invalid proposal text")
    options = dict(package_name=package, extra_sources=extra_sources, allow_package_edits=allow_package_edits)
    if extra_packages:
        options["extra_packages"] = extra_packages
    (apply_fn or apply_overlay)(source, patch, overlay, targets, **options)


def _write_replay_step(root, spec, node, overlay, parent_overlays, proposal, package, extra_sources,
                       extra_packages=None):
    """Capture the delta against the exact input, before temporary merged sources are removed."""
    try:
        ids = node["parent_ids"]
        source = parent_overlays[ids[0]] if len(ids) == 1 else root / "merged"
        source = source.resolve()
        packages = _validate_extra_packages(source, package, extra_packages)
        # Each touched package may also acquire an empty kernel initializer.
        names = set(proposal.get("file_edits", {})) | set(proposal.get("new_files", {}))
        for pkg in (package, *packages):
            init = f"{pkg}/_myinfra_kernels/__init__.py"
            if (overlay / init).is_file():
                names.add(init)
        files, patch = {}, bytearray()
        for name in sorted(names):
            if not _is_allowed_package_file(name, package, extra_sources, packages):
                return
            original = _source_path(source, name, extra_sources or {}, packages)
            edited = overlay / name
            if any(p.resolve() != p.absolute() for p in (original, edited)):
                return
            before = original.read_bytes() if original.is_file() else None
            after = edited.read_bytes()
            if before == after:
                continue
            files[name] = dict(before_sha256=hashlib.sha256(before).hexdigest() if before is not None else None,
                               after_sha256=hashlib.sha256(after).hexdigest())
            if before is None:
                # The Git header also represents an added empty __init__.py.
                patch.extend(f"diff --git a/{name} b/{name}\nnew file mode 100644\n".encode())
            for line in difflib.diff_bytes(difflib.unified_diff, (before or b"").splitlines(True),
                                           after.splitlines(True), b"/dev/null" if before is None else f"a/{name}".encode(),
                                           f"b/{name}".encode()):
                patch.extend(line)
                if not line.endswith(b"\n"):
                    patch.extend(b"\n\\ No newline at end of file\n")
        if PRIVATE_VALUE.search(patch.decode()):
            return
        step = {k: node[k] for k in ("node_id", "task_id", "parent_ids", "layer", "round", "wave")}
        step.update(schema="myinfra-replay-step/v1", source_root=str(spec.source_root),
                    modified_files=list(files), files=files,
                    proposal_sha256=hashlib.sha256((root / "proposal.json").read_bytes()).hexdigest(),
                    created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        with os.fdopen(os.open(root / "patch.diff", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
            stream.write(patch)
        write_env_snapshot(root / "replay_step.json", step)
    except Exception:
        # Optional replay artifacts must never invalidate a trial or log source text.
        return


def _safe_json(value):
    """Preserve failed measurements without emitting nonstandard JSON numbers."""
    if isinstance(value, dict):
        return {k: _safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _device_context(snapshot, devices):
    """Describe the candidate pool without probing the controller or claiming a lease."""
    snapshot = snapshot or {}
    rows = (snapshot.get("gpus") or {}).get("devices") or []
    target = (snapshot.get("runtime") or {}).get("target_python") or {}
    # Importing a package in the target interpreter does not establish driver support.
    version = target.get("triton.__version__")
    result = []
    for device in devices:
        for row in rows:
            if str(row.get("index")) != str(device):
                continue
            info = {k: row.get(k) for k in ("name", "compute_cap", "memory_total_mib")}
            sources = {}
            for key in ("triton_supported", "bf16_tensor_cores"):
                value = row.get(key)
                info[key] = value if isinstance(value, bool) else None
                sources[key] = "device_snapshot" if info[key] is not None else "unknown"
            if info["bf16_tensor_cores"] is None:
                match = re.fullmatch(r"(?:sm_)?([1-9]\d?)\.?(\d)", str(info["compute_cap"]))
                if match:
                    info["bf16_tensor_cores"] = int(match[1]) >= 8
                    sources["bf16_tensor_cores"] = "compute_cap_estimate"
            result.append(dict(info, index=str(device), target_triton_version=version,
                               capability_sources=sources))
            break
    return result


def _traceback_excerpt(root, exc):
    candidates = [exc.stderr, exc.output]
    for arm in ("b2", "c", "b1", ""):
        directory = root / arm
        for path in (directory / "driver.log", *sorted(directory.glob("driver_rank*.log")),
                     directory / "stderr.log", directory / "stderr", directory / "run.log"):
            try:
                if not path.is_file() or path.resolve() != path.absolute():
                    continue
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 16384))
                    candidates.append(stream.read())
            except OSError:
                continue
    fallback = ""
    for data in candidates:
        if not data:
            continue
        text = data.decode(errors="replace") if isinstance(data, bytes) else data
        start = text.rfind("Traceback (most recent call last):")
        if start >= 0:
            return clean_text(text[start:].strip()[-2000:])
        fallback = fallback or clean_text(text.strip()[-2000:])
    return fallback


def _outline_source(text: str) -> list[str]:
    """Return compact class/function line ranges so large files don't overflow prompt context."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [f"lines 1-{len(text.splitlines())}"]
    items: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            items.append(f"def {node.name} (L{node.lineno}-L{node.end_lineno})")
        elif isinstance(node, ast.ClassDef):
            items.append(f"class {node.name} (L{node.lineno}-L{node.end_lineno})")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    items.append(f"  .{child.name} (L{child.lineno}-L{child.end_lineno})")
    return items


def _read_window(source_root: Path, rel_file: str, start_line: int, end_line: int, max_lines: int = 260) -> str:
    return _window((source_root / rel_file).read_text(encoding="utf-8"), start_line, end_line, max_lines)


def _window(text: str, start_line: int, end_line: int, max_lines: int = 260) -> str:
    lines = text.splitlines()
    lo = max(1, int(start_line))
    hi = min(len(lines), max(lo, int(end_line)), lo + max_lines - 1)
    return "\n".join(f"{i}: {lines[i - 1]}" for i in range(lo, hi + 1))


_guidance_lock = Lock()


def _complete(config, traces, label, prompt, context, controller, api_retries, *, allow_reads=False):
    if controller:
        context["time_budget"] = controller.snapshot_dict()
    with _guidance_lock:
        peek_guidance(traces.parent, context)
    prompt += json.dumps(context, ensure_ascii=False, allow_nan=False)
    answer = complete_with_retry(
        config, prompt, traces / label, controller, api_retries,
    )
    return parse_json_reply(answer, allow_reads=allow_reads)


def _symbol_window(text: str, symbol: str, max_lines: int = 260) -> str:
    """Return the line window for a named def/class (or first substring match)."""
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError("invalid symbol")
    target = symbol.strip().split(".")[-1]
    try:
        tree = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == target:
                return _window(text, node.lineno, node.end_lineno or node.lineno + max_lines - 1, max_lines)
    lines = text.splitlines()
    for idx, line in enumerate(lines, 1):
        if target in line:
            return _window(text, max(1, idx - 5), idx + max_lines - 6, max_lines)
    return ""


def _search_packages(source: Path, pattern: str, package: str | None, packages: dict[str, Path],
                     target_pkg: str | None = None, *, extra_sources=None,
                     max_files: int = 1500, max_bytes: int = 256 * 1024):
    if not isinstance(pattern, str) or not pattern.strip() or len(pattern) > 128:
        raise ValueError("invalid search pattern")
    needle = pattern.strip().casefold()
    roots = {}
    if package:
        roots[package] = source / package
    roots.update(packages)
    extras = extra_sources or {}
    if target_pkg is not None:
        if target_pkg == "_pipeline":
            if not extras:
                raise ValueError("unapproved search package")
            roots = {}
        elif target_pkg not in roots:
            raise ValueError("unapproved search package")
        else:
            roots = {target_pkg: roots[target_pkg]}
    matched_files, snippets = [], []
    scanned = 0

    def _scan_file(rel: str, fpath: Path):
        nonlocal scanned
        if needle in rel.casefold() and len(matched_files) < 30 and rel not in matched_files:
            matched_files.append(rel)
        if scanned >= max_files:
            return
        scanned += 1
        try:
            if fpath.stat().st_size > max_bytes:
                return
            text = fpath.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return
        if needle in text.casefold():
            if len(matched_files) < 30 and rel not in matched_files:
                matched_files.append(rel)
            if len(snippets) < 20:
                for lineno, line in enumerate(text.splitlines(), 1):
                    if needle in line.casefold():
                        snippets.append(f"{rel}:{lineno}: {line.strip()[:140]}")
                        if len(snippets) >= 20:
                            break

    # Always scan authorized _pipeline/ files first when included.
    if (target_pkg is None or target_pkg == "_pipeline") and extras:
        for rel in sorted(extras):
            if not rel.startswith("_pipeline/"):
                continue
            try:
                fpath = _source_path(source, rel, extras, packages)
                if not fpath.is_symlink() and fpath.is_file():
                    _scan_file(rel, fpath)
            except (ValueError, OSError):
                continue

    # Prioritize primary package, then _CORE_PACKAGES in order, then remaining companions.
    ordered_pkgs = []
    if target_pkg is None:
        if package and package in roots:
            ordered_pkgs.append(package)
        for core in _CORE_PACKAGES:
            if core in roots and core not in ordered_pkgs:
                ordered_pkgs.append(core)
        for name in sorted(roots):
            if name not in ordered_pkgs:
                ordered_pkgs.append(name)
    else:
        ordered_pkgs = list(roots)

    for pkg in ordered_pkgs:
        default_root = roots[pkg]
        local = source / pkg
        root = local if local.is_dir() and not local.is_symlink() else default_root
        if root.is_symlink() or not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".") and d.casefold() not in {"__pycache__", "tests"}
                and not _judge_name(d) and not (Path(dirpath) / d).is_symlink()
            )
            for fname in sorted(filenames):
                if not fname.endswith(".py") or fname.startswith(".") or _judge_name(fname):
                    continue
                fpath = Path(dirpath) / fname
                if fpath.is_symlink():
                    continue
                rel = f"{pkg}/{fpath.relative_to(root).as_posix()}"
                _scan_file(rel, fpath)
            if len(matched_files) >= 30 and len(snippets) >= 20:
                break
        if len(matched_files) >= 30 and len(snippets) >= 20:
            break
    return dict(pattern=pattern.strip(), files=matched_files, matches=snippets, scanned_files=scanned)


def _optimize(config, traces, source, targets, context, controller, api_retries, *, extra_sources=None,
              extra_packages=None, trace_prefix=None, allow_package_reads=False):
    source = source.resolve()
    package = context.get("package_name")
    packages = _validate_extra_packages(source, package, extra_packages)

    def read(name):
        if package and not _is_allowed_package_file(name, package, extra_sources, packages):
            raise ValueError("unapproved source window")
        if (not package or not allow_package_reads) and name not in targets:
            raise ValueError("unapproved source window")
        path = _source_path(source, name, extra_sources or {}, packages)
        if path.resolve() != path.absolute() or not path.is_file():
            raise ValueError("unapproved source window")
        return path.read_text(encoding="utf-8")

    files = {name: read(name) for name in targets}
    if sum(map(len, files.values())) <= 45_000:
        context["sources"] = files
    else:
        context["sources"] = {name: text[:45000 // len(files)] for name, text in files.items()}
        context["outlines"] = {name: _outline_source(text)[:max(1, 300 // len(files))]
                               for name, text in files.items()}
    context["windows"] = []
    max_read_turns = 6
    for turn in range(1, max_read_turns + 2):
        remaining = max_read_turns - (turn - 1)
        context["read_turns_remaining"] = remaining
        prefix = trace_prefix or f"optimizer_{context['node_id']}"
        label = f"{prefix}{retry_suffix(context)}_turn_{turn}"
        data = _complete(config, traces, label, UNIFIED_OPTIMIZER_PROMPT, context, controller,
                         api_retries, allow_reads=(remaining > 0))
        if data.get("action") == "search":
            if remaining <= 0:
                raise ValueError("too many source requests")
            if not allow_package_reads:
                raise ValueError("unapproved source window")
            result = _search_packages(source, data.get("pattern", ""), package, packages, data.get("package"),
                                      extra_sources=extra_sources)
            context["windows"].append(dict(search=result))
            continue
        if data.get("action") != "read":
            return data
        for window in data["requests"]:
            name = window["file"]
            if name not in files:
                files[name] = read(name)
            if "symbol" in window and "start_line" not in window:
                lines = _symbol_window(files[name], window["symbol"])
            else:
                lines = _window(files[name], window["start_line"], window["end_line"])
            context["windows"].append(dict(file=name, lines=lines))
    raise ValueError("too many source requests")


def _measure(adapter, spec, root, overlay, node, label, queue, bwrap, controller, clock,
             *, device_pool=None, priority=0, live_tracker=None, cache_root=None):
    candidates, gpu_count = tuple(spec.devices), None
    if device_pool is not None and spec.devices:
        candidates, gpu_count = tuple(device_pool), len(spec.devices)

    def evaluate(leased_devices=None):
        active_devices = tuple(leased_devices) if leased_devices is not None else tuple(spec.devices)
        leased_spec = replace(spec, devices=active_devices) if active_devices != tuple(spec.devices) else spec
        _admit(controller)
        if check := getattr(adapter, "require_free", None):
            check(leased_spec)
        labels = ("b1", "c", "b2")
        arm_specs = tuple(zip(labels, getattr(adapter, "arm_names", labels), strict=True))
        arms = iter(arm_specs)

        node_id = node["node_id"]
        node["gpu_attempted"] = bool(active_devices)
        candidate = {}
        if live_tracker:
            live_tracker.register_trial_start(node_id, task_id=node["task_id"], label=label,
                parent_ids=node["parent_ids"], devices=active_devices, root=root, overlay=overlay,
                layer=node.get("metadata", {}).get("layer"), modified_files=node.get("modified_files", ()))

        def trial(path, settings=leased_spec):
            name, folder = next(arms)
            arm = root / folder
            cache_base = Path(cache_root) if cache_root is not None else (
                root.parent.parent if root.name == label and label == "stage2_realistic" else root.parent
            )
            baseline_cache = cache_base / f"_baseline_compile_cache_{label}"
            if name == "b1" and baseline_cache.is_dir() and not baseline_cache.is_symlink():
                seed_compile_cache(baseline_cache, arm)
            power = GpuPowerMonitor(active_devices)
            callback = live_tracker and live_tracker.update_arm(node_id, name, arm_dir=arm, monitor=power)
            try:
                with power:
                    receipt = adapter.run_arm(settings, arm, path, bwrap=bwrap)
            finally:
                if path is not None:
                    candidate.update(power.summary())
                    node["gpu_telemetry"] = candidate
            if name == "b1":
                seed_compile_cache(arm, root / arm_specs[1][1])
                seed_compile_cache(arm, root / arm_specs[2][1])
                # Publish the first clean baseline compile cache atomically for reuse across nodes.
                if path is None and not baseline_cache.exists():
                    tmp_cache = cache_base / f"._baseline_cache_tmp_{label}_{node_id}_{os.getpid()}"
                    try:
                        seed_compile_cache(arm, tmp_cache)
                        if tmp_cache.is_dir() and not baseline_cache.exists():
                            os.replace(tmp_cache, baseline_cache)
                    except OSError:
                        pass
                    finally:
                        if tmp_cache.exists():
                            shutil.rmtree(tmp_cache, ignore_errors=True)
            if callback:
                callback(power.live_snapshot(tail_samples=20))
            device = receipt.get("device") if isinstance(receipt, dict) else getattr(receipt, "device", None)
            if _requires_cuda(adapter, spec) and not str(device).startswith("cuda"):
                raise InvalidReceipt("cuda_unavailable")
            return receipt

        start = clock()
        result = {}
        try:
            result = adapter.judge_bcb(leased_spec, trial, overlay)
        finally:
            if live_tracker:
                live_tracker.register_trial_end(node_id, status=result.get("status", "INVALID"),
                                                speedup=_safe_json(result.get("speedup")))
        raw = result.pop("_raw_verdict", None)
        if raw is not None:
            raw.update(gpu_telemetry=candidate)
            write_env_snapshot(root / "raw_verdict.json", _safe_json(raw))
        result["leased_devices"] = list(active_devices)
        result["gpu_telemetry"] = candidate or GpuPowerMonitor(()).summary()
        if controller:
            controller.record_trial(clock() - start)
        return result

    _admit(controller)
    return run_experiment(queue, node["task_id"], node["node_id"], node["parent_ids"],
                          label, candidates, evaluate, gpu_count=gpu_count, priority=priority)


def _requires_cuda(adapter, spec):
    check = getattr(adapter, "requires_cuda", None)
    return bool(spec.devices) if check is None else check(spec)


def _checked(result, spec, confirmation, adapter=None):
    """Enforce execution and coverage evidence before admitting any promotion."""
    if (result.get("status") != "INVALID" and _requires_cuda(adapter, spec)
            and not str(result.get("device", "")).startswith("cuda")):
        raise InvalidReceipt("cuda_unavailable")
    if confirmation and callable(getattr(spec, "validate_confirmation", None)):
        spec.validate_confirmation(result)
    if result["status"] == "PASS" and (
            result["correctness_ok"] is not True or not math.isfinite(result["speedup"])
            or result["speedup"] < spec.min_speedup):
        raise InvalidReceipt("inconsistent_verdict")
    return result


def run_unified_loop(spec, work_dir, config_dir, *, adapter="generic", targets=None,
                     branches_per_wave=3, max_rounds=None, duration_s=None, grace_s=None, unlimited=False,
                     max_stagnant_waves: int = 12, chain_best=False, api_retries=2, scheduler_queue=None, task_id=None,
                     clock=time.monotonic, workload_ref=None, snapshot_fn=None, measure_fn=None,
                     device_pool: tuple[str, ...] | None = None,
                     live_observe: bool | None = None, live_observe_delay_s: float = 25.0,
                     live_observe_interval_s: float = 60.0, max_live_consults_per_wave: int = 2,
                     max_midflight_branches_per_wave: int = 2, rolling_replenish: bool | None = None,
                     prefetch_waves: bool | None = None,
                     resume_from: str | Path | None = None, memory_dir: str | Path | None = None):
    """Plan waves from qualified parents. Each round consumes one branch slot."""
    if isinstance(adapter, str):
        adapter = get_adapter(adapter)
    if bind := getattr(adapter, "for_execution", None):
        adapter = bind(spec, Path(work_dir), config_dir, scheduler_queue, device_pool)
    task_id = task_id or adapter.name
    restricted = targets is not None
    targets = tuple(targets) if restricted else adapter.targets(spec, None)
    package = adapter.package(spec)
    snapshot_fn = snapshot_fn or record_run_snapshot
    measure_fn = measure_fn or _measure
    if live_observe is None:
        live_observe = measure_fn is _measure
    work = Path(work_dir).resolve()
    config = Path(config_dir) if config_dir is not None else None
    checkout = adapter.checkout(spec) if hasattr(adapter, "checkout") else spec.source_root
    if work.is_relative_to(checkout) or checkout.is_relative_to(work):
        raise ValueError("keep run and checkout directories separate")
    if run_populated(work):
        raise FileExistsError("run directory already populated")
    prev = validate_resume(resume_from, work, checkout, task_id) if resume_from is not None else None
    prior_history = load_history(prev) if prev else []
    allocator = restore_allocator(prev, task_id, prior_history) if prev else NodeIdAllocator(task_id)
    if type(branches_per_wave) is not int or branches_per_wave < 1:
        raise ValueError("expected positive branches_per_wave")
    if type(max_stagnant_waves) is not int or max_stagnant_waves < 1:
        raise ValueError("expected positive max_stagnant_waves")
    if type(api_retries) is not int or api_retries < 0:
        raise ValueError("expected nonnegative api_retries")
    if rolling_replenish is not None and not isinstance(rolling_replenish, bool):
        raise ValueError("expected bool or None for rolling_replenish")
    duration_s, max_rounds, unlimited = loop_budget(duration_s, max_rounds, unlimited)
    extra_sources = adapter.extra_sources(spec) if hasattr(adapter, "extra_sources") else {}
    extra_packages = adapter.extra_packages(spec) if hasattr(adapter, "extra_packages") else {}
    sources = dict(extra_sources=extra_sources, extra_packages=extra_packages)
    # Legacy custom hooks without additional sources keep their original signature.
    hook_sources = {key: value for key, value in sources.items() if value}
    namespace = getattr(adapter, "allow_namespace_package", False)
    scope = SourceScope(spec.source_root, package, targets, restricted=restricted,
                        allow_namespace_package=namespace, **sources)
    if any(work.is_relative_to(p) or p.is_relative_to(work) for p in scope.extra_packages.values()):
        raise ValueError("keep run and companion package directories separate")
    pool_devices = tuple(spec.devices)
    if device_pool is not None:
        pool_devices = tuple(dict.fromkeys(str(int(d)) for d in device_pool))
        if len(pool_devices) < len(spec.devices):
            raise ValueError("device_pool too small for task")
    parallel_trials = 1
    if (scheduler_queue is not None or live_observe) and len(spec.devices) == 1 and len(pool_devices) > 1:
        extra = max_midflight_branches_per_wave if live_observe else 0
        parallel_trials = min(len(pool_devices), branches_per_wave + max(0, extra))
    rolling = (parallel_trials > 1) if rolling_replenish is None else rolling_replenish
    prefetch = (rolling and unlimited) if prefetch_waves is None else bool(prefetch_waves)
    # Extra trial workers may wait for a lease, even with explicit single-GPU rolling.
    local_devices = None
    if scheduler_queue is None and spec.devices and (parallel_trials > 1 or rolling):
        local_devices = Queue()
        if parallel_trials > 1:
            for device in pool_devices:
                local_devices.put((device,))
        else:
            local_devices.put(pool_devices[:len(spec.devices)])
    controller = (TimeBudgetController(duration_s, grace_s=grace_s, clock=clock, devices=parallel_trials)
                  if duration_s is not None else None)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    traces = work / "api-traces"
    traces.mkdir(mode=0o700)
    journal = work / "journal.jsonl"
    journal.touch(mode=0o600, exist_ok=False)
    allocator.write_lineage(work / "lineage.json")
    if prev:
        with journal.open("w", encoding="utf-8") as stream:
            for row in prior_history:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        copy_tree(prev / "api-traces", traces)
        copy_file(prev / "director_events.jsonl", work / "director_events.jsonl")
        copy_file(prev / "memory_summary.json", work / "memory_summary.json")
        chat = work / "director_chat.jsonl"
        if chat.exists():
            # Guidance may have been queued in the new run before it started.
            existing_chat = chat.read_bytes()
            chat.unlink()
            copy_file(prev / "director_chat.jsonl", chat)
            with os.fdopen(os.open(chat, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600), "ab") as stream:
                if stream.tell() and existing_chat:
                    stream.write(b"\n")
                stream.write(existing_chat)
            chat.chmod(0o600)
        else:
            copy_file(prev / "director_chat.jsonl", chat)
    resumed_rounds = len(prior_history)
    resume_metadata = dict(source_session=str(prev.parent), source_name=prev.name,
                           resumed_rounds=resumed_rounds) if prev else None
    confirmation = adapter.stage2_spec(spec)
    threshold = screen_threshold(spec.min_speedup, confirmation, spec.screen_min_speedup)
    staged = dict(stage1_screen=dict(adapter.summary_fields(spec), screen_min_speedup=threshold),
                  stage2_realistic=adapter.summary_fields(confirmation) if confirmation else None)
    workload = dict(adapter.summary_fields(spec), assessment=assessment(adapter, spec), max_rounds=max_rounds, unlimited=unlimited,
                    task_id=task_id, branches_per_wave=branches_per_wave, workload_ref=workload_ref,
                    target_files=targets, source_scope="targets" if restricted else "package",
                    chain_best=chain_best, staged_verification=staged,
                    rolling_replenish=rolling,
                    allowed_env_overrides=sorted(SAFE_CANDIDATE_ENV_ALLOWLIST))
    if resume_metadata is not None:
        workload["resumed_from"] = resume_metadata
    if extra_packages and scope.package_edits:
        workload["environment_packages"] = workload["extra_packages"] = sorted(extra_packages)
    if device_pool is not None:
        workload["device_pool"] = pool_devices

    parameters = inspect.signature(measure_fn).parameters
    variadic = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    accepted = {name for name, p in parameters.items()
                if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)}

    def _invoke_measure(settings, root, overlay, node, label, priority):
        options = {}
        if variadic or "device_pool" in accepted:
            options["device_pool"] = pool_devices if device_pool is not None else None
        if variadic or "priority" in accepted:
            options["priority"] = priority
        if measure_fn is _measure or (live_observe and (variadic or "live_tracker" in accepted)):
            options["live_tracker"] = live_tracker
        if measure_fn is _measure or variadic or "cache_root" in accepted:
            options["cache_root"] = work
        leased = local_devices.get() if local_devices is not None else None
        try:
            if leased is not None:
                settings = replace(settings, devices=leased)
                if "device_pool" in options:
                    options["device_pool"] = settings.devices
            return measure_fn(adapter, settings, root, overlay, node, label, scheduler_queue,
                              bwrap, controller, clock, **options)
        finally:
            if leased is not None:
                local_devices.put(leased)

    restored_parents = import_artifacts(prev, work, prior_history) if prev else {}
    restored_best, restored_speed = "base", 0.0
    verified = [r for r in prior_history if r.get("node_id") in restored_parents
                and (r.get("status") == "PASS" or r.get("promoted") is True)
                and isinstance(r.get("speedup"), (int, float)) and math.isfinite(r["speedup"])]
    promoted = [r for r in verified if r.get("promoted") is True]
    if promoted:
        best_row = promoted[-1]
        restored_best, restored_speed = best_row["node_id"], best_row["speedup"]
    elif verified:
        best_row = verified[-1] if chain_best else max(verified, key=lambda r: r["speedup"])
        restored_best, restored_speed = best_row["node_id"], best_row["speedup"]
    if resume_metadata is not None:
        resume_metadata.update(best_node_id=restored_best, best_speedup=restored_speed)
    inputs = adapter.snapshot_inputs(spec)
    if "vllm_schema" in inputs:
        workload["vllm_schema"] = inputs["vllm_schema"]
    snapshot = snapshot_fn(
        work, track=adapter.name, python_bin=spec.python_bin, devices=pool_devices if spec.devices else (),
        repo_dirs={package: checkout}, source_root=spec.source_root,
        sandbox={"requested_mode": "isolated" if isolated() else "trusted"},
        workload=dict(workload, **inputs, **(controller.scheduling() if controller else {})),
    ) or {}
    bwrap = isolated()
    hardware = _device_context(snapshot, pool_devices if spec.devices else ())
    history = prior_history.copy()
    counts = Counter(row.get("status") for row in history)
    counts["optimizer_abstained"] = sum("optimizer_abstained" in r.get("reasons", []) for r in history)
    parents = {"base": spec.source_root, **restored_parents}
    best_id, best_speedup = restored_best, restored_speed
    planner = WavePlanner(config, traces, controller, api_retries)
    memory = ContextMemoryManager(work=work, adapter=adapter.name, task_id=task_id, hardware=hardware, target_files=targets, memory_dir=memory_dir)
    prior_memory_metadata = read_json(work / "memory_summary.json").get("resumed_from") if prev else None
    memory_resume = dict(resume_metadata, previous=prior_memory_metadata) if prior_memory_metadata else resume_metadata
    memory.hydrate(history, resumed_from=memory_resume)
    planner.memory = memory
    max_wave = max((r.get("wave", 0) for r in history if type(r.get("wave")) is int), default=0)
    max_round = max((r.get("round", 0) for r in history if type(r.get("round")) is int), default=0)
    for path in traces.rglob("*"):
        if m := re.match(r"director_(\d+)", path.name):
            max_wave = max(max_wave, int(m[1]))
        if m := re.match(r"round_(\d+)", path.name):
            max_round = max(max_round, int(m[1]))
    for row in history:
        planner.wave = row.get("wave", 0) if type(row.get("wave")) is int else 0
        planner.record_result(row, spec.min_speedup)
    planner.wave = max_wave
    if history:
        last = history[-1]
        planner.parent = last.get("parent_id")
        planner.active_layer = last.get("layer")
        waves = {}
        for row in history:
            if row.get("wave") is not None:
                waves[row["wave"]] = row
        for row in reversed(list(waves.values())):
            if row.get("parent_id") != planner.parent:
                break
            planner.same_parent_waves += 1
        selected = next((r.get("selected_skills", {}).get("director_skills") for r in reversed(history)
                         if isinstance(r.get("selected_skills"), dict) and r["selected_skills"].get("director_skills") is not None), None)
        if selected is None and prev:
            monitor_skills = read_json(prev / "monitor.json").get("selected_skills")
            selected = monitor_skills.get("director_skills", []) if isinstance(monitor_skills, dict) else []
        if isinstance(selected, dict):
            selected = list(selected)
        if isinstance(selected, list):
            planner.loaded, _ = planner.catalog.select(selected, "director")
        plans = []
        for wave, row in list(waves.items())[-8:]:
            plans.append(dict(wave=wave, layer=row.get("layer"), parent_id=row.get("parent_id"),
                              director_reason=row.get("director_reason"), outcomes=[dict(node_id=r.get("node_id"), status=r.get("status"), speedup=r.get("speedup")) for r in history if r.get("wave") == wave]))
        planner.prior_conversation_summary = public_data(dict(resumed_from=prev.name, resumed_rounds=resumed_rounds,
                                                              best_node_id=best_id, best_speedup=best_speedup, plans=plans))

    state_lock = planner.state_lock

    def history_snapshot():
        with state_lock:
            return history.copy()

    live_tracker = LiveRunTracker(work)
    inspector = LiveInspector(spec.source_root, package, **sources, work_dir=work,
                              live_tracker=live_tracker, target_files=targets, history_provider=history_snapshot,
                              allowed_files=scope.allowed_files)

    def monitor(termination=None):
        summary = dict(**planner.layer_state(), rolling_replenish=rolling, task_id=task_id,
                       rounds_run=len(history), passes=counts["PASS"],
                       rejects=counts["REJECT"], invalids=counts["INVALID"],
                       live_consults=counts["live_consults"], midflight_dispatches=counts["midflight_dispatches"],
                       abstentions=counts["optimizer_abstained"],
                       screen_only=counts["SCREEN_ONLY"], termination=termination,
                       best_node_id=best_id, best_speedup=best_speedup,
                       best_overlay=str(parents[best_id].relative_to(work)) if best_id != "base" else None)
        summary["memory_stats"] = memory.stats()
        if resume_metadata is not None:
            summary["resumed_from"] = resume_metadata
        if termination in ("director", "blocked", "screened"):
            summary["stop_evidence"] = planner.plan_data.get("evidence_ids", [])
        if controller:
            summary["time_budget"] = controller.snapshot_dict()
        write_env_snapshot(work / "monitor.json", summary)
        return summary

    def artifact(row):
        return work / (row.get("artifact_root") or row["node_id"])

    def record(row):
        nonlocal termination
        root = artifact(row) if row["node_id"] is not None or row.get("artifact_root") else None
        if root is not None:
            root.mkdir(exist_ok=True)
            final = root / "stage2_realistic" if row.get("stage2_realistic") else root
            raw = final / "raw_verdict.json"
            details = json.loads(raw.read_bytes()) if raw.is_file() else {}
            if capture := getattr(adapter, "record", None):
                capture(root, row, details)
        planner.record_result(row, spec.min_speedup)
        history.append(_safe_json(row))
        memory.record(history[-1], min_speedup=spec.min_speedup)
        counts[row["status"]] += 1
        if root is not None:
            write_env_snapshot(root / "verdict.json", {**details, **history[-1]})
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(history[-1], allow_nan=False) + "\n")
        if provider_failure_limit(history[resumed_rounds:]):
            termination = "provider_failed"
        monitor()

    def propose(job, prompt, source):
        wave_history, wave_parents = job["wave_history"], job["wave_parents"]
        plan = job["plan"]
        ids = job["parent_ids"]
        merge_conflicts = {}
        if len(ids) == 2:
            merge_info = merge_overlays(
                spec.source_root, *(wave_parents[p] for p in ids), source,
                package_name=package, allow_namespace_package=namespace, allow_conflicts=True, **sources,
            )
            merge_conflicts = merge_info.get("conflicts") or {}
        branch_meta = job["metadata"]["branch"]
        if merge_conflicts:
            existing_targets = list(branch_meta.get("target_files", []))
            expanded_targets = list(dict.fromkeys([*merge_conflicts, *existing_targets]))
            files = scope.optimizer_inputs(source, plan, {**branch_meta, "target_files": expanded_targets})
        else:
            files = scope.optimizer_inputs(source, plan, branch_meta)
        parent_rate = max((r["speedup"] for r in wave_history
                           if r.get("node_id") in ids and r["status"] == "PASS"), default=1.0)
        body = dict(task_id=task_id, round=job["round"], node_id=job["node_id"],
                    staged_verification=staged, parent_speedup=parent_rate,
                    parent_id=ids[0], parent_ids=ids, hardware=hardware, workload=task_context(workload),
                    history=wave_history[-8:], **files, **job["metadata"], **prompt)
        if merge_conflicts:
            body["merge_conflicts"] = merge_conflicts
            merged_branch = dict(body.get("branch") or {})
            note = (
                "\n\n[合并冲突提示] 以下文件在自动按行合并两个父节点时发生冲突，"
                f"当前工作区保留了 parent_a 版本：{', '.join(sorted(merge_conflicts))}。"
                "请结合 merge_conflicts 中 parent_a_diff 和 parent_b_diff 在不破坏任一父节点优化的前提下完成语义合并。"
            )
            merged_branch["instructions"] = str(merged_branch.get("instructions", "")) + note
            body["branch"] = merged_branch
        body["history"], body["context_memory"] = memory.context("propose", history=wave_history, parent_id=ids[0], layer=body.get("layer"), files=files.get("target_files", ()))
        def request(ctx):
            args = (config, traces, source, files["target_files"], ctx, controller, api_retries)
            if custom := getattr(adapter, "propose", None):
                return custom(*args, allow_package_reads=scope.package_edits, **hook_sources)
            return _optimize(*args, **sources, allow_package_reads=scope.package_edits)

        validate_patch = None
        if config is not None:
            def _check_preflight(patch):
                # Mirror apply_proposal(): skip empty {} objects and strip prose fields.
                if not isinstance(patch, dict) or not patch:
                    return
                if preflight_fn := getattr(adapter, "preflight_proposal", None):
                    preflight_fn(source, patch, targets, allow_package_edits=scope.package_edits, **hook_sources)
                elif getattr(adapter, "apply_proposal", None) is None:
                    stripped = dict(patch)
                    for key in ("diagnosis", "rationale"):
                        if not isinstance(stripped.pop(key, ""), str):
                            raise ValueError("invalid proposal text")
                    preflight_overlay(source, stripped, targets, package_name=package, **sources,
                                      allow_package_edits=scope.package_edits)

            validate_patch = _check_preflight

        return request_patch(request, body, wave_history, allow_stop=config is None,
                             max_attempts=getattr(adapter, "proposal_attempts", 3),
                             validate_patch=validate_patch)

    failures = (transport.TransportError, _Expired, HardwareBusy, KeyError, TypeError, ValueError,
                SyntaxError, OSError, subprocess.SubprocessError)

    def failed(row, label, root, exc):
        nonlocal termination
        if isinstance(exc, HardwareBusy):
            termination = clean_text(str(exc)) or "gpu_busy_external"
            row["reasons"] = ["gpu_busy_external"]
        elif isinstance(exc, transport.TransportError):
            if transport.is_node_local_error(exc):
                row["reasons"] = [str(exc)]
            else:
                if transport.is_permanent_error(exc):
                    termination = "provider_failed"
                row["reasons"] = ["provider_failed"]
        else:
            if isinstance(exc, subprocess.CalledProcessError):
                excerpt = getattr(exc, "diagnostic", None) or _traceback_excerpt(
                    root if label == "stage1_screen" else root / label, exc)
                if not excerpt and label == "stage2_realistic":
                    excerpt = _traceback_excerpt(root, exc)
                if excerpt:
                    row["traceback_excerpt"] = excerpt
            if isinstance(exc, (ValueError, SyntaxError)):
                row["diagnostic"] = clean_text(str(exc))[:600]
            if isinstance(exc, _Expired):
                termination = "time_budget"
            reason = str(exc) if isinstance(exc, InvalidReceipt) else failure_reason(exc)
            row["reasons"] = [reason]
            if label == "stage2_realistic":
                row[label] = dict(**staged[label], status="INVALID", reasons=[reason])
                if row.get("diagnostic"):
                    row[label]["diagnostic"] = row["diagnostic"]
                row["reasons"] = ["stage2_confirm_failed", reason]

    def prepare_trial(job, source, future):
        nonlocal termination
        plan = job["plan"]
        node_id, ids, meta = job["node_id"], job["parent_ids"], job["metadata"]
        if termination != "max_rounds":
            if len(ids) == 2 and source.exists():
                shutil.rmtree(source)
            return
        planner.active_layer = meta["layer"]
        node = allocator.lineage(node_id)
        root = artifact(job)
        overlay = root / "overlay"
        row = dict(task_id=task_id, node_id=node_id, parent_id=ids[0], parent_ids=ids,
                   round=job["round"], **meta,
                   status="INVALID", promoted=False, reasons=[], speedup=0.0,
                   screen_threshold_used=threshold, escalated_reason=None,
                   stage1_screen=None, stage2_realistic=None)
        try:
            if job.get("artifact_root"):
                row["artifact_root"] = job["artifact_root"]
            proposal, guidance = future.result()
            if proposal.get("action") == "stop":
                planner.plan_data = proposal
                termination = planner.stop_outcome
                return
            _admit(controller)
            reason = abstention(proposal)
            if reason:
                row.update(status="INVALID", reasons=["optimizer_abstained"], diagnostic=reason)
                counts["optimizer_abstained"] += 1
                record(row)
                return
            if custom := getattr(adapter, "apply_proposal", None):
                custom(source, proposal, overlay, targets, allow_package_edits=scope.package_edits, **hook_sources)
            else:
                apply_proposal(source, proposal, overlay, targets, package, **sources,
                               allow_package_edits=scope.package_edits)
            commit_guidance(work, row, guidance)
            row.update(name=proposal["name"], files=[*proposal.get("file_edits", {}), *proposal.get("new_files", {})])
            row["modified_files"] = modified_files(job["wave_history"], ids, row["files"])
            node["modified_files"] = row["modified_files"]
            write_env_snapshot(root / "proposal.json", proposal)
            _write_replay_step(root, spec, row, overlay, job["wave_parents"], proposal, package, **sources)
            requested = proposal.get("screen_min_speedup", plan.get("screen_min_speedup", threshold))
            row["screen_threshold_used"] = screen_threshold(spec.min_speedup, confirmation, requested)
            screen = replace(spec, min_speedup=row["screen_threshold_used"]) if confirmation else spec
            row["gpu_attempted"] = False
            parent_rows = [r for r in job["wave_history"] if r.get("node_id") in ids]
            verify = confirmation
            if bind := getattr(adapter, "bind_trial", None):
                screen = bind(screen, source, overlay, proposal, parent_rows)
                if verify:
                    verify = bind(verify, source, overlay, proposal, parent_rows)
            return row, screen, verify, parent_rows, node, proposal, plan
        except failures as exc:
            failed(row, "stage1_screen", root, exc)
            if overlay.exists():
                shutil.rmtree(overlay)
            record(row)
        finally:
            if len(ids) == 2 and source.exists():
                shutil.rmtree(source)

    project = getattr(adapter, "comparable_speedups", None)

    def improves(result, rows, label, minimum):
        if not chain_best or not rows:
            return True
        # Chain mode admits only the best node captured when this job was dispatched.
        parent, = rows
        return beats_reference(result, parent[label], project=project, minimum=minimum, record_parent=True)

    def run_trial(row, screen, verify, parent_rows, node, proposal, plan, trial_wave):
        node_id = node["node_id"]
        root = artifact(row)
        overlay = root / "overlay"
        label = "stage1_screen"
        try:
            try:
                stage1_start = clock()
                result = _invoke_measure(screen, root, overlay, node, label, priority=0)
                stage1_elapsed = clock() - stage1_start
                if measure_fn is _measure and _should_retry_unstable_stage1(result, stage1_elapsed):
                    result = _invoke_measure(screen, root / "retry_1", overlay, node, label, priority=0)
                    row["stage1_unstable_retried"] = True
            finally:
                row["gpu_attempted"] = node.get("gpu_attempted", False)
                if "gpu_telemetry" in node:
                    row["gpu_telemetry"] = node["gpu_telemetry"]
            if measure_fn is not _measure:
                row["gpu_attempted"] = bool(screen.devices)
            row[label] = _checked(result, screen, False, adapter)
            better = improves(result, parent_rows, label, screen.min_speedup)
            if verify:
                force = plan.get("escalate_to_stage2") or proposal.get("escalate_to_stage2")
                row["escalated_reason"] = escalation_reason(result, force, improved=better)
            if row["escalated_reason"]:
                label = "stage2_realistic"
                result = _invoke_measure(verify, root / label, overlay, node, label, priority=1)
                row[label] = _checked(result, spec, True, adapter)
                better = improves(result, parent_rows, label, spec.min_speedup)
            row.update(result)
            if label == "stage2_realistic" and row["status"] != "PASS":
                row["reasons"] = ["stage2_confirm_failed", *row["reasons"]]
            elif row["status"] == "PASS" and not better:
                row.update(status="REJECT", reasons=[row.get("promotion_blocked_reason", "no_gain_over_parent")])
        except failures as exc:
            return row, label, overlay, trial_wave, exc
        return row, label, overlay, trial_wave, None

    def finalize_trial(row, label, overlay, trial_wave, exc):
        nonlocal best_id, best_speedup, resolved_since_plan
        node_id = row["node_id"]
        with state_lock:
            if exc is not None:
                failed(row, label, artifact(row), exc)
            if exc is None and confirmed_pass(row):
                parents[node_id] = overlay
                incumbent = next((r for r in reversed(history) if r.get("node_id") == best_id), None)
                # A sibling can replace the incumbent while this branch is in flight.
                reference = incumbent["stage2_realistic"] if incumbent else None
                if beats_reference(row, reference, project=project,
                                   minimum=spec.min_speedup if chain_best else None):
                    best_id, best_speedup = node_id, row["speedup"]
                    row["promoted"] = True
            elif overlay.exists() and not (exc and getattr(adapter, "keep_failed_overlay", False)):
                shutil.rmtree(overlay)
            record(row)
            resolved_since_plan += 1

    if profile := getattr(adapter, "baseline", None):
        try:
            baseline = profile(spec, work, controller, live_tracker, scheduler_queue, task_id, device_pool)
            if baseline is not None:
                workload["baseline_profile"] = baseline
                write_env_snapshot(work / "baseline_profile.json", _safe_json(baseline))
        except (HardwareBusy, _Expired, ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
            reason = ("time_budget" if isinstance(exc, _Expired) else clean_text(str(exc))
                      if isinstance(exc, HardwareBusy) else "baseline_failed")
            summary = monitor(reason)
            detail = str(exc) if isinstance(exc, ValueError) else getattr(exc, "diagnostic", None)
            summary.update(history=[], diagnostic=clean_text(detail or failure_reason(exc))[:600])
            write_env_snapshot(work / "summary.json", summary)
            return summary

    monitor()
    termination = "max_rounds"
    jobs, trials = {}, {}
    plan_future = live_future = None
    round_seq = max_round
    resolved_since_plan = wave_checks = wave_dispatched = 0
    stop_new_waves = director_stopped = budget_expired = False
    observe = live_observe and bool(spec.devices) and max_live_consults_per_wave > 0
    due = None

    def room_left():
        committed = len(history) - resumed_rounds + len(jobs) + len(trials)
        return None if max_rounds is None else max_rounds - committed

    def snapshot(wave):
        return dict(wave=wave, wave_history=history.copy(), wave_parents=parents.copy(),
                    wave_best=best_id)

    def submit_branch(plan, meta, prompt, snap):
        nonlocal round_seq
        sources = snap["wave_parents"]
        ids = branch_parents(plan, meta["branch"], sources, chain_best=chain_best, best_id=snap["wave_best"])
        node_id, = allocator.allocate(ids, metadata=meta)
        round_seq += 1
        folder = adapter.artifact_root(node_id, round_seq) if hasattr(adapter, "artifact_root") else node_id
        source = sources[ids[0]] if len(ids) == 1 else work / folder / "merged"
        job = dict(**snap, node_id=node_id, parent_ids=ids, round=round_seq, metadata=meta,
                   plan=plan, source=source, artifact_root=folder)
        allocator.write_lineage(work / "lineage.json")
        if plan["action"] == "dispatch":
            counts["midflight_dispatches"] += 1
            live_tracker.record_event("director_midflight_dispatch", wave=snap["wave"], node_id=node_id,
                                      reason=plan["reason"], parent_ids=ids, layer=meta["layer"],
                                      branch_focus=meta["branch"]["focus"], dispatch_index=wave_dispatched + 1)
        future = proposal_pool.submit(propose, job, prompt, source)
        jobs[future] = job
        return future

    def _inflight_summary(jobs, trials):
        return [dict(node_id=job["node_id"], wave=job["wave"], layer=job["metadata"]["layer"],
                     focus=job["metadata"]["branch"]["focus"], parent_ids=job["parent_ids"], state=state)
                for group, state in ((jobs, "proposing"), (trials, "running")) for job in group.values()]

    director_args = dict(task_id=task_id, hardware=hardware, workload=workload, chain_best=chain_best,
                         package_files=scope.package_files, inspector=inspector)
    proposal_workers = min(12, max(4, branches_per_wave * 2)) if rolling else 3
    trial_workers = max(parallel_trials + 4, branches_per_wave * 2) if rolling else parallel_trials
    executor = (ThreadPoolExecutor(max_workers=trial_workers, thread_name_prefix=f"trial-{task_id}")
                if parallel_trials > 1 or observe or rolling else nullcontext())
    with (ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"director-{task_id}") as director_pool,
          ThreadPoolExecutor(max_workers=proposal_workers, thread_name_prefix=f"propose-{task_id}") as proposal_pool,
          executor as trial_pool):
        done = set()
        while True:
            for future in done:
                if future in trials:
                    trials.pop(future)
                    finalize_trial(*future.result())
            for future in done:
                if future not in jobs:
                    continue
                job = jobs.pop(future)
                with state_lock:
                    prepared = prepare_trial(job, job["source"], future)
                if not prepared:
                    resolved_since_plan += 1
                elif trial_pool:
                    trials[trial_pool.submit(run_trial, *prepared, job["wave"])] = job
                else:
                    finalize_trial(*run_trial(*prepared, job["wave"]))

            if plan_future is not None and plan_future.done():
                try:
                    has_branches = plan_future.result()
                except _Expired:
                    stop_new_waves = budget_expired = True
                except (transport.TransportError, ValueError, TypeError, KeyError, OSError) as exc:
                    row, fatal = planning_failure(task_id, history[resumed_rounds:], expected_wave, exc)
                    round_seq += 1
                    row["round"] = round_seq
                    if hasattr(adapter, "artifact_root"):
                        row["artifact_root"] = adapter.artifact_root(None, round_seq)
                    with state_lock:
                        record(row)
                    if fatal:
                        termination, stop_new_waves = fatal, True
                    # A failed wave has no new parent selection for live dispatch.
                    wave_checks = max_live_consults_per_wave
                    resolved_since_plan = 0
                else:
                    if not has_branches:
                        stop_new_waves = director_stopped = True
                    elif termination == "max_rounds":
                        wave_checks = wave_dispatched = 0
                        due = None
                        current = plan_snap
                        while planner.pending and room_left() != 0:
                            if controller and controller.should_stop_before_epoch():
                                stop_new_waves = budget_expired = True
                                break
                            future = submit_branch(planner.plan_data, *planner.take(), current)
                            if planner.pending and wait([future], timeout=.01).done:
                                error = future.exception()
                                if isinstance(error, transport.TransportError) and transport.is_permanent_error(error):
                                    break
                plan_future = None

            if live_future is not None and live_future.done():
                try:
                    decision, items = live_future.result()
                except failures as exc:
                    live_tracker.record_event("director_live_error", wave=live_snap["wave"], error=type(exc).__name__)
                    if isinstance(exc, transport.TransportError) and transport.is_permanent_error(exc):
                        termination, stop_new_waves = "provider_failed", True
                else:
                    if termination == "max_rounds" and live_tracker.active_snapshots():
                        for meta, prompt in items:
                            if room_left() == 0 or (controller and controller.should_stop_before_epoch()):
                                break
                            submit_branch(decision, meta, prompt, live_snap)
                            wave_dispatched += 1
                        monitor()
                live_future = None
                due = time.monotonic() + live_observe_interval_s

            inflight = len(jobs) + len(trials)
            remaining = room_left()
            stagnant = (not unlimited and planner.waves_since_promotion >= max_stagnant_waves
                        and any(r.get("node_id") for r in history))
            budget_ok = not (controller and controller.should_stop_before_epoch())
            director_idle = plan_future is None and live_future is None
            if director_stopped and not inflight and best_id != plan_snap["wave_best"]:
                # A late promotion invalidates the stop. Replan under the normal budget gates.
                live_tracker.record_event("director_stop_superseded", wave=plan_snap["wave"],
                                          previous_best=plan_snap["wave_best"], best_node_id=best_id)
                director_stopped = False
                stop_new_waves = budget_expired
            available = director_idle and not stop_new_waves and termination == "max_rounds" and budget_ok
            can_plan = available and (remaining is None or remaining > 0) and not stagnant
            prefetch_target = max(parallel_trials + 1, branches_per_wave)
            pressure = (scheduler_queue.pool_status(pool_devices)
                        if scheduler_queue is not None and hasattr(scheduler_queue, "pool_status") and pool_devices
                        else None)
            if pressure is None:
                queue_has_room = True
            else:
                total_gpus = max(1, pressure["total_gpus"])
                task_queued = pressure["queued_by_task"].get(task_id, 0)
                queue_has_room = (
                    pressure["idle_gpus"] > 0
                    or (task_queued < max(2, parallel_trials)
                        and pressure["queued_experiments"] < max(total_gpus * 2, branches_per_wave))
                )
            need_plan = can_plan and (
                not inflight
                or (rolling and resolved_since_plan > 0 and inflight <= parallel_trials and queue_has_room)
                or (prefetch and len(jobs) == 0 and inflight <= prefetch_target and queue_has_room)
            )
            watching = (available and trials and observe
                        and wave_checks < max_live_consults_per_wave)
            # When all GPUs are busy with queued work and first live check is due,
            # let live_observe run before speculative prefetch so telemetry isn't starved.
            prefer_watch = (
                watching and inflight > 0 and wave_checks == 0
                and pressure is not None and pressure["idle_gpus"] == 0 and pressure["queued_experiments"] > 0
                and due is not None and time.monotonic() >= due
            )
            if need_plan and not prefer_watch:
                slots = branches_per_wave if remaining is None else min(branches_per_wave, remaining)
                resolved_since_plan = 0
                expected_wave = planner.wave + 1
                plan_snap = snapshot(expected_wave)
                if inflight:
                    live_tracker.record_event("director_rolling_plan", wave=expected_wave,
                                              inflight_count=inflight, slots=slots)
                plan_future = director_pool.submit(
                    planner.plan, **director_args, history=plan_snap["wave_history"], parents=plan_snap["wave_parents"],
                    best_id=plan_snap["wave_best"], slots=slots, inflight_nodes=_inflight_summary(jobs, trials) or None,
                    scheduler_pressure=pressure)
            elif watching:
                room = max_midflight_branches_per_wave - wave_dispatched
                if remaining is not None:
                    room = min(room, remaining)
                if room <= 0:
                    wave_checks = max_live_consults_per_wave
                    watching = False
                elif due is None or time.monotonic() >= due:
                    runs = live_tracker.active_snapshots()
                    now = time.monotonic()
                    if not runs:
                        due = None
                    elif due is None:
                        elapsed = max(0, time.time() - min(r["started_at"] for r in runs))
                        due = now + max(0, live_observe_delay_s - elapsed)
                    if runs and now >= due:
                        wave_checks += 1
                        counts["live_consults"] += 1
                        live_snap = snapshot(planner.wave)
                        live_tracker.record_event("director_live_check", wave=planner.wave, check_index=wave_checks,
                                                  nodes=[r["node_id"] for r in runs])
                        monitor()
                        live_future = director_pool.submit(
                            planner.observe_inflight, **director_args, check_index=wave_checks, inflight_runs=runs,
                            history=live_snap["wave_history"], parents=live_snap["wave_parents"],
                            best_id=live_snap["wave_best"], slots=room)

            if not inflight and director_idle and not need_plan:
                if termination != "max_rounds":
                    break
                if director_stopped:
                    termination = planner.stop_outcome
                elif budget_expired or not budget_ok:
                    termination = "time_budget"
                elif remaining is not None and remaining <= 0:
                    termination = "max_rounds"
                elif stagnant:
                    termination = "stagnation"
                break

            pending = list(jobs) if parallel_trials > 1 or rolling else list(jobs)[:1]
            directors = [f for f in (plan_future, live_future) if f is not None]
            timeout = None
            if watching and not directors:
                timeout = .05 if due is None else min(.05, max(.005, due - time.monotonic()))
            done, _ = wait([*pending, *trials, *directors], timeout=timeout, return_when=FIRST_COMPLETED)

    summary = monitor(termination)
    if controller:
        update_run_workload(work, **controller.scheduling())
    summary["history"] = history
    write_env_snapshot(work / "summary.json", summary)
    return summary
