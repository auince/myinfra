"""Run-local Director planning and the shared source-overlay optimization loop."""

from __future__ import annotations

import ast
import inspect
import json
import math
import re
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from agent_framework.pilots.worker_launch import isolated
from queue import Queue
from threading import Lock, RLock

from agent_framework import task_skills
from agent_framework.task_contract import assessment, task_context
from agent_framework.director_chat import ack_guidance, clean_text, peek_guidance, run_populated
from agent_framework.env_snapshot import record_run_snapshot, update_run_workload, write_env_snapshot
from agent_framework.live_telemetry import LiveInspector, LiveRunTracker
from agent_framework.gpu_telemetry import GpuPowerMonitor
from agent_framework.multi_task_scheduler import run_experiment
from agent_framework.node_naming import NodeIdAllocator
from agent_framework.task_registry import get_adapter
from agent_framework.time_budget import TimeBudgetController, loop_budget

from .proposal_api import _Expired, _admit, complete_with_retry, parse_json_reply, provider_failure_limit
from .qwen3_loop import transport
from .source_overlay import (
    apply_overlay, is_allowed_package_file, list_package_files, merge_overlays, source_path, validate_targets,
)
from .stage_gate import (
    LAYERS, PrematureStop, normalize_layer, escalation_reason, failure_reason, request_decision, retry_suffix,
    validate_stop_evidence, abstention, branch_parents, evaluated, modified_files,
    resolve_parent_ids, screen_threshold, validate_director_plan, validate_inspect_action,
    validate_live_observe_decision, _VALID_INSPECT_TOOLS,
)
from .unified_prompts import UNIFIED_DIRECTOR_PROMPT, UNIFIED_OPTIMIZER_PROMPT


class InvalidReceipt(ValueError):
    """A fixed, non-sensitive diagnosis suitable for the Director."""


def planning_failure(task_id, history, wave, exc):
    provider = isinstance(exc, transport.TransportError)
    reason = "provider_failed" if provider else "director_failed"
    row = dict(task_id=task_id, wave=wave, round=len(history) + 1, node_id=None,
               status="INVALID", promoted=False, reasons=[reason], speedup=0.0,
               stage1_screen=None, stage2_realistic=None)
    if provider:
        fatal = str(exc) in transport.PERMANENT_ERRORS or provider_failure_limit([*history, row])
    else:
        row["diagnostic"] = clean_text(str(exc))[:600]
        recent = [*history[-2:], row]
        fatal = len(recent) == 3 and all("director_failed" in r.get("reasons", []) for r in recent)
    return row, reason if fatal else None


class WavePlanner:
    """Keep immutable parents and one mailbox snapshot for a wave of siblings."""

    def __init__(self, config, traces, controller, retries, *, require_confirmation=True):
        self.state_lock = RLock()
        self.config = config
        self.traces = traces
        self.controller = controller
        self.retries = retries
        self.require_confirmation = require_confirmation
        self.catalog = task_skills.SkillCatalog()
        self.loaded = {}
        self.unknown = []
        self.pending = []
        self.guidance = []
        self.dispatched = []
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
        return "blocked" if self.plan_data.get("stop_kind") == "blocked" else "director"

    @property
    def waves_since_promotion(self):
        with self.state_lock:
            return self.wave - self.last_promotion_wave

    def _consult(self, context, inspector, limit, check=None):
        live = check is not None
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
             package_files=None, inspector=None, max_inspect_turns=3, inflight_nodes=None):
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
        if self.controller:
            context["time_budget"] = self.controller.snapshot_dict()
        if inflight_nodes:
            context["inflight_nodes"] = inflight_nodes
        with _guidance_lock:
            ids = peek_guidance(self.traces.parent, context)

        def consult(ctx):
            return self._consult(ctx, inspector, max_inspect_turns)

        def validate_stop(plan):
            validate_director_plan(plan, parents)
            validate_stop_evidence(plan, history)

        plan = request_decision(consult, context, history,
                                validate_stop=validate_stop,
                                validate_plan=lambda p: validate_director_plan(p, parents))
        loaded, issues = self.catalog.select(plan.get("director_skills", list(self.loaded)), "director")
        with _guidance_lock:
            ack_guidance(self.traces.parent, ids, context["round"], None)
        with self.state_lock:
            self.active_layer = normalize_layer(plan.get("layer"))
            self.loaded, self.unknown = loaded, list(issues)
            self.guidance = context["user_guidance"]
            self.wave_best = best_id
            self.wave_parents = tuple(parents)
            self.parent_ids = ([best_id] if chain_best or plan["action"] == "stop"
                               else resolve_parent_ids(plan, parents))
            parent = self.parent_ids[0]
            self.same_parent_waves = self.same_parent_waves + 1 if parent == self.parent else 1
            self.parent = parent
            self.pending = plan["branches"][:slots]
            self.plan_data = plan
            return bool(self.pending)

    def next_branch(self, allocator, lineage, *, history, hardware, workload, parents,
                    best_id, width, limit, chain_best, inspector=None):
        if not (self.pending or self.dispatched):
            slots = width if limit is None else min(width, limit - len(history))
            if not self.plan(task_id=allocator.task_id, history=history, hardware=hardware,
                             workload=workload, best_id=best_id, parents=parents, slots=slots,
                             chain_best=chain_best, inspector=inspector):
                return None
            self.slot = 0
        self.slot += 1
        if self.dispatched:
            self.current_plan, ids, meta, prompt = self.dispatched.pop(0)
        else:
            self.current_plan = self.plan_data
            meta, prompt = self.take()
            ids = branch_parents(self.current_plan, meta["branch"], self.wave_parents,
                                 chain_best=chain_best, best_id=self.wave_best)
        metadata = dict(meta, slot=self.slot, branches_per_wave=max(width, self.slot))
        node_id, = allocator.allocate(ids, metadata=metadata)
        allocator.write_lineage(lineage)
        node = dict(task_id=allocator.task_id, node_id=node_id, parent_ids=ids,
                    parent_id=ids[0], branch_index=allocator.lineage(node_id)["branch_index"])
        node.update(meta, branch_focus=meta["branch"]["focus"])
        return node, prompt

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


def apply_proposal(source, proposal, overlay, targets, package, *, extra_sources=None):
    if not isinstance(proposal, dict):
        raise ValueError("invalid proposal")
    patch = dict(proposal)
    for key in ("diagnosis", "rationale"):
        if not isinstance(patch.pop(key, ""), str):
            raise ValueError("invalid proposal text")
    apply_overlay(source, patch, overlay, targets, package_name=package, extra_sources=extra_sources,
                  allow_package_edits=True)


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
        ids = peek_guidance(traces.parent, context)

    def acknowledge():
        with _guidance_lock:
            ack_guidance(traces.parent, ids, context["round"], context.get("node_id"))

    prompt += json.dumps(context, ensure_ascii=False, allow_nan=False)
    answer = complete_with_retry(
        config, prompt, traces / label, controller, api_retries,
    )
    proposal = parse_json_reply(answer, allow_reads=allow_reads)
    if proposal.get("name") and (proposal.get("file_edits") or proposal.get("new_files")):
        acknowledge()
    return proposal


def _optimize(config, traces, source, targets, context, controller, api_retries, *, extra_sources=None,
              trace_prefix=None):
    source = source.resolve()

    def read(name):
        package = context.get("package_name")
        if package and not is_allowed_package_file(name, package, extra_sources):
            raise ValueError("unapproved source window")
        if not package and name not in targets:
            raise ValueError("unapproved source window")
        path = source_path(source, name, extra_sources or {})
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
    max_read_turns = 4
    for turn in range(1, max_read_turns + 2):
        remaining = max_read_turns - (turn - 1)
        context["read_turns_remaining"] = remaining
        prefix = trace_prefix or f"optimizer_{context['node_id']}"
        label = f"{prefix}{retry_suffix(context)}_turn_{turn}"
        data = _complete(config, traces, label, UNIFIED_OPTIMIZER_PROMPT, context, controller,
                         api_retries, allow_reads=(remaining > 0))
        if data.get("action") != "read":
            return data
        for window in data["requests"]:
            name = window["file"]
            if name not in files:
                files[name] = read(name)
            lines = _window(files[name], window["start_line"], window["end_line"])
            context["windows"].append(dict(file=name, lines=lines))
    raise ValueError("too many source requests")


def _measure(adapter, spec, root, overlay, node, label, queue, bwrap, controller, clock,
             *, device_pool=None, priority=0, live_tracker=None):
    candidates, gpu_count = tuple(spec.devices), None
    if device_pool is not None and spec.devices:
        candidates, gpu_count = tuple(device_pool), len(spec.devices)

    def evaluate(leased_devices=None):
        active_devices = tuple(leased_devices) if leased_devices is not None else tuple(spec.devices)
        leased_spec = replace(spec, devices=active_devices) if active_devices != tuple(spec.devices) else spec
        _admit(controller)
        arms = iter(("b1", "c", "b2"))

        node_id = node["node_id"]
        node["gpu_attempted"] = bool(active_devices)
        candidate = {}
        if live_tracker:
            live_tracker.register_trial_start(node_id, task_id=node["task_id"], label=label,
                parent_ids=node["parent_ids"], devices=active_devices, root=root, overlay=overlay,
                layer=node.get("metadata", {}).get("layer"), modified_files=node.get("modified_files", ()))

        def trial(path, settings=leased_spec):
            name = next(arms)
            arm = root / name
            power = GpuPowerMonitor(active_devices)
            callback = live_tracker and live_tracker.update_arm(node_id, name, arm_dir=arm, monitor=power)
            with power:
                receipt = adapter.run_arm(settings, arm, path, bwrap=bwrap)
            if callback:
                callback(power.live_snapshot(tail_samples=20))
            if path is not None:
                candidate.update(power.summary())
            if spec.devices and not str(receipt.get("device", "")).startswith("cuda"):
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
        result["leased_devices"] = list(active_devices)
        result["gpu_telemetry"] = candidate or GpuPowerMonitor(()).summary()
        if controller:
            controller.record_trial(clock() - start)
        return result

    _admit(controller)
    return run_experiment(queue, node["task_id"], node["node_id"], node["parent_ids"],
                          label, candidates, evaluate, gpu_count=gpu_count, priority=priority)


def _cites_confirmation(history, reason):
    return _cites_node((r for r in history if evaluated(r, "stage2_realistic")), reason)


def _cites_node(history, reason):
    return any(
        r.get("node_id")
        and re.search(rf"(?<![A-Za-z0-9_]){re.escape(r['node_id'])}(?![A-Za-z0-9_])", reason)
        for r in history
    )


def _checked(result, spec, confirmation):
    """Enforce execution and coverage evidence before admitting any promotion."""
    if spec.devices and not str(result.get("device", "")).startswith("cuda"):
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
                     max_midflight_branches_per_wave: int = 2, rolling_replenish: bool | None = None):
    """Plan waves from qualified parents. Each round consumes one branch slot."""
    if isinstance(adapter, str):
        adapter = get_adapter(adapter)
    task_id = task_id or adapter.name
    targets = adapter.targets(spec, targets)
    package = adapter.package(spec)
    snapshot_fn = snapshot_fn or record_run_snapshot
    measure_fn = measure_fn or _measure
    if live_observe is None:
        live_observe = measure_fn is _measure
    work, config = Path(work_dir).resolve(), Path(config_dir)
    if work.is_relative_to(spec.source_root) or spec.source_root.is_relative_to(work):
        raise ValueError("keep run and checkout directories separate")
    if run_populated(work):
        raise FileExistsError("run directory already populated")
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
    validate_targets(spec.source_root, targets, package, extra_sources=extra_sources)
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
    allocator = NodeIdAllocator(task_id)
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    traces = work / "api-traces"
    traces.mkdir(mode=0o700)
    journal = work / "journal.jsonl"
    journal.touch(mode=0o600, exist_ok=False)
    allocator.write_lineage(work / "lineage.json")
    confirmation = adapter.stage2_spec(spec)
    threshold = screen_threshold(spec.min_speedup, confirmation, spec.screen_min_speedup)
    staged = dict(stage1_screen=dict(adapter.summary_fields(spec), screen_min_speedup=threshold),
                  stage2_realistic=adapter.summary_fields(confirmation) if confirmation else None)
    workload = dict(adapter.summary_fields(spec), assessment=assessment(adapter, spec), max_rounds=max_rounds, unlimited=unlimited,
                    task_id=task_id, branches_per_wave=branches_per_wave, workload_ref=workload_ref,
                    target_files=targets, chain_best=chain_best, staged_verification=staged,
                    rolling_replenish=rolling)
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

    catalog = list_package_files(spec.source_root, package_name=package, extra_sources=extra_sources)
    directories = {Path(n).parent for n in targets}
    catalog.sort(key=lambda name: Path(name).parent not in directories)
    package_files = list(dict.fromkeys(
        name for name in [*targets, *extra_sources, *catalog]
        if is_allowed_package_file(name, package, extra_sources)))[:160]
    inputs = adapter.snapshot_inputs(spec)
    snapshot = snapshot_fn(
        work, track=adapter.name, python_bin=spec.python_bin, devices=pool_devices if spec.devices else (),
        repo_dirs={package: spec.source_root}, source_root=spec.source_root,
        sandbox={"requested_mode": "isolated" if isolated() else "trusted"},
        workload=dict(workload, **inputs, **(controller.scheduling() if controller else {})),
    ) or {}
    bwrap = isolated()
    hardware = _device_context(snapshot, pool_devices if spec.devices else ())
    history, counts = [], Counter()
    parents = {"base": spec.source_root}
    best_id, best_speedup = "base", 0.0
    planner = WavePlanner(config, traces, controller, api_retries)

    state_lock = planner.state_lock

    def history_snapshot():
        with state_lock:
            return history.copy()

    live_tracker = LiveRunTracker(work)
    inspector = LiveInspector(spec.source_root, package, extra_sources=extra_sources, work_dir=work,
                              live_tracker=live_tracker, target_files=targets, history_provider=history_snapshot)

    def monitor(termination=None):
        summary = dict(**planner.layer_state(), rolling_replenish=rolling, task_id=task_id,
                       rounds_run=len(history), passes=counts["PASS"],
                       rejects=counts["REJECT"], invalids=counts["INVALID"],
                       live_consults=counts["live_consults"], midflight_dispatches=counts["midflight_dispatches"],
                       abstentions=counts["optimizer_abstained"],
                       screen_only=counts["SCREEN_ONLY"], termination=termination,
                       best_node_id=best_id, best_speedup=best_speedup,
                       best_overlay=str(parents[best_id].relative_to(work)) if best_id != "base" else None)
        if termination in ("director", "blocked"):
            summary["stop_evidence"] = planner.plan_data.get("evidence_ids", [])
        if controller:
            summary["time_budget"] = controller.snapshot_dict()
        write_env_snapshot(work / "monitor.json", summary)
        return summary

    def record(row):
        nonlocal termination
        planner.record_result(row, spec.min_speedup)
        history.append(_safe_json(row))
        counts[row["status"]] += 1
        if row["node_id"] is not None:
            write_env_snapshot(work / row["node_id"] / "verdict.json", history[-1])
        with journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(history[-1], allow_nan=False) + "\n")
        if provider_failure_limit(history):
            termination = "provider_failed"
        monitor()

    def propose(job, prompt, source):
        wave_history, wave_parents = job["wave_history"], job["wave_parents"]
        plan = job["plan"]
        ids = job["parent_ids"]
        if len(ids) == 2:
            merge_overlays(spec.source_root, *(wave_parents[p] for p in ids), source,
                           package_name=package, extra_sources=extra_sources)
        branch = job["metadata"]["branch"]
        references = re.findall(r"[\w./-]+\.py\b", " ".join(
            branch[k] for k in ("focus", "instructions", "hypothesis")))
        selected = [*branch.get("target_files", []), *plan.get("target_files", [])]
        for name in references:
            if (is_allowed_package_file(name, package, extra_sources)
                    and source_path(source, name, extra_sources).is_file()):
                selected.append(name)
        names = list(dict.fromkeys([*selected, *targets]))
        body = dict(task_id=task_id, round=job["round"], node_id=job["node_id"],
                    parent_id=ids[0], parent_ids=ids, hardware=hardware, workload=task_context(workload),
                    package_name=package, package_files=package_files, target_files=names,
                    allowed_new_file_prefix=f"{package}/_myinfra_kernels/",
                    history=wave_history[-8:], **job["metadata"], **prompt)
        return request_decision(
            lambda ctx: _optimize(config, traces, source, names, ctx, controller, api_retries,
                                  extra_sources=extra_sources),
            body, wave_history,
        )

    failures = (transport.TransportError, _Expired, KeyError, TypeError, ValueError,
                SyntaxError, OSError, subprocess.SubprocessError)

    def failed(row, label, root, exc):
        nonlocal termination
        if isinstance(exc, transport.TransportError):
            if str(exc) in transport.PERMANENT_ERRORS:
                termination = "provider_failed"
            row["reasons"] = ["provider_failed"]
        else:
            if isinstance(exc, subprocess.CalledProcessError):
                excerpt = _traceback_excerpt(root if label == "stage1_screen" else root / label, exc)
                if not excerpt and label == "stage2_realistic":
                    excerpt = _traceback_excerpt(root, exc)
                if excerpt:
                    row["traceback_excerpt"] = excerpt
            if isinstance(exc, (ValueError, SyntaxError)) and row["stage1_screen"] is None:
                row["diagnostic"] = clean_text(str(exc))[:600]
            if isinstance(exc, _Expired):
                termination = "time_budget"
            reason = str(exc) if isinstance(exc, InvalidReceipt) else failure_reason(exc)
            row["reasons"] = [reason]
            if label == "stage2_realistic":
                row[label] = dict(**staged[label], status="INVALID", reasons=[reason])
                row["reasons"] = ["stage2_confirm_failed", reason]

    def prepare_trial(job, source, future):
        plan = job["plan"]
        node_id, ids, meta = job["node_id"], job["parent_ids"], job["metadata"]
        if termination != "max_rounds":
            if len(ids) == 2 and source.exists():
                shutil.rmtree(source)
            return
        planner.active_layer = meta["layer"]
        node = allocator.lineage(node_id)
        root = work / node_id
        overlay = root / "overlay"
        row = dict(task_id=task_id, node_id=node_id, parent_id=ids[0], parent_ids=ids,
                   round=job["round"], **meta,
                   status="INVALID", promoted=False, reasons=[], speedup=0.0,
                   screen_threshold_used=threshold, escalated_reason=None,
                   stage1_screen=None, stage2_realistic=None)
        try:
            proposal = future.result()
            _admit(controller)
            reason = abstention(proposal)
            if reason:
                row.update(status="INVALID", reasons=["optimizer_abstained"], diagnostic=reason)
                counts["optimizer_abstained"] += 1
                record(row)
                return
            apply_proposal(source, proposal, overlay, targets, package, extra_sources=extra_sources)
            row.update(name=proposal["name"], files=[*proposal.get("file_edits", {}), *proposal.get("new_files", {})])
            row["modified_files"] = modified_files(job["wave_history"], ids, row["files"])
            node["modified_files"] = row["modified_files"]
            write_env_snapshot(root / "proposal.json", proposal)
            requested = proposal.get("screen_min_speedup", plan.get("screen_min_speedup", threshold))
            row["screen_threshold_used"] = screen_threshold(spec.min_speedup, confirmation, requested)
            screen = replace(spec, min_speedup=row["screen_threshold_used"]) if confirmation else spec
            row["gpu_attempted"] = False
            return row, screen, node, proposal, plan
        except failures as exc:
            failed(row, "stage1_screen", root, exc)
            if overlay.exists():
                shutil.rmtree(overlay)
            record(row)
        finally:
            if len(ids) == 2 and source.exists():
                shutil.rmtree(source)

    def run_trial(row, screen, node, proposal, plan, trial_wave):
        node_id = node["node_id"]
        root = work / node_id
        overlay = root / "overlay"
        label = "stage1_screen"
        try:
            try:
                result = _invoke_measure(screen, root, overlay, node, label, priority=0)
            finally:
                row["gpu_attempted"] = node.get("gpu_attempted", False)
            if measure_fn is not _measure:
                row["gpu_attempted"] = bool(screen.devices)
            row[label] = _checked(result, screen, False)
            if confirmation:
                force = plan.get("escalate_to_stage2") or proposal.get("escalate_to_stage2")
                row["escalated_reason"] = escalation_reason(result, force)
            if row["escalated_reason"]:
                label = "stage2_realistic"
                result = _invoke_measure(confirmation, root / label, overlay, node, label, priority=1)
                row[label] = _checked(result, spec, True)
            row.update(result)
            if label == "stage2_realistic" and row["status"] != "PASS":
                row["reasons"] = ["stage2_confirm_failed", *row["reasons"]]
            elif not confirmation and row["status"] == "PASS":
                row.update(status="SCREEN_ONLY", reasons=["confirmation_disabled"])
        except failures as exc:
            return row, label, overlay, trial_wave, exc
        return row, label, overlay, trial_wave, None

    def finalize_trial(row, label, overlay, trial_wave, exc):
        nonlocal best_id, best_speedup, resolved_since_plan
        node_id = row["node_id"]
        with state_lock:
            if exc is not None:
                failed(row, label, work / node_id, exc)
            if exc is None and label == "stage2_realistic" and row["status"] == "PASS":
                parents[node_id] = overlay
                if row["speedup"] > best_speedup:
                    best_id, best_speedup = node_id, row["speedup"]
                    row["promoted"] = True
            elif overlay.exists():
                shutil.rmtree(overlay)
            record(row)
            resolved_since_plan += 1

    monitor()
    termination = "max_rounds"
    jobs, trials = {}, {}
    plan_future = live_future = None
    round_seq = resolved_since_plan = wave_checks = wave_dispatched = 0
    stop_new_waves = director_stopped = budget_expired = False
    observe = live_observe and bool(spec.devices) and max_live_consults_per_wave > 0
    due = None

    def room_left():
        committed = len(history) + len(jobs) + len(trials)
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
        source = sources[ids[0]] if len(ids) == 1 else work / node_id / "merged"
        job = dict(**snap, node_id=node_id, parent_ids=ids, round=round_seq, metadata=meta,
                   plan=plan, source=source)
        allocator.write_lineage(work / "lineage.json")
        if plan["action"] == "dispatch":
            counts["midflight_dispatches"] += 1
            live_tracker.record_event("director_midflight_dispatch", wave=snap["wave"], node_id=node_id,
                                      reason=plan["reason"], parent_ids=ids)
        future = proposal_pool.submit(propose, job, prompt, source)
        jobs[future] = job
        return future

    def _inflight_summary(jobs, trials):
        return [dict(node_id=job["node_id"], wave=job["wave"], layer=job["metadata"]["layer"],
                     focus=job["metadata"]["branch"]["focus"], parent_ids=job["parent_ids"], state=state)
                for group, state in ((jobs, "proposing"), (trials, "running")) for job in group.values()]

    director_args = dict(task_id=task_id, hardware=hardware, workload=workload, chain_best=chain_best,
                         package_files=package_files, inspector=inspector)
    proposal_workers = min(6, max(3, branches_per_wave + parallel_trials)) if rolling else 3
    trial_workers = parallel_trials + 2 if rolling else parallel_trials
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
                    row, fatal = planning_failure(task_id, history, expected_wave, exc)
                    round_seq += 1
                    row["round"] = round_seq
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
                                if isinstance(error, transport.TransportError) and str(error) in transport.PERMANENT_ERRORS:
                                    break
                plan_future = None

            if live_future is not None and live_future.done():
                try:
                    decision, items = live_future.result()
                except failures as exc:
                    live_tracker.record_event("director_live_error", wave=live_snap["wave"], error=type(exc).__name__)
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
            stagnant = (planner.waves_since_promotion >= max_stagnant_waves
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
            need_plan = can_plan and (not inflight or (rolling and resolved_since_plan > 0
                                                       and inflight <= parallel_trials))
            watching = (available and not need_plan and trials and observe
                        and wave_checks < max_live_consults_per_wave)
            if need_plan:
                slots = branches_per_wave if remaining is None else min(branches_per_wave, remaining)
                resolved_since_plan = 0
                expected_wave = planner.wave + 1
                plan_snap = snapshot(expected_wave)
                if inflight:
                    live_tracker.record_event("director_rolling_plan", wave=expected_wave,
                                              inflight_count=inflight, slots=slots)
                plan_future = director_pool.submit(
                    planner.plan, **director_args, history=plan_snap["wave_history"], parents=plan_snap["wave_parents"],
                    best_id=plan_snap["wave_best"], slots=slots, inflight_nodes=_inflight_summary(jobs, trials) or None)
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
