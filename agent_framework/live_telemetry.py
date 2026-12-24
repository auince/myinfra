"""Run-local telemetry publication and bounded, read-only Director diagnostics."""

import ast
import copy
from fnmatch import fnmatchcase
import json
import os
import re
import subprocess
import threading
import time
from itertools import islice, zip_longest
from pathlib import Path

from .director_chat import clean_text, public_data
from .env_snapshot import discover_native_toolchains, read_diagnostic, write_env_snapshot
from .gpu_telemetry import classify_bottleneck
from .node_naming import is_canonical_node_id
from .pilots.source_overlay import is_allowed_package_file, source_path
from .pilots.stage_gate import validate_inspect_action, validate_package_query, validate_symbol


class LiveRunTracker:
    def __init__(self, work):
        self.work = Path(work).resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        self._cond = threading.Condition()
        self._active = {}
        self._recent = {}
        self._monitors = {}

    def record_event(self, event_type: str, **fields):
        with self._cond:
            event = dict(public_data(fields), at=time.time(), event=event_type)
            with (self.work / "director_events.jsonl").open("a", encoding="utf8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")

    def _relative(self, path):
        path = Path(path).absolute()
        if path.resolve() != path:
            raise ValueError("unsafe live path")
        return str(path.relative_to(self.work))

    def _publish(self, row):
        row["updated_at"] = time.time()
        write_env_snapshot(self.work / row["root"] / "live_state.json", row)
        write_env_snapshot(self.work / "live_runs.json", dict(
            active=list(self._active.values()), recent=list(self._recent.values()), updated_at=row["updated_at"]))

    def register_trial_start(self, node_id, *, task_id, label, parent_ids, devices, root, overlay, layer=None,
                             modified_files=()):
        with self._cond:
            self._recent.pop(node_id, None)
            row = dict(node_id=node_id, task_id=task_id, label=label, parent_ids=list(parent_ids),
                       devices=list(devices), root=self._relative(root),
                       overlay=self._relative(overlay) if overlay else None, layer=layer,
                       status="running", started_at=time.time(), arms_observed=[], telemetry={},
                       modified_files=list(modified_files))
            self._active[node_id] = row
            self.record_event("trial_started", **row)
            self._publish(row)
            self._cond.notify_all()

    def update_arm(self, node_id, arm_name, *, arm_dir, monitor=None, devices=None):
        with self._cond:
            row = self._active[node_id]
            row.update(arm=arm_name, arm_dir=self._relative(arm_dir), telemetry={})
            if devices is not None:
                row["devices"] = list(devices)
            row["arms_observed"].append(arm_name)
            self._monitors[node_id] = monitor
            self.record_event("arm_started", node_id=node_id, arm=arm_name, devices=row["devices"])

            def publish(snapshot):
                with self._cond:
                    if self._active.get(node_id) is row and row["arm"] == arm_name:
                        row["telemetry"] = copy.deepcopy(snapshot)
                        self._publish(row)

            if monitor is not None:
                monitor.on_sample = publish
                row["telemetry"] = monitor.live_snapshot()
            self._publish(row)
            return publish

    def register_trial_end(self, node_id, *, status, speedup=None):
        with self._cond:
            row = self._active.pop(node_id)
            monitor = self._monitors.pop(node_id, None)
            if monitor is not None:
                row["telemetry"] = monitor.live_snapshot(tail_samples=20)
            row.update(status=status, speedup=speedup, finished_at=time.time())
            self._recent[node_id] = row
            if len(self._recent) > 8:
                self._recent.pop(next(iter(self._recent)))
            self.record_event("trial_completed", node_id=node_id, label=row["label"],
                              status=status, speedup=speedup)
            self._publish(row)
            self._cond.notify_all()

    def active_snapshots(self) -> list[dict]:
        with self._cond:
            return copy.deepcopy(list(self._active.values()))

    def snapshot_for(self, node_id, *, fresh=False) -> dict | None:
        with self._cond:
            row = copy.deepcopy(self._active.get(node_id) or self._recent.get(node_id))
            monitor = self._monitors.get(node_id)
        if fresh and monitor is not None:
            row["telemetry"] = monitor.live_snapshot(tail_samples=20)
        return row

    def wait_for_active(self, timeout_s: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: bool(self._active), timeout_s)


def _regular(path):
    return path.resolve() == path and path.is_file() and path.stat().st_nlink == 1


def _tail(path, count):
    if not _regular(path):
        return []
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 65536))
        return [clean_text(line) for line in stream.read(65536).decode(errors="replace").splitlines()[-count:]]


def _arm_logs(arm: Path) -> list[Path]:
    paths = [arm / "driver.log", *sorted(arm.glob("driver_rank*.log")), arm / "stderr.log"]
    return [path for path in dict.fromkeys(paths) if _regular(path)]


_COMPILER = re.compile(r"myinfra_native|inductor|\bgcc\b|\bg\+\+|\bclang|\bnvcc|\brustc|\.(?:cu|cpp|rs)[:(]", re.I)
_BUILD_ERROR = re.compile(r"error|failed|fatal|undefined reference|cannot find|not found|aborted", re.I)


def _build_failure(arm):
    lines = _log_lines(_arm_logs(arm), 120)
    if any(_COMPILER.search(line) for line in lines) and any(_BUILD_ERROR.search(line) for line in lines):
        return "\n".join(lines[-20:])[-2000:]
    return None


def _log_lines(paths, limit, *, timing_only=False):
    # Interleave newest lines first so even a noisy rank cannot crowd out its peers.
    tails = []
    for path in paths:
        lines = _tail(path, 150 if timing_only else limit)
        if timing_only:
            lines = [s for s in lines if re.search(r"step|time|\d\s*(?:ms|us|s\b)|throughput|tokens/s", s, re.I)]
        prefix = f"[{clean_text(path.name)}] " if len(paths) > 1 else ""
        tails.append([prefix + line for line in reversed(lines)])
    result = []
    for group in zip_longest(*tails):
        result.extend(line for line in group if line is not None)
        if len(result) >= limit:
            break
    return result[:limit][::-1]


def _probe(command, *, timeout=1.5):
    try:
        return subprocess.check_output(command, text=True, timeout=timeout, stderr=subprocess.DEVNULL,
                                       env={k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH") if k in os.environ})
    except (OSError, subprocess.SubprocessError, ValueError):
        return ""


class LiveInspector:
    def __init__(self, source_root, package_name, *, extra_sources=None, extra_packages=None, work_dir=None,
                 live_tracker=None, target_files=(), history_provider=None, allowed_files=None):
        self.source = Path(source_root).resolve()
        self.package = package_name
        self.extras = extra_sources or {}
        self.extra_packages = extra_packages or {}
        self.live_tracker = live_tracker
        self.work = Path(work_dir).resolve() if work_dir else getattr(live_tracker, "work", None)
        self.targets = target_files
        self.allowed_files = None if allowed_files is None else frozenset(allowed_files)
        self.history = history_provider or list
        self._toolchains = None

    def _row(self, node_id):
        if not isinstance(node_id, str) or not re.fullmatch(r"[\w-]+", node_id):
            raise ValueError("invalid node")
        row = self.live_tracker and self.live_tracker.snapshot_for(node_id, fresh=True)
        if row:
            return row
        if node_id == "base" and self.work and (self.work / "baseline_profile").is_dir():
            return dict(node_id=node_id, root="baseline_profile", telemetry={})
        for entry in reversed(self.history()):
            if entry.get("node_id") == node_id:
                stage = entry.get("stage2_realistic") or entry.get("stage1_screen") or {}
                root = entry.get("artifact_root") or node_id
                return dict(node_id=node_id, root=root, overlay=f"{root}/overlay",
                            verdict=stage or entry,
                            modified_files=entry.get("modified_files", entry.get("files", [])),
                            telemetry=dict(summary=entry.get("gpu_telemetry") or stage.get("gpu_telemetry") or {}))
        if is_canonical_node_id(node_id) and self.work:
            node = self.work / node_id
            if ((node / "overlay").is_dir() or (node / "verdict.json").is_file()
                    or any((node / arm / "stage_trace.json").is_file() for arm in ("b1", "c", "b2"))):
                return dict(node_id=node_id, root=node_id, overlay=f"{node_id}/overlay", telemetry={})
        raise ValueError("unknown node")

    def query_live_telemetry(self, node_id):
        row = self._row(node_id)
        snap = row["telemetry"]
        summary = snap.get("summary") or {}
        return dict(node_id=node_id, arm=row.get("arm"), arms_observed=row.get("arms_observed", []),
                    summary=summary, latest=snap.get("latest"), timeline_tail=snap.get("timeline_tail", [])[-20:],
                    bottleneck_diagnosis=classify_bottleneck(summary))

    def _directory(self, row, key):
        if not self.work or not row.get(key):
            return None
        path = self.work / row[key]
        if not path.is_relative_to(self.work) or path.resolve() != path:
            raise ValueError("unsafe run directory")
        return path

    def query_process_and_log(self, node_id, tail_lines=60):
        row = self._row(node_id)
        arm = self._directory(row, "arm_dir")
        processes = {}
        selected = set()
        if arm and "finished_at" not in row:
            for line in _probe(["ps", "-eo", "pid,ppid,pcpu,pmem,rss,stat,comm"]).splitlines():
                parts = line.split(None, 6)
                if len(parts) != 7 or not parts[0].isdigit():
                    continue
                pid = parts[0]
                processes[pid] = parts
                try:
                    if Path(os.readlink(f"/proc/{pid}/cwd")).is_relative_to(arm):
                        selected.add(pid)
                except OSError:
                    pass
            while selected:
                children = {pid for pid, parts in processes.items() if parts[1] in selected} - selected
                if not children:
                    break
                selected.update(children)
        return dict(node_id=node_id, processes=[clean_text(" ".join(processes[p])) for p in sorted(selected)[:40]],
                    log_tail=_log_lines(_arm_logs(arm), max(1, min(200, tail_lines))) if arm else [])

    def _source_file(self, file, row):
        if self.allowed_files is not None and file not in self.allowed_files:
            raise ValueError("source outside requested scope")
        if not is_allowed_package_file(file, self.package, self.extras, self.extra_packages):
            raise ValueError("forbidden source")
        overlay = self._directory(row, "overlay")
        directory = overlay or self._directory(row, "root")
        if directory and _regular(directory / file):
            return directory / file
        if row.get("node_id") not in (None, "base"):
            # An untouched companion is imported from its installation. Never
            # substitute base text for a missing or unsafe candidate copy.
            package = file.split("/", 1)[0]
            if (not overlay or not overlay.is_dir() or package not in self.extra_packages
                    or (overlay / package).exists() or (overlay / package).is_symlink()
                    or any(name.startswith(package + "/") for name in row.get("modified_files", ()))):
                raise ValueError("requested node source unavailable")
        path = source_path(self.source, file, self.extras, self.extra_packages)
        if not _regular(path):
            raise ValueError("unavailable source")
        return path

    def query_source_window(self, file, start_line=1, end_line=220, node_id=None, symbol=None):
        row = self._row(node_id) if node_id not in (None, "base") else {}
        path = self._source_file(file, row)
        if start_line < 1 or end_line < start_line:
            raise ValueError("invalid source range")
        result = dict(file=file, source_node_id=node_id or "base")
        if symbol is not None:
            validate_symbol(symbol)
            text = path.read_text(encoding="utf8")
            tree = ast.parse(text)
            scope = tree.body
            *classes, name = symbol.split(".")
            for cls in classes:
                match = next((n for n in scope if isinstance(n, ast.ClassDef) and n.name == cls), None)
                if match is None:
                    raise ValueError(f"unknown symbol: {symbol}")
                scope = match.body
            if not classes:
                scope = [*scope, *(n for cls in tree.body if isinstance(cls, ast.ClassDef) for n in cls.body)]
            definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            node = next((n for n in scope if isinstance(n, definitions) and n.name == name), None)
            if node is None:
                raise ValueError(f"unknown symbol: {symbol}")
            start_line = node.lineno
            end_line = min(node.end_lineno or start_line + 249, start_line + 249)
            result["matched_symbol"] = symbol
            source = text.splitlines()[start_line - 1:end_line]
        else:
            with path.open(encoding="utf8") as stream:
                source = list(islice(stream, start_line - 1, min(end_line, start_line + 249)))
        lines = []
        for line in source:
            indent = len(line) - len(line.lstrip(" \t"))
            lines.append(line[:min(indent, 120)] + clean_text(line))
        return dict(result, start_line=start_line, end_line=start_line+len(lines)-1, text="\n".join(lines))

    def query_package_files(self, package, prefix="", pattern="", limit=80):
        """List authorized originals. Filters never become filesystem paths."""
        validate_package_query(package, prefix, pattern, limit)
        if package not in (self.package, "_pipeline") and package not in self.extra_packages:
            raise ValueError("unknown package")
        files = []
        prefix = prefix.removeprefix(package + "/")
        packages = {package: self.extra_packages[package]} if package in self.extra_packages else {}

        def matches(name, path):
            relative = name.removeprefix(package + "/")
            return (relative.startswith(prefix)
                    and (not pattern or pattern in relative or fnmatchcase(name, pattern) or fnmatchcase(relative, pattern)
                         or fnmatchcase(path.name, pattern))
                    and (self.allowed_files is None or name in self.allowed_files)
                    and is_allowed_package_file(name, self.package, self.extras, packages)
                    and not path.is_symlink() and _regular(path))

        if package == "_pipeline":
            files = [name for name, path in sorted(self.extras.items())
                     if name.startswith("_pipeline/") and matches(name, path)]
        else:
            # Validate the selected installed root before traversal, including all ancestors.
            root = source_path(self.source, package + "/__init__.py", self.extras, packages).parent
            for directory, dirs, names in os.walk(root, followlinks=False):
                base = Path(directory)
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and not (base / d).is_symlink())
                for filename in sorted(names):
                    if filename.endswith(".py"):
                        path = base / filename
                        name = package + "/" + path.relative_to(root).as_posix()
                        if matches(name, path):
                            files.append(name)
                            if len(files) > limit:
                                break
                if len(files) > limit:
                    break
        return dict(package=package, files=files[:limit], truncated=len(files) > limit)

    def _hotspots(self, row):
        root = self._directory(row, "root")
        files = list(row.get("modified_files", []))
        if not files and root and _regular(root / "proposal.json"):
            try:
                proposal = json.loads((root / "proposal.json").read_text())
                if isinstance(proposal, dict):
                    for key in ("file_edits", "new_files"):
                        if isinstance(proposal.get(key), dict):
                            files.extend(proposal[key])
            except (ValueError, OSError, TypeError):
                pass
        # Standalone callers may supply a sparse overlay without proposal metadata.
        overlay = self._directory(row, "overlay")
        if overlay and not files and not (overlay / self.package).is_symlink():
            for path in (overlay / self.package).rglob("*.py"):
                name = path.relative_to(overlay).as_posix()
                if is_allowed_package_file(name, self.package, self.extras, self.extra_packages) and _regular(path):
                    files.append(name)
                if len(files) >= 12:
                    break
        calls = {"contiguous", "cat", "stack", "cpu", "item", "synchronize", "DataLoader",
                 "softmax", "layer_norm", "rms_norm", "norm", "LayerNorm", "Softmax", "gelu", "silu"}
        hits = []
        for name in list(dict.fromkeys([*files, *self.targets]))[:24]:
            try:
                path = self._source_file(name, row)
                if path.stat().st_size > 2_000_000:
                    continue
                text = path.read_text()
                tree = ast.parse(text)
            except (SyntaxError, ValueError, OSError, RecursionError):
                continue
            lines = text.splitlines()
            annotations = set()
            for node in ast.walk(tree):
                annotation = getattr(node, "annotation", None) or getattr(node, "returns", None)
                if annotation is not None:
                    annotations.update(ast.walk(annotation))
            for node in ast.walk(tree):
                if node in annotations:
                    continue
                if isinstance(node, ast.Call):
                    kind = getattr(node.func, "attr", getattr(node.func, "id", ""))
                    if kind not in calls:
                        continue
                elif isinstance(node, ast.BinOp) and isinstance(node.left, ast.BinOp) and not isinstance(node.op, ast.BitOr):
                    kind = "elementwise_chain"
                else:
                    continue
                hits.append(dict(file=name, line=node.lineno, kind=kind, snippet=clean_text(lines[node.lineno-1])[:240]))
                if len(hits) == 15:
                    return hits
        return hits

    def query_stage_breakdown(self, node_id):
        return self._stage_breakdown(self._row(node_id))

    def _stage_breakdown(self, row, *, compact=False):
        root = self._directory(row, "root")
        arms = {}
        result = dict(node_id=row["node_id"], arms=arms)
        if not root:
            return result
        # Live rows already point at the active stage. Historical rows point at
        # the node, with an optional independent confirmation underneath it.
        node = root.parent if root.name == "stage2_realistic" and root != self.work else root
        if root == node and (node / "stage2_realistic").is_dir() and not (node / "stage2_realistic").is_symlink():
            root = node / "stage2_realistic"
        result["stage"] = ("baseline_profile" if row["node_id"] == "base" else
                           "stage2_realistic" if root != node else "stage1_screen")

        def attribution(receipt):
            if isinstance(receipt, dict):
                for source in (receipt, receipt.get("diagnostic")):
                    if isinstance(source, dict):
                        for key in ("first_divergent_step", "first_mismatch_request_id", "first_mismatch_token_pos",
                                    "expected_len", "actual_len", "concurrency", "expected_arm", "actual_arm"):
                            if key in source:
                                result[key] = source[key]

        attribution(row.get("verdict"))
        for path in (node / "verdict.json", root / "raw_verdict.json"):
            attribution(read_diagnostic(path))

        for key, folder in (("b1", "baseline"), ("c", "candidate"), ("b2", "rollback"),
                            ("baseline_profile", "baseline_profile")):
            arm = root / key
            if key == "baseline_profile" and not arm.is_dir():
                arm = self.work / key
            elif not arm.is_dir():
                arm = root / folder
            if not arm.is_dir() or arm.is_symlink():
                continue
            trace = read_diagnostic(arm / "stage_trace.json")
            attribution(trace)
            if compact:
                profile = trace.get("op_profile")
                trace = {k: v for k, v in trace.items() if k.endswith(("_ms", "_s"))
                         or k in ("memory_breakdown_mib", "exception_stage", "by_concurrency", "dynamo_recompiles")}
                if isinstance(profile, dict):
                    trace.update({k: profile[k] for k in ("gpu_active_pct", "host_or_launch_gap_pct") if k in profile})
                if isinstance(trace.get("by_concurrency"), dict):
                    trace["by_concurrency"] = {k: v.get("elapsed_s") for k, v in trace["by_concurrency"].items()
                                               if isinstance(v, dict)}
            else:
                if tail := _build_failure(arm):
                    trace["native_build_stderr_tail"] = tail
                if isinstance(trace.get("steps"), list) and len(trace["steps"]) > 40:
                    trace["step_count"] = len(trace["steps"])
                    trace["steps"] = trace["steps"][:20] + trace["steps"][-20:]
            if trace:
                arms[key] = trace
        return public_data(result)

    def query_memory_compute_profile(self, node_id):
        row = self._row(node_id)
        summary = row["telemetry"].get("summary") or {}
        diagnosis = classify_bottleneck(summary)
        sm, maximum = summary.get("sm_clock_mhz_mean"), summary.get("sm_clock_max_mhz")
        roofline = dict(**diagnosis, power_wall_ratio=summary.get("power_wall_ratio"),
                        vram_utilization_pct=summary.get("vram_utilization_pct"),
                        sm_clock_ratio=sm / maximum if maximum and sm is not None else None)
        devices = ",".join(map(str, row.get("devices", [])))
        counters = {}
        if "finished_at" not in row and row.get("arm") and re.fullmatch(r"\d+(,\d+)*", devices):
            for mode, count, fields in (("pmon", "1", "um"), ("dmon", "2", "pucm")):
                command = ["nvidia-smi", mode, "-c", count, "-s", fields, "-i", devices]
                counters[mode] = clean_text(_probe(command, timeout=2.5 if mode == "dmon" else 1.5))
        arm = self._directory(row, "arm_dir")
        timing = _log_lines(_arm_logs(arm), 12, timing_only=True) if arm else []
        keys = ("WORLD_SIZE", "ACCELERATE_USE_FSDP", "FSDP_VERSION", "FSDP_RESHARD_AFTER_FORWARD",
                "FSDP_AUTO_WRAP_POLICY", "NCCL_IB_DISABLE", "NCCL_CUMEM_ENABLE", "NCCL_CUMEM_HOST_ENABLE",
                "TORCH_CUDA_ARCH_LIST", "OMP_NUM_THREADS", "VLLM_USE_FLASHINFER_SAMPLER")
        runtime_config = {}
        if arm and _regular(arm / "launch.json"):
            try:
                runtime = json.loads((arm / "launch.json").read_text()).get("runtime_config", {})
                runtime_config = {k: clean_text(str(runtime[k])) for k in keys if k in runtime}
            except (OSError, ValueError, AttributeError, TypeError):
                pass
        metrics = _tail(arm / "metrics.json", 20) if arm else []
        timings = [dict(value=float(value), unit=unit) for line in timing
                   for value, unit in re.findall(r"([0-9]{1,12}(?:[.][0-9]+)?)\s*(ms|us|s)\b", line)][:24]
        if self._toolchains is None:
            snapshot = read_diagnostic(self.work / "env_snapshot.json") if self.work else {}
            self._toolchains = public_data(snapshot.get("native_toolchains") or discover_native_toolchains())
        return dict(node_id=node_id, bottleneck_diagnosis=diagnosis, roofline=roofline, timings=timings,
                    timing_lines=timing, metrics=metrics, runtime_config=runtime_config,
                    stage_trace=self._stage_breakdown(row, compact=True), native_toolchains=self._toolchains,
                    runtime_source="worker_launch" if runtime_config else "unavailable",
                    hotspots=self._hotspots(row), **counters)

    def execute_queries(self, queries, *, max_queries=4) -> list[dict]:
        results = []
        if not isinstance(queries, (list, tuple)):
            return [dict(tool=None, error="expected a query list")]
        for query in queries[:max(0, max_queries)]:
            tool = query.get("tool") if isinstance(query, dict) else None
            try:
                validate_inspect_action(dict(action="inspect", reason="query", queries=[query]))
                result = getattr(self, tool)(**{k: v for k, v in query.items() if k != "tool"})
                results.append(dict(tool=tool, result=result))
            except Exception as exc:
                results.append(dict(tool=tool, error=type(exc).__name__))
        return results
