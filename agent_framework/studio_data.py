"""Project known run artifacts into the Studio's public, path-free view."""

import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
from collections import Counter, defaultdict

from .api_quota_freeze import safe_result
from .director_chat import _messages, clean_text
from .pilots.proposal_api import parse_json_reply

TASK = ("lineage.json", "journal.jsonl", "summary.json", "monitor.json")
SESSION = ("scheduler_summary.json", "scheduler_journal.jsonl")
LAYERS = ("logic", "semantics", "graph", "subgraph", "operator", "hardware")
ID = re.compile(r"[\w-][\w.-]{0,99}")
STAGE_KEYS = """status speedup reasons correctness_ok iou_match max_abs_err baseline_drift drift
    baseline_fps fps rollback_fps baseline_tokens_per_s tokens_per_s rollback_tokens_per_s
    primary_metric baseline_metric candidate_metric rollback_metric metric_unit p50_ms p95_ms ttft_ms tpot_ms
    loss_rel_diff grad_rel_diff overall_speedup steady_speedup screen_min_speedup min_speedup
    unique_images_verified detections_observed steady_prompts_observed steady_steps_observed
    num_images max_steps max_new_tokens""".split()
PLAN_KEYS = """queries action name reason rationale diagnosis hypothesis focus instructions branches parent_id
    requests windows file target_file start_line end_line edits file_edits new_files screen_min_speedup
    escalate_to_stage2 layer director_skills optimizer_skills skills selected_skills""".split()


def number(*values):
    return next((n for n in values if type(n) in (float, int) and abs(n) < 1e25), None)


def obj(value):
    return value if isinstance(value, dict) else {}


def items(value):
    return value if isinstance(value, list) else []


def select(d, keys):
    return {k: d[k] for k in keys if k in d}


def safe_id(name, fallback=""):
    if isinstance(name, str) and ID.fullmatch(name) and clean_text(name) == name:
        return name
    return fallback


def public_string(value):
    return clean_text(value)[:300] or None if isinstance(value, str) else None


def active_skills(info, history, calls):
    result = {"director": [], "optimizer": []}
    sources = [info] + list(reversed(history)) + [t.get("details", {}) for t in reversed(calls)]
    for role in result:
        for source in sources:
            source = obj(source)
            nested = obj(source.get("active_skills") or source.get("selected_skills"))
            value = source.get(role + "_skills")
            if value is None:
                value = nested.get(role) if role in nested else nested.get(role + "_skills")
            if isinstance(value, dict):
                value = list(value)
            if isinstance(value, list):
                result[role] = list(dict.fromkeys(safe_id(v) for v in value if safe_id(v)))
                break
    return result


def regular(path):
    """All callers build paths below canonical roots using fixed or checked names."""
    try:
        if path.resolve(strict=True) != path:
            return False
        info = path.stat()
        return stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    except (OSError, RuntimeError):
        return False


def directories(parent):
    try:
        if parent.resolve(strict=True) == parent:
            return sorted(p for p in parent.iterdir()
                          if not p.name.startswith(".") and not p.is_symlink() and p.is_dir())
    except (OSError, RuntimeError):
        pass
    return []


def read(path):
    if not regular(path):
        return {}
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            return obj(json.load(stream))
    except (ValueError, OSError, RecursionError):
        return {}


def journal(path):
    if not regular(path):
        return []
    rows = []
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        rows.append(row)
                except (ValueError, RecursionError):
                    continue
    except OSError:
        pass
    return rows


def tail_jsonl(path, limit=30):
    if not regular(path):
        return []
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb") as stream:
            stream.seek(max(0, path.stat().st_size - 262144))
            rows = []
            for line in stream.read(262144).splitlines():
                try:
                    row = json.loads(line)
                    if isinstance(row, dict):
                        rows.append(row)
                except (ValueError, RecursionError):
                    continue
            return rows[-limit:]
    except OSError:
        return []


def discover(roots):
    """Stop at a task boundary, so a trace's summary never becomes a task."""
    runs, seen, sessions = [], set(), {}
    stack = [(root, root) for root in reversed(roots)]
    while stack:
        path, session = stack.pop()
        if path in seen or path.name in ("api-traces", "api-trace", "overlay", "trajectories", "config.toml", "api.key"):
            continue
        seen.add(path)
        scheduler = any(regular(path / f) for f in SESSION)
        task = not scheduler and any(regular(path / f) for f in TASK)
        if scheduler or (task and session not in sessions):
            session = path
        if scheduler or task:
            if session not in sessions:
                name = safe_id(session.name, "session")
                sessions[session] = name
            if task:
                identity = read(path / "lineage.json").get("task_id") or read(path / "monitor.json").get("task_id")
                if not identity:
                    identity = read(path / "summary.json").get("task_id")
                key = safe_id(identity, safe_id(path.name, "task"))
                runs.append((path, session, key))
                continue
        stack.extend((child, session) for child in reversed(directories(path)))
    # Discovery order must never reassign a link to another session.
    counts = Counter(sessions.values())
    for root, name in sessions.items():
        if counts[name] > 1:
            sessions[root] = name + "~" + hashlib.sha256(os.fsencode(root)).hexdigest()[:16]
    found = {}
    for path, root, name in runs:
        key = f"{sessions[root]}::{name}"
        if key in found:
            raise ValueError("duplicate task within session")
        found[key] = path, root, name
    return found, sessions


def trace_files(path):
    for directory in directories(path / "api-traces"):
        yield directory / "api-trace/summary.json", directory / "proposal.json"


def signature(roots):
    tasks, sessions = discover(roots)
    paths = [session / f for session in sessions for f in SESSION]
    for path, _, _ in tasks.values():
        paths.extend(path / f for f in (*TASK, "live_runs.json", "director_events.jsonl", "quota_freeze.json", "director_chat.jsonl", "env_snapshot.json"))
        paths.extend(f for pair in trace_files(path) for f in pair)
    result = []
    for path in paths:
        if regular(path):
            try:
                info = path.stat()
                result.append((path, info.st_mtime_ns, info.st_size))
            except OSError:
                pass
    return result


def leases(session, tasks):
    names = {name: key for key, (_, root, name) in tasks.items() if root == session}
    active, timeline = {}, []
    for row in journal(session / "scheduler_journal.jsonl"):
        task = names.get(safe_id(row.get("task_id")))
        if not task:
            continue
        key = task, safe_id(row.get("node_id")), safe_id(row.get("label"))
        if row.get("event") == "dispatched":
            active[key] = number(row.get("at"))
        if row.get("event") not in ("dispatched", "completed"):
            continue
        end = number(row.get("finished_at"), row.get("at"))
        start = number(row.get("started_at"), active.get(key))
        if row["event"] == "completed":
            active.pop(key, None)
            if start is None and end:
                start = end - (number(row.get("duration_s")) or 0)
            timeline[:] = [t for t in timeline if not t["active"]
                           or (t["task_id"], t["node_id"], t["label"]) != key]
        if start is not None:
            live = row["event"] == "dispatched"
            timeline.append(dict(task_id=task, node_id=key[1], label=key[2],
                                 devices=items(row.get("devices")), start=start,
                                 end=None if live else end, active=live))
            # Optional samples for the queue wait sparkline. An idle gap is not queue time.
            wait = number(row.get("queue_wait_s"))
            if wait is not None and wait >= 0:
                timeline[-1]["queue_wait_s"] = wait
    return timeline


def layer(value):
    key = str(value).lower()
    if key in LAYERS:
        return "L" + str(LAYERS.index(key) + 1)
    match = re.match(r"l?([1-6])\b", key)
    return "L" + match[1] if match else None


def stage(source):
    data = select(obj(source), STAGE_KEYS)
    if not data:
        return None
    unit = data.get("metric_unit") or ("fps" if "fps" in data else "tok/s" if "tokens_per_s" in data else None)
    for arm in ("baseline", "candidate", "rollback"):
        prefix = "" if arm == "candidate" else arm + "_"
        data[arm + "_metric"] = number(data.get(arm + "_metric"), data.get(prefix + "fps"),
                                       data.get(prefix + "tokens_per_s"), obj(source.get(arm)).get("tokens_per_s"))
    data["metric_unit"] = unit
    data["drift"] = number(data.get("drift"), data.get("baseline_drift"))
    return data


def make_node(name, row, base):
    root = name == base
    metadata = obj(row.get("metadata"))
    branch = obj(row.get("branch"))
    parents = items(row.get("parent_ids")) or items(row.get("parents")) or [row.get("parent_id") or base]
    parents = [] if root else [p for p in parents if safe_id(p) and p != name]
    first = stage(row.get("stage1_screen") or row.get("stage1"))
    second = stage(row.get("stage2_realistic") or row.get("stage2"))
    if (not root and "stage1_screen" not in row and "stage2_realistic" not in row
            and not first and not second and row.get("status") in ("PASS", "REJECT") and "speedup" in row):
        first = stage(row)
    metrics = {**(second or first or {}), **row}
    values = stage(metrics) or {}
    status = "BASELINE" if root else str(metrics.get("status", "RUNNING")).upper()
    reasons = [s for s in items(metrics.get("reasons")) if isinstance(s, str)]
    return dict(id=name, parents=parents, generation=0,
                layer=layer(row.get("layer") or metadata.get("layer") or branch.get("focus")),
                action="baseline" if root else "merge" if len(parents) > 1 else
                row.get("action") or ("brainstorm" if parents == [base] else "continue"),
                status=status, fast_rejected=status != "SCREEN_ONLY" and bool(row.get("fast_rejected", first and not second and status == "REJECT")),
                promoted=row.get("promoted") is True,
                execution_mode=public_string(row.get("execution_mode") or metadata.get("execution_mode")),
                relative_speedup=number(row.get("relative_speedup"), metadata.get("relative_speedup")),
                speedup=1.0 if root else number(metrics.get("speedup")),
                threshold=number(row.get("screen_threshold_used"), row.get("threshold")),
                **{key: values.get(key) for key in ("baseline_metric", "candidate_metric", "rollback_metric",
                                                    "metric_unit", "drift", "correctness_ok", "iou_match")},
                files=items(row.get("files")) or ([row["target_file"]] if row.get("target_file") else []),
                diagnosis=row.get("diagnosis") or row.get("diagnostic") or row.get("error") or ", ".join(reasons),
                rationale=row.get("rationale") or branch.get("hypothesis") or metadata.get("hypothesis")
                or row.get("director_reason") or row.get("name"), reasons=reasons, stage1=first, stage2=second,
                ts=number(row.get("ts"), row.get("at")), round=number(row.get("round")))


def tree_for(lineage, history):
    raw = lineage.get("nodes", {})
    if isinstance(raw, list):
        raw = {safe_id(r.get("node_id") or r.get("id")): r for r in raw if isinstance(r, dict)}
    rows = {key: obj(row) for key, row in obj(raw).items() if safe_id(key)}
    base = "root" if "root" in rows and "base" not in rows else "base"
    rows = {base: {}, **rows}
    for i, row in enumerate(history, 1):
        name = safe_id(row.get("node_id") or row.get("id"), f"round-{i}")
        rows[name] = {**rows.get(name, {}), **row, "round": row.get("round", i)}
    nodes = {k: make_node(k, v, base) for k, v in rows.items()}
    # Topological pass supports unordered ledgers, multi-parent nodes and partial writes.
    children, waiting = defaultdict(list), {}
    for name, node in nodes.items():
        node["parents"] = [p for p in node["parents"] if p in nodes]
        waiting[name] = len(node["parents"])
        for p in node["parents"]:
            children[p].append(name)
    order = [k for k in nodes if not waiting[k]]
    edges = []
    for parent in order:
        for child in children[parent]:
            node = nodes[child]
            waiting[child] -= 1
            node["generation"] = max(node["generation"], nodes[parent]["generation"] + 1)
            if not waiting[child]:
                order.append(child)
                edges.extend(dict(source=p, target=child, kind="merge" if len(node["parents"]) > 1 else "branch")
                             for p in node["parents"])
    return dict(nodes=list(nodes.values()), edges=edges)


def turn(role, ident, ts, summary, details, *, node_id=None, round=None, index=1, status=None, **stats):
    row = dict(id=ident, role=role, ts=ts, summary=summary, details=details, node_id=node_id,
                round=round, turn=index, status=status, latency_ms=None, tokens=None,
                reasoning_tokens=None, model=None, response_model=None)
    row.update(stats)
    return row


def ms(record, field, ns):
    value = number(record.get(ns))
    return number(record.get(field), value / 1e6 if value is not None else None)


def parse_trace(text):
    """Decode recorded proposals, including fenced JSON and batched read windows."""
    return parse_json_reply(text, allow_reads=True)


def traces(path, history):
    by_node = {safe_id(r.get("node_id")): r for r in history}
    rounds = {number(r.get("round")): r for r in history}
    waves = {number(r.get("wave")): r for r in reversed(history)}
    for summary, proposal in trace_files(path):
        data, reply = read(summary), read(proposal)
        if not data and not reply:
            continue
        name = proposal.parent.name
        parsed, valid = {}, data.get("json_valid")
        if isinstance(reply.get("text"), str):
            try:
                parsed = parse_trace(reply["text"])
                valid = True
            except (ValueError, RecursionError):
                valid = False
        match = re.search(r"(round|director)_(\d+)|optimizer_([a-zA-Z]+\d+)", name)
        node_id = safe_id(data.get("node_id"))
        idx = number(data.get("round"))
        director = name.startswith("director") or data.get("role") == "director"
        if match:
            node_id = match[3] or node_id
            idx = int(match[2]) if match[2] else idx
            row = by_node.get(node_id) if node_id else (waves if director else rounds).get(idx)
            if row:
                idx, node_id = number(row.get("round")), safe_id(row.get("node_id"))
        index = re.search(r"turn_(\d+)", name)
        usage = obj(data.get("usage"))
        start = number(data.get("start_ns"))
        ts = number(data.get("ts"), start / 1e9 if start else None)
        if not ts:
            ts = next((p.stat().st_mtime for p in (summary, proposal) if regular(p)), None)
        details = select(parsed, PLAN_KEYS)
        title = parsed.get("name") or parsed.get("reason") or parsed.get("action")
        http = None
        for raw_http in (data.get("http_status"), data.get("status_code")):
            if type(raw_http) is int:
                http = raw_http
                break
            if isinstance(raw_http, str) and re.fullmatch(r"[0-9]{3}", raw_http):
                http = int(raw_http)
                break
        failed = (data.get("status") == "failed" or
                  any(value.strip() if isinstance(value, str) else value is not None
                      for value in (data.get(k) for k in ("error", "error_kind", "failure_reason"))) or
                  (type(http) is int and http >= 400))
        if failed:
            kind = public_string(data.get("error_kind") or data.get("reason") or data.get("fault"))
            error = public_string(data.get("error") or data.get("failure_reason") or data.get("fault"))
            if not kind:
                kind = "http_" + str(http) if type(http) is int and 400 <= http <= 599 else "call_failed"
            if error == kind:
                error = None
            details.update(error_kind=kind, http_status=http, error=error)
            title = (title or ("规划分支" if director else "生成候选")) + " · " + (kind or "调用失败")
        yield turn("director" if director else "optimizer", safe_id(name, "call"), ts,
                   title or ("规划分支" if director else "生成候选"), details,
                   node_id=node_id or None, round=idx, index=int(index[1]) if index else 1,
                   status="failed" if failed else data.get("status", "completed"), model=data.get("model") or reply.get("model"),
                   response_model=reply.get("response_model") or data.get("response_model"),
                   latency_ms=ms(data, "latency_ms", "duration_ns"), ttft_ms=ms(data, "ttft_ms", "first_text_ns"),
                   tokens=number(usage.get("total_tokens"), data.get("tokens")),
                   output_tokens=number(usage.get("output_tokens"), data.get("output_tokens")),
                   reasoning_tokens=number(usage.get("reasoning_tokens"), data.get("reasoning_tokens"),
                                           obj(usage.get("output_tokens_details")).get("reasoning_tokens")),
                   json_valid=valid if isinstance(valid, bool) else None)


def conversations(path, nodes, history, chat):
    turns = list(traces(path, history))
    calls = {(t["role"], t["node_id"]): t for t in turns}
    by_node = {safe_id(r.get("node_id")): r for r in history}
    planned = {t["round"] for t in turns if t["role"] == "director"}
    planned_waves = {number(r.get("wave")) for r in history if number(r.get("round")) in planned}
    for node in nodes:
        name, idx = node["id"], node["round"]
        if not idx:
            continue
        ts = node["ts"]
        call = calls.get(("optimizer", name))
        if not ts and call:
            ts = call["ts"] + (call["latency_ms"] or 0) / 1000
        row = by_node.get(name, {})
        wave = number(row.get("wave"), idx)
        if row.get("director_reason") and wave not in planned_waves and ("director", name) not in calls:
            planned_waves.add(wave)
            turns.append(turn("director", "plan-" + name, ts, row["director_reason"],
                              select(row, ("wave", "branch")), node_id=name, round=idx))
        if not call:
            proposal = read(path / name / "proposal.json")
            if not proposal:
                proposal = obj(read(path / f"trajectories/round_{int(idx):02d}.json").get("proposal"))
            if proposal or row.get("name"):
                turns.append(turn("optimizer", "edit-" + name, ts, row.get("name") or name,
                                  select(proposal, PLAN_KEYS), node_id=name, round=idx))
        turns.append(turn("verdict", "verdict-" + name, ts, node["diagnosis"] or node["status"],
                          select(node, ("stage1", "stage2", "reasons", "speedup")),
                          node_id=name, round=idx, status=node["status"]))
    for msg in chat:
        turns.append(turn(msg["role"], msg["id"], msg["ts"], msg["text"], select(msg, ("kind", "guidance_branches")),
                          node_id=msg["applied_node"], round=msg["applied_round"], status=msg["status"]))
    return sorted(turns, key=lambda t: (number(t["ts"]) or 0, number(t["round"]) or 0))


def mailbox_snapshot(path):
    """Read without the writer's permission repair or exclusive lock."""
    if regular(path):
        try:
            with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
                info = os.fstat(stream.fileno())
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    fcntl.flock(stream, fcntl.LOCK_SH)
                    return _messages(stream)
        except OSError:
            pass
    return []


def task_chat(path, history=None):
    """Join explicit optimizer adoptions to their own receipts, never to a nearby round."""
    messages = mailbox_snapshot(path / "director_chat.jsonl")
    if not messages:
        return messages
    if history is None:
        history = journal(path / "journal.jsonl") or items(read(path / "summary.json").get("history"))
    receipts = {(r["node_id"], r["round"]): r for r in history
                if isinstance(r, dict) and safe_id(r.get("node_id")) and type(r.get("round")) is int}
    for message in messages:
        adoptions = message.pop("adoptions", [])
        if message["kind"] != "guidance" or message["role"] != "user" or message["status"] != "applied":
            continue
        # Old applied records only attest delivery. No correlation by text or timing.
        message["status"] = "delivered"
        branches = []
        for binding in adoptions:
            node, idx = safe_id(binding["node_id"]), binding["round"]
            if not node:
                continue
            branch = dict(node_id=node, round=idx, status="adopted")
            branches.append(branch)
            row = receipts.get((node, idx), {})
            if message["id"] not in items(row.get("adopted_guidance_ids")):
                continue
            screen = obj(row.get("stage1_screen"))
            if screen.get("status") not in ("PASS", "REJECT"):
                continue
            branch.update(status="executed", screen=screen["status"])
            confirm = obj(row.get("stage2_realistic"))
            if confirm.get("status") in ("REJECT", "INVALID"):
                branch["confirmation"] = confirm["status"]
            elif confirm.get("status") == "PASS":
                if (row.get("status") == "PASS" and confirm.get("correctness_ok") is True
                        and (number(confirm.get("speedup")) or 0) > 0):
                    branch.update(status="verified", confirmation="PASS")
        if branches:
            stages = ("adopted", "executed", "verified")
            message["guidance_branches"] = sorted(branches, key=lambda ref: ref["round"])
            message["status"] = max((ref["status"] for ref in branches), key=stages.index)
    return messages


def detail(key, path, session, timeline, *, summary_only=False):
    lineage, env = read(path / "lineage.json"), read(path / "env_snapshot.json")
    summary = read(path / "summary.json")
    info = {**read(path / "monitor.json"), **summary}
    history = journal(path / "journal.jsonl") or [r for r in items(info.get("history")) if isinstance(r, dict)]
    chat = task_chat(path, history)
    work = obj(env.get("workload"))
    for i, row in enumerate(history, 1):
        if summary_only:
            break
        idx = int(number(row.get("round"), i))
        name = safe_id(row.get("node_id"))
        candidates = [path / f"round_{idx:04d}", path / f"round_{idx:02d}"]
        if name:
            candidates.insert(0, path / name)
        for directory in candidates:
            verdict = directory / "verdict.json"
            if regular(verdict):
                raw = read(verdict)
                arm = "stage2_realistic" if row.get("stage2_realistic") else "stage1_screen"
                if raw.get("candidate"):
                    row[arm] = {**raw, **obj(row.get(arm))}
                    row[arm]["drift"] = number(raw.get("baseline_drift"), raw.get("overall_drift"))
                row.setdefault("ts", verdict.stat().st_mtime)
                break
    tree = tree_for(lineage, history)
    nodes = tree["nodes"]
    ordered = sorted(nodes[1:], key=lambda n: n["round"] or math.inf)
    last = (ordered or nodes)[-1]
    measured = next((n for n in reversed(ordered) if n["stage1"] or n["threshold"]), last)
    counts = Counter(n["status"] for n in ordered)
    pilot = info.get("pilot") or env.get("track") or key
    gpu = [g.get("name") for g in items(obj(env.get("gpus")).get("devices"))
           if isinstance(g, dict) and isinstance(g.get("name"), str)]
    hardware = ", ".join(f"{v}× {k}" for k, v in Counter(gpu).items()) or info.get("hardware")
    budget = obj(info.get("time_budget"))
    target = number(budget.get("target_s"), work.get("duration_s"))
    elapsed = number(budget.get("elapsed_s"), work.get("elapsed_s"))
    percent = number(budget.get("progress_pct"))
    if percent is None and target and elapsed is not None:
        percent = min(100, 100 * elapsed / target)
    passed = [n for n in nodes if n["status"] == "PASS"]
    best = max(passed, key=lambda n: n["speedup"] or 0, default=nodes[0])
    promoted = [r for r in history if r.get("promoted")]
    if promoted:
        best = next((n for n in nodes if n["id"] == promoted[-1].get("node_id")), best)
    active = layer(info.get("active_layer") or info.get("layer")) or next(
        (n["layer"] for n in reversed(ordered) if n["layer"]), None)
    route = info.get("technical_route") or info.get("route") or work.get("mode") or (
        "多分支搜索" if work.get("branches_per_wave", 1) != 1 else "最优父节点迭代" if work.get("chain_best") else "候选评测")
    state = str(info.get("status", "")).lower()
    if state == "frozen" and info.get("termination"):
        state = "completed"
    if state not in ("frozen", "running", "completed", "failed", "paused", "queued", "stopped"):
        state = "completed" if summary or info.get("termination") else "running"
    if "fail" in str(info.get("termination")):
        state = "failed"
    calls = list(traces(path, history))
    raw_memory = info.get("memory_stats")
    memory_keys = ("window_size", "total_rounds", "summarized_rounds", "milestones",
                   "dead_ends", "long_term_entries", "long_term_hits")
    memory_stats = ({k: (raw_memory[k] if isinstance(raw_memory[k], bool) else number(raw_memory[k])) for k in memory_keys
                     if k in raw_memory and isinstance(raw_memory[k], (int, float, bool))
                     and (isinstance(raw_memory[k], bool) or number(raw_memory[k]) is not None)}
                    if isinstance(raw_memory, dict) else None)
    task = dict(memory_stats=memory_stats, termination=public_string(info.get("termination")),
                stop_kind=public_string(info.get("stop_kind") or summary.get("stop_kind")),
                stop_reason=public_string(info.get("stop_reason") or info.get("error") or info.get("reason")),
                evidence_ids=[safe_id(v) for v in items(info.get("evidence_ids")) if safe_id(v)],
                active_skills=active_skills(info, history, calls),
                node_id="local", node_name="本机 Local", node_kind="local", node_status="online",
                id=key, task_id=key.rsplit("::", 1)[-1], session=session, status=state, pilot=pilot, hardware=hardware,
                route=route, active_layer=active, best_node=safe_id(info.get("best_node_id"), best["id"]),
                best_speedup=number(info.get("promoted_speedup"), info.get("best_speedup")) or best["speedup"],
                passes=number(info.get("passes"), counts["PASS"]), rejects=number(info.get("rejects"), counts["REJECT"]),
                invalids=number(info.get("invalids"), counts["INVALID"]), nodes=len(nodes),
                generations=max(n["generation"] for n in nodes),
                time_budget=dict(target_s=target, elapsed_s=elapsed, progress_pct=percent),
                queued_guidance=sum(m["status"] == "queued" and m["kind"] == "guidance" for m in chat))
    freeze = read(path / "quota_freeze.json")
    if not freeze and not info.get("termination"):
        freeze = obj(info.get("quota_freeze"))
    if freeze.get("frozen") is True and not info.get("termination"):
        task["status"] = state = "frozen"
        metadata = {k: number(freeze[k]) for k in (
            "frozen_at", "probe_count", "backoff_s", "next_probe_at", "last_probe_at"
        ) if k in freeze}
        task["quota_freeze"] = dict(metadata, frozen=True,
                                    freeze_kind=freeze.get("freeze_kind") if freeze.get("freeze_kind") in ("outage", "quota") else None,
                                    reason=safe_result(freeze.get("reason")),
                                    last_probe_result=safe_result(freeze.get("last_probe_result")))
    if summary_only:
        return task
    active_leases = [t for t in timeline if t["task_id"] == key and t["active"]]
    lease = active_leases[0] if active_leases else None
    staged = obj(work.get("staged_verification"))
    gate = dict(stage1=number(measured["threshold"], obj(staged.get("stage1_screen")).get("screen_min_speedup")),
                stage2=number(work.get("min_speedup"), info.get("min_speedup")),
                stage1_status=obj(measured["stage1"]).get("status"),
                stage2_status=obj(measured["stage2"]).get("status"),
                escalated_reason=history[-1].get("escalated_reason") if history else None)
    route_state = dict(live_runs=read(path / "live_runs.json") or None,
                       director_events=tail_jsonl(path / "director_events.jsonl"),
                       steps=items(info.get("steps")) or ["基线", "分支规划", "候选优化", "初筛", "复验", "晋升"],
                       active_layer=active, gate=gate, active_lease=lease, active_leases=active_leases,
                       best_parent=task["best_node"],
                       current_step=5 if state == "completed" else 4 if lease and "stage2" in lease["label"]
                       else 3 if lease else 2 if last["status"] == "RUNNING" else 1)
    return dict(task=task, route_state=route_state, tree=tree,
                conversations=conversations(path, nodes, history, chat), chat=chat)


def telemetry(calls):
    def percentile(field, fraction):
        values = sorted(c[field] for c in calls if c[field] is not None)
        return round(values[math.ceil(len(values) * fraction) - 1], 2) if values else None

    valid = [c["json_valid"] for c in calls if c["json_valid"] is not None]
    return dict(calls=len(calls), ttft_ms=percentile("ttft_ms", .5), p50_ms=percentile("latency_ms", .5),
                p95_ms=percentile("latency_ms", .95), output_tokens=sum(c["output_tokens"] or 0 for c in calls),
                reasoning_tokens=sum(c["reasoning_tokens"] or 0 for c in calls),
                json_validity=sum(valid) / len(valid) if valid else None)


def overview(details, timeline, sessions, roots, session_filter=""):
    tasks = [d["task"] for d in details]
    layers = Counter({f"L{i}": 0 for i in range(1, 7)})
    verdicts, reasons, stages = Counter(), Counter(), Counter()
    series, events, models = [], [], defaultdict(list)
    for d in details:
        task = d["task"]
        key = task["id"]
        for name in ("passes", "rejects", "invalids"):
            verdicts[name] += task[name]
        points = [dict(round=0, speedup=1, ts=None)]
        best = 1
        for n in sorted(d["tree"]["nodes"][1:], key=lambda n: n["round"] or math.inf):
            if n["layer"]:
                layers[n["layer"]] += 1
            for name in ("stage1", "stage2"):
                stages[name] += int(bool(n[name]))
            if n["status"] in ("INVALID", "REJECT", "BUILD_REJECT"):
                reasons.update(n["reasons"] or [n["status"]])
            if n["status"] == "PASS" and n["speedup"]:
                best = max(best, n["speedup"])
            if n["round"]:
                points.append(dict(round=n["round"], speedup=best, ts=n["ts"]))
        series.append(dict(task_id=key, points=points))
        for turn_data in d["conversations"]:
            if "json_valid" in turn_data:
                models[str(turn_data["model"] or "unknown")].append(turn_data)
            events.append(dict(task_id=key, **select(turn_data, ("ts", "role", "node_id", "status", "summary"))))
    api = [dict(model=model, **telemetry(calls)) for model, calls in models.items()]
    disk = [shutil.disk_usage(root) for root in roots if root.is_dir()]
    schedulers = []
    for root, name in sessions.items():
        if session_filter and session_filter != name:
            continue
        stats = read(root / "scheduler_summary.json")
        if stats or regular(root / "scheduler_journal.jsonl"):
            schedulers.append(dict(session=name, **{k: number(stats.get(k)) for k in
                                                   ("queued", "completed", "failed", "cooldowns")}))
    return dict(sessions=list(sessions.values()), schedulers=schedulers, tasks=tasks,
                speedup_series=series, gpu_timeline=timeline,
                layers=layers, stages=stages, verdicts=verdicts, rejection_reasons=dict(reasons.most_common()),
                api_telemetry=api, hardware=sorted({str(t["hardware"]) for t in tasks if t["hardware"]}),
                disk=[dict(total=d.total, free=d.free) for d in disk],
                events=sorted(events, key=lambda e: number(e["ts"]) or 0, reverse=True)[:40],
                kpis=dict(tasks=len(tasks), running=sum(t["status"] == "running" for t in tasks),
                          best_speedup=max((t["best_speedup"] or 0 for t in tasks), default=None),
                          attempts=sum(verdicts.values()), evaluations=stages["stage1"], passes=verdicts["passes"],
                          api_calls=sum(a["calls"] for a in api), queued=sum(t["queued_guidance"] for t in tasks)))
