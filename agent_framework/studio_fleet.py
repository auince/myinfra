"""Studio fleet. Only sync and explicit user actions use remote transports."""
import csv
import inspect
import ipaddress
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from urllib.parse import quote, urlsplit

from . import director_chat as chat, redaction, studio_data as data
from .api_quota_freeze import transport
from .drivers.api import _NoRedirect


def require(condition):
    if not condition:
        raise ValueError("invalid fleet settings")


def matches(pattern, value):
    return isinstance(value, str) and re.fullmatch(pattern, value)


def valid_host(value):
    if not isinstance(value, str) or len(value) > 253:
        return False
    if re.fullmatch(r"[0-9.]+", value) or ":" in value:
        try:
            ipaddress.ip_address(value)
            return "%" not in value
        except ValueError:
            return False
    return all(matches("[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", part)
               for part in value.split("."))


@dataclass(frozen=True)
class FleetNode:
    id: str
    name: str
    kind: str
    enabled: bool = True
    poll_interval_s: int = 15
    tags: list[str] = field(default_factory=list)
    runs_dir: str = ""
    url: str = ""
    token_env: str = ""
    host: str = ""
    user: str = ""
    port: int = 22
    key_path: str = ""
    nvidia_smi: str = ""
    password_env: str = ""

    def __post_init__(self):
        require(matches(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", self.id))
        require(self.kind in ("local", "http", "ssh") and type(self.enabled) is bool)
        require(type(self.poll_interval_s) is int and 1 <= self.poll_interval_s <= 86400)
        require(isinstance(self.tags, list) and len(self.tags) <= 20)
        for text in [self.name, *self.tags]:
            require(matches(r"[^/\\\x00-\x1f]{1,80}", text) and chat.clean_text(text) == text)
        for env in (self.token_env, self.password_env):
            require(env == "" or matches("[A-Z_][A-Z0-9_]*", env))
        if self.kind != "ssh":
            require((self.user, self.host, self.key_path, self.nvidia_smi, self.password_env, self.port)
                    == ("", "", "", "", "", 22))
        if self.kind == "http":
            require(self.runs_dir == "" and matches(r"https?://[^\s\x00-\x1f\x7f\\?#]+", self.url))
            url = urlsplit(self.url)
            require(valid_host(url.hostname) and url.username is None and url.port != 0 and "%" not in url.netloc
                    and ".." not in url.path and not url.netloc.endswith(":"))
            return
        require(self.url == self.token_env == "")
        require(matches(r"/[^\x00]*", self.runs_dir) and ".." not in self.runs_dir)
        if self.kind == "ssh":
            require(type(self.port) is int and 1 <= self.port <= 65535)
            require(matches("[a-z_][a-z0-9_-]{0,31}", self.user))
            require(valid_host(self.host))
            for path in (self.runs_dir, self.key_path, self.nvidia_smi):
                require(path == "" or matches(r"/[A-Za-z0-9_./-]+", path) and ".." not in path)

    @classmethod
    def parse(cls, payload):
        require(isinstance(payload, dict) and payload.get("id") != "local")
        try:
            return cls(**{"name": payload.get("id"), **payload})
        except TypeError:
            raise ValueError("invalid node fields") from None


def http_request(node, path, body=None):
    headers = {"Content-Type": "application/json"}
    if node.token_env:
        token = os.environ[node.token_env]
        require(matches(r"[!-~]+", token))
        headers["Authorization"] = "Bearer " + token
    request = urllib.request.Request(node.url.rstrip("/") + "/api/v1/" + path,
                                     json.dumps(body).encode() if body else None, headers)
    with urllib.request.build_opener(_NoRedirect()).open(request, timeout=10) as response:
        value = chat.public_data(json.load(response))
        if node.token_env and token in json.dumps(value, ensure_ascii=False):
            raise ValueError("credential in response")
        return value


def scan(roots, session="", summary=False):
    tasks, sessions = data.discover(roots)
    selected = [r for r in sessions if not session or sessions[r] == session]
    timeline = [lease for root in selected for lease in data.leases(root, tasks)]
    details = {k: data.detail(k, work, sessions[root], timeline, summary_only=summary)
               for k, (work, root, _) in tasks.items() if root in selected}
    if summary:
        return dict(tasks=list(details.values()), sessions=list(sessions.values()))
    result = data.overview(list(details.values()), timeline, sessions, roots, session)
    result["details"] = details
    return result


GPU_FIELDS = ("index", "name", "util", "power", "limit", "used", "total", "temp")


def remote_snapshot(root, binary, key, message):
    if not root.is_dir() or root.resolve() != root:
        raise ValueError
    if message:
        tasks, _ = data.discover([root])
        path = tasks[key][0]
        if path.resolve(strict=True) != path or root not in path.parents:
            raise ValueError
        user = chat.append_message(path, "user", message, kind="guidance", status="queued")
        return dict(user_message=user, chat=data.task_chat(path))
    result = scan([root])
    disk = shutil.disk_usage("/")
    result["disk"].append(dict(total=disk.total, free=disk.free))
    result["gpus"] = gpu_readings(binary)
    return result


def gpu_readings(binary=""):
    readings = []
    query = "index,name,utilization.gpu,power.draw,power.limit,memory.used,memory.total,temperature.gpu"
    try:
        output = subprocess.run([binary or "nvidia-smi", "--query-gpu=" + query,
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                timeout=5, check=True).stdout
        for row in csv.reader(output.splitlines(), skipinitialspace=True):
            if len(row) == len(GPU_FIELDS):
                readings.append({k: v if k == "name" else float(v) if re.fullmatch(r"\d+(\.\d+)?", v)
                                       else None for k, v in zip(GPU_FIELDS, row)})
    except (OSError, subprocess.SubprocessError):
        pass
    return readings


def ssh_script(node, key="", message=""):
    # Ship the same stdlib-only readers and mailbox implementation, without provider imports.
    def standalone(module):
        return re.sub(r"^from \..*$", "", inspect.getsource(module), flags=re.M)

    args = json.dumps([node.runs_dir, node.nvidia_smi, key, message])
    return f"""from __future__ import annotations
from types import SimpleNamespace
import csv, subprocess
{standalone(redaction)}
_PRIVATE = PRIVATE_KEY
{standalone(chat)}
chat = SimpleNamespace(append_message=append_message, list_messages=list_messages)
transport = SimpleNamespace(QUOTA_ERRORS={tuple(transport.QUOTA_ERRORS)!r},
                            PERMANENT_ERRORS={tuple(transport.PERMANENT_ERRORS)!r},
                            TRANSIENT_OUTAGE_ERRORS={tuple(transport.TRANSIENT_OUTAGE_ERRORS)!r})
{inspect.getsource(data.safe_result)}
{inspect.getsource(data.parse_json_reply)}
{standalone(data)}
data = SimpleNamespace(**globals())
GPU_FIELDS = {GPU_FIELDS!r}
{inspect.getsource(scan)}
{inspect.getsource(gpu_readings)}
{inspect.getsource(remote_snapshot)}
root, binary, key, message = json.loads({args!r})
result = remote_snapshot(Path(root), binary, key, message)
for key in list(result):
    result[key] = public_data(result[key])
print(json.dumps(result))
"""


def ssh_request(node, key="", message=""):
    env = {k: os.environ[k] for k in ("PATH", "HOME", "SSH_AUTH_SOCK", "LANG") if k in os.environ}
    args = ["ssh", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=yes", "-p", str(node.port)]
    if node.password_env:
        env["SSHPASS"] = os.environ[node.password_env]
        args = ["sshpass", "-e", *args]
    else:
        args.extend(["-o", "BatchMode=yes"])
    if node.key_path:
        args.extend(["-i", node.key_path])
    result = subprocess.run([*args, node.user + "@" + node.host, "python3", "-"], shell=False,
                            env=env, input=ssh_script(node, key, message), check=True,
                            text=True, capture_output=True, timeout=30)
    return json.loads(result.stdout)


def public_node(node, snapshot=None, *, status="connecting", latency_ms=None, last_sync_ts=None, error_code=None):
    snap = snapshot or {}
    tasks = snap.get("tasks", [])
    counts = Counter(t.get("status") for t in tasks) if status == "online" else Counter()
    label = urlsplit(node.url).hostname if node.kind == "http" else node.host or "本机"
    require(status in ("online", "offline", "disabled", "degraded", "connecting"))
    return dict(id=node.id, name=node.name, kind=node.kind, enabled=node.enabled, tags=node.tags.copy(),
                poll_interval_s=node.poll_interval_s, host_label=label, status=status if node.enabled else "disabled",
                latency_ms=data.number(latency_ms), last_sync_ts=data.number(last_sync_ts),
                error_code=error_code if error_code in ("unreachable", "missing_env") else None,
                sessions=[s for s in snap.get("sessions", []) if matches(r"[\w.~_-]+", s)],
                gpus=[{k: chat.clean_text(g[k]) if k == "name" and isinstance(g.get(k), str)
                       else data.number(g.get(k)) for k in GPU_FIELDS} for g in snap.get("gpus", [])],
                disk=[{k: data.number(d.get(k)) for k in ("total", "free")} for d in snap.get("disk", [])],
                task_counts=dict(total=len(tasks), **{k: counts[k] for k in
                                 ("running", "frozen", "completed", "queued", "failed", "paused", "stopped")}),
                best_speedup=max((data.number(t.get("best_speedup")) or 0 for t in tasks), default=None))


class AmbiguousTask(Exception):
    pass


class FleetManager:
    def __init__(self, local_roots, fleet_config=None, *, demo=False):
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.version = 0
        self.demo = demo
        self.config = Path(fleet_config) if fleet_config and not demo else None
        self.nodes = {}
        self.snapshots = {}
        self.states = {}
        self.http_details = {}
        self.local_gpus = []
        self.temp = None
        self.due = {}
        self.roots = {}
        self.metrics = {}
        if demo:
            from .studio_demo import build_demo_fleet
            self.temp = tempfile.TemporaryDirectory()
            for name, (root, metrics) in build_demo_fleet(Path(self.temp.name).resolve()).items():
                self.nodes[name] = FleetNode(name, name, "ssh", host=name, user="demo", runs_dir="/demo",
                                             tags=["演示"])
                self.roots[name] = [root]
                self.metrics[name] = metrics
        else:
            self.nodes["local"] = FleetNode("local", "本机 Local", "local", runs_dir="/")
            self.roots["local"] = [Path(r).resolve() for r in local_roots]
        if self.config and self.config.exists():
            saved = json.loads(self.config.read_text())
            for payload in saved["nodes"] if isinstance(saved, dict) else saved:
                node = FleetNode.parse(payload)
                require(node.id not in self.nodes)
                self.nodes[node.id] = node
        self.thread = threading.Thread(target=self._poll, daemon=True, name="studio-fleet")
        self.thread.start()

    def close(self):
        self.stop.set()
        self.thread.join()
        if self.temp:
            self.temp.cleanup()

    def _poll(self):
        gpu_binary = None if self.demo else shutil.which("nvidia-smi")
        gpu_due = 0
        while not self.stop.wait(.25):
            if gpu_binary and time.monotonic() >= gpu_due:
                readings = gpu_readings(gpu_binary)
                with self.lock:
                    if self.local_gpus != readings:
                        self.local_gpus = readings
                        self.version += 1
                gpu_due = time.monotonic() + 15
            with self.lock:
                pending = [n for n in self.nodes.values() if n.enabled and n.kind != "local"
                           and n.id not in self.roots and time.monotonic() >= self.due.get(n.id, 0)]
            for node in pending:
                if self.stop.is_set():
                    return
                try:
                    self.sync_node(node.id, expected=node)
                except (KeyError, ValueError):
                    continue

    def signature(self):
        with self.lock:
            roots = [r for n in self.nodes.values() if n.enabled for r in self._roots(n)]
            version = self.version
        return version, data.signature(roots)

    def _roots(self, node):
        if node.id in self.roots:
            return self.roots[node.id]
        return [Path(node.runs_dir).resolve()] if node.kind == "local" else []

    def _save(self, nodes):
        if self.config:
            self.config.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.config.parent, mode="w", delete=False) as file:
                tmp = Path(file.name)
                try:
                    json.dump({"nodes": [asdict(n) for n in nodes.values() if n.id != "local"]}, file)
                    file.flush()
                    os.fsync(file.fileno())
                    tmp.replace(self.config)
                finally:
                    tmp.unlink(missing_ok=True)
        self.nodes = nodes
        self.version += 1

    def add_node(self, payload):
        node = FleetNode.parse(payload)
        with self.lock:
            require(node.id not in self.nodes and not self.demo)
            self._save({**self.nodes, node.id: node})
        return self._view(node)[0]

    def remove_node(self, node_id):
        with self.lock:
            require(node_id != "local")
            nodes = self.nodes.copy()
            nodes.pop(node_id)
            self._save(nodes)
            for cache in (self.states, self.snapshots, self.due, self.http_details):
                cache.pop(node_id, None)
        return {"removed": node_id}

    def toggle_node(self, node_id, enabled=None):
        with self.lock:
            require(node_id != "local")
            old = self.nodes[node_id]
            node = replace(old, enabled=not old.enabled if enabled is None else enabled)
            self._save({**self.nodes, node_id: node})
            self.due.pop(node_id, None)
        return self._view(node)[0]

    def _collect(self, node):
        if node.id in self.roots or node.kind == "local":
            roots = self._roots(node)
            if not all(root.is_dir() for root in roots):
                raise OSError
            return {**scan(roots), "gpus": self.local_gpus, **self.metrics.get(node.id, {})}
        require(not self.demo)
        if node.kind == "ssh":
            return ssh_request(node)
        snap = http_request(node, "overview")
        if len(snap.get("nodes", [])) > 1:
            # Never transitively import another Studio's managed machines.
            snap = http_request(node, "overview?node=local")
        if snap.get("nodes"):
            snap["gpus"] = snap["nodes"][0].get("gpus", [])
        sessions = {t["session"] for t in snap["tasks"]}
        if len(sessions) > 1:
            scoped = {}
            for session in sorted(sessions):
                if self.stop.is_set():
                    raise RuntimeError
                scoped[session] = http_request(node, "overview?node=local&session=" + quote(session, safe=""))
            snap = dict(snap, scoped=scoped)
        return snap

    def _probe(self, node):
        start = time.monotonic()
        try:
            snap = self._collect(node)
            require(isinstance(snap["tasks"], list))
            for task in snap["tasks"]:
                require(matches(r"[\w.~_-]+::[\w.-]+", task["id"]))
                require(task["id"] == task["session"] + "::" + task["task_id"])
                require(isinstance(task["status"], str))
            public_node(node, snap)
            return snap, dict(status="online", latency_ms=round((time.monotonic()-start)*1000),
                              last_sync_ts=time.time())
        except Exception:
            return None, dict(status="offline", error_code="unreachable")

    def probe_node(self, payload_or_id):
        if isinstance(payload_or_id, str):
            node = self.nodes[payload_or_id]
        else:
            require(not self.demo)
            node = FleetNode.parse(payload_or_id)
            require(node.id not in self.roots)
        snap, state = self._probe(node)
        return public_node(replace(node, enabled=True), snap, **state)

    def sync_node(self, node_id, expected=None):
        node = self.nodes[node_id]
        require(node.enabled and (expected is None or node is expected))
        snap, state = self._probe(node)
        with self.lock:
            require(self.nodes.get(node_id) is node)
            if snap is not None:
                self.snapshots[node_id] = snap
                if node.kind == "http":
                    cache = self.http_details.get(node_id, {})
                    self.http_details[node_id] = {t["id"]: cache[t["id"]] for t in snap["tasks"]
                                                  if t["id"] in cache}
            else:
                state["last_sync_ts"] = self.states.get(node_id, {}).get("last_sync_ts")
            self.states[node_id] = state
            self.version += 1
            self.due[node_id] = time.monotonic() + node.poll_interval_s
            return public_node(node, self.snapshots.get(node_id), **state)

    def _view(self, node, session="", summary=True):
        with self.lock:
            snap = self.snapshots.get(node.id, {})
            state = self.states.get(node.id, {})
        if node.enabled and (node.kind == "local" or node.id in self.roots):
            roots = self._roots(node)
            if all(r.is_dir() for r in roots):
                snap = scan(roots, session, summary)
                if summary:
                    snap["disk"] = [dict(total=d.total, free=d.free) for d in map(shutil.disk_usage, roots)]
                snap["gpus"] = self.local_gpus
                snap.update(self.metrics.get(node.id, {}))
                state = dict(status="online", last_sync_ts=time.time(), latency_ms=snap.get("latency_ms", 0))
            else:
                state = dict(status="offline", error_code="unreachable")
        return public_node(node, snap, **state), snap

    def list_nodes(self):
        return [self._view(n)[0] for n in self.nodes.values()]

    def _groups(self, node_filter, session_filter, summary):
        for node in self.nodes.values():
            if not node.enabled or node_filter and node.id != node_filter:
                continue
            info, snap = self._view(node, session_filter, summary)
            prefix = "" if node.id == "local" else node.id + "::"
            tasks = {t["id"]: dict(t, id=prefix + t["id"], node_id=node.id, node_name=node.name,
                                   node_kind=node.kind, node_status=info["status"])
                     for t in snap.get("tasks", []) if not session_filter or t["session"] == session_filter}
            if info["status"] != "online":
                for task in tasks.values():
                    task.update(last_observed_status=task["status"], status="unknown",
                                last_sync_ts=info["last_sync_ts"])
            yield node, snap, tasks

    def aggregate_tasks(self, node_filter="", session_filter=""):
        return [t for _, _, tasks in self._groups(node_filter, session_filter, True) for t in tasks.values()]

    def aggregate_overview(self, node_filter="", session_filter=""):
        result = data.overview([], [], {}, [])
        for node, snap, tasks in self._groups(node_filter, session_filter, False):
            result["tasks"].extend(tasks.values())
            result["sessions"].extend(snap.get("sessions", []))
            result["disk"].extend(snap.get("disk", []))
            result["schedulers"].extend(row for row in snap.get("schedulers", [])
                                        if not session_filter or row["session"] == session_filter)
            if session_filter and len(tasks) < len(snap.get("tasks", [])):
                if not tasks:
                    continue
                if node.kind == "ssh":
                    details = [snap["details"][k] for k in tasks]
                    timeline = [row for row in snap.get("gpu_timeline", []) if row["task_id"] in tasks]
                    snap = data.overview(details, timeline, {}, [])
                else:
                    snap = snap["scoped"][session_filter]
            for field in ("speedup_series", "gpu_timeline", "events"):
                for row in snap.get(field, []):
                    task = tasks.get(row["task_id"])
                    if task is None:
                        continue
                    copy = dict(row, task_id=task["id"])
                    if field == "gpu_timeline" and task["node_status"] != "online" and row.get("active"):
                        copy.update(active=False, end=task.get("last_sync_ts"), stale=True)
                    result[field].append(copy)
            for field in ("api_telemetry", "hardware"):
                result[field].extend(snap.get(field, []))
            for field in ("layers", "stages", "verdicts", "rejection_reasons"):
                counts = Counter(result[field])
                counts.update(snap.get(field, {}))
                result[field] = counts
        for field in ("sessions", "hardware"):
            result[field] = list(dict.fromkeys(result[field]))
        result["events"] = sorted(result["events"], key=lambda e: e["ts"] or 0, reverse=True)[:40]
        tasks = result["tasks"]
        verdicts = result["verdicts"]
        frozen = sum(t["status"] == "frozen" for t in tasks)
        result["kpis"] = dict(tasks=len(tasks), total_tasks=len(tasks), frozen=frozen,
                              running=sum(t["status"] == "running" for t in tasks),
                              best_speedup=max((t.get("best_speedup") or 0 for t in tasks), default=None),
                              attempts=sum(verdicts.values()), evaluations=result["stages"].get("stage1", 0),
                              passes=verdicts.get("passes", 0),
                              api_calls=sum(a["calls"] for a in result["api_telemetry"]),
                              queued=sum(t.get("queued_guidance", 0) for t in tasks))
        # Legacy demo clients count only unfrozen workloads.
        if self.demo and not node_filter and not session_filter:
            result["kpis"]["tasks"] -= frozen
        result["nodes"] = self.list_nodes()
        return result

    def _resolve(self, key, node_filter, session_filter):
        if self.demo and key == "YOLO":
            key = "I2_YOLO_COCO"
        found = [(n, s, t, raw) for n, s, tasks in self._groups(node_filter, session_filter, True)
                 for raw, t in tasks.items() if key in (t["id"], t["task_id"]) or node_filter and key == raw]
        if len(found) > 1:
            raise AmbiguousTask
        if not found:
            raise KeyError
        return found[0]

    def _local_detail(self, node, raw):
        roots = self._roots(node)
        tasks, sessions = data.discover(roots)
        path, root, _ = tasks[raw]
        require(path.resolve(strict=True) == path and any(path.is_relative_to(r) for r in roots))
        return path, data.detail(raw, path, sessions[root], data.leases(root, tasks))

    def get_task_detail(self, task_key, node_filter="", session_filter=""):
        node, snap, task, raw = self._resolve(task_key, node_filter, session_filter)
        if node.kind == "local" or self.demo:
            _, detail = self._local_detail(node, raw)
        elif node.kind == "http":
            with self.lock:
                cached = self.http_details.get(node.id, {}).get(raw)
            try:
                detail = (cached if task["node_status"] == "offline" and cached
                          else http_request(node, "tasks/" + quote(raw)))
                require(detail["task"]["id"] == raw)
            except (OSError, ValueError, KeyError):
                if not cached:
                    raise RuntimeError("detail unavailable") from None
                detail = cached
                task["node_status"] = "offline"
            else:
                with self.lock:
                    if self.nodes.get(node.id) is node:
                        self.http_details.setdefault(node.id, {})[raw] = detail
        else:
            detail = snap["details"][raw]
        return dict(detail, task={**detail["task"], **{k: task[k] for k in
                           ("id", "node_id", "node_name", "node_kind", "node_status")}})

    def post_task_chat(self, task_key, payload, config_dir=None, node_filter="", session_filter=""):
        from .web_studio import director_reply
        node, _, _, raw = self._resolve(task_key, node_filter, session_filter)
        mode = payload.get("mode", "guidance")
        text = chat.clean_text(payload.get("text"))
        require(text and mode in ("guidance", "ask"))
        if not self.demo and node.kind != "local":
            require(node.kind != "ssh" or mode == "guidance")
            try:
                if node.kind == "http":
                    return http_request(node, "tasks/" + quote(raw) + "/chat", dict(mode=mode, text=text))
                result = ssh_request(node, raw, text)
            except (OSError, KeyError, ValueError, subprocess.SubprocessError):
                raise RuntimeError("chat unavailable") from None
            self.sync_node(node.id)
            return result
        path, detail = self._local_detail(node, raw)
        user = chat.append_message(path, "user", text, kind="guidance" if mode == "guidance" else "chat",
                                   status="queued" if mode == "guidance" else "answered")
        answer = director_reply(None if self.demo else config_dir, detail, user)
        require(path.resolve(strict=True) == path)
        reply = chat.append_message(path, "director", answer, kind="chat", status="answered")
        return dict(user_message=user, director_reply=reply, chat=data.task_chat(path))
