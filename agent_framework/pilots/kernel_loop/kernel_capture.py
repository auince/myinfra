"""Private, read-only checks for fresh Kineto process identities and exact names."""

import gzip
import hashlib
import json
import math
from collections import Counter

from . import pid_namespace
from .observe import sha
from .recovery import _regular
from .verifier import _digest, _load, _unique


def _check(ok):
    if not ok:
        raise ValueError("unbound kernel capture")


def _engine(root, task, device, commit):
    folder = root / "scratch" / task
    context = _load(_regular(folder / "run-context.json"))
    lease = int(_regular(folder / "lease").read_text())
    clean = _load(_regular(folder / "clean"))["time_ns"]
    command = _load(_regular(folder / "command.json"))
    _check(
        context["attempt_id"] == task
        and context["framework_commit"] == commit
        and context["clock"] == "time.monotonic_ns"
        and context["unit"] == "ns"
        and _digest({"argv": command}) == context["deployment_sha256"]
    )
    identity = None
    previous = lease
    for phase in ("begin", "end"):
        record = _load(_regular(folder / f"process-{phase}.json"))
        _check(not record["unobserved"])
        for field in (
            "attempt_id",
            "run_id",
            "target",
            "clock",
            "unit",
            "framework_commit",
            "workload_sha256",
            "deployment_sha256",
        ):
            _check(record[field] == context[field])
        start, stop = record["before_ns"], record["after_ns"]
        _check(type(start) is type(stop) is int and previous < start <= stop < clean)
        previous = stop
        (engine,) = [p for p in record["processes"] if p["role"] == "engine"]
        pid, instance = engine["pid"], engine["instance"]
        _check(type(pid) is int and pid > 0 and isinstance(instance, str) and instance.strip())
        _check(engine["loaded"]["vllm_sha"] == commit)
        _check((engine["loaded"].get("gpu_uuid") or device) == device)
        _check(identity is None or identity == (pid, instance))
        identity = (pid, instance)
    return identity


def engine_pid(root, work, label, site, meta, row):
    """Bind a fourth engine to the three independently judged runs and its host journal."""
    journal = _regular(work / "journal.jsonl").read_bytes().splitlines()
    markers = [
        entry
        for entry in (json.loads(line, object_pairs_hook=_unique) for line in journal)
        if entry["event"] == "verifier.start" or entry["event"].startswith("kernel_attest.")
    ]
    _check(
        [e["event"] for e in markers]
        == [
            "verifier.start",
            "kernel_attest.start",
            "kernel_attest.done",
        ]
    )
    _check(all(type(e["ts_ns"]) is int for e in markers))
    first, capture, done = markers
    _check(0 < first["ts_ns"] <= capture["ts_ns"] <= done["ts_ns"])
    probe = row["kernel_probe"]
    _check(
        done["receipt"]
        == probe["receipt_sha256"]
        == sha(_regular(work / "kernel-attestation.json"))
    )
    for field in ("matched", "symbols"):
        _check(type(done[field]) is int and done[field] == probe[field])
    proof = root / ("proof-" + label)
    capture_task = "UPROF" + label.upper()
    stamps = pid_namespace.bindings(root, [*first["ids"], capture_task])
    pids, instances = set(), set()
    for role, task in zip(("b1", "c", "b2"), first["ids"], strict=True):
        record = _load(_regular(proof / (role + ".json")))
        identity = _engine(root, task, site.device, meta["commit" if role == "c" else "base"])
        if stamps:
            _check(record["host_engine"] == stamps[task])
            identity = (stamps[task]["pid"], identity[1])
        _check(identity == (record["pid"], record["instance"]))
        pids.add(identity[0])
        instances.add(identity[1])
    local_pid, instance = _engine(root, capture_task, site.device, meta["commit"])
    pid = stamps[capture_task]["pid"] if stamps else local_pid
    _check(len(pids) == len(instances) == 3 and pid not in pids and instance not in instances)
    return local_pid  # Kineto records sandbox-local PIDs.


def trace(path, *, engine=None):
    """Count complete events over full names. Display names truncated by rank are unsafe here."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with gzip.open(path, "rb") as stream:
        data = json.load(stream, object_pairs_hook=_unique)
    counts = Counter()
    bound = False
    total = 0
    for event in data["traceEvents"]:
        if (
            type(event.get("pid")) is int
            and event["pid"] == engine
            and (
                (event.get("cat") == "cuda_runtime" and event.get("ph") == "X")
                or (event.get("name") == "process_name" and event.get("ph") == "M")
            )
        ):
            bound = True
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        duration, name = event["dur"], event["name"]
        _check(type(duration) in (int, float) and math.isfinite(duration) and duration >= 0)
        _check(type(name) is str and name.strip())
        counts[name] += 1
        total += duration
    # Kernel events may use device indices as pids. Match the host-side events instead.
    _check(engine is None or bound)
    _check(total > 0)
    with path.open("rb") as stream:
        _check(hashlib.file_digest(stream, "sha256").hexdigest() == digest)
    return {"trace_sha256": digest, "kernels": [{"name": k, "n": n} for k, n in counts.items()]}
