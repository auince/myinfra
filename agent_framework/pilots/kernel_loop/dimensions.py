"""Read-only dimension evidence for a frozen pilot. Never issue a formal verdict."""

import os
import re
from pathlib import Path

from . import pid_namespace
from . import verifier as v
from .bundle_judge import _inputs
from .materialize import _apply
from .multi_evidence import entries
from .planner import decode
from .recovery import supplemental_first

KEYS = ("correctness", "throughput", "latency")
PREFIX = dict(b1="UDF", c="UDC", b2="UDL")


def _check(ok):
    if not ok:
        raise ValueError("unbound dimension evidence")


def _build(root, label, *, checkout=False):
    folder = v._folder(root / ("build-" + label))
    meta = v._load(folder / "build.json")
    parts = entries(
        folder,
        meta,
        root.parents[1] / "vllm",
        checkout=root / ("checkout-" + label) if checkout else None,
    )
    raw = root / (label + ".json")
    _check(
        v._sha(raw) == meta["response_sha256"]
        and v._sha(folder / "candidate.patch") == meta["patch_sha256"]
    )
    decision = decode(v._load(raw)["text"], max_files=3 if "files" in meta else 1)
    changes = decision.get("changes", [decision])
    _check(decision["action"] == "edit" and len(changes) == len(parts))
    edits = {item["file"]: item["edits"] for item in changes}
    _check(len(edits) == len(parts))
    for row, original, edited in parts:
        _check(_apply(v._read(original).decode(), edits[row["file"]]).encode() == v._read(edited))
    return meta, [row for row, _, _ in parts]


def _engine(record):
    (engine,) = [p for p in record["processes"] if p["role"] == "engine"]
    _check(
        type(engine["pid"]) is int
        and engine["pid"] > 0
        and type(engine["instance"]) is str
        and engine["instance"]
    )
    return engine


def _role(root, task, role, device, meta, parts, workload, window_hash):
    folder = v._task_dir(root, task)

    def read(name):
        return v._load(folder / name)

    ctx, summary, clean = read("run-context.json"), read("summary.json"), read("clean")
    first, last = read("process-begin.json"), read("process-end.json")
    start, stop = _engine(first), _engine(last)
    expected = meta["commit" if role == "c" else "base"]
    _check(
        type(clean["code"]) is int
        and clean["code"] == 0
        and all(v._number(clean[k]) < 500 for k in ("start", "post"))
    )
    _check(
        ctx["clock"] == "time.monotonic_ns"
        and ctx["unit"] == "ns"
        and ctx["workload_sha256"] == workload
    )
    _check(
        ctx["attempt_id"] == summary["attempt"] == task
        and ctx["run_id"] == summary["run"] == first["run_id"] == last["run_id"]
    )
    _check(ctx["deployment_sha256"] == v._digest({"argv": read("command.json")}))
    _check(
        summary["context"] == ctx
        and summary["trial_only"] is True
        and summary["formal"] is False
        and summary["schema"] == "infer-live-trial/v1"
    )
    _check(
        not first["unobserved"]
        and not last["unobserved"]
        and summary["begin_sha256"] == v._digest(first)
        and summary["end_sha256"] == v._digest(last)
    )
    _check(
        {p["role"] for p in summary["processes"]} == {"engine", "listener", "resource_tracker"}
        and all(p["observed_both"] is True for p in summary["processes"])
    )
    _check(
        ctx["framework_commit"]
        == expected
        == start["loaded"]["vllm_sha"]
        == stop["loaded"]["vllm_sha"]
    )
    _check(start["instance"] == stop["instance"] and start["pid"] == stop["pid"])
    _check(
        all(
            not e["loaded"].get("gpu_uuid") or e["loaded"]["gpu_uuid"] == device
            for e in (start, stop)
        )
    )
    loaded = read(f"modules-{start['pid']}.json")
    _check(loaded["instance"] == start["instance"])
    for part in parts:
        name = part["file"]
        module = loaded["modules"][name[:-3].replace("/", ".")]
        _check(
            module["path"].endswith("/" + name)
            and module["sha256"] == part["source_sha256" if role == "c" else "base_sha256"]
        )
    lo, hi = v._clock(first["after_ns"]), v._clock(last["before_ns"])
    lease = int(v._read(folder / "lease"))
    _check(
        0
        < lease
        <= v._clock(first["before_ns"])
        <= lo
        < hi
        <= v._clock(last["after_ns"])
        <= v._clock(clean["time_ns"])
    )
    _check(len(summary["listener_instances"]) == 1 and len(summary["windows"]) == 8)
    measured = [x for x in summary["windows"] if x["warmup"] is False]
    _check(len(measured) == 5 and all(type(x["warmup"]) is bool for x in summary["windows"]))
    _check({p.name for p in folder.glob("measure*.json")} <= {f"measure{i}.json" for i in range(5)})
    windows = []
    for i, record in enumerate(measured):
        name = f"measure{i}.json"
        if not os.path.lexists(folder / name):
            windows.append(None)
            continue
        data = read(name)
        _check(
            data["workload_sha256"] == window_hash
            and data["concurrency"] == 4
            and data["run_id"] == ctx["run_id"]
            and data["warmup"] is False
        )
        # A present but contradictory summary cannot be treated as a missing sample.
        _check(
            all(
                k in data and v._digest(data[k]) == v._digest(value)
                for k, value in record.items()
                if k not in ("metrics", "start_ns", "end_ns")
                and (k in data or k in ("workload_sha256", "concurrency", "run_id", "warmup"))
            )
        )
        _check(
            all(data[k] == record[k] for k in ("start_ns", "end_ns") if k in data and k in record)
        )
        if "metrics" in data and "metrics" in record:
            _check(
                all(
                    v._digest(data["metrics"][k]) == v._digest(record["metrics"][k])
                    for k in data["metrics"].keys() & record["metrics"].keys()
                )
            )
        windows.append(data)
    holdout = read("holdout.json") if os.path.lexists(folder / "holdout.json") else None
    value = dict(windows=windows, holdout=holdout, start_ns=lo, end_ns=hi)
    identity = dict(
        pid=start["pid"],
        instance=start["instance"],
        run=ctx["run_id"],
        deployment=ctx["deployment_sha256"],
        start=lease,
        end=clean["time_ns"],
    )
    return value, identity


def _scores(runs, fixtures, hashes, replaced):
    """A shared launch ticket never authorizes replacing a complete role in another axis."""
    from .dimension_metrics import evaluate

    scores = evaluate(runs, fixtures, replay_roles=tuple(replaced))
    bindings = {}
    if len(replaced) < 2:
        return scores, bindings
    originals = {**runs, **{k: value for k, (value, _) in replaced.items()}}
    initial = evaluate(originals, fixtures)
    cache = {}
    for name in KEYS:
        roles = tuple(r for r in replaced if r in initial[name]["missing_roles"])
        if not roles or len(roles) == len(replaced):
            continue
        # Compare only the requested supplements with the retained originals,
        # preserving the actual launch order within each selected set.
        if roles not in cache:
            selected = {**originals, **{r: runs[r] for r in roles}}
            cache[roles] = evaluate(selected, fixtures, replay_roles=roles)
        scores[name] = cache[roles][name]
        bindings[name] = {
            r: replaced[r][1] if r in replaced and r not in roles else hashes[r] for r in v.ROLES
        }
    return scores, bindings


def _assess(root, label, tasks, device, replacements):
    _check(root.resolve(strict=True) == root and re.fullmatch("[a-z][0-9]{1,9}r[0-9]{1,2}", label))
    _check(tasks[1:] == ("UC" + label.upper(), "UR" + label.upper()))
    _check(
        re.fullmatch(r"(?:UB[A-Z][0-9]{1,8}|U[RX][A-Z][0-9]{1,9}R[0-9]{1,2})", tasks[0])
        or supplemental_first(tasks[0], label)
    )
    v._pins(root)
    meta, parts = _build(root, label)
    names = dict(zip(v.ROLES, tasks, strict=True))
    for role, task in replacements.items():
        _check(task == PREFIX[role] + label.upper())
    all_tasks = (*tasks, *replacements.values())
    before = _inputs(root, label, tasks, device)
    if replacements:
        before.update(
            _inputs(root, label, tuple(replacements.get(k, n) for k, n in names.items()), device)
        )
    fixtures = {k: v._load(root / "bin" / (k + ".json")) for k in ("requests", "reference")}
    stable = v._load(root / "bin" / "queue-plan.json")["trace"]
    workload = v._digest(fixtures["requests"])
    _check(stable["input_sha256"] == workload)
    window_hash = v._digest({**stable, "concurrency": 4})
    runs, identities, hashes, replaced = {}, [], {}, {}
    for role, task in (*names.items(), *replacements.items()):
        value, identity = _role(root, task, role, device, meta, parts, workload, window_hash)
        if identities:
            _check(
                identities[-1]["end"] < identity["start"]
                and identities[0]["deployment"] == identity["deployment"]
            )
        identities.append(identity)
        if role in runs:
            replaced[role] = (runs[role], hashes[role])
        runs[role] = value
        hashes[role] = v._digest(
            {
                k: h
                for k, h in before.items()
                if k.startswith("scratch/" + task + "/") or k == task + ".control"
            }
        )
    stamps = pid_namespace.bindings(root, all_tasks)
    if stamps:
        for task, identity in zip(all_tasks, identities, strict=True):
            identity["pid"] = stamps[task]["pid"]
    for k in ("pid", "instance", "run"):
        _check(len({i[k] for i in identities}) == len(all_tasks))
    binding = v._digest(
        dict(
            version=1,
            meta=meta,
            device=device,
            site=str(root),
            deployment=identities[0]["deployment"],
            static={
                k: h
                for k, h in before.items()
                if not k.startswith("scratch/") and not k.endswith(".control")
            },
        )
    )
    scores, bindings = _scores(runs, fixtures, hashes, replaced)
    after = _inputs(root, label, tasks, device)
    if replacements:
        after.update(
            _inputs(root, label, tuple(replacements.get(k, n) for k, n in names.items()), device)
        )
    _check(before == after and _build(root, label) == (meta, parts))
    v._pins(root)
    # Retain the original wire format when all retested axes use the same roles.
    evidence = [binding, hashes, scores]
    if bindings:
        evidence.append(bindings)
    return dict(
        dimensions=scores,
        binding_sha256=binding,
        task_sha256=hashes,
        evidence_sha256=v._digest(evidence),
        retest=[k for k in KEYS if scores[k]["status"] == "MISSING"],
        formal=False,
        acceptance_eligible=False,
        **({"dimension_task_sha256": bindings} if bindings else {}),
    )


def assess(root, label, first, candidate, last, device, *, replacements=None):
    """Verify all shared identity records first. No candidate code is imported."""
    try:
        return _assess(
            Path(root).absolute(), label, (first, candidate, last), device, replacements or {}
        )
    except (
        ValueError,
        v._Invalid,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        ArithmeticError,
        RecursionError,
        AttributeError,
    ) as exc:
        raise ValueError("unbound dimension evidence") from exc
