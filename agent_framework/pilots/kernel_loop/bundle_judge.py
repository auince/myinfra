"""Bind one fresh B-C-B trial to every changed module, using the frozen checkers.

Each projection contains the complete, identical raw measurements. Only the
selected source and its hashes change. Neither projection nor aggregation runs
candidate code or constructs a score. The original judge calculates every score.
"""

import json
import re
import tempfile
from pathlib import Path

from . import pid_namespace
from . import verifier as v
from .materialize import _apply, bundle_sha256
from .multi_evidence import entries
from .planner import decode

_NAMES = ("plan", *v.ROLES)


def _check(ok):
    v._check(ok, "bundle_evidence_mismatch")


def _write(path, raw):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(raw)
    path.chmod(0o400)


def _encode(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, sort_keys=True).encode()


def _members(root, label, build):
    build_dir = v._folder(root / ("build-" + label))
    parts = entries(build_dir, build, root.resolve().parents[1] / "vllm")
    _check(v._digest(build) == v._digest(v._load(build_dir / "build.json")))
    _check(v._sha(build_dir / "candidate.patch") == build["patch_sha256"])
    response = root / (label + ".json")
    _check(v._sha(response) == build["response_sha256"])
    decision = decode(v._load(response)["text"], max_files=3)
    changes = {part["file"]: part["edits"] for part in decision["changes"]}
    _check(sorted(changes) == [row["file"] for row, _, _ in parts])
    for row, original, edited in parts:
        _check(_apply(v._read(original).decode(), changes[row["file"]]).encode() == v._read(edited))
    return parts


def _inputs(root, label, tasks, device):
    """Select only closed, regular trial inputs needed by the original extractor."""
    _check(re.fullmatch(r"GPU-[A-Fa-f0-9-]{32,40}", device))
    _check(len(tasks) == len(set(tasks)) == len(v.ROLES))
    paths = [
        root / "extract.py",
        root / "judge.py",
        root / (label + ".json"),
        root / ("build-" + label) / "candidate.patch",
    ]
    for name in ("requests", "reference", "queue-plan", "holdout"):
        paths.append(v._folder(root / "bin") / (name + ".json"))
    for task in tasks:
        directory = v._task_dir(root, task)
        clean, lease = directory / "clean", directory / "lease"
        _check(0 < int(v._read(lease)) < v._clock(v._load(clean)["time_ns"]))
        control = root / (task + ".control")
        lines = v._read(control).decode().splitlines()
        (acquired,) = [
            i for i, line in enumerate(lines) if line.startswith(device[:12] + " acquired ")
        ]
        (released,) = [i for i, line in enumerate(lines) if line == device[:12] + " released"]
        _check(acquired < released)
        paths.extend((control, clean, lease, *sorted(directory.glob("*.json"))))
    return {str(path.relative_to(root)): v._sha(path) for path in paths}


def _project(root, view, inputs, label, tasks, device, build, part, dest):
    """Private regular files only. The frozen extractor resolves ../../vllm from view."""
    for name, sha in inputs.items():
        path = root / name
        raw = v._read(path)
        if path.suffix == ".json":
            v._digest(json.loads(raw, object_pairs_hook=v._unique))
        _write(view / name, raw)
        _check(v._sha(view / name) == sha)
    row, _, edited = part
    base = view / ("build-" + label)
    projected = {k: val for k, val in build.items() if k != "files"}
    projected.update(row)
    _write(base / "build.json", _encode(projected))
    _write(base / "edited.py", v._read(edited))
    _write(
        base / "module.pyc", v._read(root / ("build-" + label) / "compiled" / (row["file"] + "c"))
    )
    # This invokes the unmodified single-file extraction, judge and independent replay.
    result = v._verify(view, label, *tasks, device)
    if result["status"] == "INVALID":
        raise v._Invalid(result["reasons"][0])
    (view / ("proof-" + label)).rename(dest)


def _score(verdict):
    """Compare the entire judgment except hashes which must vary between modules."""
    _check(set(verdict["runs"]) == set(v.ROLES))
    scores = {role: dict(row, loaded_sha256=None) for role, row in verdict["runs"].items()}
    return v._digest(dict(verdict, evidence_sha256=None, runs=scores))


def _check_score(verdict, score, combined):
    _check(
        _score(verdict) == score
        and all(
            verdict["runs"][role]["loaded_sha256"] == combined[role]["loaded_sha256"]
            for role in v.ROLES
        )
    )


def _judge(root, directory):
    names = [str((directory / (name + ".json")).relative_to(root)) for name in _NAMES]
    v._pins(root)
    code, stdout, stderr = v._execute(root, "judge.py", *names)
    v._pins(root)
    _check(not stderr and code in (0, 1))
    verdict = json.loads(stdout, object_pairs_hook=v._unique)
    _check(verdict["status"] == ("PASS" if code == 0 else "REJECT"))
    return code, stdout, verdict


def _combined(root, label, tasks, device, build, parts, inputs, *, replay):
    proof = v._folder(root / ("proof-" + label))
    members = v._folder(proof / "members")
    _check({p.name for p in members.iterdir()} == {str(i) for i in range(len(parts))})
    merged = {}
    loaded = {r: [] for r in v.ROLES}
    receipts = []
    score = None
    for i, (row, _, _) in enumerate(parts):
        directory = v._folder(members / str(i))
        files = {name: directory / (name + ".json") for name in _NAMES}
        verdict = v._load(directory / "verdict.json")
        _check(verdict["evidence_sha256"] == {k: v._sha(p) for k, p in files.items()})
        if replay:
            _, _, fresh = _judge(root, directory)
            _check(v._digest(fresh) == v._digest(verdict))
        _check(verdict["status"] in ("PASS", "REJECT"))
        if score is None:
            score = _score(verdict)
        _check(score == _score(verdict))
        receipts.append(dict(row, verdict_sha256=v._sha(directory / "verdict.json")))
        plan = v._load(files["plan"])
        pid_namespace.check_saved(root, directory, plan)
        _check(
            plan["base_sha256"] == row["base_sha256"]
            and plan["candidate_sha256"] == row["source_sha256"]
            and plan["gpu_uuid"] == device
            and plan["judge_sha256"] == v.JUDGE_SHA256
            and "bundle" not in plan
        )
        plan.update(base_sha256=build["base_sha256"], candidate_sha256=build["source_sha256"])
        _check(v._digest(merged.setdefault("plan", plan)) == v._digest(plan))
        for role, task in zip(v.ROLES, tasks, strict=True):
            record = v._load(files[role])
            key = "source_sha256" if role == "c" else "base_sha256"
            _check(
                record["source_sha256"]
                == record["loaded_sha256"]
                == row[key]
                == verdict["runs"][role]["loaded_sha256"]
                and record["gpu_uuid"] == device
                and record["workload_sha256"] == plan["workload_sha256"]
                and record["commit"] == build["commit" if role == "c" else "base"]
            )
            directory = v._task_dir(root, task)
            _check(
                record["raw_sha256"]
                == {p.name: inputs[str(p.relative_to(root))] for p in directory.glob("*.json")}
            )
            _check(v._load(directory / "run-context.json")["run_id"] == record["run_id"])
            loaded[role].append({"file": row["file"], key: record["loaded_sha256"]})
            record.update(source_sha256=build[key], loaded_sha256=None)
            _check(v._digest(merged.setdefault(role, record)) == v._digest(record))
    for role in v.ROLES:
        key = "source_sha256" if role == "c" else "base_sha256"
        observed = bundle_sha256(loaded[role], key)
        _check(observed == build[key])
        merged[role]["loaded_sha256"] = observed
    merged["plan"]["bundle"] = {
        "tasks": list(tasks),
        "members": receipts,
        "inputs_sha256": v._digest(inputs),
        "build_sha256": v._sha(root / ("build-" + label) / "build.json"),
    }
    return merged, score


def extract(root, label, tasks, device, build):
    """Called only after the host has reserved a new, exclusive proof directory."""
    proof = root / ("proof-" + label)
    parts = _members(root, label, build)
    inputs = _inputs(root, label, tasks, device)
    members = proof / "members"
    members.mkdir(mode=0o700)
    for index, part in enumerate(parts):
        with tempfile.TemporaryDirectory(prefix=".bundle-", dir=root.parent) as tmp:
            _project(
                root, Path(tmp), inputs, label, tasks, device, build, part, members / str(index)
            )
    _check(_inputs(root, label, tasks, device) == inputs)
    _members(root, label, build)
    combined, score = _combined(root, label, tasks, device, build, parts, inputs, replay=False)
    for name, record in combined.items():
        _write(proof / (name + ".json"), _encode(record))
    code, raw, verdict = _judge(root, proof)
    _check_score(verdict, score, combined)
    _write(proof / "verdict.json", raw)
    return code, raw, b""


def check_saved(root, label):
    """Rejudge archived constituents. Never trust a standalone aggregate or a sidecar."""
    try:
        root = v._folder(Path(root))
        _check(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", label))
        v._pins(root)
        proof = v._folder(root / ("proof-" + label))
        plan = v._load(proof / "plan.json")
        tasks, device = plan["bundle"]["tasks"], plan["gpu_uuid"]
        _check(type(tasks) is list)
        build = v._load(root / ("build-" + label) / "build.json")
        parts = _members(root, label, build)
        inputs = _inputs(root, label, tasks, device)
        combined, score = _combined(root, label, tasks, device, build, parts, inputs, replay=True)
        for name, record in combined.items():
            _check(v._digest(v._load(proof / (name + ".json"))) == v._digest(record))
        verdict = v._load(proof / "verdict.json")
        _check_score(verdict, score, combined)
        _check(verdict["evidence_sha256"] == {k: v._sha(proof / (k + ".json")) for k in _NAMES})
    except Exception as exc:
        raise ValueError("invalid bundle evidence") from exc
