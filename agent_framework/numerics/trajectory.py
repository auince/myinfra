"""Paired trajectory evidence. Keep the original TOST diagnostic separate from SOP gates."""

from copy import deepcopy
import math
from pathlib import Path
import re
import statistics

from .stats import paired_ttest, tost
from .validation import (
    array, canonical, digest, identifier, integer, loads, mapping, metadata, number,
    precision, read, require, unique, write,
)


_DELTA_FLOOR = 1e-12  # Historical TOST only. Never widen a 3-sigma or registered delta gate.


def _read_spec(source):
    if isinstance(source, dict):
        spec = deepcopy(source)
    elif isinstance(source, str) and source.lstrip().startswith("{"):
        spec = loads(source)
    else:
        spec = read(source)
    mapping(spec, "trajectory spec")
    require(set(spec) <= {"case_id", "cases", "seeds", "endpoints", "steps", "metric",
                          "rule", "target", "deltas", "initial_seeds", "control_lr_factor"},
            "Unknown spec field")
    require(("endpoints" in spec) != ("steps" in spec), "Specify either endpoints or steps")
    require("case_id" not in spec or "cases" not in spec, "Conflicting case selectors")
    if "case_id" in spec:
        identifier(spec["case_id"], "case_id")
    if "cases" in spec:
        unique(spec["cases"], identifier, "case")
    if "seeds" in spec:
        unique(spec["seeds"], integer, "seed")
    if "rule" in spec:
        require(spec["rule"] in ("paired_3sigma", "paired_delta"), "Unknown trajectory rule")
        require("seeds" in spec and ("cases" in spec or "case_id" in spec),
                "Register case and seed identities before comparison")
        if spec["rule"] == "paired_delta":
            require(len(spec["seeds"]) == 6, "Expanded delta needs six registered paired seeds")
            initial = unique(spec.get("initial_seeds"), integer, "initial seed")
            require(len(initial) == 3 and set(initial) <= set(spec["seeds"]),
                    "The six paired seeds must include the three initial seeds")
            mapping(spec.get("deltas"), "registered deltas")
        else:
            require(len(spec["seeds"]) >= 3, "Need at least three registered seeds")
    require(not {"deltas", "initial_seeds"}.intersection(spec) or spec.get("rule") == "paired_delta",
            "Unexpected expansion parameters")
    if "control_lr_factor" in spec:
        factor = number(spec["control_lr_factor"], "control_lr_factor")
        require(factor > 0 and factor != 1, "Invalid control multiplier")
    return spec


def _index(documents):
    records = {}
    for doc in documents:
        mapping(doc, "trajectory")
        require(doc.get("schema") == "numerics-trajectory@1", "Unexpected trajectory schema")
        require(set(doc) <= {"case_id", "seed", "steps", "endpoints", "schema", "metadata",
                             "run_id"}, "Unknown trajectory fields")
        key = (identifier(doc.get("case_id"), "case_id"), integer(doc.get("seed"), "seed"))
        require(key not in records, f"Duplicate trajectory {key}")
        if "run_id" in doc:
            identifier(doc["run_id"], "run_id")
        if "metadata" in doc:
            metadata(doc["metadata"])
        require("steps" in doc or "endpoints" in doc, "Empty trajectory")
        if "endpoints" in doc:
            for name, value in mapping(doc["endpoints"], "endpoints").items():
                number(value, identifier(name, "endpoint"))
        if "steps" in doc:
            steps = array(doc["steps"], "steps")
            explicit = "step" in mapping(steps[0], "step")
            last = -1
            for row in steps:
                mapping(row, "step")
                require(("step" in row) == explicit, "Mixed positional and explicit steps")
                if explicit:
                    step = integer(row["step"], "step")
                    require(step > last, "Duplicate, negative or out-of-order step")
                    last = step
                require(row.keys() - {"step"}, "No step metrics")
                for metric in row.keys() - {"step"}:
                    number(row[metric], identifier(metric, "metric"))
        records[key] = doc
    require(records, "No trajectory manifests")
    return records


def load_trajectory_dir(root: str | Path) -> dict:
    """Read a dedicated directory of numerics-trajectory@1 JSON files."""
    return _index(read(path) for path in sorted(Path(root).rglob("*.json")))


def _infer_endpoint_cfg(name):
    match = re.fullmatch(r"step_(-?\d+)_(\w+)", name)
    if match:
        return {"kind": "step", "step": int(match[1]), "metric": match[2]}
    if name == "final_loss":
        return {"kind": "auto", "metric": "loss"}
    if name == "mean_loss":
        return {"kind": "mean", "metric": "loss"}
    return {"kind": "endpoint", "key": name}


def _endpoints(spec):
    result = {}

    def add(name, cfg):
        identifier(name, "endpoint")
        require(name not in result, f"Duplicate endpoint {name}")
        if type(cfg) is int:
            cfg = {"step": cfg}
        mapping(cfg, "endpoint definition")
        kind = cfg.get("kind", "step" if "step" in cfg else "endpoint" if "key" in cfg else "auto")
        allowed = {"step": {"step", "metric"}, "endpoint": {"key"}, "auto": {"metric"},
                   "mean_last_n": {"n", "metric"}, "mean": {"metric"}, "min": {"metric"},
                   "max": {"metric"}}
        require(isinstance(kind, str) and kind in allowed and cfg.keys() - {"kind"} <= allowed[kind],
                f"Invalid endpoint definition: {name}")
        if "step" in cfg:
            integer(cfg["step"], "step")
        if "n" in cfg:
            require(integer(cfg["n"], "n") > 0, "Invalid tail length")
        for field in {"key", "metric"} & cfg.keys():
            identifier(cfg[field], field)
        result[name] = {"kind": kind, **cfg}

    if "steps" in spec:
        metric = identifier(spec.get("metric", "loss"), "metric")
        for i in unique(spec["steps"], integer, "step"):
            add(f"step_{i}_{metric}" if i >= 0 else f"final_{metric}", {"step": i, "metric": metric})
    else:
        require("metric" not in spec, "Unexpected metric")
        entries = spec["endpoints"]
        if isinstance(entries, dict):
            for name, cfg in mapping(entries, "endpoints").items():
                add(name, cfg)
        else:
            for item in array(entries, "endpoints"):
                if isinstance(item, str):
                    add(item, _infer_endpoint_cfg(item))
                else:
                    cfg = dict(mapping(item, "endpoint"))
                    add(cfg.pop("name", None), cfg)
    return result


def _extract_endpoint(record, name, cfg):
    kind = cfg["kind"]
    metric = cfg.get("metric", "loss")
    endpoints = record.get("endpoints", {})
    steps = record.get("steps", [])
    if kind == "endpoint" or (kind == "auto" and name in endpoints):
        key = cfg.get("key", name)
        require(key in endpoints, f"Missing endpoint {key}")
        return number(endpoints[key], key)
    require(steps, "Trajectory has no steps")
    if kind in ("auto", "step"):
        index = cfg.get("step", -1)
        if index >= 0 and "step" in steps[0]:
            steps = [row for row in steps if row["step"] == index]
            require(len(steps) == 1, f"Missing step {index}")
            index = 0
        require(-len(steps) <= index < len(steps), f"Step {index} out of range")
        return number(steps[index].get(metric), metric)
    if kind == "mean_last_n":
        n = cfg.get("n", 1)
        require(n <= len(steps), "Not enough steps")
        steps = steps[-n:]
    values = [number(row.get(metric), metric) for row in steps]
    return {"min": min, "max": max}.get(kind, statistics.fmean)(values)


def _select(records, spec):
    if "case_id" in spec and "rule" not in spec:
        records = {key: rec for key, rec in records.items() if key[0] == spec["case_id"]}
    cases = {spec["case_id"]} if "case_id" in spec else set(spec.get("cases", [c for c, _ in records]))
    seeds = set(spec.get("seeds", [seed for _, seed in records]))
    require(cases and len(seeds) >= 2, "Need at least two seeds per case")
    require(set(records) == {(case, seed) for case in cases for seed in seeds},
            "Incomplete or unexpected case/seed grid")
    if "rule" in spec:
        for rec in records.values():
            require("metadata" in rec and "run_id" in rec, "Missing trajectory identity or metadata")
            precision(rec["metadata"], "training")
        for case in cases:
            expected = _layout(records[case, min(seeds)])
            require(all(_layout(records[case, s]) == expected for s in seeds),
                    "Step or endpoint layout differs across seeds")
    return records


def _independent(records, used):
    ids = {doc["run_id"] for doc in records.values() if "run_id" in doc}
    require(not ids.intersection(used), "Reused run_id across arms")
    used.update(ids)


def _layout(rec):
    return (sorted(rec.get("endpoints", {})),
            [(row.get("step"), sorted(row)) for row in rec.get("steps", [])])


def _pair(reference, other, factor=None):
    require(reference.keys() == other.keys(), "Mismatched case/seed grid")
    changed = []
    for key, ref in reference.items():
        rec = other[key]
        require(_layout(ref) == _layout(rec), f"Step or endpoint mismatch at {key}")
        expected = ref.get("metadata")
        if factor is not None:
            expected = deepcopy(mapping(expected, "control metadata"))
            lr = number(expected["config"].get("lr"), "lr")
            require(lr > 0, "Invalid reference lr")
            expected["config"]["lr"] = lr * factor
        if canonical(rec.get("metadata")) != canonical(expected):
            changed.append(list(key))
    return changed


def _freeze_records(records, spec, k, repeat_ids):
    k = number(k, "k")
    require(k > 0, "Expected positive k")
    cases = sorted({case for case, _ in records})
    seeds = sorted({seed for _, seed in records})
    definitions = _endpoints(spec)
    endpoints = {}
    for case in cases:
        for name, cfg in definitions.items():
            full_name = f"{case}:{name}" if len(cases) > 1 else name
            require(full_name not in endpoints, "Ambiguous case and endpoint")
            by_seed = {str(s): _extract_endpoint(records[case, s], name, cfg) for s in seeds}
            sigma = statistics.stdev(by_seed.values())
            raw_delta = number(k * sigma, "TOST margin")
            gate = None
            if spec.get("rule") == "paired_3sigma":
                gate = number(3 * sigma, "3 sigma")
            if spec.get("rule") == "paired_delta":
                gate = number(spec["deltas"].get(full_name), "delta")
                require(gate >= 0, "Negative delta")
            endpoints[full_name] = {
                "case_id": case, "endpoint": name, "config": cfg, "seeds": seeds,
                "ref_by_seed": by_seed, "mean": statistics.fmean(by_seed.values()),
                "sigma": sigma, "k": k, "raw_delta": raw_delta,
                "delta": max(raw_delta, _DELTA_FLOOR), "gate": gate,
            }
    if "deltas" in spec:
        require(spec["deltas"].keys() == endpoints.keys(), "Delta coverage mismatch")
    if "target" in spec:
        require(identifier(spec["target"], "target") in endpoints, "Unknown control target")
    frozen = {
        "schema": "numerics-trajectory-frozen@1", "case_filter": spec.get("case_id"),
        "k": k, "seeds": seeds, "endpoints_spec": definitions, "endpoints": endpoints,
        "spec": spec, "reference": [records[key] for key in sorted(records)],
        "repeat_ids": repeat_ids,
    }
    return {**frozen, "sha256": digest(frozen)}


def _reference(ref_dir, spec, repeat_dir):
    ref = _select(load_trajectory_dir(ref_dir), spec)
    used = set()
    _independent(ref, used)
    if repeat_dir is None:
        require("rule" not in spec, "Registered comparisons require independent repeat")
        return ref, [], []
    repeat = _select(load_trajectory_dir(repeat_dir), spec)
    require(Path(ref_dir).resolve() != Path(repeat_dir).resolve(), "Repeat reuses reference")
    _independent(repeat, used)
    changed = _pair(ref, repeat)
    for key, rec in ref.items():
        if any(canonical(rec.get(field)) != canonical(repeat[key].get(field))
               for field in ("steps", "endpoints")) and list(key) not in changed:
            changed.append(list(key))
    ids = sorted({doc["run_id"] for doc in repeat.values() if "run_id" in doc})
    return ref, ids, changed


def traj_freeze(ref_dir, spec_path_or_dict, out_path=None, *, k=2.0, repeat_dir=None):
    """Freeze registered paired bounds and the original independent TOST diagnostics."""
    spec = _read_spec(spec_path_or_dict)
    ref, repeat_ids, changed = _reference(ref_dir, spec, repeat_dir)
    frozen = _freeze_records(ref, spec, k, repeat_ids)
    if changed:
        return {"status": "INCORRECT", "reason": "reference_replay_mismatch", "changed": changed}
    if out_path is not None:
        write(out_path, frozen)
    return frozen


def _compare_records_against_frozen(records, frozen, *, alpha, final=False):
    results = {}
    for full_name, ep in frozen["endpoints"].items():
        diffs = []
        for seed in ep["seeds"]:
            record = records[ep["case_id"], seed]
            value = _extract_endpoint(record, ep["endpoint"], ep["config"])
            diffs.append(value - ep["ref_by_seed"][str(seed)])
        tt = paired_ttest(diffs)
        ts = tost(diffs, ep["delta"], alpha=alpha)
        gate = ep["gate"]
        verdict = "unclear" if gate is None else (
            "within" if all(abs(diff) <= gate for diff in diffs) else "deviates"
        )
        results[full_name] = {
            "verdict": verdict, "tost_verdict": ts["verdict"], "gate": gate,
            "mean_diff": ts["mean"], "sd_diff": ts["sd"], "se_diff": tt["se"],
            "t": tt["t"], "t_reason": tt["t_reason"], "p_value": tt["p_value"],
            "p_lower": ts["p_lower"], "p_upper": ts["p_upper"],
            "ci_low": ts["ci_low"], "ci_high": ts["ci_high"],
            "delta": ep["delta"], "sigma": ep["sigma"], "diffs": diffs,
        }
    verdicts = {ep["verdict"] for ep in mapping(results, "endpoints").values()}
    overall = "different" if "deviates" in verdicts else (
        "inconclusive" if "unclear" in verdicts else "equivalent"
    )
    observations = [doc for (_, seed), doc in sorted(records.items()) if seed in frozen["seeds"]]
    return {
        "schema": "numerics-trajectory-compare@1", "verdict": overall,
        "run_ids": sorted({doc["run_id"] for doc in observations if "run_id" in doc}),
        "observation_sha256": digest(observations),
        "reason": "unregistered_pairing_rule" if overall == "inconclusive" else None,
        "rule": frozen["spec"].get("rule"), "final_requested": final, "alpha": alpha,
        "seeds": frozen["seeds"], "endpoints": results, "frozen_sha256": frozen["sha256"],
    }


def traj_compare(cand_dir, frozen_path, *, alpha=0.05, final=False):
    """Reconstruct frozen statistics before comparing exactly paired records."""
    require(type(final) is bool, "Expected boolean final")
    frozen = mapping(read(frozen_path), "frozen")
    mapping(frozen.get("endpoints"), "frozen endpoints")
    spec = _read_spec(mapping(frozen.get("spec"), "frozen spec"))
    ref = _select(_index(array(frozen.get("reference"), "reference")), spec)
    repeat_ids = frozen.get("repeat_ids")
    require(isinstance(repeat_ids, list), "Missing repeat identities")
    if "rule" in spec:
        unique(repeat_ids, identifier, "repeat run_id")
    rebuilt = _freeze_records(ref, spec, frozen.get("k"), repeat_ids)
    require(canonical(frozen) == canonical(rebuilt), "Inconsistent frozen trajectory")
    candidate = _select(load_trajectory_dir(cand_dir), spec)
    used = set(repeat_ids)
    _independent(ref, used)
    _independent(candidate, used)
    changed = _pair(ref, candidate)
    report = _compare_records_against_frozen(candidate, frozen, alpha=alpha, final=final)
    if changed:
        report.update(verdict="different", reason="exact_metadata_mismatch", changed=changed)
    return report


def traj_loo(ref_dir, variant_dirs, control_dirs, spec_path_or_dict, *,
             k=2.0, alpha=0.05, repeat_dir=None):
    """SOP leave-one-seed-out subsets. Invalid arms never count as detected controls."""
    spec = _read_spec(spec_path_or_dict)
    require(spec.get("rule") != "paired_delta", "LOO calibration requires 3-sigma subsets")
    ref, repeat_ids, changed = _reference(ref_dir, spec, repeat_dir)
    seeds = sorted({seed for _, seed in ref})
    require(len(seeds) >= 3, "Need at least three seeds for LOO")
    used = set(repeat_ids)
    _independent(ref, used)
    paths = {Path(ref_dir).resolve()}
    if repeat_dir is not None:
        paths.add(Path(repeat_dir).resolve())
    arms = {}
    for role, directories in (("variants", variant_dirs), ("controls", control_dirs)):
        arms[role] = []
        for directory in array(directories, role):
            path = Path(directory).resolve()
            require(path not in paths, "Reused trajectory directory")
            paths.add(path)
            records = _select(load_trajectory_dir(directory), spec)
            _independent(records, used)
            factor = spec.get("control_lr_factor") if role == "controls" else None
            require(not _pair(ref, records, factor), f"Invalid {role} metadata")
            arms[role].append((str(directory), records))

    folds = []
    for held in seeds:
        subset = {key: doc for key, doc in ref.items() if key[1] != held}
        frozen = _freeze_records(subset, spec, k, repeat_ids)
        require("target" in spec or len(frozen["endpoints"]) == 1, "Specify the control target")
        target = spec.get("target", next(iter(frozen["endpoints"])))
        fold = {"held_out_seed": held, "train_seeds": frozen["seeds"], "passed": True}
        for role, group in arms.items():
            fold[role] = []
            for label, records in group:
                report = _compare_records_against_frozen(records, frozen, alpha=alpha)
                ok = (report["verdict"] == "equivalent" if role == "variants"
                      else report["endpoints"][target]["verdict"] == "deviates")
                fold[role].append({"dir": label, "passed": ok, **report})
                fold["passed"] &= ok
        folds.append(fold)
    if changed:
        return {"status": "INCORRECT", "passed": False, "reason": "reference_replay_mismatch",
                "changed": changed, "folds": []}
    passed = all(fold["passed"] for fold in folds)
    status = "PASS" if passed else ("INCORRECT" if "rule" in spec else "inconclusive")
    return {
        "schema": "numerics-trajectory-loo@1", "passed": passed, "status": status,
        "rule": spec.get("rule"), "k": k, "alpha": alpha, "ref_seeds": seeds, "folds": folds,
        "reason": None if "rule" in spec else "unregistered_pairing_rule",
    }
