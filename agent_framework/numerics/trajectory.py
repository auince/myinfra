"""Multi-seed short-trajectory freezing, paired comparison, and LOO calibration gate."""

import json
import math
import re
from pathlib import Path
from typing import Any

from .stats import paired_ttest, tost


_DELTA_FLOOR = 1e-12


def _read_json_or_dict(path_or_dict: str | Path | dict[str, Any]) -> dict[str, Any]:
    if isinstance(path_or_dict, dict):
        return dict(path_or_dict)
    if isinstance(path_or_dict, Path):
        return json.loads(path_or_dict.read_text(encoding="utf-8"))
    if isinstance(path_or_dict, str):
        candidate = Path(path_or_dict)
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
        return json.loads(path_or_dict)
    raise TypeError(f"Expected Path, JSON str, or dict, got {type(path_or_dict).__name__}")


def load_trajectory_dir(root: str | Path) -> dict[tuple[str, int], dict[str, Any]]:
    """Load all numerics-trajectory@1 manifests from root, keyed by (case_id, seed)."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise ValueError(f"Trajectory directory does not exist: {root_path}")

    records: dict[tuple[str, int], dict[str, Any]] = {}
    for path in sorted(root_path.rglob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid JSON in trajectory directory {path}: {exc}") from exc
        if not isinstance(data, dict) or data.get("schema") != "numerics-trajectory@1":
            continue
        case_id = str(data.get("case_id", "default"))
        if "seed" not in data:
            raise ValueError(f"Trajectory manifest missing 'seed': {path}")
        seed = int(data["seed"])
        key = (case_id, seed)
        if key in records:
            raise ValueError(f"Duplicate trajectory for case_id={case_id!r}, seed={seed} at {path}")
        records[key] = data

    if not records:
        raise ValueError(f"No numerics-trajectory@1 manifests found in {root_path}")
    return records


def _normalize_spec(
    spec_path_or_dict: str | Path | dict[str, Any],
    available_cases: list[str],
) -> tuple[str | None, dict[str, dict[str, Any]]]:
    spec = _read_json_or_dict(spec_path_or_dict)
    case_filter = spec.get("case_id")
    if case_filter is not None:
        case_filter = str(case_filter)
    elif len(available_cases) == 1:
        case_filter = available_cases[0]

    endpoints_raw = spec.get("endpoints")
    endpoints: dict[str, dict[str, Any]] = {}

    if isinstance(endpoints_raw, dict):
        for name, cfg in endpoints_raw.items():
            if isinstance(cfg, dict):
                endpoints[str(name)] = dict(cfg)
            else:
                endpoints[str(name)] = {"kind": "step", "step": int(cfg), "metric": "loss"}
    elif isinstance(endpoints_raw, list):
        for item in endpoints_raw:
            if isinstance(item, str):
                endpoints[item] = _infer_endpoint_cfg(item)
            elif isinstance(item, dict) and "name" in item:
                cfg = dict(item)
                name = str(cfg.pop("name"))
                endpoints[name] = cfg
            else:
                raise ValueError(f"Invalid endpoint entry in spec: {item!r}")
    elif "steps" in spec:
        metric = str(spec.get("metric", "loss"))
        for step_idx in spec["steps"]:
            idx = int(step_idx)
            name = f"step_{idx}_{metric}" if idx >= 0 else f"final_{metric}"
            endpoints[name] = {"kind": "step", "step": idx, "metric": metric}
    else:
        endpoints["final_loss"] = {"kind": "auto", "metric": "loss"}

    if not endpoints:
        raise ValueError("Trajectory spec resolved to zero endpoints")
    return case_filter, endpoints


def _infer_endpoint_cfg(name: str) -> dict[str, Any]:
    match = re.fullmatch(r"step_(-?\d+)_(\w+)", name)
    if match:
        return {"kind": "step", "step": int(match.group(1)), "metric": match.group(2)}
    if name == "final_loss":
        return {"kind": "auto", "metric": "loss"}
    if name == "mean_loss":
        return {"kind": "mean", "metric": "loss"}
    return {"kind": "endpoint", "key": name}


def _extract_step_value(steps: list[dict[str, Any]], step_sel: int, metric: str) -> float:
    if not steps:
        raise ValueError("Trajectory has no steps")
    if step_sel < 0:
        entry = steps[step_sel]
    else:
        matches = [entry for entry in steps if entry.get("step") == step_sel]
        if matches:
            entry = matches[0]
        elif step_sel < len(steps):
            entry = steps[step_sel]
        else:
            raise ValueError(f"Step {step_sel} not found in trajectory")
    if metric not in entry:
        raise ValueError(f"Metric {metric!r} missing from step {entry!r}")
    return float(entry[metric])


def _extract_endpoint(record: dict[str, Any], name: str, cfg: dict[str, Any]) -> float:
    kind = cfg.get("kind")
    metric = str(cfg.get("metric", "loss"))
    endpoints_map = record.get("endpoints") or {}
    steps = record.get("steps") or []

    if kind is None:
        if "step" in cfg:
            kind = "step"
        elif "key" in cfg:
            kind = "endpoint"
        else:
            kind = "auto"

    if kind == "auto":
        if name in endpoints_map:
            return float(endpoints_map[name])
        return _extract_step_value(steps, -1, metric)
    if kind == "endpoint":
        key = str(cfg.get("key", name))
        if key not in endpoints_map:
            raise ValueError(f"Endpoint {key!r} not found in trajectory manifest")
        return float(endpoints_map[key])
    if kind == "step":
        return _extract_step_value(steps, int(cfg.get("step", -1)), metric)
    if kind == "mean_last_n":
        n = int(cfg.get("n", 1))
        if n <= 0 or len(steps) < n:
            raise ValueError(f"Cannot take mean_last_n={n} over {len(steps)} steps")
        vals = [float(s[metric]) for s in steps[-n:]]
        return math.fsum(vals) / len(vals)
    if kind == "mean":
        if not steps:
            raise ValueError("Trajectory has no steps")
        vals = [float(s[metric]) for s in steps]
        return math.fsum(vals) / len(vals)
    if kind == "min":
        if not steps:
            raise ValueError("Trajectory has no steps")
        return min(float(s[metric]) for s in steps)
    if kind == "max":
        if not steps:
            raise ValueError("Trajectory has no steps")
        return max(float(s[metric]) for s in steps)
    raise ValueError(f"Unknown trajectory endpoint kind: {kind!r}")


def _select_case_records(
    records: dict[tuple[str, int], dict[str, Any]],
    case_filter: str | None,
) -> dict[tuple[str, int], dict[str, Any]]:
    if case_filter is None:
        return dict(records)
    filtered = {k: v for k, v in records.items() if k[0] == case_filter}
    if not filtered:
        raise ValueError(f"No trajectory manifests match case_id={case_filter!r}")
    return filtered


def _freeze_records(
    records: dict[tuple[str, int], dict[str, Any]],
    case_filter: str | None,
    endpoints_spec: dict[str, dict[str, Any]],
    k: float,
    seed_subset: list[int] | None = None,
) -> dict[str, Any]:
    kf = float(k)
    if not math.isfinite(kf) or kf <= 0.0:
        raise ValueError(f"k must be finite and > 0, got {k!r}")

    selected = _select_case_records(records, case_filter)
    by_case: dict[str, dict[int, dict[str, Any]]] = {}
    for (cid, seed), rec in selected.items():
        if seed_subset is not None and seed not in seed_subset:
            continue
        by_case.setdefault(cid, {})[seed] = rec

    if not by_case:
        raise ValueError("No matching trajectory records selected to freeze")

    multi_case = len(by_case) > 1
    frozen_endpoints: dict[str, dict[str, Any]] = {}
    all_seeds_set: set[int] = set()

    for cid in sorted(by_case):
        seed_map = by_case[cid]
        seeds = sorted(seed_map)
        if len(seeds) < 2:
            raise ValueError(f"Need at least 2 seeds to freeze sigma for case {cid!r}, got {len(seeds)}")
        all_seeds_set.update(seeds)
        for ep_name, ep_cfg in endpoints_spec.items():
            full_name = f"{cid}:{ep_name}" if multi_case else ep_name
            ref_by_seed: dict[str, float] = {}
            vals: list[float] = []
            for seed in seeds:
                val = _extract_endpoint(seed_map[seed], ep_name, ep_cfg)
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite reference value for {full_name} seed={seed}: {val}")
                ref_by_seed[str(seed)] = val
                vals.append(val)
            mean = math.fsum(vals) / len(vals)
            ss = math.fsum((v - mean) ** 2 for v in vals)
            sigma = math.sqrt(ss / (len(vals) - 1))
            raw_delta = kf * sigma
            delta = max(raw_delta, _DELTA_FLOOR)
            frozen_endpoints[full_name] = {
                "case_id": cid,
                "endpoint": ep_name,
                "config": ep_cfg,
                "seeds": seeds,
                "ref_by_seed": ref_by_seed,
                "mean": mean,
                "sigma": sigma,
                "k": kf,
                "raw_delta": raw_delta,
                "delta": delta,
            }

    return {
        "schema": "numerics-trajectory-frozen@1",
        "case_filter": case_filter,
        "k": kf,
        "seeds": sorted(all_seeds_set),
        "endpoints_spec": endpoints_spec,
        "endpoints": frozen_endpoints,
    }


def traj_freeze(
    ref_dir: str | Path,
    spec_path_or_dict: str | Path | dict[str, Any],
    out_path: str | Path,
    *,
    k: float = 2.0,
) -> dict[str, Any]:
    """Freeze reference multi-seed endpoint statistics (mean, sigma, delta = k * sigma)."""
    records = load_trajectory_dir(ref_dir)
    cases = sorted({cid for cid, _ in records})
    case_filter, endpoints_spec = _normalize_spec(spec_path_or_dict, cases)
    frozen = _freeze_records(records, case_filter, endpoints_spec, k)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return frozen


def _compare_records_against_frozen(
    cand_records: dict[tuple[str, int], dict[str, Any]],
    frozen: dict[str, Any],
    *,
    alpha: float = 0.05,
    final: bool = False,
) -> dict[str, Any]:
    if frozen.get("schema") != "numerics-trajectory-frozen@1":
        raise ValueError(f"Unexpected frozen trajectory schema: {frozen.get('schema')!r}")

    endpoint_results: dict[str, dict[str, Any]] = {}
    any_deviates = False
    any_unclear = False

    for full_name, ep in frozen["endpoints"].items():
        cid = str(ep["case_id"])
        ep_name = str(ep["endpoint"])
        ep_cfg = ep["config"]
        seeds = [int(s) for s in ep["seeds"]]
        ref_by_seed = ep["ref_by_seed"]
        delta = float(ep["delta"])

        diffs: list[float] = []
        cand_vals: dict[str, float] = {}
        nonfinite = False
        for seed in seeds:
            key = (cid, seed)
            if key not in cand_records:
                raise ValueError(f"Candidate missing trajectory for case_id={cid!r}, seed={seed}")
            c_val = _extract_endpoint(cand_records[key], ep_name, ep_cfg)
            cand_vals[str(seed)] = c_val
            if not math.isfinite(c_val):
                nonfinite = True
            else:
                diffs.append(c_val - float(ref_by_seed[str(seed)]))

        if nonfinite:
            any_deviates = True
            endpoint_results[full_name] = {
                "verdict": "deviates",
                "reason": "nonfinite_candidate",
                "delta": delta,
                "sigma": ep["sigma"],
                "cand_by_seed": cand_vals,
            }
            continue

        tt = paired_ttest(diffs)
        ts = tost(diffs, delta, alpha=alpha)
        if ts["verdict"] == "equivalent":
            ep_verdict = "within"
        elif ts["verdict"] in ("different", "suspicious"):
            ep_verdict = "deviates"
            any_deviates = True
        else:
            ep_verdict = "unclear"
            any_unclear = True

        endpoint_results[full_name] = {
            "verdict": ep_verdict,
            "tost_verdict": ts["verdict"],
            "mean_diff": ts["mean"],
            "sd_diff": ts["sd"],
            "se_diff": tt["se"],
            "t": tt["t"],
            "p_value": tt["p_value"],
            "p_lower": ts["p_lower"],
            "p_upper": ts["p_upper"],
            "ci_low": ts["ci_low"],
            "ci_high": ts["ci_high"],
            "delta": delta,
            "sigma": ep["sigma"],
            "diffs": diffs,
        }

    if any_deviates:
        overall = "different"
    elif any_unclear:
        overall = "different" if final else "inconclusive"
    else:
        overall = "equivalent"

    return {
        "schema": "numerics-trajectory-compare@1",
        "verdict": overall,
        "final": bool(final),
        "alpha": float(alpha),
        "seeds": frozen["seeds"],
        "endpoints": endpoint_results,
    }


def traj_compare(
    cand_dir: str | Path,
    frozen_path: str | Path,
    *,
    alpha: float = 0.05,
    final: bool = False,
) -> dict[str, Any]:
    """Compare candidate multi-seed trajectories against frozen reference statistics."""
    frozen = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
    cand_records = load_trajectory_dir(cand_dir)
    return _compare_records_against_frozen(cand_records, frozen, alpha=alpha, final=final)


def traj_loo(
    ref_dir: str | Path,
    variant_dirs: list[str | Path],
    control_dirs: list[str | Path],
    spec_path_or_dict: str | Path | dict[str, Any],
    *,
    k: float = 2.0,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Leave-one-seed-out calibration gate across legitimate variants and negative controls."""
    ref_records = load_trajectory_dir(ref_dir)
    cases = sorted({cid for cid, _ in ref_records})
    case_filter, endpoints_spec = _normalize_spec(spec_path_or_dict, cases)
    selected_ref = _select_case_records(ref_records, case_filter)
    ref_seeds = sorted({seed for _, seed in selected_ref})
    if len(ref_seeds) < 3:
        raise ValueError(f"traj_loo requires at least 3 reference seeds, got {len(ref_seeds)}")

    loaded_variants = [(str(v), load_trajectory_dir(v)) for v in variant_dirs]
    loaded_controls = [(str(c), load_trajectory_dir(c)) for c in control_dirs]

    folds: list[dict[str, Any]] = []
    all_passed = True

    for held_seed in ref_seeds:
        train_seeds = [s for s in ref_seeds if s != held_seed]
        frozen_fold = _freeze_records(
            selected_ref, case_filter, endpoints_spec, k, seed_subset=train_seeds
        )
        variant_checks = []
        for label, v_recs in loaded_variants:
            res = _compare_records_against_frozen(v_recs, frozen_fold, alpha=alpha, final=False)
            ok = res["verdict"] == "equivalent"
            if not ok:
                all_passed = False
            variant_checks.append({"dir": label, "verdict": res["verdict"], "passed": ok})

        control_checks = []
        for label, c_recs in loaded_controls:
            res = _compare_records_against_frozen(c_recs, frozen_fold, alpha=alpha, final=False)
            ok = res["verdict"] == "different"
            if not ok:
                all_passed = False
            control_checks.append({"dir": label, "verdict": res["verdict"], "passed": ok})

        fold_passed = all(x["passed"] for x in variant_checks) and all(
            x["passed"] for x in control_checks
        )
        folds.append(
            {
                "held_out_seed": held_seed,
                "train_seeds": train_seeds,
                "passed": fold_passed,
                "variants": variant_checks,
                "controls": control_checks,
            }
        )

    return {
        "schema": "numerics-trajectory-loo@1",
        "passed": all_passed,
        "status": "PASS" if all_passed else "INCORRECT",
        "k": float(k),
        "alpha": float(alpha),
        "ref_seeds": ref_seeds,
        "folds": folds,
    }
