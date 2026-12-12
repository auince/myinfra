"""Single-step calibration and evidence. No release verdicts or device execution."""

from copy import deepcopy
import math

from .recording import _capture, _fingerprint, _sample_key, checked
from .validation import (
    array, canonical, digest, identifier, integer, mapping, number, require, unique,
)


def _grid(plan, run):
    cases = unique(plan.get("cases"), identifier, "case")
    seeds = unique(plan.get("seeds"), integer, "seed")
    steps = unique(plan.get("steps"), integer, "step")
    require(steps == sorted(steps), "Expected ordered steps")
    expected = [(c, s, t) for c in cases for s in seeds for t in steps]
    require([_sample_key(row) for row in run["samples"]] == expected, "Wrong case/seed/step grid")


def _multipliers(kind):
    return {"loss": 2, "grad": 3} if kind == "training" else {"logprob": 2}


def _validate_plan(plan, reference):
    mapping(plan, "plan")
    require(plan.keys() <= {"cases", "seeds", "steps", "target", "metric", "floors", "stand_in",
                            "control_lr_factor"}, "Unknown calibration option")
    _grid(plan, reference)
    require(plan.get("metric") == "max_abs", "Register max_abs or use a separate error policy")
    require(type(plan.get("stand_in")) is bool, "Register whether a stand-in is required")
    factors = _multipliers(reference["kind"])
    require(identifier(plan.get("target"), "target") in factors, "Unknown control target")
    require(mapping(plan.get("floors"), "floors").keys() == factors.keys(), "Incomplete floors")
    for key, value in plan["floors"].items():
        require(number(value, key) >= 0, "Negative floor")
        if key == "logprob":
            require(value == 0, "Inference uses 2 x envelope")
    if "control_lr_factor" in plan:
        factor = number(plan["control_lr_factor"], "control_lr_factor")
        require(reference["kind"] == "training" and factor > 0 and factor != 1,
                "Invalid control multiplier")


def _structural_errors(reference, other, factor=None, *, golden=False):
    """An invalid control cannot serve as a negative observation."""
    errors = []
    if other["kind"] != reference["kind"]:
        return ["kind"]
    for base, row in zip(reference["samples"], other["samples"], strict=True):
        expected = deepcopy(base["metadata"])
        if factor is not None:
            lr = number(expected["config"].get("lr"), "lr")
            require(lr > 0, "Invalid reference lr")
            expected["config"]["lr"] = lr * factor
        if golden:
            expected["dtype_trace"] = {key: "float64" for key in expected["dtype_trace"]}
        observed = row["metadata"]
        for key in expected.keys() | observed.keys():
            if key not in expected or key not in observed or canonical(expected[key]) != canonical(observed[key]):
                errors.append(f"metadata.{key}")
        for name in base["tensors"].keys() | row["tensors"].keys():
            a, b = base["tensors"].get(name), row["tensors"].get(name)
            if not a or not b:
                errors.append(f"tensors.{name}")
                continue
            dtype = "float64" if golden and name != "greedy" else a["dtype"]
            if b["dtype"] != dtype or a["shape"] != b["shape"]:
                errors.append(f"layout.{name}")
    return sorted(set(errors))


def _same(a, b):
    return _fingerprint(a, None)["sha256"] == _fingerprint(b, None)["sha256"]


def _error(a, b):
    distance = max(abs(x - y) for x, y in zip(a["values"], b["values"], strict=True))
    return number(distance, "max_abs")


def _cosine(a, b):
    left, right = a["values"], b["values"]
    product = math.hypot(*left) * math.hypot(*right)
    if product == 0:
        return None
    return math.fsum(x * y for x, y in zip(left, right, strict=True)) / product


def _bounds(reference, variants, plan):
    bounds = []
    for index, row in enumerate(reference["samples"]):
        limits = {}
        for key, k in _multipliers(reference["kind"]).items():
            tensor = row["tensors"][key]
            envelope = max(_error(tensor, arm["samples"][index]["tensors"][key])
                           for arm in variants)
            floor = plan["floors"][key]
            limits[key] = {"envelope": envelope, "k": k, "floor": floor,
                           "gate": max(k * envelope, floor)}
        bounds.append(limits)
    return bounds


def _measure(reference, arm, bounds, *, factor=None):
    errors = _structural_errors(reference, arm, factor)
    result = {"run_id": arm["run_id"], "observation_sha256": digest(arm),
              "exact_errors": errors, "outside": [],
              "unclear": [], "bitwise": not errors, "measurements": []}
    if errors:
        return result
    for base, row, limits in zip(reference["samples"], arm["samples"], bounds, strict=True):
        evidence = {"key": list(_sample_key(row)), "errors": {}}
        for key, a in base["tensors"].items():
            b = row["tensors"][key]
            identical = _same(a, b)
            result["bitwise"] &= identical
            if key not in limits:
                if not identical:
                    errors.append(f"exact.{key}")
                continue
            distance = _error(a, b)
            evidence["errors"][key] = distance
            if distance > limits[key]["gate"]:
                result["outside"].append(key)
            if key == "logprob":
                cosine = _cosine(a, b)
                evidence["cos_sim"] = cosine
                if cosine is None:
                    result["unclear"].append("zero_logprob_norm")
                elif cosine < 0.9995:
                    result["outside"].append("cos_sim")
        result["measurements"].append(evidence)
    return result


def _arms(reference, repeat, variants, controls, plan):
    ref, replay = checked(reference), checked(repeat)
    _validate_plan(plan, ref)
    _grid(plan, replay)
    used = {ref["run_id"], replay["run_id"]}
    require(len(used) == 2, "Reference and repeat must be independent runs")
    groups = []
    for role, items in (("variants", variants), ("controls", controls)):
        group = []
        for item in array(items, role):
            arm = checked(item)
            require(arm["run_id"] not in used, "Reused calibration run_id")
            used.add(arm["run_id"])
            _grid(plan, arm)
            factor = plan.get("control_lr_factor") if role == "controls" else None
            errors = _structural_errors(ref, arm, factor)
            require(not errors, f"Invalid {role} layout or metadata: {errors}")
            group.append(arm)
        groups.append(group)
    return ref, replay, *groups


def _check_arms(ref, replay, variants, controls, plan, bounds):
    double = _measure(ref, replay, bounds)
    checks = {"repeat": double, "variants": [], "controls": []}
    ok = double["bitwise"]
    unclear = False
    for arm in variants:
        evidence = _measure(ref, arm, bounds)
        evidence["passed"] = not any(evidence[k] for k in ("outside", "exact_errors", "unclear"))
        unclear |= bool(evidence["unclear"])
        ok &= evidence["passed"]
        checks["variants"].append(evidence)
    for arm in controls:
        evidence = _measure(ref, arm, bounds, factor=plan.get("control_lr_factor"))
        require(not evidence["exact_errors"], "Control changes non-target exact tensors")
        evidence["passed"] = plan["target"] in evidence["outside"] and not evidence["unclear"]
        unclear |= bool(evidence["unclear"])
        ok &= evidence["passed"]
        checks["controls"].append(evidence)
    checks["status"] = "inconclusive" if unclear else ("PASS" if ok else "INCORRECT")
    return checks


def calibrate(reference, repeat, variants, controls, plan):
    """Freeze per-observation legal-variant envelopes and measure control sensitivity."""
    ref, replay, legal, negative = _arms(reference, repeat, variants, controls, plan)
    bounds = _bounds(ref, legal, plan)
    checks = _check_arms(ref, replay, legal, negative, plan, bounds)
    frozen = {"schema": "numerics-calibration@1", "reference": ref, "plan": deepcopy(plan),
              "observations": {"repeat": replay, "variants": legal, "controls": negative},
              "bounds": bounds, **checks}
    return {**frozen, "sha256": digest(frozen)}


def loo(reference, repeat, variants, controls, plan):
    """Leave one legal variant out of the envelope, then recheck all controls."""
    ref, replay, legal, negative = _arms(reference, repeat, variants, controls, plan)
    require(len(legal) >= 2, "Need at least two independent legal variants for LOO")
    folds = []
    for index, held in enumerate(legal):
        bounds = _bounds(ref, legal[:index] + legal[index + 1:], plan)
        checks = _check_arms(ref, replay, [held], negative, plan, bounds)
        folds.append({"held_out": held["run_id"], "bounds": bounds, **checks})
    statuses = {fold["status"] for fold in folds}
    status = "PASS" if statuses == {"PASS"} else (
        "inconclusive" if "inconclusive" in statuses else "INCORRECT"
    )
    return {"schema": "numerics-loo@1", "status": status, "folds": folds}


def _unpack(frozen):
    mapping(frozen, "calibration")
    require(frozen.get("schema") == "numerics-calibration@1" and frozen.get("status") == "PASS",
            "Calibration incomplete or unsuccessful")
    observations = mapping(frozen.get("observations"), "observations")
    # Recompute from all independent arms. A rehashed summary alone proves nothing.
    rebuilt = calibrate(frozen.get("reference"), observations.get("repeat"),
                        observations.get("variants"), observations.get("controls"), frozen.get("plan"))
    require(canonical(frozen) == canonical(rebuilt), "Inconsistent calibration evidence")
    used = {rebuilt["reference"]["run_id"], rebuilt["repeat"]["run_id"]}
    used.update(arm["run_id"] for role in ("variants", "controls") for arm in rebuilt[role])
    return rebuilt["reference"], rebuilt["plan"], rebuilt["bounds"], used


def _fp64_distances(ref, candidate, golden, plan, used):
    gold = _capture(golden, golden=True)["data"]
    require(gold["run_id"] not in used, "Reused FP64 evidence")
    _grid(plan, gold)
    require(not _structural_errors(ref, gold, golden=True), "FP64 observations not paired")
    distances = []
    for a, b, g in zip(ref["samples"], candidate["samples"], gold["samples"], strict=True):
        distances.append({
            key: {"ref": _error(a["tensors"][key], g["tensors"][key]),
                  "cand": _error(b["tensors"][key], g["tensors"][key])}
            for key in _multipliers(ref["kind"])
        })
    return {"run_id": gold["run_id"], "max_abs_to_fp64": distances}


def _observed_impact(ref, data, evidence):
    """Report only directly evidenced SOP violations, never infer approval from a match."""
    if "metadata.workload" in evidence["exact_errors"]:
        return {"grade": "N5", "reason": "workload_changed"}
    if ref["kind"] == data["kind"] == "training":
        if "metadata.order" in evidence["exact_errors"]:
            return {"grade": "N4", "reason": "sample_order_changed"}
        for base, row in zip(ref["samples"], data["samples"], strict=True):
            left = base["metadata"]["config"]
            right = row["metadata"]["config"]
            for field in ("lr", "score_centering", "loss_type"):
                if field in left and field in right and canonical(left[field]) != canonical(right[field]):
                    return {"grade": "N4", "reason": f"{field}_changed"}
    return {"grade": None, "reason": "independent_kernel_and_semantic_evidence_required"}


def compare(calibration, candidate, *, stand_in=None, fp64=None):
    """Report exact checks, envelope and optional independent FP64 distances."""
    ref, plan, bounds, used = _unpack(calibration)

    def observe(item):
        data = checked(item)
        require(data["run_id"] not in used, "Reused run_id")
        used.add(data["run_id"])
        _grid(plan, data)
        return data, _measure(ref, data, bounds)

    data, evidence = observe(candidate)
    report = {"schema": "numerics-compare@1", "calibration_sha256": calibration["sha256"],
              "observed_impact": _observed_impact(ref, data, evidence),
              "candidate": evidence, "verdict": "inconclusive", "match": None}
    if stand_in is not None:
        require(plan["stand_in"], "Unexpected stand-in")
        _, stand = observe(stand_in)
        report["stand_in"] = stand
        if not stand["bitwise"]:
            return {**report, "verdict": "different", "reason": "stand_in_not_bitwise"}
    if evidence["exact_errors"]:
        return {**report, "verdict": "different", "reason": "exact_mismatch"}
    if fp64 is not None:
        report["fp64"] = _fp64_distances(ref, data, fp64, plan, used)
    if plan["stand_in"] and stand_in is None:
        return {**report, "reason": "stand_in_required"}
    if evidence["unclear"]:
        return {**report, "reason": "undefined_cosine"}
    if evidence["outside"]:
        if ref["kind"] == "inference":
            return {**report, "verdict": "different", "reason": "logprob_gate"}
        return {**report, "reason": "fp64_required" if fp64 is None else "fp64_policy_required"}
    match = "bitwise" if evidence["bitwise"] else "envelope"
    return {**report, "verdict": "equivalent", "match": match}


def selftest(calibration):
    """Inject isolated structural faults into an intact reference and exercise the same checks."""
    ref, _, bounds, _ = _unpack(calibration)
    tensor = "grad" if ref["kind"] == "training" else "greedy"
    mutations = {
        f"tensors.{tensor}": lambda row: row["tensors"].pop(tensor),
        "metadata.rng": lambda row: row["metadata"].update(rng="!" + row["metadata"]["rng"]),
        "metadata.config": lambda row: row["metadata"]["config"].update(
            injected=not row["metadata"]["config"].get("injected")),
        "metadata.order": lambda row: row["metadata"]["order"].append("injected"),
        "metadata.workload": lambda row: row["metadata"]["workload"].clear(),
        "metadata.math_mode": lambda row: row["metadata"].update(math_mode="!" + row["metadata"]["math_mode"]),
        "metadata.dtype_trace": lambda row: row["metadata"]["dtype_trace"].update(reduction="float16"),
    }
    checks = {}
    for expected, mutate in mutations.items():
        broken = deepcopy(ref)
        mutate(broken["samples"][0])
        errors = _measure(ref, broken, bounds)["exact_errors"]
        checks[expected] = {"observed": errors, "detected": errors == [expected]}
    passed = all(check["detected"] for check in checks.values())
    return {"schema": "numerics-selftest@1", "status": "PASS" if passed else "INCORRECT",
            "calibration_sha256": calibration["sha256"], "injections": checks}
