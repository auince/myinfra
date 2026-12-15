"""Role-safe device evidence and feedback pacing, also used to replay each consultation."""

from . import admission
from .nsys_summary import public
from .pacing import window
from .resources import validate_snapshot


def traces(records, devices=None):
    if (
        type(records) is not list
        or not 1 <= len(records) <= 200
        or devices is not None
        and len(records) != devices
    ):
        raise ValueError("wrong number of Nsight observations")
    return [public(v) for v in records]


def choose(
    snapshot,
    *,
    hardware,
    width,
    reserve,
    assigned=0,
    completed=0,
    valid=0,
    device_results=0,
    queued=0,
):
    """Recompute the exact maximum from a sealed prefix. Never increase CLI limits."""
    devices = snapshot["queue"]["devices"]
    stats = validate_snapshot(hardware, devices)
    counts = {
        "assigned": assigned,
        "completed": completed,
        "device_results": device_results,
        "valid": valid,
        "queued": queued,
    }
    policy = window
    opts = {}
    if not assigned and "time_budget" in snapshot:
        # Bound the opening queue as well as slots, including during replay.
        opts["opening_limit"] = snapshot["slots"]
    if "admission" in snapshot:
        routing = snapshot["admission"]
        if bool(assigned) != ("progress" in snapshot):
            raise ValueError("bad admission phase")
        opts["policy_version"] = admission.version(routing, supplement=bool(assigned))
        opts["previous_valid"] = routing.get("previous_valid", 0)
        policy = admission.window
        opts["opening"] = routing["opening"]
        opts["approved"] = routing.get("approved")
    limit = policy(
        **opts,
        remaining=snapshot["remaining"] + assigned,
        width=width,
        reserve=reserve,
        devices=devices,
        hardware=stats,
        **counts,
    )
    allowed = min(limit["slots"], snapshot["slots"])
    if not allowed:
        return None
    if not assigned:
        queue = limit["queue"]
    else:
        queue = {"width": allowed, "reserve": 0, "devices": devices, "target": allowed}
    pacing = {
        k: limit[k] for k in ("hardware_state", "held", "inflight_limit", "wave_limit", "reason")
    }
    if opts.get("approved") is not None:
        pacing["opening_approved"] = opts["approved"]
    if "pipeline" in limit:
        pacing["pipeline"] = limit["pipeline"]
    return dict(
        snapshot,
        slots=allowed,
        queue=queue,
        hardware=stats,
        pacing=dict(pacing, **counts, max_width=width, max_reserve=reserve),
    )


def _frontier(snapshot, finished):
    """Make exactly the reviewed prefix available to this consultation and its children."""
    stage = snapshot.get("stage")
    nodes = list(snapshot["nodes"])
    measured = []
    streak = snapshot["no_gain_streak"]
    for node in finished:
        if node["status"] not in ("PASS", "REJECT"):
            continue
        proof = node.get("review") or {}
        if node.get("fast_rejected") is True or proof.get("fast_rejected") is True:
            continue
        if proof.get("replayed") is not True or proof.get("status") != node["status"]:
            raise ValueError("unreviewed rolling parent")
        view = {
            k: node[k] for k in (
                "node_id", "optimizer", "parents", "principle", "summary", "files",
                "status", "metrics", "reasons",
            )
        }
        if "dimension_status" in node:
            view["dimension_status"] = node["dimension_status"]
        if stage:
            view["layer"] = stage["key"]
        nodes.append(view)
        measured.append(node["node_id"])
        streak = 0 if node["status"] == "PASS" else streak + 1
    if stage:
        snapshot["stage"] = {**stage, "measured": [*stage["measured"], *measured], "streak":streak}
    snapshot["nodes"] = nodes
    snapshot["no_gain_streak"] = streak
    snapshot["fresh_parents"] = measured
    return snapshot


def update(extra, initial, finished, hardware, queued, device_results):
    pacing = initial["pacing"]
    result = choose(
        extra,
        hardware=hardware,
        width=pacing["max_width"],
        reserve=pacing["max_reserve"],
        assigned=initial["remaining"] - extra["remaining"],
        completed=len(finished),
        valid=sum(v["status"] in ("PASS", "REJECT") for v in finished),
        device_results=device_results,
        queued=queued,
    )
    if result is not None and "pipeline" in result["pacing"]:
        return _frontier(result, finished)
    return result


def project(snapshot):
    """No live device identifiers or arbitrary metadata enter either model's input."""
    result = {}
    q = snapshot.get("queue", {})
    if "nsight" in snapshot:
        result["nsight"] = traces(snapshot["nsight"], q.get("devices"))
    if "pacing" in snapshot or "hardware" in snapshot or "admission" in snapshot:
        p = snapshot.get("pacing")
        if (
            not isinstance(p, dict)
            or "hardware" not in snapshot
            or not {
                "max_width",
                "max_reserve",
                "assigned",
                "completed",
                "device_results",
                "valid",
                "queued",
            }
            <= p.keys()
        ):
            raise ValueError("incomplete GPU pacing context")
        data = choose(
            snapshot,
            hardware=snapshot["hardware"],
            width=p["max_width"],
            reserve=p["max_reserve"],
            **{k: p[k] for k in ("assigned", "completed", "device_results", "valid", "queued")},
        )
        if data is None or any(snapshot[k] != data[k] for k in ("queue", "pacing", "slots")):
            raise ValueError("invalid GPU pacing context")
        result.update(hardware=data["hardware"], pacing=data["pacing"])
        if "pipeline" in data["pacing"]:
            fresh = snapshot.get("fresh_parents")
            n = data["pacing"]["valid"]
            # Fast rejects count toward pacing but cannot be patch parents.
            ids = [
                r["node_id"] for r in snapshot["nodes"]
                if r["status"] in ("PASS", "REJECT") and not r.get("fast_rejected")
            ]
            if type(fresh) is not list or len(fresh) > n or fresh != ids[len(ids) - len(fresh):]:
                raise ValueError("unbound rolling frontier")
            result["fresh_parents"] = fresh
    return result
