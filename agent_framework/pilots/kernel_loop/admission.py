"""Versioned rolling admission for an adaptive council with lookahead.

Run only after the opening standby list is empty. The dispatcher owns call
capacity, completion-prefix freshness, failure/deferral fences and the final
lookahead bound. This pure calculation can also run on archived snapshots.
"""

from . import pacing

CURRENT_VERSION = 2


def version(routing, *, supplement=False):
    """V1 required a full opening. V2 seals its actual size on supplements."""
    if type(routing) is not dict:
        raise ValueError("bad admission policy")
    value = routing.get("version")
    keys = {"version", "opening"}
    if type(value) is not int or value not in (1, 2):
        raise ValueError("bad admission version")
    if value == 2 and supplement:
        keys.add("approved")
        if type(routing.get("approved")) is not int:
            raise ValueError("invalid opening approval")
    if set(routing) != keys:
        raise ValueError("bad admission policy")
    return value


def window(
    *,
    opening,
    remaining,
    width,
    reserve,
    devices,
    approved=None,
    hardware=None,
    assigned=0,
    completed=0,
    device_results=0,
    valid=0,
    queued=0,
):
    """Bound one consultation using the original queue and a fresh sample.

    Opening is the exact queue from the initial pacing decision. Only
    approved opening assignments count toward the frozen seed. Every
    strong verdict earns one replacement. At low water at most one extra
    device round may be outstanding against future strong verdicts.
    """
    plan = pacing.window(
        remaining=remaining,
        width=width,
        reserve=reserve,
        devices=devices,
        hardware=hardware,
        assigned=assigned,
        completed=completed,
        device_results=device_results,
        valid=valid,
        queued=queued,
    )
    if (
        type(opening) is not dict
        or set(opening) != {"width", "reserve", "target", "devices"}
        or any(type(n) is not int or n < 0 for n in opening.values())
        or opening["devices"] != devices
        or not 1 <= opening["width"] <= width
        or opening["reserve"] > reserve
        or opening["width"] + opening["reserve"] != opening["target"]
        or opening["target"] > plan["wave_limit"]
        or (not assigned and (approved is not None or opening != plan["queue"]))
    ):
        raise ValueError("invalid opening queue")
    if not assigned:
        return plan
    seed = opening["target"] if approved is None else approved
    if type(seed) is not int or not 1 <= seed <= min(assigned, opening["target"]):
        raise ValueError("invalid opening approval")

    def offer(slots, reason):
        plan.update(slots=slots, reason=reason)
        plan["queue"].update(width=slots, target=slots)
        return plan

    active = assigned - completed
    if not active or not completed or not opening["reserve"]:
        return offer(0, "drain")
    # All active work is either a planner or already handed to a device.
    # The dispatcher rejects a whole request if it exceeds the planner room.
    room = min(
        opening["width"] - (active - queued),
        opening["reserve"],
        2 * devices,
        plan["wave_limit"] - assigned,
        plan["inflight_limit"] - active,
    )
    if room <= 0:
        return offer(0, plan["reason"] if not plan["slots"] else "planner_limit")

    credit = seed + valid - assigned
    ordinary = min(room, plan["slots"], max(0, credit))
    # queued includes running jobs. Below two rounds we lack a complete
    # waiting round to cover another director + optimizer request.
    bridge = 0
    healthy = valid > 0 and 2 * valid >= device_results
    if plan["hardware_state"] in ("light", "normal"):
        if healthy:
            bridge = min(devices, max(0, 2 * devices - queued))
        elif not device_results and queued < devices:
            # Preflight losses are not credits. Only actual idle capacity
            # can justify one bounded new direction before any GPU receipt.
            idle = sum(site["gpu_pct"]["now"] < 35 for site in hardware["sites"])
            bridge = min(idle, devices - queued)
    if queued < devices or bridge:
        slots = min(room, credit + bridge)
        if slots > ordinary:
            return offer(slots, "low_water" if valid else "preflight_bridge")
    reason = plan["reason"] if ordinary or not plan["slots"] else "await_feedback"
    return offer(ordinary, reason)
