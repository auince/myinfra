"""Versioned rolling admission for an adaptive council with lookahead.

Run only after the opening standby list is empty. The dispatcher owns call
capacity, completion-prefix freshness, failure/deferral fences and the final
lookahead bound. This pure calculation can also run on archived snapshots.
"""

from . import pacing
from .dispatch import MAX_API

CURRENT_VERSION = 4
VERSIONS = (1, 2, 3, 4)


def version(routing, *, supplement=False):
    """V2 seals the actual opening. V3 also seals the preceding consultation's verdict count."""
    if type(routing) is not dict:
        raise ValueError("bad admission policy")
    value = routing.get("version")
    keys = {"version", "opening"}
    if type(value) is not int or value not in VERSIONS:
        raise ValueError("bad admission version")
    if value >= 2 and supplement:
        keys.add("approved")
        if type(routing.get("approved")) is not int:
            raise ValueError("invalid opening approval")
    if value >= 3 and supplement:
        keys.add("previous_valid")
        if type(routing.get("previous_valid")) is not int or routing["previous_valid"] < 0:
            raise ValueError("invalid prior verdict count")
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
    policy_version=CURRENT_VERSION,
    previous_valid=0,
    hardware=None,
    assigned=0,
    completed=0,
    device_results=0,
    valid=0,
    queued=0,
    opening_limit=MAX_API,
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
        opening_limit=opening_limit,
    )
    if (
        type(policy_version) is not int
        or policy_version not in VERSIONS
        or type(previous_valid) is not int
        or not 0 <= previous_valid <= valid
        or (policy_version < 3 and previous_valid)
    ):
        raise ValueError("invalid admission prefix")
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
    healthy = valid > 0 and 2 * valid >= device_results
    fresh = plan["hardware_state"] in ("light", "normal")
    cap = plan["wave_limit"]
    # All active work is either a planner or already handed to a device.
    # The dispatcher rejects a whole request if it exceeds the planner room.
    room = min(
        opening["width"] - (active - queued),
        opening["reserve"],
        2 * devices,
        plan["inflight_limit"] - active,
    )
    if policy_version == 4:
        # A fresh reviewed node is a usable parent immediately. Refill the
        # freed position even while there is a ready queue. Reserve a final
        # device round for a control decision after all siblings have settled.
        planning = active - queued
        running = min(queued, devices)
        ready = queued - running
        delta = valid - previous_valid
        near = max(0, devices - queued)
        mid = max(0, min(devices, 2 * devices - queued))
        far = max(0, plan["inflight_limit"] - max(queued, 2 * devices))
        plan["pipeline"] = {
            "running": running, "ready": ready, "planning": planning,
            "near": near, "mid": mid, "far": far, "fresh_valid": delta,
        }
        if delta and room > 0 and healthy and plan["hardware_state"] != "memory_pressure":
            ceiling = min(MAX_API, max(cap, remaining - devices))
            # Only a genuinely short ready queue can spend a speculative
            # bridge. Prior grants debit the seed even after build failures.
            bridge = min(devices, near + mid) if fresh else 0
            slots = min(room, ceiling - assigned, seed + valid + bridge - assigned, delta + bridge)
            if slots > 0:
                limit = max(cap, assigned + slots)
                plan.update(wave_limit=limit, held=remaining - limit)
                reason = "result_ready" if near else "reserve_refill" if mid else "planning_ahead"
                return offer(slots, reason)
        # Preflight-only losses may still use the bounded V2 idle bridge.
        # Never issue a second request on an already consumed verdict.
        if device_results:
            return offer(0, "await_feedback")
    # Only a budget-limited opening can borrow from the next wave. Each
    # new verdict covers one new slot. The frozen cap limits cumulative
    # borrowing to one device round across all consultations.
    if (
        policy_version == 3
        and assigned >= cap == opening["target"]
        and healthy
        and fresh
        and queued < 2 * devices
        and valid > previous_valid
    ):
        limit = min(
            cap + devices,
            remaining - devices,
            MAX_API,
            seed + valid,
            assigned + valid - previous_valid,
            assigned + room,
        )
        if limit > assigned:
            plan.update(wave_limit=limit, held=remaining - limit)
            return offer(limit - assigned, "low_water_release")
    room = min(room, cap - assigned)
    if room <= 0:
        return offer(0, plan["reason"] if not plan["slots"] else "planner_limit")

    credit = seed + valid - assigned
    ordinary = min(room, plan["slots"], max(0, credit))
    # queued includes running jobs. Below two rounds we lack a complete
    # waiting round to cover another director + optimizer request.
    bridge = 0
    if fresh:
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
