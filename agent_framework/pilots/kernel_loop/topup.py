"""Bounded mid-wave consultations, using only aggregate feedback and frozen parents."""

from collections import Counter

from . import admission
from .dispatch import MAX_API

OUTCOMES = ("PASS", "REJECT", "INVALID", "BUILD_REJECT")


def supplement(snapshot, batch, completed):
    """Return a bounded extra assignment window while the original wave still has work.

    This is also the replay function. Count only sealed outcomes in the original
    wave's completion prefix. The director cannot branch from a partial result,
    advance a stage, or consume an unbounded stream of speculative approvals.
    """
    q = snapshot["queue"]
    assigned = sum(d["count"] for d in batch)
    active = assigned - len(completed)
    remaining = snapshot["remaining"] - assigned
    limit = min(q["reserve"], q["width"] - active, remaining, MAX_API - assigned)
    if assigned != q["target"] or limit < 1 or not 2 * q["devices"] <= active <= q["width"] // 2:
        return None
    named = {f"d{snapshot['round']}-{i}": d for i, d in enumerate(batch, 1)}
    return _window(snapshot, named, completed, limit, remaining, active)


def extra_prefix(number):
    """Keep first-supplement IDs compatible with previously sealed trials."""
    return "x" if number == 1 else f"x{number}-"


def extra_suffix(number):
    return "-extra" if number == 1 else f"-extra{number}"


def rolling(snapshot, orders, completed, number, *, approved=None, previous_valid=0):
    """Reconstruct a consultation using the entire prior wave and a sealed prefix.

    Ask as soon as a device-sized group of slots opens. No later request may
    reuse the same completion prefix. Only the director decides whether to spend
    these slots. The epoch still ends at 200 total approvals or its budget.
    """
    q = snapshot["queue"]
    assigned = sum(item["count"] for item in orders.values())
    active = assigned - len(completed)
    remaining = snapshot["remaining"] - assigned
    limit = min(q["reserve"], q["width"], 2 * q["devices"], remaining, MAX_API - assigned)
    room = q["width"] + snapshot["lookahead"] - active
    routing = snapshot.get("admission")
    version = admission.version(routing) if "admission" in snapshot else 0
    actual = version >= 2
    if actual and (type(approved) is not int or not 1 <= approved <= min(assigned, q["target"])):
        raise ValueError("invalid opening approval")
    if (
        (not actual and assigned < q["target"])
        or active < 1
        or limit < 1
        or room < (1 if "admission" in snapshot else min(q["devices"], limit))
    ):
        return None
    extra = _window(snapshot, orders, completed, min(room, limit), remaining, active)
    extra["consultation"] = number
    if actual:
        # Leave the initial snapshot unchanged for subsequent consultations.
        extra["admission"] = dict(routing, approved=approved)
        if version == 3:
            extra["admission"]["previous_valid"] = previous_valid
            admission.version(extra["admission"], supplement=True)
    return extra


def _window(snapshot, orders, completed, limit, remaining, active):
    q = snapshot["queue"]
    groups = []
    for key, directive in orders.items():
        counts = Counter(n["status"] for n in completed if n["decision_id"] == key)
        pending = directive["count"] - counts.total()
        if pending < 0 or counts.keys() - set(OUTCOMES):
            raise ValueError("invalid wave outcomes")
        groups.append(
            dict(
                **{k: directive[k] for k in ("parents", "instructions", "action", "count")},
                pending=pending,
                **{k: counts[k] for k in OUTCOMES},
            )
        )
    if sum(g["pending"] for g in groups) != active:
        raise ValueError("unknown wave assignment")
    return dict(
        snapshot,
        slots=limit,
        remaining=remaining,
        progress=groups,
        queue=dict(width=limit, reserve=0, devices=q["devices"], target=limit),
    )
