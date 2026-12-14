"""One optional mid-wave consultation, using only aggregate feedback and frozen parents."""

from collections import Counter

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
    groups = []
    for i, directive in enumerate(batch, 1):
        key = f"d{snapshot['round']}-{i}"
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
