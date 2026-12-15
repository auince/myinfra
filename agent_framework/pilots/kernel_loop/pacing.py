"""Proposal ceilings for a wave of workers sharing a frozen set of parents.

Pure host policy. It never mints an approval, debits a call, touches a device
lease or treats a hardware sample as a verdict. The director may spend less.
"""

from .dispatch import MAX_API
from .resources import validate_snapshot


def _pressure(hardware, devices):
    """Use a complete fresh ResourceMonitor window or take the neutral path."""
    if hardware is None:
        return "unknown"
    try:
        validate_snapshot(hardware, devices)
    except ValueError:
        return "unknown"
    sites = hardware["sites"]
    if not hardware["ready"] or any(
        site["samples"] < 3 or site["missed"] > site["samples"] for site in sites
    ):
        return "unknown"
    if any(site["used_mib"]["now"] >= 0.95 * site["total_mib"] for site in sites):
        return "memory_pressure"
    utilization = [site["gpu_pct"]["avg"] for site in sites]
    if min(utilization) >= 90:
        return "busy"
    if max(utilization) < 35:
        return "light"
    return "normal"


def window(
    *,
    remaining,
    width,
    reserve,
    devices,
    hardware=None,
    assigned=0,
    completed=0,
    device_results=0,
    valid=0,
    queued=0,
    opening_limit=MAX_API,
):
    """Bound the next director request, returning slots=0 to drain or defer.

    remaining is fixed at the wave's opening budget, width and reserve are the
    configured maxima. All other counts are for this wave only. queued includes
    running jobs and jobs handed to devices, excluding planners and completions.
    valid counts independently replayed PASS and REJECT outcomes only. Call at
    admission or after progress, never repeatedly on the same completion prefix.
    """
    counts = (
        remaining,
        width,
        reserve,
        devices,
        assigned,
        completed,
        device_results,
        valid,
        queued,
        opening_limit,
    )
    if (
        any(type(n) is not int or n < 0 for n in counts)
        or not 1 <= width <= width + reserve <= MAX_API
        or not 1 <= devices <= MAX_API
        or not 1 <= opening_limit <= MAX_API
        or not valid <= device_results <= completed <= assigned <= min(MAX_API, remaining)
        or queued > assigned - completed
    ):
        raise ValueError("invalid pacing counts")

    # Keep at least half (rounded down) for decisions after this wave
    # seals. Let the last two device rounds finish together.
    wave_limit = min(MAX_API, remaining if remaining <= 2 * devices else (remaining + 1) // 2)
    pressure = _pressure(hardware, devices)
    # A ready queue already covers launch gaps. Lower activity alone cannot
    # justify further clones if every device already has multiple jobs ready.
    depth = {"light": 6, "normal": 4, "unknown": 4, "busy": 3, "memory_pressure": 2}[pressure]
    inflight_limit = min(wave_limit, depth * devices)
    initial = min(width + reserve, inflight_limit, opening_limit)
    active = assigned - completed
    standby = 0
    slots = 0
    if assigned >= wave_limit:
        reason = "wave_limit"
    elif not assigned:
        reason = "initial"
        slots = initial
        # Retain a rolling consultation slot even when configured width
        # exceeds this wave's target. A one-job tail needs no reserve.
        standby = min(reserve, max(slots - width, min(devices, slots // 3)))
    elif not reserve or not queued:
        reason = "drain"
    elif not valid or valid * 2 < device_results:
        reason = "insufficient_feedback"
    elif queued >= (depth - 1) * devices or active >= inflight_limit:
        reason = "queue_covered"
    else:
        # A valid device result unlocks at most one replacement beyond the
        # current seed. A build rejection or an invalid run earns no credit.
        room = min(wave_limit, initial + valid) - assigned
        slots = max(0, min(room, inflight_limit - active, reserve, width, 2 * devices))
        reason = "refill" if slots else "await_feedback"
    return {
        "slots": slots,
        "queue": {
            "width": slots - standby,
            "reserve": standby,
            "devices": devices,
            "target": slots,
        },
        "held": remaining - wave_limit,
        "wave_limit": wave_limit,
        "inflight_limit": inflight_limit,
        "reason": reason,
        "hardware_state": pressure,
    }
