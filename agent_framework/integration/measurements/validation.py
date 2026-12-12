"""Host-only measurement checks. No launches, site reads, registration or verdicts.

The public live v1 document describes requirements. It does not define a
successful approval or observation encoding. Reject unknown encodings even
when the sender supplies every readiness flag. Diagnostics name fields only.
"""

from agent_framework.schemas import canonical_digest


# evaluation.measure passes this snapshot to the inspector, not to Backend.call.
_TIME_FIELDS = (
    "task_id", "run_id", "attempt_id", "request_id", "operation", "workload_id",
    "revision_id", "repos", "build_id", "proof_id", "baseline_id", "timing_id", "final",
)


def launch_gaps(expected, approval):
    """Describe the known prelaunch stop without treating readiness as approval."""
    if (type(expected) is not dict or expected.keys() != set(_TIME_FIELDS)
            or expected["operation"] != "time" or expected["final"] is not False):
        return ("expected",)
    if type(approval) is not dict or not approval:
        return ("approval",)
    if (approval.get("version") != "source-runtime-live/v1"
            or approval.get("status") != "checks_only"):
        # There is no agreed layout locating the frozen workload, build inventory
        # and process plan in an actual, request-bound approval yet.
        return ("unsupported_approval",)

    gaps = ["checks_only"]
    ready = approval.get("source_ready")
    for lane in ("infer", "train"):
        if type(ready) is not dict or ready.get(lane) is not True:
            gaps.append("source_ready." + lane)
    contract = approval.get("contract")
    if type(contract) is not dict:
        return (*gaps, "contract")
    if contract.get("approved") is not True:
        gaps.append("contract.approved")
    for key in ("build_id", "proof_id"):
        if not contract.get(key) or contract[key] != expected[key]:
            gaps.append("contract." + key)
    for key in ("build_sha256", "site_attestation", "workload_sha256"):
        if not contract.get(key):
            gaps.append("contract." + key)
    # required_before_launch and runtime_evidence are lists of field names.
    # Neither is a process inventory or a set of measured intervals.
    return tuple(gaps)


def observation_gaps(expected, approval, record):
    """Compare the independently read header. A matching header cannot prove coverage."""
    gaps = launch_gaps(expected, approval)
    if type(record) is not dict or not record:
        return (*gaps, "record")
    if "expected" in gaps:
        return gaps
    # Compare only the original service snapshot. Never hash the private record,
    # infer the workload digest from an ID, or expose received values on error.
    try:
        header = {key: record[key] for key in _TIME_FIELDS}
        if canonical_digest(header) != canonical_digest(expected):
            return (*gaps, "record.expected")
    except (KeyError, ValueError, TypeError, RecursionError, OverflowError):
        return (*gaps, "record.expected")
    # #34/#42 own the evidence ID lookup and registration checks. Neither trial
    # specifies how to locate the actual module/native mappings and per-slot
    # lifetimes covering the requests or the trainer through its final save.
    return (*gaps, "unsupported_observation")


def validate_launch(expected, approval) -> bool:
    """For inspector.authorize only. No supported live approval has been supplied."""
    return not launch_gaps(expected, approval)


def validate_observation(expected, approval, record) -> bool:
    """For inspector.inspect only. Reuse the same prelaunch approval."""
    return not observation_gaps(expected, approval, record)
