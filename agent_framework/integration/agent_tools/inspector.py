"""Private, attempt-local bindings for #34's timing path. No site client or issuer."""

from copy import deepcopy
from threading import RLock

from agent_framework.schemas import canonical_digest


class HostInspector:
    """Only trusted host code supplies the readers and the two pure #40 checks.

    read_approval(expected) reads the original, still-valid authorization for
    this request. read_record(evidence_id) independently reads its registration.
    Neither callback may mint an approval or reconstruct one from a result.
    """

    def __init__(self, *, read_approval=None, read_record=None,
                 validate_launch=None, validate_observation=None):
        self._read_approval = read_approval
        self._read_record = read_record
        self._launch = validate_launch
        self._observation = validate_observation
        self._lock = RLock()
        self._pending = None
        self._observed = {}

    @property
    def ready(self):
        return all(callable(f) for f in (
            self._read_approval, self._read_record, self._launch, self._observation))

    def _approval(self, expected):
        approval = deepcopy(self._read_approval(deepcopy(expected)))
        if (type(approval) is not dict or approval.keys() <= {"approved", "formal", "status"}
                or approval.get("status") == "checks_only" or approval.get("formal") is False
                or approval.get("approved") is False
                or approval.get("contract", {}).get("approved") is False
                or self._launch(deepcopy(expected), deepcopy(approval)) is not True):
            raise ValueError
        return approval

    def authorize(self, expected):
        # #34 serializes writes and claims the request before calling this hook.
        with self._lock:
            self._pending = None
            try:
                if not self.ready:
                    return False
                from agent_framework.optimizer_tools.registry import TOOLS, valid_id
                tool = TOOLS["bench_run"]
                if (expected["operation"] != tool.operation or expected["final"] is not False
                        or expected["timing_id"] is not None or "mode" in expected
                        or not tool.valid({k: expected[k] for k in tool.required})
                        or not all(valid_id(expected[k]) for k in (
                            "task_id", "run_id", "attempt_id", "proof_id"))
                        or not expected["repos"] or "baseline_id" not in expected):
                    return False
                expected = deepcopy(expected)
                approval = self._approval(expected)
                self._pending = (expected, canonical_digest(approval))
                return True
            except Exception:
                return False

    def inspect(self, evidence_id):
        """Read again on every lookup. Never use a previous result as proof."""
        with self._lock:
            pending, self._pending = self._pending, None
            try:
                from agent_framework.optimizer_tools.evaluation import _attested
                from agent_framework.optimizer_tools.registry import valid_id
                if not valid_id(evidence_id):
                    return None
                previous = self._observed.pop(evidence_id, None)
                if pending is not None:
                    if previous is not None:
                        return None
                    expected, approved = pending
                elif previous is not None:
                    expected, approved, _ = previous
                else:
                    return None
                record = deepcopy(self._read_record(evidence_id))
                if not _attested(record, evidence_id, expected):
                    return None
                digest = canonical_digest(record)
                if previous is not None and digest != previous[2]:
                    return None
                approval = self._approval(expected)
                if (canonical_digest(approval) != approved
                        or self._observation(deepcopy(expected), approval, deepcopy(record)) is not True):
                    return None
                self._observed[evidence_id] = (expected, approved, digest)
                return record
            except Exception:
                return None

    def _finish(self):
        # Also close an unconsumed authorization on cancellation or measurement failure.
        with self._lock:
            self._pending = None


def create_time_host(config, *, runtime_grant, measurement=None, read_approval=None, read_record=None,
                     validate_launch=None, validate_observation=None):
    """Bind one trusted process to #34. Use its make_server(host) for stdio."""
    from . import SEARCH_PROFILES, TIME_PROFILE, preflight, profile_name

    profile = profile_name()
    modules = preflight(profile=profile)["modules"]
    required = modules if profile == TIME_PROFILE else (
        "mcp_service", "source_revisions", "source_runtime", "measurements")
    if profile not in (*SEARCH_PROFILES, TIME_PROFILE) or any(
            modules[name]["files"] != "match" for name in required):
        raise ValueError("Missing pinned host modules")
    from agent_framework.optimizer_tools.evaluation import Adapters, latest
    from agent_framework.optimizer_tools.service import Service

    reader = HostInspector(read_approval=read_approval, read_record=read_record,
                           validate_launch=validate_launch, validate_observation=validate_observation)
    adapters = Adapters(measurement=measurement if reader.ready else None, inspector=reader)

    timings = {}

    class TimeHost(Service):
        # The pinned service handles profile replay, but not timing replay.
        # Use its original dispatch lock, generation and latest-active lookup.
        def reason(self, name):
            reason = super().reason(name)
            if not reason and name in ("profile_run", "check_run"):
                return "No verified reader for this operation."
            return reason

        def _dispatch(self, db, name, args):
            try:
                result = super()._dispatch(db, name, args)
                if name == "bench_run" and result["ok"]:
                    timings[args["request_id"]] = canonical_digest(result)
                return result
            finally:
                if name == "bench_run":
                    reader._finish()

        def _recovery_error(self, db, name, key, receipt):
            error = super()._recovery_error(db, name, key, receipt)
            if error or name != "bench_run" or not receipt["ok"]:
                return error
            if self.reason(name):
                return "unavailable"
            snapshot = self._snapshot()
            build = self._current_build(db, snapshot)
            data = receipt["data"]
            eid = data["evidence_id"]
            if (not build or not build["proof"] or data["snapshot"] != snapshot
                    or latest(db, data["workload_id"], name, build) != eid):
                return "invalid_evidence"
            record = reader.inspect(eid)
            if (not record or canonical_digest({"request_id": record["request_id"]}) != key
                    or timings.get(record["request_id"]) != canonical_digest(receipt)
                    or self.runtime.revoked):
                return "invalid_evidence"
            return None

    return TimeHost(config, adapters=adapters, runtime_grant=runtime_grant)
