"""One evidence-gated new consultation after a proven transient transport failure.

No retry, approval, device lease or model call lives here. The next snapshot
binds the failed request's immutable receipts and the dispatcher completion
prefix at acceptance of the failure, not at the start of the failed request.
"""

import hashlib
import json
import os

from .admission import version
from .memory import Delivery
from .roles import director_prompt, skill_sha256
from .topup import extra_suffix
from .trace_report import _Invalid, _timeline
from .verifier import MAX_JSON

_TRANSIENT = {
    "http_502",
    "http_503",
    "http_504",
    "provider_failed_upstream_failed",
    "provider_failed_upstream_timeout",
    "provider_failed_timeout",
    "provider_failed_request_timeout",
    "provider_failed_overloaded",
    "provider_failed_model_overloaded",
    "provider_failed_service_unavailable",
    "provider_failed_server_error",
    "provider_failed_internal_server_error",
}


def _check(ok):
    if not ok:
        raise ValueError("invalid supplemental failure evidence")


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _read(path):
    _check(path.resolve() == path.absolute() and path.is_file() and path.stat().st_size <= MAX_JSON)
    return path.read_bytes()


def _name(epoch, number):
    return f"director{epoch}{extra_suffix(number)}"


def _proof(root, snapshot, expected_reason):
    _check(version(snapshot["admission"], supplement=True) >= 2)
    epoch, number = snapshot["round"], snapshot["consultation"]
    folder = root / _name(epoch, number)
    _check(not os.path.lexists(folder / "proposal.json"))
    hashes = {}

    def read(name):
        raw = _read(folder / name)
        hashes[name] = _hash(raw)
        return json.loads(raw)

    _check(read("snapshot.json") == snapshot)
    transport = read("transport.json")
    reason = transport["reason"]
    _check(expected_reason is None or reason == expected_reason)
    _check(
        transport == {"reason": reason, "retry": False, "billing": "unconfirmed"}
        and transport["retry"] is False
    )
    role, request = read("role.json"), read("request.json")
    if reason in ("provider_failed_upstream", "unknown_transport_or_protocol"):
        trace = read("api-trace/summary.json")
        _check(
            trace["status"] == "failed"
            and trace["reason"] == reason
            and trace["model"] == request["model"]
        )
        data = _read(folder / "api-trace/events.jsonl")
        hashes["api-trace/events.jsonl"] = _hash(data)
        _, marks = _timeline(data, trace, set())
        if reason == "provider_failed_upstream":
            # A broad upstream label alone could hide a service refusal.
            # Require an accepted stream, actual output and a provider
            # terminal fault before the recorder's own final failure event.
            terminal = json.loads(data.rstrip(b"\n").rsplit(b"\n", 2)[-2])
            _check(
                type(trace["http_status"]) is int
                and 200 <= trace["http_status"] < 300
                and "first_text_ns" in marks
                and terminal["kind"] in ("error", "response.failed", "response.incomplete")
            )
        else:
            _check(trace["fault"] in ("timeout", "network"))
    else:
        _check(reason in _TRANSIENT)
    _check(role["role"] == "director" and role["skill_sha256"] == skill_sha256("director"))
    _check(isinstance(request["model"], str) and request["model"].strip())
    package = None
    if "memory" in role:
        package = Delivery("director", json.dumps(read("memory.json")))
        _check(package.receipt() == role["memory"])
    else:
        _check(not os.path.lexists(folder / "memory.json"))
    prompt = director_prompt(snapshot, delivery=package)
    _check(_hash(prompt.encode()) == request["prompt_sha256"] == role["prompt_sha256"])
    return hashes


def receipt(root, snapshot, reason=None):
    """Refuse to reopen admission on missing, ambiguous or unbound evidence."""
    try:
        return _proof(root, snapshot, reason)
    except (
        _Invalid,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        RecursionError,
    ):
        return None


def valid(rows):
    return sum(n["status"] in ("PASS", "REJECT") for n in rows)


def devices(rows):
    return sum(
        n["status"] != "BUILD_REJECT"
        and n.get("reasons")
        not in (["api_capacity_timeout"], ["provider_request_failed"], ["operator_stop"])
        for n in rows
    )


def gate(ticket, extra):
    """One more whole device round, a new strong receipt and a low queue."""
    p = extra["pacing"]
    size = extra["queue"]["devices"]
    return (
        extra["consultation"] == ticket["consultation"] + 1
        and p["queued"] < 2 * size
        and p["device_results"] >= ticket["device_results"] + size
        and p["valid"] > ticket["valid"]
    )


def recoveries(journal):
    """Every skipped consultation is a stop unless a new request explicitly binds it."""
    prior = {}
    reopened = {}
    for row in journal:
        epoch = row.get("epoch")
        if row["event"] == "supplement.skipped":
            prior[epoch] = row.get("consultation", 1)
        if row["event"] == "director.supplement":
            if epoch in prior:
                _check(
                    not reopened
                    and row["consultation"] == prior.pop(epoch) + 1
                    and "after_failure" in row
                )
                reopened[epoch] = row["consultation"]
            else:
                _check("after_failure" not in row)
    return reopened


def verify(root, before, after, finished, journal):
    """Check order, exact queue depths and completion prefixes independently."""
    epoch, failed = before["round"], before["consultation"]
    request = _name(epoch, failed)
    fresh = _name(epoch, failed + 1)
    proof = receipt(root, before)
    _check(proof and after["round"] == epoch and after["consultation"] == failed + 1)
    summary = json.loads(_read(root / "summary.json"))
    saved = summary["guidance"]["snapshots"]
    policy = summary["scheduling"]["admission_version"]
    _check(
        summary["scheduling"]["low_water"] is True
        and type(policy) is int
        and policy == version(before["admission"], supplement=True)
        and policy == version(after["admission"], supplement=True)
    )
    _check(
        saved[request] == proof["snapshot.json"]
        and saved[fresh] == _hash(_read(root / fresh / "snapshot.json"))
    )
    sequence = []
    active = False
    count = queued = 0
    ticket = None
    for row in journal:
        event = row["event"]
        if event == "director.request":
            active = row["epoch"] == epoch
            continue
        if event in ("api.start", "api.end") and row.get("request") == request:
            _check(row["role"] == "director")
            sequence.append(event)
        if row.get("epoch") == epoch and row.get("consultation") in (failed, failed + 1):
            n = row["consultation"]
            first = n == failed
            if event == "director.supplement":
                snap = before if first else after
                p = snap["pacing"]
                _check(
                    row["completed"] == count == p["completed"] and p["queued"] == queued - count
                )
                _check(row["device_results"] == p["device_results"] == devices(finished[:count]))
                _check(row["slots"] == snap["slots"])
                if not first:
                    _check(
                        ticket
                        and row["after_failure"] == ticket == after["after_failure"]
                        and gate(ticket, after)
                    )
                sequence.append(event)
            elif event == "director.resources":
                _check(row["digest"] == saved[request if first else fresh])
                sequence.append(event)
            elif first and event == "supplement.skipped":
                _check(row["reason"] == "TransportError")
                sequence.append(event)
            elif first and event == "supplement.cooldown":
                ticket = {
                    "consultation": failed,
                    "completed": count,
                    "device_results": devices(finished[:count]),
                    "valid": valid(finished[:count]),
                    "proof": proof,
                }
                _check(row["ticket"] == ticket)
                sequence.append(event)
        if event == "queued" and active:
            queued += 1
        if event == "node.finished" and active:
            _check(
                count < len(finished)
                and row["node"] == finished[count]["node_id"]
                and row["status"] == finished[count]["status"]
            )
            count += 1
        if len(sequence) == 8:
            break
    _check(
        sequence
        == [
            "director.supplement",
            "director.resources",
            "api.start",
            "api.end",
            "supplement.skipped",
            "supplement.cooldown",
            "director.supplement",
            "director.resources",
        ]
    )
    return request
