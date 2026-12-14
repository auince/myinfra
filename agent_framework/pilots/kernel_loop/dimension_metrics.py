"""Pure, independent diagnostics over previously bound Qwen stream evidence.

The frozen pilot verdict remains authoritative. Missing stream timestamps must
never be reconstructed from throughput or redistributed across coalesced tokens.
"""

import math
from fractions import Fraction
from itertools import pairwise
from statistics import mean, median

from .verifier import ROLES, _digest

_WINDOWS, _REQUESTS, _TOKENS, _CONCURRENCY = 5, 64, 24, 4
_LIMITS = {"ttft": 260, "tpot": 65}
_NS = 1_000_000_000
_MS = 1_000_000


class _Fault(Exception):
    def __init__(self, reason, status="INVALID"):
        self.reason, self.status = reason, status


def _check(ok, reason):
    if not ok:
        raise _Fault(reason)


def _need(value, reason):
    if value is None:
        raise _Fault(reason, "MISSING")
    return value


def _integer(value, minimum=0):
    return type(value) is int and minimum <= value < 2**63


def _clock(value):
    _need(value, "missing_clock")
    _check(_integer(value, 1), "invalid_clock")
    return value


class _Axis:
    def __init__(self):
        self.metrics = {"runs": {}}
        self.status = "PASS"
        self.reasons = []
        self.missing = set()

    def add(self, role, reason, status="INVALID"):
        priority = ("PASS", "MISSING", "REJECT", "INVALID")
        if priority.index(status) > priority.index(self.status):
            self.status = status
        if reason not in self.reasons:
            self.reasons.append(reason)
        if status == "MISSING":
            self.missing.add(role)

    def result(self):
        return {
            "status": self.status,
            "reasons": self.reasons,
            "metrics": self.metrics,
            "missing_roles": [r for r in ROLES if r in self.missing]
            if self.status == "MISSING"
            else [],
        }


def _fail(axes, role, exc):
    for axis in axes:
        axis.add(role, exc.reason, exc.status)


def _fixtures(fixtures):
    _check(type(fixtures) is dict, "invalid_fixtures")
    dims = _need(fixtures.get("requests"), "missing_requests")
    _check(type(dims) is dict, "invalid_requests")
    rows = _need(dims.get("requests"), "missing_requests")
    _check(type(rows) is list and len(rows) >= 2, "invalid_requests")
    result = []
    for row in rows[:2]:
        _check(type(row) is dict and _integer(row.get("input_tokens"), 1), "invalid_requests")
        try:
            result.append((_digest(row), row["input_tokens"]))
        except (TypeError, ValueError, OverflowError, RecursionError):
            raise _Fault("invalid_requests") from None
    return result


def _common(window, expected):
    _check(type(window) is dict and window.get("warmup") is False, "invalid_window")
    _check(
        type(window.get("concurrency")) is int and window["concurrency"] == _CONCURRENCY,
        "invalid_concurrency",
    )
    raw = _need(window.get("raw"), "missing_window")
    metrics = window.get("metrics")
    _check(type(raw) is dict and (metrics is None or type(metrics) is dict), "invalid_window")
    metrics = metrics or {}
    requests = _need(raw.get("requests"), "missing_requests")
    _check(type(requests) is list and len(requests) == _REQUESTS, "request_conservation")
    for key in ("offered_requests", "successful_requests"):
        value = metrics.get(key)
        if value is not None:
            _check(_integer(value) and value == len(requests), "request_conservation")
    for key in (
        "failed_requests",
        "timed_out_requests",
        "cancelled_requests",
        "zero_token_requests",
        "unknown_token_requests",
    ):
        value = metrics.get(key, 0)
        _check(_integer(value) and value == 0, "request_conservation")
    ids = window.get("ids")
    if ids is not None:
        _check(type(ids) is list and len(ids) == len(requests), "request_conservation")
    tokens = 0
    for i, request in enumerate(requests):
        fingerprint, prompt_tokens = expected[i % 2]
        _check(type(request) is dict, "invalid_request")
        _check(
            _integer(request.get("ordinal"))
            and request["ordinal"] == i
            and request.get("request_sha256") == fingerprint
            and _integer(request.get("prompt_tokens"))
            and request["prompt_tokens"] == prompt_tokens,
            "request_mismatch",
        )
        _check(
            request.get("status") == "successful" and request.get("finish") == "length",
            "invalid_response",
        )
        count = _need(request.get("completion_tokens"), "missing_token_count")
        _check(_integer(count) and count == _TOKENS, "request_conservation")
        if ids is not None and type(ids[i]) is list:
            _check(len(ids[i]) == count, "request_conservation")
        tokens += count
    return requests, tokens


def _range(record):
    start, end = _clock(record.get("start_ns")), _clock(record.get("end_ns"))
    _check(start < end, "clock_mismatch")
    return start, end


def _bound(window, key):
    """Every available copy constrains timing. A missing copy cannot certify a rate."""
    values = [_clock(row[key]) for row in (window, window["raw"]) if row.get(key) is not None]
    _check(len(set(values)) <= 1, "clock_mismatch")
    return (values[0] if values else None), len(values) == 2


def _span(window, previous, end, requests):
    clock = window["raw"].get("clock")
    _check(clock is None or clock == "time.monotonic_ns", "clock_mismatch")
    left, both_left = _bound(window, "start_ns")
    right, both_right = _bound(window, "end_ns")
    # Process and neighbor bounds still validate individual requests when a
    # window boundary is unavailable. Never use them as the window duration.
    start = left if left is not None else previous
    stop = right if right is not None else end
    _check(previous <= start < stop <= end, "clock_mismatch")
    latest = right if right is not None else start
    pairs = []
    for r in requests:
        arrival, finish = r.get("arrival_ns"), r.get("end_ns")
        for stamp in (arrival, finish):
            if stamp is not None:
                _check(start <= _clock(stamp) <= stop, "clock_mismatch")
                latest = max(latest, stamp)
        if arrival is not None and finish is not None:
            _check(arrival < finish, "clock_mismatch")
            pairs.append((arrival, finish))
    active = []
    peak = 0
    for arrival, finish in sorted(pairs):
        active = [x for x in active if x > arrival] + [finish]
        peak = max(peak, len(active))
    _check(
        peak <= _CONCURRENCY and (len(pairs) < len(requests) or peak == _CONCURRENCY),
        "invalid_concurrency",
    )
    span = (start, stop) if both_left and both_right and clock is not None else None
    return span, latest


def _ids(ids, n):
    _need(ids, "missing_token_ids")
    _check(
        type(ids) is list
        and len(ids) == n
        and all(
            type(row) is list
            and len(row) == _TOKENS
            and all(type(v) is int and 0 <= v < 2**31 for v in row)
            for row in ids
        ),
        "invalid_token_ids",
    )
    return ids


def _correct(window, requests, reference, role, axis):
    ids = _ids(window.get("ids"), len(requests))
    _need(reference, "missing_reference")
    _check(type(reference) is dict, "invalid_reference")
    flags = _need(window.get("matches"), "missing_matches")
    count = _need(window.get("matched"), "missing_matches")
    _check(
        type(flags) is list
        and len(flags) == len(ids)
        and all(type(x) is bool for x in flags)
        and _integer(count)
        and count == sum(flags),
        "invalid_matches",
    )
    mismatch = 0
    for request, output, matched in zip(requests, ids, flags, strict=True):
        golden = _need(reference.get(str(request["prompt_tokens"])), "missing_reference")
        _check(
            type(golden) is str
            and len(golden) == 64
            and all(c in "0123456789abcdef" for c in golden),
            "invalid_reference",
        )
        actual = _digest({"token_ids": output})
        reported = request.get("output_sha256")
        if reported is None:
            axis.add(role, "missing_output_digest", "MISSING")
        if actual != golden or not matched:
            mismatch += 1
        elif reported is not None:
            _check(actual == reported, "output_digest_mismatch")
    return mismatch


def _rate(window, tokens, span):
    metrics = window.get("metrics") or {}
    count = metrics.get("output_tokens")
    if count is not None:
        _check(_integer(count) and count == tokens, "throughput_mismatch")
    duration = metrics.get("window_s")
    reported = metrics.get("output_tok_s")
    for value in (duration, reported):
        if value is not None:
            _check(type(value) in (float, int) and 0 < value < 2**63, "throughput_mismatch")
    if span is None:
        if duration is not None and reported is not None:
            _check(math.isclose(duration * reported, tokens), "throughput_mismatch")
        raise _Fault("missing_clock", "MISSING")
    elapsed = span[1] - span[0]
    rate = Fraction(tokens * _NS, elapsed)
    if duration is not None:
        _check(math.isclose(duration, elapsed / _NS), "throughput_mismatch")
    if reported is not None:
        _check(math.isclose(reported, float(rate)), "throughput_mismatch")
    if any(metrics.get(key) is None for key in ("offered_requests", "successful_requests")):
        raise _Fault("missing_request_counters", "MISSING")
    if count is None or duration is None or reported is None:
        raise _Fault("missing_throughput", "MISSING")
    return rate


def _request_times(request):
    events = _need(request.get("events"), "missing_token_timestamps")
    _check(type(events) is list and len(events) <= _TOKENS, "invalid_stream")
    for event in events:
        _check(type(event) is dict, "invalid_stream")
        count = _need(event.get("count"), "missing_token_timestamps")
        _check(_integer(count, 1) and count <= _TOKENS, "invalid_stream")
    if len(events) != _TOKENS or any(e["count"] != 1 for e in events):
        raise _Fault("missing_token_timestamps", "MISSING")
    stamps = [_clock(_need(e.get("at_ns"), "missing_token_timestamps")) for e in events]
    arrival, sent, finish = (_clock(request.get(k)) for k in ("arrival_ns", "sent_ns", "end_ns"))
    _check(
        arrival <= sent <= stamps[0] < stamps[-1] <= finish
        and arrival < stamps[0]
        and stamps == sorted(stamps),
        "invalid_timestamps",
    )
    # Match the frozen extractor's milliseconds and the judge's decimal comparison.
    return (
        Fraction(str((stamps[0] - arrival) / _MS)),
        Fraction(str((stamps[-1] - stamps[0]) / ((_TOKENS - 1) * _MS))),
        [Fraction(b - a, _MS) for a, b in pairwise(stamps)],
    )


def _latency(window, requests, role, axis, samples):
    flagged = 0
    for key in ("coalesced_requests", "empty_stream_requests"):
        counter = (window.get("metrics") or {}).get(key, 0)
        _check(_integer(counter) and counter <= len(requests), "invalid_stream_counters")
        flagged = max(flagged, counter)
    measured = []
    for request in requests:
        try:
            measured.append(_request_times(request))
        except _Fault as exc:
            axis.add(role, exc.reason, exc.status)
    if len(requests) - len(measured) < flagged:
        # Unknown which request(s) lost stream granularity. Do not use this window.
        raise _Fault("missing_token_timestamps", "MISSING")
    for first, per_token, gaps in measured:
        samples["ttft"].append(first)
        samples["tpot"].append(per_token)
        samples["itl"].extend(gaps)


def _spread(rates):
    return (max(rates) - min(rates)) / median(rates)


def _summarize(role, perf, timing, rates, duration, count, tokens, samples):
    if rates:
        row = perf.metrics["runs"][role] = {
            "windows": len(rates),
            "requests": count,
            "output_tokens": tokens,
            "measured_seconds": duration / _NS,
            "window_tps": [float(v) for v in rates],
        }
        if len(rates) == _WINDOWS:
            tps, spread = mean(rates), _spread(rates)
            row.update(aggregate_tps=tokens * _NS / duration, tps=float(tps), spread=float(spread))
            if role == "c":
                perf.metrics["candidate_tps"] = float(tps)
            if spread > Fraction(1, 10):
                perf.add(role, "unstable_windows")
    if samples["ttft"]:
        latency = timing.metrics["runs"][role] = {"timed_requests": len(samples["ttft"])}
        if len(samples["ttft"]) == _WINDOWS * _REQUESTS:
            latency.update({f"{k}_p95_ms": float(_p95(v)) for k, v in samples.items()})


def _p95(values):
    return sorted(values)[math.ceil(len(values) * 0.95) - 1]


def _throughput(perf, rates):
    if not all(len(rates[r]) == _WINDOWS for r in ("b1", "b2")):
        return
    controls = [mean(rates[r]) for r in ("b1", "b2")]
    reference, drift = mean(controls), _spread(controls)
    noise = max(_spread(rates["b1"]), _spread(rates["b2"]), drift)
    threshold = max(Fraction(102, 100), 1 + 2 * noise)
    perf.metrics.update(
        baseline_tps=float(reference),
        baseline_drift=float(drift),
        baseline_spread=float(noise),
        threshold=float(threshold),
    )
    if drift > Fraction(1, 10):
        perf.add("b2", "baseline_drift")
    if len(rates["c"]) == _WINDOWS:
        candidate = mean(rates["c"])
        speedup = candidate / reference
        perf.metrics["speedup"] = float(speedup)
        if speedup <= threshold:
            perf.add("c", "insufficient_speedup", "REJECT")


def _compare_latency(timing, streams):
    n = _WINDOWS * _REQUESTS
    for key in ("ttft", "tpot", "itl"):
        expected = n * (_TOKENS - 1) if key == "itl" else n
        complete = {role: _p95(s[key]) for role, s in streams.items() if len(s[key]) == expected}
        row = {}
        limit = None
        if "b1" in complete and "b2" in complete:
            control = (complete["b1"] + complete["b2"]) / 2
            row["baseline_ms"] = float(control)
            if key in _LIMITS:
                limit = control * Fraction(110, 100)
                row["limit_ms"] = float(limit)
        if "c" in complete:
            row["candidate_ms"] = float(complete["c"])
        if key in _LIMITS:
            absolute = row["absolute_limit_ms"] = _LIMITS[key]
            # P95 necessarily exceeds the bound even if every missing sample were zero.
            allowance = expected - math.ceil(0.95 * expected)
            for role, s in streams.items():
                if sum(x > absolute for x in s[key]) > allowance:
                    timing.add(
                        role, f"{key}_absolute_limit", "REJECT" if role == "c" else "INVALID"
                    )
            if limit is not None and sum(x > limit for x in streams["c"][key]) > allowance:
                timing.add("c", f"{key}_budget_exceeded", "REJECT")
        timing.metrics[key] = row


def evaluate(runs, fixtures, *, replay_roles=()):
    """Compare bound records in physical order.

    The caller binds every original lease and any later supplements. Only replaced
    roles move to the end, in the verified order of their separate launches.
    """
    correct, perf, timing = _Axis(), _Axis(), _Axis()
    axes = {"correctness": correct, "throughput": perf, "latency": timing}
    rates = {r: [] for r in ROLES}
    streams = {r: {"ttft": [], "tpot": [], "itl": []} for r in ROLES}
    holdouts = {}
    try:
        _check(type(runs) is dict, "invalid_runs")
        _check(
            type(replay_roles) is tuple
            and len(replay_roles) <= len(ROLES)
            and all(type(r) is str and r in ROLES for r in replay_roles)
            and len(set(replay_roles)) == len(replay_roles),
            "invalid_replay_order",
        )
        expected = _fixtures(fixtures)
    except _Fault as exc:
        for role in ROLES:
            _fail(axes.values(), role, exc)
        return {k: v.result() for k, v in axes.items()}
    prior_end = 0
    order = tuple(r for r in ROLES if r not in replay_roles) + replay_roles
    for role in order:
        run = runs.get(role)
        try:
            _need(run, "missing_role")
            _check(type(run) is dict, "invalid_run")
        except _Fault as exc:
            _fail(axes.values(), role, exc)
            continue
        try:
            holdouts[role] = _ids(_need(run.get("holdout"), "missing_holdout"), 8)
        except _Fault as exc:
            _fail([correct], role, exc)
        try:
            previous, end = _range(run)
            _check(prior_end <= previous, "invalid_process_order")
            prior_end = end
            windows = _need(run.get("windows"), "missing_windows")
            _check(type(windows) is list and len(windows) <= _WINDOWS, "invalid_windows")
            if len(windows) < _WINDOWS:
                _fail(axes.values(), role, _Fault("missing_windows", "MISSING"))
        except _Fault as exc:
            _fail(axes.values(), role, exc)
            continue
        duration = count = tokens = examined = mismatches = 0
        for window in windows:
            try:
                requests, size = _common(_need(window, "missing_window"), expected)
                span, previous = _span(window, previous, end, requests)
            except _Fault as exc:
                _fail(axes.values(), role, exc)
                continue
            try:
                mismatch = _correct(window, requests, fixtures.get("reference"), role, correct)
                examined += len(requests)
                mismatches += mismatch
                if mismatch:
                    if role == "c":
                        correct.add(role, "greedy_token_mismatch", "REJECT")
                    else:
                        correct.add(role, "baseline_not_repeatable")
            except _Fault as exc:
                _fail([correct], role, exc)
            try:
                rates[role].append(_rate(window, size, span))
                duration += span[1] - span[0]
                tokens += size
                count += len(requests)
            except _Fault as exc:
                _fail([perf], role, exc)
            try:
                _latency(window, requests, role, timing, streams[role])
            except _Fault as exc:
                _fail([timing], role, exc)
        correct.metrics["runs"][role] = {
            "requests": examined,
            "mismatched_requests": mismatches,
            "holdout_requests": len(holdouts[role]) if role in holdouts else None,
        }
        if role == "c" and examined:
            correct.metrics["mismatched_requests"] = mismatches
        _summarize(role, perf, timing, rates[role], duration, count, tokens, streams[role])
    if "b1" in holdouts and "b2" in holdouts and holdouts["b1"] != holdouts["b2"]:
        correct.add("b2", "baseline_holdout_not_repeatable")
    if "c" in holdouts:
        controls = [holdouts[r] for r in ("b1", "b2") if r in holdouts]
        if any(holdouts["c"] != v for v in controls):
            correct.metrics["holdout_match"] = False
            correct.add("c", "holdout_token_mismatch", "REJECT")
        elif len(controls) == 2:
            correct.metrics["holdout_match"] = True
    _throughput(perf, rates)
    _compare_latency(timing, streams)
    return {k: v.result() for k, v in axes.items()}
