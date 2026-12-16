"""Host-side adapter for the frozen MyInfra stream pilot.

The trusted runner owns the root, inputs and lease records. Each call to verify
consumes a new build label. Only allowlisted metrics and reason codes leave the
host. These reports cannot issue a formal site verdict.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
from pathlib import Path

EXTRACT_SHA256 = "a2ad9a53f82ec2e57639d172f76a0b47ad2327ab85b252f72c12e9337ee249ef"
JUDGE_SHA256 = "6ab03d11937a94aa6facac2c986421d28e635d22798ac9fcde4a85aeca2db08a"
ROLES = ("b1", "c", "b2")
SERVER = (
    "request_prefill_time",
    "request_decode_time",
    "request_queue_time",
    "request_inference_time",
)
MAX_JSON = 32 * 1024 * 1024


class _Invalid(Exception):
    """Only static codes authored in this file may be returned to the caller."""


def _check(condition, code):
    if not condition:
        raise _Invalid(code)


def _folder(directory):
    _check(directory.is_dir() and not directory.is_symlink(), "invalid_evidence_directory")
    return directory


def _read(path):
    _check(path.is_file() and not path.is_symlink(), "missing_or_linked_evidence")
    _check(path.stat().st_size <= MAX_JSON, "oversized_evidence")
    return path.read_bytes()


def _sha(path):
    return hashlib.sha256(_read(path)).hexdigest()


def _unique(items):
    data = dict(items)
    _check(len(data) == len(items), "duplicate_fields")
    return data


def _digest(data):
    return hashlib.sha256(
        json.dumps(
            data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def _load(path):
    data = json.loads(_read(path), object_pairs_hook=_unique)
    _digest(data)  # reject NaN and infinity, including fields not used in aggregation
    return data


def _number(x, positive=False):
    _check(
        type(x) in (float, int) and math.isfinite(x) and (x > 0 if positive else x >= 0),
        "invalid_metric",
    )
    return x


def _clock(value):
    _check(type(value) is int and 0 < value < 2**63, "invalid_clock")
    return value


def _task_dir(root, task):
    _check(isinstance(task, str) and re.fullmatch(r"[A-Za-z0-9]{1,100}", task), "invalid_attempt")
    return _folder(_folder(root / "scratch") / task)


def _percentile(values, pct):
    return sorted(values)[math.ceil(len(values) * pct / 100) - 1]


def _baseline(root, task):
    directory = _task_dir(root, task)
    clean = _load(directory / "clean")
    _check(type(clean["code"]) is int and clean["code"] == 0, "run_failed")
    _check(all(_number(clean[k]) < 500 for k in ("start", "post")), "device_not_released")
    summary = _load(directory / "summary.json")
    context = _load(directory / "run-context.json")
    _check(
        summary["context"] == context
        and summary["attempt"] == task == context["attempt_id"]
        and summary["run"] == context["run_id"]
        and summary["schema"] == "infer-live-trial/v1"
        and summary["trial_only"] is True
        and summary["formal"] is False,
        "attempt_mismatch",
    )
    _check(context["clock"] == "time.monotonic_ns" and context["unit"] == "ns", "invalid_clock")
    _check(
        _digest({"argv": _load(directory / "command.json")}) == context["deployment_sha256"],
        "command_mismatch",
    )
    start = _load(directory / "process-begin.json")
    stop = _load(directory / "process-end.json")
    _check(
        summary["begin_sha256"] == _digest(start)
        and summary["end_sha256"] == _digest(stop)
        and not start["unobserved"]
        and not stop["unobserved"]
        and {p["role"] for p in summary["processes"]} == {"engine", "listener", "resource_tracker"}
        and all(p["observed_both"] is True for p in summary["processes"]),
        "process_mismatch",
    )
    previous = _clock(start["after_ns"])
    end = _clock(stop["before_ns"])
    rows = summary["windows"]
    _check(all(type(w["warmup"]) is bool for w in rows), "invalid_window")
    windows = [w for w in rows if not w["warmup"]]
    _check(
        windows
        and {p.name for p in directory.glob("measure*.json")}
        == {f"measure{i}.json" for i in range(len(windows))},
        "incomplete_windows",
    )
    rates, ttft, tpot, itl, latencies, durations = [], [], [], [], [], []
    counters = {k: [] for k in SERVER}
    count = tokens = 0
    for i, window in enumerate(windows):
        evidence = _load(directory / f"measure{i}.json")
        _check(
            all(evidence[k] == v for k, v in window.items())
            and evidence["warmup"] is False
            and evidence["run_id"] == context["run_id"]
            and evidence["workload_sha256"] == windows[0]["workload_sha256"]
            and evidence["concurrency"] == windows[0]["concurrency"],
            "window_mismatch",
        )
        raw, metrics = evidence["raw"], evidence["metrics"]
        begin_ns, end_ns = _clock(raw["start_ns"]), _clock(raw["end_ns"])
        _check(
            raw["clock"] == context["clock"]
            and previous <= begin_ns < end_ns <= end
            and begin_ns == window["start_ns"]
            and end_ns == window["end_ns"],
            "clock_mismatch",
        )
        previous = end_ns
        reqs = raw["requests"]
        n = len(reqs)
        _check(
            n > 0
            and n
            == metrics["offered_requests"]
            == metrics["successful_requests"]
            == evidence["matched"]
            == len(evidence["ids"])
            and evidence["matches"] == [True] * n
            and all(
                metrics[k] == 0
                for k in (
                    "failed_requests",
                    "timed_out_requests",
                    "cancelled_requests",
                    "zero_token_requests",
                    "unknown_token_requests",
                    "empty_stream_requests",
                    "coalesced_requests",
                )
            ),
            "request_conservation",
        )
        size = 0
        for index, (request, ids) in enumerate(zip(reqs, evidence["ids"])):
            _check(
                request["ordinal"] == index
                and request["status"] == "successful"
                and request["completion_tokens"] == len(ids) >= 2
                and request["output_sha256"] == _digest({"token_ids": ids}),
                "invalid_response",
            )
            events = request["events"]
            _check(
                len(events) == len(ids) and all(e["count"] == 1 for e in events),
                "missing_token_timestamps",
            )
            stamps = [_clock(e["at_ns"]) for e in events]
            arrival = _clock(request["arrival_ns"])
            finished = _clock(request["end_ns"])
            _check(
                begin_ns
                <= arrival
                <= _clock(request["sent_ns"])
                <= stamps[0]
                < stamps[-1]
                <= finished
                <= end_ns
                and stamps == sorted(stamps),
                "invalid_timestamps",
            )
            ttft.append((stamps[0] - arrival) / 1e6)
            tpot.append((stamps[-1] - stamps[0]) / (len(stamps) - 1) / 1e6)
            latencies.append((finished - arrival) / 1e6)
            itl.extend((b - a) / 1e6 for a, b in zip(stamps, stamps[1:]))
            size += len(ids)
        duration = (end_ns - begin_ns) / 1e9
        _check(
            size == metrics["output_tokens"]
            and math.isclose(duration, metrics["window_s"])
            and math.isclose(size / duration, metrics["output_tok_s"]),
            "throughput_mismatch",
        )
        rates.append(size / duration)
        durations.append(duration)
        count += n
        tokens += size
        if evidence.get("engine"):
            before, after = evidence["engine"]
            for key in SERVER:
                fields = (key + "_seconds_count", key + "_seconds_sum")
                if any(s.get(f) is None for s in (before, after) for f in fields):
                    continue
                samples, seconds = [_number(after[f]) - _number(before[f]) for f in fields]
                if samples == n and seconds >= 0:
                    counters[key].append(seconds)

    report = dict(
        status="READY",
        formal=False,
        acceptance_eligible=False,
        reasons=[],
        windows=len(rates),
        requests=count,
        output_tokens=tokens,
        concurrency=_number(windows[0]["concurrency"], True),
        measured_seconds=sum(durations),
        tps=statistics.mean(rates),
        aggregate_tps=tokens / sum(durations),
        min_tps=min(rates),
        max_tps=max(rates),
        spread=(max(rates) - min(rates)) / statistics.median(rates),
    )
    for key, samples in (("ttft", ttft), ("tpot", tpot), ("itl", itl), ("request", latencies)):
        for pct in (50, 95, 99):
            report[f"{key}_p{pct}_ms"] = _percentile(samples, pct)
    report["server_mean_ms"] = {
        key: sum(seconds) * 1000 / count if len(seconds) == len(rates) else None
        for key, seconds in counters.items()
    }
    _digest(report)
    return report


def _invalid(reason):
    return dict(
        status="INVALID", passed=False, formal=False, acceptance_eligible=False, reasons=[reason]
    )


def inspect_baseline(root: Path, task: str) -> dict:
    """Summarize every non-warmup window; never emit raw inputs, outputs or paths."""
    try:
        return _baseline(_folder(Path(root)), task)
    except _Invalid as exc:
        return _invalid(str(exc))
    except Exception:
        return _invalid("malformed_or_unavailable_baseline")


def _pins(root):
    _check(
        _sha(root / "extract.py") == EXTRACT_SHA256 and _sha(root / "judge.py") == JUDGE_SHA256,
        "frozen_checker_mismatch",
    )


def _execute(root, script, *args):
    # No credentials, inherited Python paths or GPU access required.
    child = subprocess.Popen(
        [sys.executable, "-I", "-B", "-S", script, *args],
        cwd=root,
        start_new_session=True,
        env={"CUDA_VISIBLE_DEVICES": "", "LC_ALL": "C.UTF-8"},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        stdout, stderr = child.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.communicate()
        raise _Invalid("checker_timeout") from None
    return child.returncode, stdout, stderr


def _extract_failure(stderr):
    # The traceback and file names remain private. Match only hard-coded reasons.
    last = stderr.strip().splitlines()[-1:] or [b""]
    return {
        b"ValueError: execution status/device cleanup": "run_or_cleanup_failure",
        b"ValueError: unobserved process": "process_mismatch",
        b"ValueError: engine replaced": "engine_changed",
        b"ValueError: wrong attempt": "attempt_mismatch",
        b"ValueError: wrong commit": "source_commit_mismatch",
        b"ValueError: module source not bound": "unbound_source",
        b"ValueError: module path": "source_mismatch",
        b"ValueError: processes changed": "process_mismatch",
        b"ValueError: prompt fixture": "input_mismatch",
        b"ValueError: request error": "invalid_response",
        b"ValueError: golden reference": "greedy_token_mismatch",
        b"ValueError: invalid holdout": "invalid_holdout",
        b"ValueError: deployment digest": "command_mismatch",
        b"ValueError: missing device lease": "missing_lease",
        b"ValueError: Astra provenance": "model_response_mismatch",
        b"ValueError: candidate hash": "patch_mismatch",
        b"ValueError: different launch or inputs": "workload_mismatch",
    }.get(last[0], "extraction_failed")


def _reason(text):
    for fragment, code in (
        ("greedy token IDs changed", "greedy_token_mismatch"),
        ("holdout token IDs changed", "holdout_token_mismatch"),
        ("baseline outputs not repeatable", "baseline_not_repeatable"),
        ("baseline holdout IDs changed", "baseline_holdout_not_repeatable"),
        ("window spread", "unstable_windows"),
        ("baseline drift", "baseline_drift"),
        ("noise-adjusted threshold", "insufficient_speedup"),
        ("ttft P95", "ttft_budget_exceeded"),
        ("tpot P95", "tpot_budget_exceeded"),
        ("source or loaded module", "source_mismatch"),
        ("reused", "process_reuse"),
        ("runs overlap", "invalid_process_order"),
        ("incomplete holdout", "incomplete_holdout"),
    ):
        if fragment in text:
            return code
    return "evidence_rejected"


def _verify(root, label, first, candidate, last, device):
    _check(
        isinstance(label, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,99}", label),
        "invalid_label",
    )
    _check(
        isinstance(device, str) and re.fullmatch(r"GPU-[A-Fa-f0-9-]{32,40}", device),
        "invalid_device",
    )
    _pins(root)
    _folder(root / "bin")
    for name in ("requests", "reference", "queue-plan", "holdout"):
        _load(root / "bin" / (name + ".json"))
    build_dir = _folder(root / ("build-" + label))
    build = _load(build_dir / "build.json")
    if "files" not in build:
        _check(
            re.fullmatch(r"vllm/(?:[\w]+/)*[\w]+\.py", build["file"], flags=re.ASCII),
            "invalid_source",
        )
        source_root = _folder(root.resolve().parents[1] / "vllm")
        source = source_root / build["file"]
        _check(
            source.resolve().is_relative_to(source_root) and _sha(source) == build["base_sha256"],
            "source_mismatch",
        )
        _check(
            _sha(build_dir / "edited.py") == build["source_sha256"] != build["base_sha256"],
            "candidate_mismatch",
        )
    _check(_sha(build_dir / "candidate.patch") == build["patch_sha256"], "patch_mismatch")
    _check(_sha(root / (label + ".json")) == build["response_sha256"], "model_response_mismatch")
    tasks = (first, candidate, last)
    _check(len(set(tasks)) == 3, "process_reuse")
    histories = {}
    for role, task in zip(ROLES, tasks):
        directory = _task_dir(root, task)
        _check(
            all(
                p.is_file() and not p.is_symlink() and p.stat().st_size <= MAX_JSON
                for p in directory.glob("*.json")
            ),
            "unsafe_record",
        )
        _read(root / (task + ".control"))
        histories[role] = _baseline(root, task)

    # A prior run cannot satisfy a failed extraction or be overwritten.
    proof = root / ("proof-" + label)
    try:
        proof.mkdir(mode=0o700)
    except FileExistsError:
        raise _Invalid("proof_already_exists") from None
    if "files" in build:
        from .bundle_judge import extract

        code, _, err = extract(root, label, tasks, device, build)
    else:
        from . import pid_namespace

        code, _, err = _execute(root, "extract.py", label, *tasks, device)
        if not err:
            code = pid_namespace.project(root, proof, tasks, code)
    _check(not err, _extract_failure(err))
    _folder(proof)
    _check((proof / "verdict.json").is_file(), "missing_verdict")
    verdict = _load(proof / "verdict.json")
    names = [f"proof-{label}/{item}.json" for item in ("plan", *ROLES)]
    _pins(root)
    repeated, stdout, err = _execute(root, "judge.py", *names)
    _pins(root)
    _check(
        not err
        and repeated == code
        and _digest(json.loads(stdout, object_pairs_hook=_unique)) == _digest(verdict),
        "non_reproducible_verdict",
    )
    status = verdict["status"]
    _check(
        status in ("PASS", "REJECT", "INVALID")
        and code == {"PASS": 0, "REJECT": 1, "INVALID": 2}[status]
        and verdict["formal"] is False
        and verdict["acceptance_eligible"] is False
        and verdict["judge_sha256"] == JUDGE_SHA256,
        "untrusted_verdict",
    )
    if status == "INVALID":
        out = _invalid("invalid_evidence")
        out["reasons"] = [_reason(s) for s in verdict["reasons"]] or out["reasons"]
        return out
    _check(
        verdict["evidence_sha256"] == {k: _sha(proof / (k + ".json")) for k in ("plan", *ROLES)},
        "evidence_changed",
    )
    for role, task in zip(ROLES, tasks):
        record = _load(proof / (role + ".json"))
        directory = _task_dir(root, task)
        _check(
            record["raw_sha256"] == {p.name: _sha(p) for p in directory.glob("*.json")},
            "raw_evidence_changed",
        )
        _check(
            record["run_id"] == _load(directory / "run-context.json")["run_id"]
            and record["gpu_uuid"] == device,
            "unbound_run",
        )
        for metric in ("tps", "ttft_p95_ms", "tpot_p95_ms"):
            _check(
                math.isclose(histories[role][metric], verdict["runs"][role][metric]),
                "metric_mismatch",
            )
    _check((status == "PASS") == (not verdict["reasons"]), "inconsistent_verdict")
    if status == "PASS":
        _check(
            verdict["speedup"] > verdict["threshold"]
            and verdict["holdout_match"] is True
            and verdict["mismatched_requests"] == 0,
            "incomplete_pass",
        )
    return dict(
        status=status,
        passed=status == "PASS",
        formal=False,
        acceptance_eligible=False,
        reasons=[_reason(s) for s in verdict["reasons"]],
        runs={
            role: {
                k: _number(verdict["runs"][role][k])
                for k in ("tps", "spread", "ttft_p95_ms", "tpot_p95_ms", "requests", "tokens")
            }
            for role in ROLES
        },
        **{
            k: _number(verdict[k])
            for k in (
                "speedup",
                "threshold",
                "baseline_tps",
                "candidate_tps",
                "baseline_drift",
                "baseline_spread",
            )
        },
    )


def verify(root: Path, label: str, first: str, candidate: str, last: str, device: str) -> dict:
    """Extract and independently rejudge a fresh B-C-B run. Fail closed on errors."""
    try:
        return _verify(_folder(Path(root)), label, first, candidate, last, device)
    except _Invalid as exc:
        return _invalid(str(exc))
    except Exception:
        return _invalid("malformed_or_unavailable_evidence")
