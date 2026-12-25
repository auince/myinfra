"""Budget-aware provider calls and reply parsing for the inference pilots."""

import json
import re

from ..api_quota_freeze import (outage_freeze_enabled, outage_max_resumes, wait_for_outage_recovery,
                                wait_for_quota_recovery, wait_if_frozen)
from ..director_chat import guidance_receipt
from .qwen3_loop import transport
from .stage_gate import abstention, request_decision, validate_inspect_action, validate_stop_evidence


class _Expired(Exception):
    pass


def _admit(controller):
    if controller and controller.should_stop_before_epoch():
        raise _Expired


def _retryable(error):
    return not transport.is_quota_error(error) and not transport.is_permanent_error(error)


def complete_with_retry(config, prompt, trace, controller, api_retries, *, on_success=None):
    """Retry the same turn without reusing a failed request's private receipts."""
    run_dir = trace.parent.parent if trace.parent.name == "api-traces" else None
    attempt = resumes = outage_resumes = 0
    work = trace
    while True:
        wait_if_frozen(config, run_dir=run_dir, controller=controller)
        _admit(controller)
        work.mkdir(mode=0o700)
        try:
            answer = transport.complete(config, prompt, work)
        except transport.TransportError as exc:
            if transport.is_quota_error(exc):
                wait_for_quota_recovery(config, str(exc), run_dir=run_dir,
                                        trace_root=trace.parent if run_dir else None, controller=controller)
                resumes += 1
                work = trace.with_name(f"{trace.name}_resume_{resumes}")
            elif attempt < api_retries and _retryable(exc):
                attempt += 1
                prefix = f"{trace.name}_resume_{resumes}" if outage_resumes else trace.name
                work = trace.with_name(f"{prefix}_retry_{attempt}")
            elif (transport.is_transient_outage_error(exc) and outage_freeze_enabled(config)
                  and outage_resumes < outage_max_resumes(config)):
                wait_for_outage_recovery(config, str(exc), run_dir=run_dir,
                                         trace_root=trace.parent if run_dir else None, controller=controller)
                outage_resumes += 1
                resumes += 1
                attempt = 0
                work = trace.with_name(f"{trace.name}_resume_{resumes}")
            else:
                raise
        else:
            if on_success is not None:
                on_success()
            _admit(controller)
            return answer


def complete_reserved(config, prompt, work, *, run_dir=None, controller=None, send=None):
    """Keep the final receipts at the fixed paths required by kernel and Qwen audits."""
    resumes = 0
    while True:
        wait_if_frozen(config, run_dir=run_dir, controller=controller)
        try:
            return (send or transport.complete)(config, prompt, work)
        except transport.TransportError as exc:
            if not transport.is_quota_error(exc):
                raise
            resumes += 1
            archive = work / f"quota_attempt_{resumes:04d}"
            archive.mkdir(mode=0o700)
            for name in ("request.json", "transport.json", "api-trace"):
                receipt = work / name
                if receipt.exists():
                    receipt.rename(archive / name)
            wait_for_quota_recovery(config, str(exc), run_dir=run_dir, trace_root=work, controller=controller)


def parse_json_reply(answer, *, allow_reads=False, allow_inspects=False):
    """Keep plans and edits singular. Only homogeneous read or inspect batches may span objects."""
    remaining = answer.strip()
    if remaining.startswith("```") and remaining.endswith("```"):
        remaining = re.sub(r"^\s*json\b", "", remaining[3:-3], flags=re.I).strip()
    decoder = json.JSONDecoder()
    queries = []
    selections = {}
    reasons = []
    requests = []
    while True:
        data, end = decoder.raw_decode(remaining)
        remaining = remaining[end:].lstrip()
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
        if allow_inspects and data.get("action") == "inspect" and not requests:
            validate_inspect_action(data)
            if "director_skills" in data:
                if selections and selections["director_skills"] != data["director_skills"]:
                    raise ValueError("conflicting director_skills in inspection batch")
                selections["director_skills"] = data["director_skills"]
            queries.extend(data["queries"])
            if len(queries) > 4:
                raise ValueError("expected at most four inspection queries")
            reason = data["reason"].strip()
            if reason not in reasons:
                reasons.append(reason)
            if not remaining:
                return dict(action="inspect", queries=queries, reason="；".join(reasons), **selections)
            continue
        if queries:
            raise ValueError("cannot mix inspection and other actions")
        if not allow_reads or data.get("action") != "read":
            if remaining or requests:
                raise ValueError("expected a single plan or proposal")
            return data
        windows = data.get("requests", [data])
        if (not isinstance(windows, list) or not windows or len(requests) + len(windows) > 4
                or not all(isinstance(window, dict) for window in windows)):
            raise ValueError("expected one to four read windows")
        requests.extend(windows)
        if not remaining:
            return dict(action="read", requests=requests)


def request_patch(request, context, history, *, max_attempts=3, allow_stop=False, validate_patch=None):
    """Keep the mailbox evidence of the successful attempt out of the edit schema."""
    receipt = None

    def propose(ctx):
        nonlocal receipt
        patch = request(ctx)
        if not isinstance(patch, dict):
            raise ValueError("expected a patch object")
        patch = patch.copy()
        receipt = guidance_receipt(ctx, patch.pop("adopted_guidance_ids", []))
        if validate_patch is not None and patch.get("action") != "stop" and not abstention(patch):
            validate_patch(patch)
        return patch

    def stop(plan):
        if not allow_stop:
            raise ValueError("only the Director may stop a wave")
        validate_stop_evidence(plan, history)

    proposal = request_decision(propose, context, history, validate_stop=stop, max_attempts=max_attempts)
    return proposal, receipt


_PROVIDER_STREAK_REASONS = frozenset({"provider_failed", *transport.NODE_LOCAL_PERMANENT_ERRORS})


def provider_failure_limit(history):
    """Count exhausted rounds, not individual calls within a proposal."""
    return len(history) >= 3 and all(
        len(row["reasons"]) == 1 and row["reasons"][0] in _PROVIDER_STREAK_REASONS
        for row in history[-3:]
    )
