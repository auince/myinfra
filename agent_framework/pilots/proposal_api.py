"""Budget-aware provider calls and reply parsing for the inference pilots."""

import json
import re

from .qwen3_loop import transport


class _Expired(Exception):
    pass


def _admit(controller):
    if controller and controller.should_stop_before_epoch():
        raise _Expired


def _retryable(error):
    # An identical request cannot fix a refusal, invalid credentials or a bad model pin.
    reason = str(error)
    if reason in transport.PERMANENT_ERRORS:
        return False
    if reason.startswith("http_"):
        return reason.startswith("http_5") or reason in {"http_408", "http_429", "http_400_upstream_error"}
    return reason not in {
        "model_mismatch", "unsafe_output", "over_size", "provider_failed_context_length_exceeded",
        "provider_failed_usage_limit_reached",
        "provider_failed_content_filter", "provider_failed_max_output_tokens",
    }


def complete_with_retry(config, prompt, trace, controller, api_retries, *, on_success=None):
    """Retry the same turn without reusing a failed request's private receipts."""
    for attempt in range(api_retries + 1):
        _admit(controller)
        work = trace.with_name(f"{trace.name}_retry_{attempt}") if attempt else trace
        work.mkdir(mode=0o700)
        try:
            answer = transport.complete(config, prompt, work)
        except transport.TransportError as exc:
            if attempt == api_retries or not _retryable(exc):
                raise
        else:
            if on_success is not None:
                on_success()
            _admit(controller)
            return answer


def parse_json_reply(answer, *, allow_reads=False):
    """Keep plans and edits singular. Only read windows can span multiple objects."""
    remaining = answer.strip()
    if remaining.startswith("```") and remaining.endswith("```"):
        remaining = re.sub(r"^\s*json\b", "", remaining[3:-3], flags=re.I).strip()
    decoder = json.JSONDecoder()
    requests = []
    while True:
        data, end = decoder.raw_decode(remaining)
        remaining = remaining[end:].lstrip()
        if not isinstance(data, dict):
            raise ValueError("expected a JSON object")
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


def provider_failure_limit(history):
    """Count exhausted rounds, not individual calls within a proposal."""
    return len(history) >= 3 and all(row["reasons"] == ["provider_failed"] for row in history[-3:])
