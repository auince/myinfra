"""One Responses request with an endpoint pin and optional response-model pins."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from agent_framework.drivers.api import load_target, _NoRedirect

from . import api_trace

LIMIT = 32 * 1024 * 1024
INSTRUCTIONS = "Follow the user request and respond concisely."


class TransportError(RuntimeError):
    """Safe classification only. The raw provider error is never logged."""


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _write(path, data):
    with path.open("x", encoding="utf-8") as out:
        os.fchmod(out.fileno(), 0o600)
        json.dump(data, out, ensure_ascii=False, allow_nan=False, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())


QUOTA_ERRORS = frozenset({
    "http_402", "provider_failed_insufficient_quota", "provider_failed_quota",
    "provider_failed_usage_limit_reached", "provider_failed_insufficient_balance",
    "provider_failed_billing_hard_limit_reached",
})
_BALANCE = re.compile(
    r"insufficient[ _-]?(quota|balance|credit|fund)|credit balance.*too low|out of credits|"
    r"billing.*hard.*limit|余额不足|额度不足|欠费", re.I)


def is_quota_error(error) -> bool:
    return str(error) in QUOTA_ERRORS


def _classify(code, raw):
    if code in (401, 402):
        return f"http_{code}"
    try:
        error = json.loads(raw)["error"]
        reason = _terminal_failure(error)
        if reason in QUOTA_ERRORS or reason in PERMANENT_ERRORS:
            return reason
        message = error.get("message")
        if code in (400, 403, 429) and isinstance(message, str) and _BALANCE.search(message):
            return "provider_failed_insufficient_quota"
        if code == 400:
            if error.get("code") in ("upstream_rejected", "request_rejected"):
                return "http_400_upstream_rejected"
            if error.get("type") == "upstream_error":
                return "http_400_upstream_error"
            if error.get("type") == "invalid_request":
                return "http_400_invalid_request"
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        pass
    return "http_400_unclassified" if code == 400 else f"http_{code}"


PERMANENT_ERRORS = frozenset({
    "http_401", "http_403", "provider_failed_invalid_api_key",
    "provider_failed_model_not_found", "provider_failed_invalid_request_error",
    "http_400_invalid_request", "http_400_upstream_rejected",
    "model_mismatch", "unsafe_output", "over_size", "provider_failed_refusal",
    "provider_failed_context_length_exceeded", "provider_failed_content_filter",
    "provider_failed_max_output_tokens",
})


NODE_LOCAL_PERMANENT_ERRORS = frozenset({
    "over_size", "provider_failed_max_output_tokens",
})


def is_node_local_error(error) -> bool:
    """Permanent errors scoped to one verbose call rather than the whole campaign."""
    return str(error) in NODE_LOCAL_PERMANENT_ERRORS


def is_permanent_error(error) -> bool:
    """Use the same decision for transport retries, live observations and subsequent rounds."""
    reason = str(error)
    if reason in QUOTA_ERRORS:
        return False
    if reason.startswith("http_"):
        return not (reason.startswith("http_5") or reason in {"http_408", "http_429", "http_400_upstream_error"})
    return reason in PERMANENT_ERRORS



TRANSIENT_OUTAGE_ERRORS = frozenset({
    "http_408", "http_429", "http_400_upstream_error", "incomplete_stream",
    "unknown_transport_or_protocol", "provider_failed", "provider_failed_server_error",
    "provider_failed_upstream_failed", "provider_failed_rate_limit_exceeded",
    "provider_failed_overloaded", "provider_failed_service_unavailable", "provider_failed_timeout",
    "provider_failed_upstream_error", "provider_failed_stream_incomplete", "provider_failed_stream_disconnected",
    "provider_failed_response_failed", "provider_failed_request_timeout", "provider_failed_upstream_timeout",
    "provider_failed_stream_error", "provider_failed_connection_error", "provider_failed_model_overloaded",
    "provider_failed_internal_server_error",
})


def is_transient_outage_error(error) -> bool:
    reason = str(error)
    return (not is_quota_error(error) and not is_permanent_error(error)
            and (re.fullmatch(r"http_5[0-9]{2}", reason) is not None or reason in TRANSIENT_OUTAGE_ERRORS))

def _read(stream, trace=None):
    if trace:
        trace.headers(stream)
    mime = stream.headers.get_content_type()
    if mime == "application/json":
        data = stream.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise TransportError("over_size")
        response = json.loads(data)
        if trace:
            trace.frame({"response": response, "type": "response.completed" if isinstance(response, dict) and response.get("status") == "completed" else "other"},len(data))
        return response
    if mime != "text/event-stream":
        raise TransportError("unexpected_content_type")
    # Only accept a terminal Responses object. Deltas are not an authorization
    # to use a partial edit. Ignore event names, comments and heartbeat fields.
    parts, left = [], LIMIT
    while True:
        line = stream.readline(left + 1)
        if not line:
            raise TransportError("incomplete_stream")
        left -= len(line)
        if left < 0:
            raise TransportError("over_size")
        line = line.rstrip(b"\r\n")
        if trace and line.startswith(b":"):
            trace.event("heartbeat", bytes=len(line))
        if line.startswith(b"data:"):
            parts.append(line[5:].removeprefix(b" "))
        elif not line and parts:
            data = b"\n".join(parts)
            parts.clear()
            if data.strip() == b"[DONE]":
                raise TransportError("incomplete_stream")
            event = json.loads(data)
            if trace:
                trace.frame(event,len(data))
            if event["type"] == "response.completed":
                return event["response"]
            if event["type"] == "response.refusal.done":
                raise TransportError("provider_failed_refusal")
            if event["type"] in ("error", "response.failed", "response.incomplete"):
                raise TransportError(_terminal_failure(event))


def _terminal_failure(event):
    """Classify a terminal fault without relaying arbitrary provider content."""
    allowed = (
        "server_error", "upstream_failed", "invalid_request_error", "rate_limit_exceeded",
        "context_length_exceeded", "insufficient_quota", "model_not_found", "overloaded",
        "service_unavailable", "timeout", "upstream_error", "stream_incomplete",
        "stream_disconnected", "response_failed", "request_timeout", "upstream_timeout",
        "stream_error", "connection_error", "invalid_api_key", "usage_limit_reached",
        "insufficient_balance", "billing_hard_limit_reached", "payment_required",
        "quota", "max_output_tokens", "content_filter", "refusal", "model_overloaded", "internal_server_error",
    )
    response = event.get("response")
    frames = [event, event.get("error"), event.get("incomplete_details")]
    if isinstance(response, dict):
        frames.extend([response.get("error"), response.get("incomplete_details")])
    labels = []
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        for key in ("code", "type", "reason"):
            value = frame.get(key)
            if value in allowed:
                label = "provider_failed_" + value
                if value == "payment_required":
                    return "http_402"
                if label in QUOTA_ERRORS:
                    return label
                labels.append(label)
    return next((label for label in labels if label in PERMANENT_ERRORS), labels[0] if labels else "provider_failed")


def _text(response, model, *, web_search=False, allowed_models=None, strict_model_match=False):
    if response.get("status") in ("failed", "incomplete") or response.get("error"):
        raise TransportError(_terminal_failure({"response": response}))
    pins = allowed_models or ((model,) if strict_model_match else ())
    if pins and response.get("model") not in pins:
        raise TransportError("model_mismatch")
    if response.get("status") != "completed":
        raise TransportError("incomplete_response")
    if not isinstance(response.get("id"), str) or not response["id"]:
        raise TransportError("missing_response_id")
    parts = []
    for item in response["output"]:
        if item["type"] == "reasoning":
            continue
        if web_search and item["type"] == "web_search_call" and item.get("status") == "completed":
            continue
        if item["type"] != "message" or item.get("role") != "assistant":
            raise TransportError("unexpected_output")
        for part in item["content"]:
            if part["type"] == "refusal":
                raise TransportError("provider_failed_refusal")
            if part["type"] != "output_text" or not isinstance(part["text"], str):
                raise TransportError("non_text_output")
            parts.append(part["text"])
    answer = "\n".join(parts)
    if not answer.strip():
        raise TransportError("empty_output")
    return answer


def _provider_config(directory: Path):
    """Validate the same private inputs at scheduler admission and on each POST."""
    directory = Path(directory)
    files = [directory / f for f in ("config.toml", "api.key", "allowed_endpoint.sha256")]
    for file in files:
        if (file.is_symlink() or not file.is_file() or file.stat().st_uid != os.getuid()
                or file.stat().st_mode & 0o077):
            raise PermissionError("expected private provider files")
    config, secret, endpoint = files
    target = load_target(None, config)
    if _sha(target.endpoint.encode()) != endpoint.read_text().strip():
        raise PermissionError("endpoint pin mismatch")
    key = secret.read_text().strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise PermissionError("invalid secret")
    return target, key


def validate_provider_config(directory: Path):
    """Check private inputs without retaining credentials in the scheduler."""
    try:
        _provider_config(directory)
    except (ValueError, OSError) as exc:
        raise ValueError("invalid config_dir or private provider files") from exc


def complete(directory: Path, prompt: str, work: Path, *, web_search=False) -> str:
    """Reserve a fresh work directory before the POST. No redirects or retries."""
    directory, work = Path(directory), Path(work)
    target, key = _provider_config(directory)
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("missing prompt")
    if key in prompt:
        raise PermissionError("invalid prompt")
    body = dict(model=target.model, store=False, stream=True, instructions=INSTRUCTIONS,
                input=[dict(role="user", content=[dict(type="input_text", text=prompt)])])
    if web_search:
        body["tools"] = [{"type": "web_search"}]
        body["tool_choice"] = "required"
    if target.service_tier:
        body["service_tier"] = target.service_tier
    req = Request(target.endpoint, json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Accept": "text/event-stream",
        "Authorization": "Bearer " + key,
    })
    if any(os.path.lexists(work / f) for f in ("proposal.json", "transport.json")):
        raise FileExistsError("attempt already has a result")
    _write(work / "request.json", {"prompt_sha256": _sha(prompt.encode()), "model": target.model})
    trace = api_trace.begin(directory, work, body, target.endpoint, req.data)
    http = fault = None
    try:
        with build_opener(_NoRedirect()).open(req, timeout=180) as stream:
            response = _read(stream, trace)
        answer = _text(response, target.model, web_search=web_search,
                       allowed_models=target.allowed_response_models, strict_model_match=target.strict_model_match)
        if key in answer or key in str(response.get("model")):
            raise TransportError("unsafe_output")
        if trace is not None and getattr(trace, "capture_reasoning", False):
            reasoning = api_trace.extract_reasoning(response)
            if key in json.dumps(reasoning, ensure_ascii=False):
                raise TransportError("unsafe_output")
    except HTTPError as error:
        with error:
            try:
                raw = error.read(4096)
            except Exception:
                raw = b""
        reason = _classify(error.code, raw)
        http = error.code
    except TransportError as error:
        reason = str(error)
    except Exception as error:
        reason = "unknown_transport_or_protocol"
        cause = error.reason if isinstance(error, URLError) else error
        fault = ("timeout" if isinstance(cause, TimeoutError) else
                 "network" if isinstance(cause, OSError) else "protocol")
    else:
        _write(work / "proposal.json", dict(response=_sha(response["id"].encode()),
                                            model=target.model, response_model=response.get("model"),
                                            text=answer))
        if trace:
            trace.finish(answer=answer, response=response)
        return answer
    _write(work / "transport.json", dict(reason=reason, retry=False, billing="unconfirmed"))
    if trace:
        trace.finish(reason=reason, http=http, fault=fault)
    raise TransportError(reason)


def _credit(value):
    if type(value) not in (int, float, str):
        return None
    try:
        amount = float(value)
    except (ValueError, OverflowError):
        return None
    return amount if math.isfinite(amount) else None


def probe_balance(directory: Path, *, timeout: float = 30.0) -> str | None:
    target, key = _provider_config(directory)
    if not target.balance_url:
        return None
    request = Request(target.balance_url, headers={"Authorization": "Bearer " + key})
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as stream:
            raw = stream.read(LIMIT + 1)
        data = json.loads(raw) if len(raw) <= LIMIT else None
    except HTTPError as exc:
        exc.close()
        return None
    except (OSError, HTTPException, ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    for frame in (data, data.get("data")):
        if not isinstance(frame, dict):
            continue
        for field in ("remaining", "balance", "available_balance", "credit_balance", "total_available"):
            amount = _credit(frame.get(field))
            if amount is not None:
                return "available" if amount > 0 else "insufficient"
        limit, used = _credit(frame.get("hard_limit_usd")), _credit(frame.get("total_usage"))
        if limit is not None and used is not None:
            return "available" if limit > used else "insufficient"
    return None


def probe_availability(directory: Path, work: Path | None = None, *, timeout: float = 30.0) -> tuple[bool, str]:
    target, key = _provider_config(directory)
    if work is not None:
        work.mkdir(mode=0o700, parents=True)
    body = dict(model=target.model, store=False, stream=True, max_output_tokens=1, instructions="Reply OK.",
                input=[dict(role="user", content=[dict(type="input_text", text="ping")])])
    request = Request(target.endpoint, json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Accept": "text/event-stream", "Authorization": "Bearer " + key,
    })
    try:
        with build_opener(_NoRedirect()).open(request, timeout=timeout) as stream:
            response = _read(stream)
        reason = ("recovered" if response.get("status") == "completed" and not response.get("error")
                  else _terminal_failure(response))
    except HTTPError as exc:
        with exc:
            try:
                raw = exc.read(4096)
            except (OSError, HTTPException):
                raw = b""
        reason = _classify(exc.code, raw)
    except TransportError as exc:
        reason = str(exc)
    except Exception:
        reason = "unknown_transport_or_protocol"
    if reason == "provider_failed_max_output_tokens":
        reason = "recovered"
    ok = reason == "recovered"
    if work is not None:
        _write(work / "probe.json", dict(ok=ok, reason=reason))
    if reason in PERMANENT_ERRORS:
        raise TransportError(reason)
    return ok, reason
