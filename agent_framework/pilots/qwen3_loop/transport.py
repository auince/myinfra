"""One pinned Responses request. Only a completed, model-matched message is editable."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, build_opener

from agent_framework.drivers.api import load_target, _NoRedirect

from . import api_trace

LIMIT = 8 * 1024 * 1024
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


def _classify(code, raw):
    if code != 400:
        return f"http_{code}"
    try:
        error = json.loads(raw)["error"]
        kind = error.get("type")
        if kind == "upstream_error":
            if error.get("message") == "请求被拒绝":
                return "http_400_upstream_rejected"
            return "http_400_upstream_error"
        if kind in ("invalid_request_error", "invalid_request"):
            return "http_400_invalid_request"
    except (ValueError, TypeError, KeyError, AttributeError):
        pass
    return "http_400_unclassified"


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
        "max_output_tokens", "content_filter", "model_overloaded", "internal_server_error",
    )
    response = event.get("response")
    frames = [event, event.get("error")]
    if isinstance(response, dict):
        frames.extend([response.get("error"), response.get("incomplete_details")])
    for frame in frames:
        if not isinstance(frame, dict):
            continue
        for key in ("code", "type", "reason"):
            value = frame.get(key)
            if value in allowed:
                return "provider_failed_" + value
        message = frame.get("message")
        if isinstance(message, str):
            for phrase, label in (
                ("stream closed", "disconnected"), ("stream ended", "disconnected"),
                ("timeout", "timeout"), ("timed out", "timeout"), ("超时", "timeout"),
                ("overloaded", "overloaded"), ("quota", "quota"), ("余额", "quota"),
                ("rate limit", "rate_limit"), ("upstream", "upstream"), ("上游","upstream"),
                ("connection", "connection"), ("未完成", "incomplete"),
            ):
                if phrase in message.lower():
                    return "provider_failed_" + label
    return "provider_failed"


def _text(response, model, *, web_search=False, allowed_models=None):
    if response.get("model") not in (allowed_models or (model,)):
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
            if part["type"] != "output_text" or not isinstance(part["text"], str):
                raise TransportError("non_text_output")
            parts.append(part["text"])
    answer = "\n".join(parts)
    if not answer.strip():
        raise TransportError("empty_output")
    return answer


def complete(directory: Path, prompt: str, work: Path, *, web_search=False) -> str:
    """Reserve a fresh work directory before the POST. No redirects or retries."""
    directory, work = Path(directory), Path(work)
    files = [directory / f for f in ("config.toml", "api.key", "allowed_endpoint.sha256")]
    for file in files:
        if (file.is_symlink() or not file.is_file() or file.stat().st_uid != os.getuid()
                or file.stat().st_mode & 0o077):
            raise PermissionError("expected private provider files")
    config, secret, endpoint = files
    target = load_target(None, config)
    if _sha(target.endpoint.encode()) != endpoint.read_text().strip():
        raise PermissionError("endpoint pin mismatch")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("missing prompt")
    key = secret.read_text().strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key or key in prompt:
        raise PermissionError("invalid secret or prompt")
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
                       allowed_models=target.allowed_response_models or (target.model,))
        if key in answer:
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
            trace.finish(answer=answer)
        return answer
    _write(work / "transport.json", dict(reason=reason, retry=False, billing="unconfirmed"))
    if trace:
        trace.finish(reason=reason, http=http, fault=fault)
    raise TransportError(reason)
