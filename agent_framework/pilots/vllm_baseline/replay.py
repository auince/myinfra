"""One frozen arrival window. Times are all client monotonic nanoseconds."""

import asyncio
from contextlib import aclosing, suppress
from datetime import datetime, timezone
import time

from agent_framework.schemas import canonical_digest
from .freeze import MODEL, SAMPLING, token_ids
from .service import StreamError


TRANSPORT_ERRORS = (OSError, EOFError, asyncio.LimitOverrunError, ValueError, TypeError,
                    AttributeError, KeyError, IndexError, StreamError)


def payload(row, salt):
    request = {
        "model": MODEL, "prompt": row["prompt_ids"].copy(), "max_tokens": row["output_tokens"],
        "seed": row["seed"], **SAMPLING, "stream": True,
        "stream_options": {"include_usage": True}, "return_token_ids": True,
    }
    if salt:
        request["cache_salt"] = salt
    return request


async def collect(events, row, record, clock):
    """Keep event widths and timestamps, never text, IDs, prompts or error bodies."""
    ids = []
    finish = None
    async for event in events:
        received = clock()
        if "error" in event:
            raise StreamError("service_error")
        if event.get("model", MODEL) != MODEL:
            raise StreamError("wrong_model")
        choices = event["choices"]
        if not isinstance(choices, list) or len(choices) > 1:
            raise StreamError("choices")
        if choices:
            choice = choices[0]
            if type(choice["index"]) is not int or choice["index"] != 0 or finish is not None:
                raise StreamError("unexpected_choice")
            prompt = choice.get("prompt_token_ids")
            if prompt is not None and (not token_ids(prompt) or prompt != row["prompt_ids"]):
                raise StreamError("prompt_mismatch")
            delta = choice.get("token_ids")
            if delta is None:
                delta = []
            if not token_ids(delta) or (not delta and choice.get("text")):
                raise StreamError("missing_token_boundary")
            if delta:
                record["events"].append({"at_ns": received, "count": len(delta)})
                ids.extend(delta)
                if len(ids) > row["output_tokens"]:
                    raise StreamError("excess_tokens")
            finish = choice.get("finish_reason")
            if finish is not None:
                if finish not in ("length", "stop"):
                    raise StreamError("finish_reason")
                record["finish"] = finish
        usage = event.get("usage")
        if usage is not None:
            if record["completion_tokens"] is not None or finish is None:
                raise StreamError("unexpected_usage")
            for name in ("prompt_tokens", "completion_tokens"):
                value = usage.get(name)
                if type(value) is not int or value < 0:
                    raise StreamError("bad_usage")
                record[name] = value
            total = record["prompt_tokens"] + record["completion_tokens"]
            if usage.get("total_tokens", total) != total:
                raise StreamError("usage_mismatch")

    record["output_sha256"] = canonical_digest({"token_ids": ids})
    if record["completion_tokens"] is None:
        raise StreamError("missing_usage" if ids or finish else "empty_stream")
    if record["prompt_tokens"] != row["input_tokens"] or record["completion_tokens"] != len(ids):
        raise StreamError("usage_mismatch")
    if not ids:
        raise StreamError("zero_tokens")
    if finish != "length" or len(ids) != row["output_tokens"]:
        raise StreamError("length_mismatch")


async def _request(i, row, digest, start, timeout_ms, semaphore, service, salt, clock):
    arrival = start + row["arrival_ms"] * 1_000_000
    deadline = arrival + timeout_ms * 1_000_000
    record = {
        "ordinal": i, "request_sha256": digest,
        "arrival_ns": arrival, "sent_ns": None, "end_ns": None, "events": [],
        "prompt_tokens": None, "completion_tokens": None, "output_sha256": None,
        "finish": None, "status": "failed", "reason": None,
    }
    try:
        await asyncio.sleep(max(0, arrival - clock()) / 1e9)
    except asyncio.CancelledError:
        return None  # not yet offered
    try:
        async with asyncio.timeout(max(0, deadline - clock()) / 1e9), semaphore:
            now = clock()
            if now >= deadline:
                raise TimeoutError
            record["sent_ns"] = now
            async with aclosing(service.stream(payload(row, salt))) as stream:
                await collect(stream, row, record, clock)
        if clock() >= deadline:
            raise TimeoutError
        record["status"] = "successful"
    except TimeoutError:
        record.update(status="timed_out", reason="deadline")
    except asyncio.CancelledError:
        record["reason"] = "cancelled"
    except StreamError as exc:
        record["reason"] = str(exc)
    except TRANSPORT_ERRORS:
        record["reason"] = "transport_or_protocol"
    record["end_ns"] = clock()
    return record


async def replay(plan, service, run_id, cancel, clock=time.monotonic_ns):
    """Emit one raw window for downstream timing/telemetry, without a judge verdict."""
    salt = run_id if plan["deployment"]["prefix_cache"] == "isolated" else None
    raw = {
        "run_id": run_id, "cache_salt": salt,
        "clock": "time.monotonic_ns" if clock is time.monotonic_ns else "fixture_ns",
        "start_ns": None, "end_ns": None, "started_utc": None,
        "requests": [], "cache_samples": [], "problem": None,
    }
    if cancel.is_set():
        raw["problem"] = "cancelled"
        return raw
    digests = [canonical_digest(row) for row in plan["requests"]]
    try:
        await service.check()
    except TRANSPORT_ERRORS:
        raw["problem"] = "service_preflight"
        return raw

    async def sample(phase):
        try:
            values = await service.metrics()
        except TRANSPORT_ERRORS:
            values = {}
        raw["cache_samples"].append({"phase": phase, "at_ns": clock(), **values})

    async def sampling():
        while True:
            await asyncio.sleep(0.2)
            await sample("during")

    await sample("before")
    if cancel.is_set():
        raw["problem"] = "cancelled"
        return raw
    semaphore = asyncio.Semaphore(plan["concurrency"])
    raw["started_utc"] = datetime.now(timezone.utc).isoformat()
    start = raw["start_ns"] = clock()
    sampler = asyncio.create_task(sampling())
    stop = asyncio.create_task(cancel.wait())
    tasks = [asyncio.create_task(_request(i, row, digests[i], start, plan["timeout_ms"],
                                          semaphore, service, salt, clock))
             for i, row in enumerate(plan["requests"])]
    group = asyncio.gather(*tasks)
    try:
        await asyncio.wait([group, stop], return_when=asyncio.FIRST_COMPLETED)
        if cancel.is_set():
            raw["problem"] = "cancelled"
            for task in tasks:
                task.cancel()
        raw["requests"] = [row for row in await group if row is not None]
        raw["end_ns"] = clock()
    finally:
        for task in (sampler, stop):
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
    if not cancel.is_set():
        await sample("after")
    return raw
