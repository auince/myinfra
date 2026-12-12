"""Native vLLM completions on an explicitly identified, job-local loopback port."""

import asyncio
from contextlib import asynccontextmanager
import json
import math
import re

from agent_framework.schemas import canonical_digest
from .freeze import MODEL, VERSION, load, require, snapshot


class StreamError(Exception):
    """Only fixed reason codes reach the evidence, never server messages."""


def service_port(target):
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{3,4})", target or "")
    require(match and 1024 <= int(match[1]) <= 65535, "explicit loopback service target")
    return int(match[1])


def bind_service(frozen, target, attestation, model_dir):
    port = service_port(target)
    require(frozen["mode"] == "service" and attestation and model_dir, "service arguments")
    dep = frozen["workload"]["task_profile"]["deployment"]
    expected = {"target": target, "deployment": dep, "exclusive": True, "bwrap": True,
                "worker_start": "spawn", "workload_sha256": frozen["workload_sha256"]}
    require(canonical_digest(load(attestation)) == canonical_digest(expected), "site attestation")
    for key, digest in snapshot(model_dir).items():
        require(dep[key] == digest, key)
    return Service(port, dep["max_model_len"], workload_sha256=frozen["workload_sha256"],
                   attestation_sha256=canonical_digest(expected))


async def _body(reader, headers):
    """Decode HTTP framing before parsing SSE. vLLM may split any UTF-8 or JSON boundary."""
    encoding = headers.get(b"transfer-encoding", b"")
    if encoding:
        if encoding != b"chunked" or b"content-length" in headers:
            raise StreamError("http_framing")
        while True:
            size = int((await reader.readline()).split(b";", 1)[0], 16)
            if size == 0:
                return
            if not 0 < size <= 8 << 20:
                raise StreamError("http_chunk")
            while size:
                part = await reader.read(min(size, 65536))
                if not part:
                    raise StreamError("http_truncated")
                size -= len(part)
                yield part
            if await reader.readexactly(2) != b"\r\n":
                raise StreamError("http_chunk")
    else:
        remaining = int(headers[b"content-length"]) if b"content-length" in headers else None
        while remaining is None or remaining > 0:
            part = await reader.read(min(remaining or 65536, 65536))
            if not part:
                if remaining:
                    raise StreamError("http_truncated")
                return
            if remaining is not None:
                remaining -= len(part)
            yield part


@asynccontextmanager
async def _http(port, path, payload=None):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        method = "POST" if payload is not None else "GET"
        data = json.dumps(payload).encode() if payload is not None else b""
        head = (f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                f"Connection: close\r\nContent-Type: application/json\r\n"
                f"Content-Length: {len(data)}\r\n\r\n")
        writer.write(head.encode() + data)
        await writer.drain()
        status, *lines = (await reader.readuntil(b"\r\n\r\n")).split(b"\r\n")
        if status.split()[1:2] != [b"200"]:
            raise StreamError("http_status")
        headers = {}
        for line in lines:
            if line:
                name, value = line.lower().split(b":", 1)
                headers[name] = value.strip()
        if payload is not None and not headers.get(b"content-type", b"").startswith(b"text/event-stream"):
            raise StreamError("expected_sse")
        yield _body(reader, headers)
    finally:
        writer.close()


async def _get(port, path):
    async with asyncio.timeout(3), _http(port, path) as parts:
        buf = bytearray()
        async for part in parts:
            buf.extend(part)
            if len(buf) > 8 << 20:
                raise StreamError("oversize_response")
        return buf.decode()


async def _events(parts):
    buf = b""
    data = []
    async for part in parts:
        buf += part
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.removesuffix(b"\r")
            if line.startswith(b"data:"):
                data.append(line[5:].lstrip(b" "))
            elif not line and data:
                event = b"\n".join(data)
                data.clear()
                if event == b"[DONE]":
                    return
                yield json.loads(event)
        if len(buf) + sum(map(len, data)) > 8 << 20:
            raise StreamError("oversize_event")
    raise StreamError("missing_done")


METRICS = {
    "vllm:kv_cache_usage_perc": "kv",
    "vllm:prefix_cache_hits_total": "hits",
    "vllm:prefix_cache_queries_total": "queries",
    "vllm:num_preemptions_total": "preemptions",
}


def parse_metrics(text):
    values = {}
    for line in text.splitlines():
        match = re.fullmatch(r"([\w:]+)(\{.*\})?\s+(\S+)(?:\s+\d+)?", line)
        if not match or match[1] not in METRICS:
            continue
        labels = match[2] or ""
        model = re.search(r'\bmodel_name="([^"]*)"', labels)
        if model and model[1] != MODEL:
            continue
        key = METRICS[match[1]]
        try:
            value = float(match[3])
        except ValueError:
            value = math.nan
        if key in values or not math.isfinite(value) or value < 0:
            values[key] = None  # ambiguous series or unusable sample
        elif key == "kv":
            values[key] = value if value <= 1 else None
        else:
            values[key] = int(value) if value.is_integer() else None
    return values


class Service:
    mode = "service"

    def __init__(self, port, context, *, workload_sha256=None, attestation_sha256=None):
        self.port = port
        self.context = context
        self.workload_sha256 = workload_sha256
        self.attestation_sha256 = attestation_sha256

    async def check(self):
        version = json.loads(await _get(self.port, "/version"))
        models = json.loads(await _get(self.port, "/v1/models"))["data"]
        require(version["version"] == VERSION and len(models) == 1 and
                models[0]["id"] == MODEL and models[0]["max_model_len"] == self.context,
                "vLLM service identity")

    async def metrics(self):
        return parse_metrics(await _get(self.port, "/metrics"))

    async def stream(self, payload):
        async with _http(self.port, "/v1/completions", payload) as parts:
            async for event in _events(parts):
                yield event


class Demo:
    """Protocol exercise only. No socket, model, hardware or cache estimates."""
    mode = "demo"
    attestation_sha256 = None

    async def check(self):
        pass

    async def metrics(self):
        return {}

    async def stream(self, payload):
        for i in range(payload["max_tokens"]):
            await asyncio.sleep(0.001)
            finish = "length" if i + 1 == payload["max_tokens"] else None
            yield {"choices": [{"index": 0, "token_ids": [i], "finish_reason": finish}]}
        yield {"choices": [], "usage": {"prompt_tokens": len(payload["prompt"]),
                                        "completion_tokens": payload["max_tokens"]}}
