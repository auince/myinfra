"""Compare controller-supplied MCP captures. No transport, execution or approval."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Callable

from .local import _INPUTS


@dataclass(frozen=True, repr=False)
class Capture:
    """Local audit inputs, not a service API. Calls are tools/call (params, result) pairs."""

    stdio: dict
    tools_list: dict
    calls: tuple[tuple[dict, dict], ...]


def unavailable(message: str) -> dict:
    return {"ok": False, "error": {"code": "unavailable", "message": message, "retryable": False}}


def _require(condition):
    if not condition:
        raise ValueError


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _object_id(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", value)


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _catalog(result):
    # Compare complete descriptors, including annotations and extensions, by name.
    _require(result.get("nextCursor") is None and isinstance(result["tools"], list))
    tools = {}
    for tool in result["tools"]:
        name = tool["name"]
        _require(_text(name) and name not in tools and isinstance(tool["inputSchema"], dict))
        tools[name] = tool
    return {**result, "tools": tools}


def _envelope(result):
    body = result["structuredContent"]
    text, = result["content"]
    _require(isinstance(result.get("isError", False), bool))
    _require(text["type"] == "text" and _json(json.loads(text["text"])) == _json(body))
    if body["ok"] is True:
        _require("error" not in body and result.get("isError", False) is False
                 and isinstance(body["data"], dict))
    else:
        error = body["error"]
        _require(body["ok"] is False and "data" not in body
                 and _text(error["code"]) and _text(error["message"])
                 and isinstance(error["retryable"], bool))
    return body


def _calls(capture, tools, identity, source, build_id):
    # One frozen snapshot per check. Even matching successful calls confer no authority.
    statuses = {}
    replay = []
    for params, result in capture.calls:
        name, args = params["name"], params["arguments"]
        _require(name in tools and isinstance(args, dict))
        body = _envelope(result)
        if name in ("task_status", "source_status"):
            _require(not args and name not in statuses and body["ok"])
            statuses[name] = body["data"]
        for fields in (args, body.get("data", {})):
            _require(all(fields.get(key, value) == value for key, value in identity.items()))
            if "revision_id" in fields:
                _require(fields["revision_id"] == source["revision_id"])
            if "build_id" in fields:
                _require(_text(build_id) and fields["build_id"] == build_id)
        replay.append((params, body, result.get("isError", False)))
    task = statuses["task_status"]
    _require(identity.items() <= task.items())
    _require(task["revision_id"] == source["revision_id"])
    _require(_json(statuses["source_status"]) == _json(source))
    return _json(replay), len(replay)


def check_connections(*, context: dict | None, source: dict | None, build_id: str | None,
                      compose: Callable[[dict], Capture] | None,
                      api: Capture | None, codex: Capture | None) -> dict:
    """Check two independently captured views against the one trusted composition."""
    if not callable(compose) or api is None or codex is None:
        return unavailable("Missing service or client observations")
    if not isinstance(context, dict) or not isinstance(source, dict):
        return unavailable("Missing trusted context or snapshot")
    stage = "trusted context"
    try:
        # The blind comparison has no learned library, prior matches or cache hand-off.
        _require(context.keys() <= _INPUTS | {"runtime"})
        identity = {key: context[key] for key in ("task_id", "run_id", "attempt_id")}
        _require(all(map(_text, identity.values())) and _text(context["state_dir"]))
        state = Path(context["state_dir"])
        _require(state.is_absolute() and not state.is_symlink() and state.is_dir()
                 and os.access(state, os.W_OK | os.X_OK))
        _require(isinstance(context["repos"], dict) and context["repos"]
                 and isinstance(context.get("runtime", {}), dict))
        for repo_id, repo in context["repos"].items():
            _require(_text(repo_id) and _text(repo["path"]) and Path(repo["path"]).is_absolute()
                     and _object_id(repo["commit"]))
        stage = "trusted snapshot"
        _require(_text(source["revision_id"]) and isinstance(source["repos"], list))
        _require(len(source["repos"]) == len(context["repos"]))
        _require({repo["repo_id"] for repo in source["repos"]} == set(context["repos"]))
        for repo in source["repos"]:
            _require(_object_id(repo["commit"]) and _object_id(repo["tree"]) and "path" not in repo)

        stage = "service composition"
        reference = compose(context)
        _require(reference is not api and reference is not codex and api is not codex)
        stage = "stdio binding"
        binding = reference.stdio
        _require(set(binding) == {"command", "args"} and _text(binding["command"]))
        _require(isinstance(binding["args"], list) and all(isinstance(a, str) for a in binding["args"]))
        _require(api.stdio == binding and codex.stdio == binding)

        clients = (("API", api), ("Codex", codex))
        stage = "service tools/list"
        catalog = _catalog(reference.tools_list)
        for label, client in clients:
            stage = f"{label} tools/list"
            _require(_json(_catalog(client.tools_list)) == _json(catalog))
        tools = catalog["tools"]
        stage = "service tools/call and task, revision, build binding"
        expected, count = _calls(reference, tools, identity, source, build_id)
        for label, client in clients:
            stage = f"{label} tools/call and task, revision, build binding"
            actual, _ = _calls(client, tools, identity, source, build_id)
            _require(actual == expected)
    except Exception:
        # Configuration, paths, MCP messages and third-party exceptions are private.
        return unavailable(f"Cannot verify {stage}")
    return {"ok": True, "data": {"scope": "capture_parity_only", "tool_count": len(tools),
                                 "call_count": count}}
