"""Pluggable client adapters for optimizer acceptance testing.

Supports:
- McpStdioClient: JSON-RPC 2.0 over stdio subprocess (newline-delimited or
  Content-Length framed MCP responses).
- BackendCallClient: direct wrapper around Python create_backend(context).
- CallableToolClient: wrapper for in-process / fault-injection test doubles.
"""

from __future__ import annotations

import collections
import inspect
import json
import os
import queue
import shlex
import subprocess
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Union


@dataclass(frozen=True)
class ToolCallResult:
    """Normalized result from calling one optimizer tool."""

    tool_name: str
    arguments: Dict[str, Any]
    caller: str
    envelope: Dict[str, Any]
    raw_mcp_result: Optional[Dict[str, Any]]
    transport: str


class OptimizerClient(ABC):
    """Abstract interface for invoking the optimizer tool surface."""

    def __init__(self, caller: str = "api_agent", transport: str = "abstract") -> None:
        self.caller = caller
        self.transport = transport

    @abstractmethod
    def list_tools(self) -> List[Dict[str, Any]]:
        """Return the tool schema list exposed by the target service."""

    @abstractmethod
    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        caller: Optional[str] = None,
    ) -> ToolCallResult:
        """Invoke a tool and return a normalized ToolCallResult."""

    def close(self) -> None:
        """Release any underlying transport resources."""

    def __enter__(self) -> "OptimizerClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class McpStdioClient(OptimizerClient):
    """JSON-RPC 2.0 MCP client communicating with a server over stdio pipes."""

    def __init__(
        self,
        command: Union[str, Sequence[str]],
        *,
        cwd: Optional[str] = None,
        env: Optional[Dict[str, str]] = None,
        inherit_env: bool = True,
        caller: str = "api_agent",
        timeout_sec: float = 20.0,
        pass_caller_in_arguments: bool = False,
    ) -> None:
        super().__init__(caller=caller, transport="mcp_stdio")
        if isinstance(command, str):
            argv = shlex.split(command)
        else:
            argv = list(command)
        if not argv:
            raise ValueError("McpStdioClient requires a non-empty command")
        self._argv = argv
        self._timeout_sec = float(timeout_sec)
        self._pass_caller_in_arguments = bool(pass_caller_in_arguments)
        self._next_id = 1
        self._io_lock = threading.Lock()
        self._responses: "queue.Queue[Any]" = queue.Queue()
        self._stderr_lines: Deque[str] = collections.deque(maxlen=200)
        self._closed = False

        merged_env = os.environ.copy() if inherit_env else {}
        if env:
            merged_env.update(env)
        merged_env.setdefault("PYTHONDONTWRITEBYTECODE", "1")

        self._proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=merged_env,
            bufsize=0,
        )

        self._stdout_thread = threading.Thread(
            target=self._read_stdout_loop,
            name=f"mcp-stdout-{caller}",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr_loop,
            name=f"mcp-stderr-{caller}",
            daemon=True,
        )
        self._stdout_thread.start()
        self._stderr_thread.start()

        try:
            self._initialize()
        except Exception:
            self.close()
            raise

    @property
    def stderr_tail(self) -> List[str]:
        """Return captured stderr tail lines for diagnostics."""
        return list(self._stderr_lines)

    @property
    def returncode(self) -> Optional[int]:
        """Exit status after closing a stdio session."""
        return self._proc.poll()

    def _read_exact(self, stream: Any, nbytes: int) -> bytes:
        chunks: List[bytes] = []
        remaining = nbytes
        while remaining > 0:
            chunk = stream.read(remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    def _read_stdout_loop(self) -> None:
        stream = self._proc.stdout
        if stream is None:
            self._responses.put(EOFError("MCP stdout pipe unavailable"))
            return
        try:
            while True:
                line = stream.readline()
                if not line:
                    self._responses.put(EOFError("MCP server closed stdout"))
                    return
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.lower().startswith(b"content-length:"):
                    try:
                        length = int(stripped.split(b":", 1)[1].strip())
                    except ValueError as exc:
                        self._responses.put(exc)
                        return
                    while True:
                        hdr = stream.readline()
                        if not hdr:
                            self._responses.put(EOFError("Truncated Content-Length headers"))
                            return
                        if hdr in (b"\r\n", b"\n"):
                            break
                    body = self._read_exact(stream, length)
                    if len(body) != length:
                        self._responses.put(EOFError("Truncated Content-Length body"))
                        return
                    payload = json.loads(body.decode("utf-8"))
                else:
                    payload = json.loads(stripped.decode("utf-8"))
                self._responses.put(payload)
        except Exception as exc:
            self._responses.put(exc)

    def _read_stderr_loop(self) -> None:
        stream = self._proc.stderr
        if stream is None:
            return
        try:
            for raw_line in iter(stream.readline, b""):
                text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                self._stderr_lines.append(text)
        except Exception:
            pass

    def _write_message(self, msg: Dict[str, Any]) -> None:
        if self._closed or self._proc.stdin is None:
            raise RuntimeError("MCP stdio client is closed")
        encoded = (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        self._proc.stdin.write(encoded)
        self._proc.stdin.flush()

    def _request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._io_lock:
            req_id = self._next_id
            self._next_id += 1
            request_obj: Dict[str, Any] = {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": method,
            }
            if params is not None:
                request_obj["params"] = params
            self._write_message(request_obj)

            while True:
                try:
                    msg = self._responses.get(timeout=self._timeout_sec)
                except queue.Empty as exc:
                    stderr_ctx = "\n".join(self._stderr_lines)
                    raise TimeoutError(
                        f"Timed out waiting for MCP response to {method} (id={req_id}). "
                        f"stderr tail:\n{stderr_ctx}"
                    ) from exc

                if isinstance(msg, Exception):
                    stderr_ctx = "\n".join(self._stderr_lines)
                    raise RuntimeError(
                        f"MCP transport error during {method}: {msg}. stderr tail:\n{stderr_ctx}"
                    ) from msg

                if not isinstance(msg, dict):
                    continue
                if "id" not in msg:
                    # Server-initiated notification; ignore while awaiting response.
                    continue
                if msg.get("id") != req_id:
                    continue
                return msg

    def _notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        with self._io_lock:
            msg: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
            if params is not None:
                msg["params"] = params
            self._write_message(msg)

    def _initialize(self) -> None:
        resp = self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": self.caller, "version": "1.0.0"},
            },
        )
        if "error" in resp:
            raise RuntimeError(f"MCP initialize failed: {resp['error']}")
        result = resp.get("result")
        if not isinstance(result, dict) or not result.get("protocolVersion"):
            raise RuntimeError("Missing MCP initialization result")
        self._notify("notifications/initialized", {})

    def list_tools(self) -> List[Dict[str, Any]]:
        resp = self._request("tools/list", {})
        if "error" in resp:
            raise RuntimeError(f"MCP tools/list failed: {resp['error']}")
        result = resp.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("tools"), list):
            raise RuntimeError(f"Invalid MCP tools/list response: {resp}")
        return list(result["tools"])

    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        caller: Optional[str] = None,
    ) -> ToolCallResult:
        eff_caller = caller or self.caller
        args = dict(arguments or {})
        if self._pass_caller_in_arguments and "caller" not in args:
            args["caller"] = eff_caller

        resp = self._request(
            "tools/call",
            {
                "name": name,
                "arguments": args,
                "_meta": {"caller": eff_caller},
            },
        )
        if "error" in resp:
            err = resp["error"]
            envelope = {
                "ok": False,
                "error": {
                    "code": str(err.get("code", "mcp_protocol_error")),
                    "message": str(err.get("message", "MCP protocol error")),
                    "retryable": False,
                },
            }
            return ToolCallResult(
                tool_name=name,
                arguments=args,
                caller=eff_caller,
                envelope=envelope,
                raw_mcp_result={"jsonrpc_error": err},
                transport=self.transport,
            )

        raw_result = resp.get("result")
        if not isinstance(raw_result, dict):
            raw_result = {}

        envelope: Dict[str, Any] = {}
        structured = raw_result.get("structuredContent")
        if isinstance(structured, dict):
            envelope = structured
        else:
            content = raw_result.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        try:
                            parsed = json.loads(str(item.get("text", "")))
                            if isinstance(parsed, dict):
                                envelope = parsed
                                break
                        except Exception:
                            pass

        return ToolCallResult(
            tool_name=name,
            arguments=args,
            caller=eff_caller,
            envelope=envelope,
            raw_mcp_result=raw_result,
            transport=self.transport,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        for stream in (proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        self._stdout_thread.join(timeout=1.0)
        self._stderr_thread.join(timeout=1.0)


class BackendCallClient(OptimizerClient):
    """In-process adapter wrapping any create_backend(context) instance."""

    def __init__(
        self,
        backend: Any,
        *,
        caller: str = "api_agent",
        tool_schemas: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        super().__init__(caller=caller, transport="backend_call")
        self._backend = backend
        self._tool_schemas = list(tool_schemas) if tool_schemas is not None else None
        sig = inspect.signature(backend.call)
        self._accepts_caller = (
            "caller" in sig.parameters
            or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        )

    def list_tools(self) -> List[Dict[str, Any]]:
        if self._tool_schemas is not None:
            return list(self._tool_schemas)
        list_fn = getattr(self._backend, "list_tools", None)
        if callable(list_fn):
            sig = inspect.signature(list_fn)
            if "caller" in sig.parameters:
                return list(list_fn(caller=self.caller))
            return list(list_fn())
        raise AttributeError("Backend has neither list_tools() nor supplied tool_schemas")

    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        caller: Optional[str] = None,
    ) -> ToolCallResult:
        eff_caller = caller or self.caller
        args = dict(arguments or {})
        if self._accepts_caller:
            envelope = self._backend.call(name, args, caller=eff_caller)
        else:
            envelope = self._backend.call(name, args)
        return ToolCallResult(
            tool_name=name,
            arguments=args,
            caller=eff_caller,
            envelope=envelope if isinstance(envelope, dict) else {},
            raw_mcp_result=None,
            transport=self.transport,
        )


class CallableToolClient(OptimizerClient):
    """Lightweight callable-based client for fault-injection and negative testing."""

    def __init__(
        self,
        list_tools_fn: Callable[[], List[Dict[str, Any]]],
        call_tool_fn: Callable[[str, Dict[str, Any], str], Any],
        *,
        caller: str = "api_agent",
        transport: str = "callable",
    ) -> None:
        super().__init__(caller=caller, transport=transport)
        self._list_tools_fn = list_tools_fn
        self._call_tool_fn = call_tool_fn

    def list_tools(self) -> List[Dict[str, Any]]:
        return list(self._list_tools_fn())

    def call_tool(
        self,
        name: str,
        arguments: Optional[Dict[str, Any]] = None,
        caller: Optional[str] = None,
    ) -> ToolCallResult:
        eff_caller = caller or self.caller
        args = dict(arguments or {})
        raw = self._call_tool_fn(name, args, eff_caller)
        if isinstance(raw, ToolCallResult):
            return raw
        if isinstance(raw, dict) and ("structuredContent" in raw or "content" in raw):
            envelope = raw.get("structuredContent") if isinstance(raw.get("structuredContent"), dict) else {}
            if not envelope and isinstance(raw.get("content"), list):
                for item in raw["content"]:
                    if isinstance(item, dict) and item.get("type") == "text":
                        try:
                            parsed = json.loads(str(item.get("text", "")))
                            if isinstance(parsed, dict):
                                envelope = parsed
                                break
                        except Exception:
                            pass
            return ToolCallResult(
                tool_name=name,
                arguments=args,
                caller=eff_caller,
                envelope=envelope,
                raw_mcp_result=raw,
                transport=self.transport,
            )
        return ToolCallResult(
            tool_name=name,
            arguments=args,
            caller=eff_caller,
            envelope=raw if isinstance(raw, dict) else {},
            raw_mcp_result=None,
            transport=self.transport,
        )
