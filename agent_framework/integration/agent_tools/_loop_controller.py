"""One owner, one private controller child and its direct local MCP transport."""

import asyncio
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys

from ._shared import ROOT, require


def endpoint(work):
    return work / "api.sock"


def transport(work):
    # #31 spawns the proxy from a fixed package with an empty environment.
    return dict(command="/usr/bin/env", args=[
        "-i", "-C", str(ROOT), "PATH=" + os.defpath, "LANG=C", sys.executable,
        "-EsB", "-m", "agent_framework.integration.agent_tools._loop_proxy", str(endpoint(work))])


def _direct_child(sock, pid):
    if sys.platform == "linux":
        peer, uid, _ = struct.unpack("3i", sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        return (uid == os.geteuid()
                and int(Path(f"/proc/{peer}/stat").read_text().rsplit(")", 1)[1].split()[1]) == pid)
    if sys.platform == "darwin":
        peer = sock.getsockopt(0, 2)  # SOL_LOCAL, LOCAL_PEERPID
        line = subprocess.check_output(["/bin/ps", "-o", "ppid=,uid=", "-p", str(peer)],
                                       env={"PATH": os.defpath}, timeout=3)
        return list(map(int, line.split())) == [pid, os.geteuid()]
    return False


class Wire:
    """Observe only if the offline test has installed its in-memory verifier."""

    def __init__(self, reader, writer, session, observe):
        self.reader = reader
        self.writer = writer
        self.session = session
        self.observe = observe

    async def __aiter__(self):
        async for line in self.reader:
            require(not self.session.channel_closed.is_set(), "disconnected")
            self.session.check_access()
            if self.observe:
                self.observe("in", json.loads(line))
            yield line.decode()

    async def write(self, text):
        self.session.check_access()
        self.session.capture()
        if self.observe:
            self.observe("out", json.loads(text))
        self.writer.write(text.encode())

    async def flush(self):
        await self.writer.drain()


async def invoke(host, command, *, payload=None, observe=None, stopping):
    """Keep the tree and grants in the owner, even across controller reconnects."""
    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server

    handlers = []
    path = endpoint(host.work)
    process = None
    connected = False

    async def handle(reader, writer):
        nonlocal connected
        try:
            if (connected or process is None or process.returncode is not None
                    or not _direct_child(writer.get_extra_info("socket"), process.pid)):
                return
            connected = True
            host.check_access()
            server = make_server(host.service)
            stream = Wire(reader, writer, host, observe)
            async with stdio_server(stdin=stream, stdout=stream) as streams:
                await server.run(*streams, server.create_initialization_options())
        finally:
            writer.close()
            await writer.wait_closed()

    def accept(reader, writer):
        handlers.append(asyncio.create_task(handle(reader, writer)))

    host.check_access()
    require(not stopping.is_set() and not os.path.lexists(path), "busy")
    server = await asyncio.start_unix_server(accept, path=path, limit=2**20)
    try:
        process = await asyncio.create_subprocess_exec(
            # Only the real controller inherits its dedicated owner launch environment.
            # The stdio relay starts behind env -i. The site runs separately.
            *command, cwd=ROOT / "agents/api-optimizer", env=None if payload is None else {
                "HOME": str(host.work), "TMPDIR": str(host.work), "PATH": os.defpath, "LANG": "C"},
            stdin=asyncio.subprocess.PIPE if payload is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        done = asyncio.create_task(process.communicate(payload))
        deadline = asyncio.get_running_loop().time() + host.task["budget"]["wall_ms"] / 1000 + 30
        while not done.done():
            await asyncio.wait([done], timeout=0.25)
            if stopping.is_set() or asyncio.get_running_loop().time() >= deadline:
                raise RuntimeError("stop")
            host.check_access()
            if host.runtime.errors or host.tree.unresolved():
                raise RuntimeError("reconciliation required")
            host.capture()
        raw, _ = done.result()
        require(process.returncode in (0, 1), "controller failed")
        return json.loads(raw)
    except BaseException:
        # Close admission before draining. For an operator stop or lost
        # permission the durable stop must precede revocation instead.
        server.close()
        if not stopping.is_set() and not host.lost_access.is_set():
            host.channel_closed.set()
            if process is not None and process.returncode is None:
                process.terminate()
        host.disconnect(stopping)
        raise
    finally:
        server.close()
        await server.wait_closed()
        path.unlink(missing_ok=True)
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=10)
            except TimeoutError:
                process.kill()
                await process.wait()
        if handlers:
            await asyncio.wait_for(asyncio.gather(*handlers), timeout=5)
