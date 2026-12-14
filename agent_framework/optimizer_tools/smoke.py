"""Offline two-client smoke test. Only writes a disposable Git fixture."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from mcp import ClientSession, StdioServerParameters, stdio_client


from .config import trusted_json


CLI = ["-m", "agent_framework.optimizer_tools", "--config"]
ENV = {"LANG": "C", "PATH": "/usr/bin:/bin", "GIT_CONFIG_NOSYSTEM": "1",
       "GIT_CONFIG_GLOBAL": "/dev/null", "CUDA_VISIBLE_DEVICES": ""}
PATCH = "diff --git a/model.py b/model.py\n--- a/model.py\n+++ b/model.py\n@@ -1 +1 @@\n-VALUE = 1\n+VALUE = 2\n"


def check_receipt(raw):
    result = raw["structuredContent"]
    if json.loads(raw["content"][0]["text"]) != result or raw.get("isError", False) == result["ok"]:
        raise AssertionError("MCP receipt mismatch")
    return result


class Wire:
    """An independent JSON-RPC implementation for the handshake-era stdio protocol."""

    def __init__(self, process):
        self.process = process
        self.seq = 0

    async def send(self, method, params, *, notification=False):
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notification:
            self.seq += 1
            message["id"] = self.seq
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        await self.process.stdin.drain()
        return self.seq

    async def rpc(self, method, params):
        seq = await self.send(method, params)
        while True:
            line = await asyncio.wait_for(self.process.stdout.readline(), 60)
            if not line:
                raise RuntimeError("MCP process terminated")
            reply = json.loads(line)
            if reply.get("id") == seq:
                return reply["result"]

    async def call(self, name, **args):
        return check_receipt(await self.rpc("tools/call", {"name": name, "arguments": args}))


@asynccontextmanager
async def wire(path, prefix=CLI):
    process = await asyncio.create_subprocess_exec(
        sys.executable, *prefix, str(path), env={**ENV, "HOME": str(path.parent)},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, limit=4 * 1024**2)
    try:
        client = Wire(process)
        init = await client.rpc("initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                              "clientInfo": {"name": "raw", "version": "1"}})
        if init["serverInfo"]["name"] != "myinfra" or "tools" not in init["capabilities"]:
            raise AssertionError("Invalid MCP handshake")
        await client.send("notifications/initialized", {}, notification=True)
        yield client
    finally:
        process.stdin.close()
        try:
            await asyncio.wait_for(process.wait(), 4)
        except TimeoutError:
            process.kill()
            await process.wait()


@asynccontextmanager
async def clients(path, prefix=CLI):
    params = StdioServerParameters(command=sys.executable, args=[*prefix, str(path)],
                                   env={**ENV, "HOME": str(path.parent)})
    async with stdio_client(params) as streams, ClientSession(*streams) as sdk:
        init = await sdk.initialize()
        async with wire(path, prefix) as raw:
            listing = (await raw.rpc("tools/list", {}))["tools"]
            official = (await sdk.list_tools()).tools
            if init.server_info.name != "myinfra" or listing != [
                    t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in official]:
                raise AssertionError("MCP tools, schemas or annotations differ")

            async def call(name, **args):
                result = await sdk.call_tool(name, args)
                return check_receipt(result.model_dump(mode="json", by_alias=True, exclude_none=True))

            yield call, raw, listing


def fixture(root, runtime):
    repo = root / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", *args],
                                       cwd=repo, env={**ENV, "HOME": str(root)}, text=True).strip()

    git("init", "-q")
    (repo / "model.py").write_text("VALUE = 1\n")
    git("add", "model.py")
    git("-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
    allow = ["task_status", "request_status", "source_status", "source_list", "source_read",
             "source_apply", "source_rollback"]
    if runtime:
        allow.extend(["env_build", "env_verify"])
    config = dict(task_id="smoke", run_id="run1", attempt_id="attempt1",
                  state_dir=str(root / "attempt"), allow_tools=allow,
                  repos={"demo": {"path": str(repo), "commit": git("rev-parse", "HEAD")}},
                  runtime=trusted_json(runtime) if runtime else {})
    path = root / "config.json"
    path.write_text(json.dumps(config))
    path.chmod(0o600)
    return path


async def exercise(path, build, require_source=False):
    async with clients(path) as (sdk, raw, listing):
        status = await sdk("task_status")
        if not status["ok"] or status != await raw.call("task_status"):
            raise AssertionError("Task identity or policy mismatch")
        for call in (sdk, raw.call):
            blocked = await call("bench_run", request_id="x", workload_id="w", revision_id="r", build_id="b")
            if blocked["error"]["code"] != "unavailable":
                raise AssertionError("Expected disabled workload")
            if (await call("task_status", task_id="foreign"))["error"]["code"] != "invalid_arguments":
                raise AssertionError("Accepted foreign task")
        print(f"Both handshakes, {len(listing)} tools, status and negative checks passed.")
        if not status["data"]["capabilities"]["source_status"]["available"]:
            if build or require_source:
                raise RuntimeError("Source module unavailable")
            print("Source backend unavailable. No edit or build exercised.")
            return
        original = (await sdk("source_status"))["data"]["revision_id"]
        request = dict(request_id="edit", expected_revision_id=original, repo_id="demo", patch=PATCH)
        left, right = await asyncio.gather(sdk("source_apply", **request), raw.call("source_apply", **request))
        if not left["ok"] or left != right:
            raise AssertionError("Concurrent write failed or results differ")
        current = left["data"]["revision_id"]
        read = await sdk("source_read", repo_id="demo", revision_id=current, path="model.py")
        if read["data"]["content"].strip() != "VALUE = 2":
            raise AssertionError("Snapshot content mismatch")
        if build:
            for call in (sdk, raw.call):
                for name, extra in (("env_build", {}), ("env_verify", {"build_id": "foreign"})):
                    if status["data"]["capabilities"][name]["available"]:
                        raise AssertionError("JSON must not authorize builds")
                    result = await call(name, request_id=name, revision_id=current, **extra)
                    if result.get("error", {}).get("code") != "unavailable":
                        raise AssertionError("Expected host policy refusal")
            print("JSON alone cannot authorize a build or verification.")
    async with wire(path) as restarted:
        if left != await restarted.call("source_apply", **request):
            raise AssertionError("Restart did not replay original receipt")
        rolled = await restarted.call("source_rollback", request_id="restore",
                                      expected_revision_id=current, target_revision_id=original)
        restored = await restarted.call("source_read", repo_id="demo", path="model.py",
                                        revision_id=rolled["data"]["revision_id"])
        if restored["data"]["content"].strip() != "VALUE = 1":
            raise AssertionError("Restore mismatch")
        print("Managed Git edit, replay after restart and rollback passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-source", action="store_true")
    parser.add_argument("--runtime", type=Path, help="Check that local JSON alone cannot grant runtime authority")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        asyncio.run(exercise(fixture(Path(directory), args.runtime), bool(args.runtime), args.require_source))
