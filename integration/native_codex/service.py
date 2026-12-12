"""The pinned stdio service, limited to a single synthetic task. Never log payloads."""

import asyncio
from importlib.metadata import version
import logging
import os
from pathlib import Path
import sys


def mark(event):
    with Path("state/observer").open("a") as stream:
        print(event, file=stream)


class Observed:
    def __init__(self, service):
        self.service = service

    def call(self, name, arguments, stop):
        mark("tool")
        return self.service.call(name, arguments, stop)


async def serve():
    os.umask(0o077)
    root = Path(__file__).resolve().parent
    os.chdir(root)
    mark("child")
    logging.disable(logging.CRITICAL)
    os.environ.clear()
    os.environ.update(HOME=str(root / "home"), TMPDIR=str(root / "tmp"), LANG="C")
    sys.path[:0] = [str(root), str(Path(sys.executable).parents[1] / "venv/lib/python3.11/site-packages")]
    if version("mcp") != "2.3.0":
        raise RuntimeError("SDK")

    from mcp import stdio_server
    from agent_framework.optimizer_tools.__main__ import make_server
    from agent_framework.optimizer_tools.evaluation import Adapters
    from agent_framework.optimizer_tools.service import Service
    from agent_framework.skills_loader import SkillContext, SkillGrant, SkillsBackend

    context = SkillContext("cold", "offline", "local", "development")
    grant = SkillGrant(context, frozenset({"tiered-profiling"}))
    backend = SkillsBackend(root / "skills", context, lambda: grant)
    service = Service(root / "attempt.json", adapters=Adapters(skills=backend))
    if service.problem or service.config["task_id"] != context.task_id:
        raise RuntimeError("service binding")
    async with stdio_server() as streams:
        server = make_server(Observed(service))
        mark("stdio")
        await server.run(*streams, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(serve())
