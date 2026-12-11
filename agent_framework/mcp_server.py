from typing import Literal

from anyio import to_thread
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel


class Ack(BaseModel):
    job_id: str
    status: Literal["succeeded", "failed_retryable", "failed_fatal", "cancelled", "blocked", "running"]


def serve(runner, job_id, driver, stop):
    server = MCPServer("MyInfra")

    @server.tool()
    async def run_a0() -> Ack:
        """Run the fixed, frozen BF16 forward/backward/update probe on L40-FRP GPU 0."""
        try:
            result = await to_thread.run_sync(runner.run, job_id, driver, stop,
                                              abandon_on_cancel=True)
        except BaseException:
            stop.set()
            raise
        return Ack(job_id=result["job_id"], status=result["status"])

    server.run(transport="stdio")
