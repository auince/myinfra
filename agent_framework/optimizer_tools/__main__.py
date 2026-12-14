"""Official MCP Python SDK adapter. One stdio connection per process."""

import argparse
import json
import logging
import os
from threading import Event

import anyio
from mcp import stdio_server, types
from mcp.server import Server

from .service import Service


def make_server(service):
    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[
            types.Tool(name=name, description=spec.description, input_schema=spec.schema,
                       output_schema=spec.output_schema,
                       annotations=types.ToolAnnotations(read_only_hint=not spec.writes,
                                                        idempotent_hint=True,
                                                        destructive_hint=spec.writes),
                       meta={"myinfra.dev/capability": name, "myinfra.dev/operation": spec.operation})
            for name, spec in service.tools.items()
        ])

    async def call_tool(ctx, params):
        stop = Event()
        # The SDK accepts unknown envelope fields. Neither misplaced arguments
        # (e.g. final) nor explicit null substitutes for an argument object.
        fields = ctx.params or {}
        arguments = fields.get("arguments", {})
        if fields.keys() - {"name", "arguments", "_meta"}:
            arguments = None
        try:
            result = await anyio.to_thread.run_sync(
                service.call, params.name, arguments, stop, abandon_on_cancel=True)
        except anyio.get_cancelled_exc_class():
            stop.set()
            raise
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=json.dumps(result, allow_nan=False))],
            structured_content=result, is_error=not result["ok"])

    return Server("myinfra", version="1", on_list_tools=list_tools, on_call_tool=call_tool)


async def serve(config, *, runtime_grant=None, adapters=None, tree_grant=None):
    # Protect protocol stdout even during optional backend imports.
    async with stdio_server() as streams:
        server = make_server(Service(config, runtime_grant=runtime_grant, adapters=adapters,
                                     tree_grant=tree_grant))
        await server.run(*streams, server.create_initialization_options())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    logging.disable(logging.CRITICAL)
    anyio.run(serve, args.config)
