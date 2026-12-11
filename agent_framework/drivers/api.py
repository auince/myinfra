import asyncio
import json
import os
from urllib.request import Request, urlopen


TOOL = "run_a0"


def request_call(model):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is required on the controller")
    schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    body = {
        "model": model, "store": False,
        "input": "Call run_a0 once with no arguments to execute the frozen diagnostic.",
        "tools": [{"type": "function", "name": TOOL, "strict": True,
                   "description": "Run the frozen L40-FRP GPU 0 BF16 diagnostic.",
                   "parameters": schema}],
        "tool_choice": {"type": "function", "name": TOOL},
        "parallel_tool_calls": False,
        "max_output_tokens": 1024,
    }
    request = Request("https://api.openai.com/v1/responses", json.dumps(body).encode(),
                      headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                      method="POST")
    with urlopen(request, timeout=45) as response:
        return json.load(response)


def validate_call(response):
    calls = [item for item in response["output"] if item["type"] == "function_call"]
    if (response["status"] != "completed" or len(calls) != 1 or calls[0]["name"] != TOOL
            or json.loads(calls[0]["arguments"]) != {}):
        raise ValueError("Responses API did not request the exact A0 tool")
    return response["id"]


async def call_site(command, job_id):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=command[0], args=command[1:])
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=145) as client:
            await client.initialize()
            result = await client.call_tool(TOOL, {})
            if result.is_error or not result.structured_content:
                raise RuntimeError("A0 MCP server returned an error")
            if result.structured_content["job_id"] != job_id:
                raise RuntimeError("A0 MCP server returned a mismatched attempt")


def execute(command, job_id, model):
    response_id = validate_call(request_call(model))
    asyncio.run(call_site(command, job_id))
    return response_id
