import asyncio
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import tomllib
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


TOOL = "run_a0"


@dataclass(frozen=True)
class Target:
    model: str
    endpoint: str = "https://api.openai.com/v1/responses"
    key_env: str = "OPENAI_API_KEY"
    service_tier: str | None = None
    allowed_response_models: tuple[str, ...] = ()
    strict_model_match: bool = False
    quota_probe_initial_s: float = 60.0
    quota_probe_max_s: float = 3600.0
    quota_probe_multiplier: float = 2.0
    balance_url: str | None = None

    def __post_init__(self):
        validate_probe_policy(self.quota_probe_initial_s, self.quota_probe_max_s, self.quota_probe_multiplier)
        if self.balance_url is not None:
            url = self.balance_url
            if not isinstance(url, str) or any(c.isspace() or not c.isprintable() or c in "\\#" for c in url):
                raise ValueError("Invalid balance_url")
            parts = urlsplit(url)
            if (parts.scheme != "https" or not parts.hostname or parts.username is not None
                    or parts.port == 0 or parts[:2] != urlsplit(self.endpoint)[:2]):
                raise ValueError("Expected balance_url on the provider HTTPS origin")
            object.__setattr__(self, "balance_url", parts.geturl())


def validate_probe_policy(initial, maximum, multiplier):
    if (any(type(v) not in (int, float) or not math.isfinite(v) for v in (initial, maximum, multiplier))
            or not 0 < initial <= maximum or multiplier < 1):
        raise ValueError("Invalid quota probe policy")


def probe_settings(settings, provider):
    return {key: settings.get(key, provider.get(key, default)) for key, default in (
        ("quota_probe_initial_s", 60.0), ("quota_probe_max_s", 3600.0), ("quota_probe_multiplier", 2.0)
    )}



def outage_probe_settings(settings, provider):
    values = {key: settings.get(key, provider.get(key, default)) for key, default in (
        ("outage_freeze", True), ("outage_probe_initial_s", 15.0),
        ("outage_probe_max_s", 300.0), ("outage_probe_multiplier", 2.0),
        ("outage_max_resumes", 8),
    )}
    validate_probe_policy(values["outage_probe_initial_s"], values["outage_probe_max_s"],
                          values["outage_probe_multiplier"])
    if type(values["outage_freeze"]) is not bool:
        raise ValueError("Invalid outage_freeze")
    if type(values["outage_max_resumes"]) is not int or values["outage_max_resumes"] < 0:
        raise ValueError("Invalid outage_max_resumes")
    return values

def load_target(model, config=None):
    """Only an explicit, trusted config can select a custom provider."""
    if config is None:
        if not model or not model.strip():
            raise ValueError("api requires --model or --api-config")
        return Target(model)

    raw = sys.stdin.buffer.read() if config == "-" else Path(config).read_bytes()
    settings = tomllib.loads(raw.decode("utf-8"))
    try:
        provider = settings["model_providers"][settings["model_provider"]]
        base = provider["base_url"]
        wire = provider["wire_api"]
    except (KeyError, TypeError):
        raise ValueError("Missing Responses provider configuration") from None
    if wire != "responses":
        raise ValueError("The A0 driver requires wire_api=responses")
    model = model or settings.get("model")
    tier = settings.get("service_tier")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Missing API model")
    if tier is not None and (not isinstance(tier, str) or not tier.strip()):
        raise ValueError("Invalid service_tier")
    strict = settings.get("strict_model_match", False)
    if type(strict) is not bool:
        raise ValueError("Invalid strict_model_match")
    allowed_response_models = ()
    if "allowed_response_models" in settings:
        entries = settings["allowed_response_models"]
        if (not isinstance(entries, list) or not entries
                or not all(isinstance(s, str) and s.strip() for s in entries)):
            raise ValueError("Invalid allowed_response_models")
        allowed_response_models = tuple(dict.fromkeys([model, *(s.strip() for s in entries)]))
    if not isinstance(base, str) or any(c.isspace() or c in "\\?#" for c in base):
        raise ValueError("Invalid provider base_url")
    parts = urlsplit(base)
    local_http = (parts.scheme == "http" and parts.hostname == "127.0.0.1"
                  and parts.port not in (None, 0))
    if ((parts.scheme != "https" and not local_http) or not parts.hostname
            or parts.username is not None or parts.port == 0):
        raise ValueError("Expected HTTPS or http://127.0.0.1:<port> without credentials")
    outage_probe_settings(settings, provider)
    return Target(model, base.rstrip("/") + "/responses", "MYINFRA_API_KEY", tier, allowed_response_models, strict,
                  balance_url=settings.get("balance_url", provider.get("balance_url")),
                  **probe_settings(settings, provider))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        # Never forward a Bearer token to a redirect target.
        return None


def prepare_request(target):
    key = os.environ.get(target.key_env, "").strip()
    if not key:
        raise RuntimeError(f"{target.key_env} is required on the controller")
    if not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError(f"Invalid {target.key_env}")
    schema = {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    body = {
        "model": target.model, "store": False,
        "input": "Call run_a0 once with no arguments to execute the frozen diagnostic.",
        "tools": [{"type": "function", "name": TOOL, "strict": True,
                   "description": "Run the frozen L40-FRP GPU 0 BF16 diagnostic.",
                   "parameters": schema}],
        "tool_choice": {"type": "function", "name": TOOL},
        "parallel_tool_calls": False,
        "max_output_tokens": 1024,
    }
    if target.service_tier is not None:
        body["service_tier"] = target.service_tier
    return Request(target.endpoint, json.dumps(body).encode(),
                   headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                   method="POST")


def request_call(request):
    try:
        with build_opener(_NoRedirect()).open(request, timeout=45) as response:
            return json.load(response)
    except HTTPError as error:
        error.close()
        raise RuntimeError(f"Responses API returned HTTP {error.code}") from None


def validate_call(response):
    if (not isinstance(response, dict) or response.get("status") != "completed"
            or not isinstance(response.get("id"), str) or not response["id"].strip()
            or not isinstance(response.get("output"), list)
            or not all(isinstance(item, dict) for item in response["output"])):
        raise ValueError("Invalid Responses API completion")
    calls = [item for item in response["output"] if item.get("type") == "function_call"]
    if (len(calls) != 1 or calls[0].get("name") != TOOL
            or not isinstance(calls[0].get("arguments"), str)
            or json.loads(calls[0]["arguments"]) != {}):
        raise ValueError("Responses API did not request the exact A0 tool")
    return response["id"]


async def call_site(command, job_id, request):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(command=command[0], args=command[1:])
    async with stdio_client(params) as (reader, writer):
        async with ClientSession(reader, writer, read_timeout_seconds=145) as client:
            await client.initialize()
            reservation = await client.call_tool("reserve_a0", {})
            receipt = reservation.structured_content
            if (reservation.is_error or not isinstance(receipt, dict)
                    or receipt.get("job_id") != job_id
                    or not isinstance(receipt.get("accepted"), bool)):
                raise RuntimeError("A0 MCP server returned an invalid reservation")
            if not receipt["accepted"]:
                return None

            try:
                session_ref = validate_call(request_call(request))
            except Exception as error:
                # Let the owning MCP session close before reporting the request failure.
                request_failure = error
            else:
                result = await client.call_tool(TOOL, {})
                if result.is_error or not result.structured_content:
                    raise RuntimeError("A0 MCP server returned an error")
                if result.structured_content["job_id"] != job_id:
                    raise RuntimeError("A0 MCP server returned a mismatched attempt")
                return session_ref
    raise request_failure


def run_attempt(command, job_id, request):
    return asyncio.run(call_site(command, job_id, request))
