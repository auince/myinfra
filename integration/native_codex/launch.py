"""Disposable client scope for the profile-search card, with an independent attempt journal."""

import json
from pathlib import Path
import shutil


def prepare(scope, tree):
    scope.mkdir(mode=0o700)
    for name in ("home", "tmp", "codex", "work", "state", "skills"):
        (scope / name).mkdir(mode=0o700)
    package = "agent_framework"
    dest = scope / package
    dest.mkdir()
    for name in ("schemas", "optimizer_tools"):
        shutil.copytree(tree / package / name, dest / name)
    (dest / "harness").mkdir()
    for name in ("__init__.py", "skills_loader.py", "site.py", "store.py",
                 "harness/integrity.py", "harness/sandbox.py"):
        shutil.copyfile(tree / package / name, dest / name)
    shutil.copyfile(tree / "skills/index.json", scope / "skills/index.json")
    shutil.copyfile(Path(__file__).with_name("service.py"), scope / "service.py")
    attempt = dict(task_id="cold", run_id="run", attempt_id="first",
                   allow_tools=["skills_list", "skills_read"], state_dir=str(scope / "state"))
    path = scope / "attempt.json"
    path.touch(mode=0o600)
    path.write_text(json.dumps(attempt))

    card = "skills/tiered-profiling/SKILL.md"
    (scope / card).parent.mkdir()
    shutil.copyfile(tree / card, scope / card)


def configuration(scope, py, port):
    disable = """api_key_model_discovery apps auth_elicitation browser_use code_mode
    code_mode_host computer_use daemon_auto_start daemon_updates enable_request_compression
    goals hooks image_generation in_app_browser in_app_updates mcp_connection_sharing
    mcp_lazy_stdio_startup multi_agent plugins remote_plugin shell_snapshot shell_tool
    skill_mcp_dependency_install sleep_tool system_proxy_fallback unified_exec view_image
    workspace_dependencies"""
    flags = "\n".join(f"{key} = false" for key in disable.split())
    config = f"""model = "offline-test"
model_provider = "fixture"
sandbox_mode = "read-only"
approval_policy = "never"
web_search = "disabled"
check_for_update_on_startup = false
cli_auth_credentials_store = "file"
mcp_oauth_credentials_store = "file"
[analytics]
enabled = false
[feedback]
enabled = false
[features]
{flags}
[model_providers.fixture]
name = "fixture"
base_url = "http://127.0.0.1:{port}/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
request_max_retries = 0
stream_max_retries = 0
[mcp_servers.myinfra]
command = {json.dumps(str(py))}
args = ["-IBS", "service.py"]
cwd = {json.dumps(str(scope))}
enabled_tools = ["skills_list", "skills_read"]
default_tools_approval_mode = "approve"
required = true
startup_timeout_sec = 10
tool_timeout_sec = 10
"""
    return config


def configure(scope, py, port):
    (scope / "codex/config.toml").write_text(configuration(scope, py, port))
