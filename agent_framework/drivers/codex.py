import json
import os
from pathlib import Path
import subprocess
from uuid import UUID


SCHEMA = Path(__file__).resolve().parents[1] / "schemas" / "a0_ack.json"


def command_for(executable, site_command, resume=None):
    args = [
        executable, "-a", "never", "-s", "read-only", "exec",
        "--ignore-user-config", "--ignore-rules", "--json",
        "--output-schema", str(SCHEMA),
        "-c", 'approval_policy="never"',
        "-c", 'sandbox_mode="read-only"',
        "-c", 'mcp_servers.myinfra.command=' + json.dumps(site_command[0]),
        "-c", 'mcp_servers.myinfra.args=' + json.dumps(site_command[1:]),
        "-c", "mcp_servers.myinfra.required=true",
        "-c", 'mcp_servers.myinfra.enabled_tools=["run_a0"]',
        "-c", 'mcp_servers.myinfra.tools.run_a0.approval_mode="approve"',
        "-c", "mcp_servers.myinfra.tool_timeout_sec=145",
    ]
    if resume:
        args.extend(("resume", str(UUID(resume))))
    return args


def read_session(events, resume):
    observed = resume
    for line in events.splitlines():
        event = json.loads(line)
        if event["type"] in ("thread.started", "session.started"):
            identifier = event.get("thread_id") or event.get("session_id")
            if observed and identifier != observed:
                raise ValueError("Codex returned a different session ID")
            observed = str(UUID(identifier))
    if not observed:
        raise ValueError("Codex returned no session ID")
    return observed


def execute(command, job_id, cwd, executable, run_dir, resume):
    original_events = run_dir / "codex-start.jsonl"
    if resume and (not original_events.is_file() or read_session(original_events.read_text(), None) != resume):
        raise ValueError("Resume requires the original Codex session for this A0 attempt")
    args = command_for(executable, command, resume)
    prompt = (
        f"Run the frozen MyInfra A0 diagnostic for attempt {job_id}. "
        "Call only the myinfra MCP tool run_a0 with no arguments. "
        "Return exactly the tool's job_id and status. Do not run shell commands."
    )
    suffix = "resume" if resume else "start"
    env = {name: os.environ[name] for name in ("HOME", "PATH", "USER", "LOGNAME",
                                             "TMPDIR", "CODEX_HOME", "LANG")
           if name in os.environ}
    errors = run_dir / f"codex-{suffix}.log"
    events = run_dir / f"codex-{suffix}.jsonl"
    with errors.open("wb") as stderr, events.open("wb") as stdout:
        result = subprocess.run([*args, prompt], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                stdout=stdout, stderr=stderr, timeout=210)
    if result.returncode:
        raise RuntimeError(f"Codex exited {result.returncode}. See {errors} and {events}")
    return read_session(events.read_text(), resume)
