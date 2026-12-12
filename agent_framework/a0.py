"""Controller CLI. Trust only the separately retrieved site ledger for verdicts."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

from .drivers import api, codex
from .store import attempt_id


SSH = ["/usr/bin/ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
       "-o", "StrictHostKeyChecking=yes", "-o", "ControlPath=none",
       "-o", "ForwardAgent=no", "-o", "ClearAllForwardings=yes"]
DEFAULT_PYTHON = "/home/user/miniforge3/envs/myinfra/bin/python"


def site_command(args, action, driver=None):
    command = [args.python, "-B", "-m", "agent_framework.site", action, args.job_id]
    if driver:
        command.extend(("--driver", driver))
    remote = f"cd {shlex.quote(args.deployment)} && exec {shlex.join(command)}"
    return [*SSH, "-p", str(args.port), "--", args.ssh, remote]


def query_site(args, action):
    output = subprocess.check_output(site_command(args, action), text=True, timeout=25)
    return json.loads(output)


def execute(args, driver, *, new_attempt=False):
    print(f"A0 attempt {args.job_id}", file=sys.stderr, flush=True)
    command = site_command(args, "mcp", driver)
    if driver == "api":
        target = api.load_target(args.model, args.api_config)
        if not new_attempt:
            prior = query_site(args, "status")
            if prior is not None:
                if prior["job_id"] != args.job_id or prior["driver"] != driver:
                    raise RuntimeError("A0 attempt belongs to another invocation")
                if prior["status"] != "running":
                    # A ledger replay is not evidence of a new Responses call.
                    return {**prior, "session_ref": None}
        session = api.validate_call(api.request_call(target))
    else:
        run_dir = Path(".a0") / args.job_id
        run_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        if driver == "api":
            api.submit(command, args.job_id)
        else:
            session = codex.execute(command, args.job_id, args.cwd, args.codex, run_dir, args.resume)
    except (Exception, KeyboardInterrupt):
        # A caller-supplied ID can belong to a concurrent invocation.
        if new_attempt:
            try:
                query_site(args, "cancel")
            except (ValueError, OSError, subprocess.SubprocessError):
                pass
        raise
    result = query_site(args, "status")
    if not result or result["job_id"] != args.job_id or result["driver"] != driver:
        raise RuntimeError("No matching trusted site record after the driver completed")
    if result["status"] == "running":
        raise RuntimeError("Driver exited before the site completed the attempt")
    return {**result, "session_ref": session}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("api", "codex", "status", "cancel"))
    parser.add_argument("--ssh", required=True, help="SSH destination with an enrolled host key")
    parser.add_argument("--port", type=int, default=6012)
    parser.add_argument("--deployment", required=True, help="Absolute site path containing agent_framework/")
    parser.add_argument("--python", default=DEFAULT_PYTHON)
    parser.add_argument("--job-id", type=attempt_id)
    parser.add_argument("--model", help="Responses API model ID")
    parser.add_argument("--api-config", metavar="PATH",
                        help="Trusted controller TOML, or - for stdin. Uses MYINFRA_API_KEY")
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--cwd", type=Path, default=Path.cwd())
    parser.add_argument("--resume", help="Resume an A0 Codex session using the original --job-id")
    args = parser.parse_args()
    if args.api_config is not None and args.action != "api":
        parser.error("--api-config requires api")
    if args.action == "api" and not (args.model or args.api_config):
        parser.error("api requires --model or --api-config")
    if args.resume and (args.action != "codex" or not args.job_id):
        parser.error("--resume requires codex and the original --job-id")
    new_attempt = not args.job_id
    if new_attempt:
        if args.action in ("status", "cancel"):
            parser.error("status and cancel require --job-id")
        args.job_id = str(uuid4())
    try:
        if args.action in ("status", "cancel"):
            result = query_site(args, args.action)
        else:
            result = execute(args, args.action, new_attempt=new_attempt)
    except (Exception, KeyboardInterrupt) as failure:
        print(f"{type(failure).__name__}: {failure}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(result is None or
               (args.action in ("api", "codex") and result["status"] != "succeeded"))


if __name__ == "__main__":
    raise SystemExit(main())
