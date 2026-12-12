"""Non-executable, offline task sandbox previews. Real dispatch belongs to SiteRunner."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from .task_policy import requested_devices
from .workspace import Job, SafeParser, checked_engine, load_job, skill_roots


def _mounts(job: Job, engine: str):
    profile = job.profile
    for path in ("/usr", "/bin", "/lib", "/lib64", "/etc/ld.so.cache", "/etc/localtime"):
        yield "--ro-bind-try", path, path
    for path in (profile["conda_env"], profile["cuda_home"], *profile["readonly_paths"],
                 *(repo["path"] for repo in profile["repos"].values())):
        yield "--ro-bind", path, path

    yield "--bind", job.home, job.environment["HOME"]
    for name in skill_roots(engine):
        yield "--ro-bind", job.home / name, Path(job.environment["HOME"]) / name
    yield "--bind", job.tmp, job.environment["TMPDIR"]
    # Default read-only, then opt in only the candidate and output paths.
    yield "--ro-bind", job.ws, job.guest(job.ws)
    for path in (job.build, *job.candidates, job.output, job.ws / "WORK_LOG.md", job.ws / "FINAL.json"):
        yield "--bind", path, job.guest(path)
    for path in (*job.read_only, job.root / "sandbox.env"):
        yield "--ro-bind", path, job.guest(path)


def build_task_sandbox_command(
    task_root, profile, devices, command, *, job_id: str, dry_run=False, gpus=None,
    ipc_mode="isolated", net_mode="none", prep=False, local_tmp=None,
    env_file=None, extra_env=None, check_char_device=True,
) -> dict:
    """Describe a private job. Never serialize the command or accept devices/credentials."""
    if dry_run is not True:
        raise PermissionError("Execution blocked: trusted site projection and lease unavailable")
    if (ipc_mode != "isolated" or net_mode != "none" or prep is not False or devices or
            any(v is not None for v in (local_tmp, env_file, extra_env))):
        raise PermissionError("Untrusted sandbox override")
    if (not isinstance(command, (tuple, list)) or not command or not command[0] or
            any(not isinstance(part, str) or "\x00" in part for part in command)):
        raise ValueError("Invalid payload")
    job = load_job(task_root, job_id, profile)
    engine = checked_engine(job)
    requested = [] if gpus is None else [d["index"] for d in requested_devices(job.profile, gpus)]
    argv = [
        "/usr/bin/bwrap", "--die-with-parent", "--new-session", "--clearenv",
        "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-net",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/var/tmp", "--tmpfs", "/dev/shm",
    ]
    for mode, source, target in _mounts(job, engine):
        argv.extend((mode, str(source), str(target)))
    for key, value in job.environment.items():
        argv.extend(("--setenv", key, value))
    argv.extend(("--chdir", str(job.guest(job.ws)), "--"))
    return {
        "dry_run": True, "executable": False, "lease": None, "requested_indices": requested,
        "job_id": job_id, "site_ref": job.profile["site_ref"], "argv": argv, "env": {},
    }


def _build_cli_parser() -> SafeParser:
    parser = SafeParser(
        description="Preview a local sandbox. Separate payload with -- (payload is never printed).",
        allow_abbrev=False,
    )
    parser.add_argument("task_root")
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--gpus", help="Request only. No device or lease is assigned.")
    parser.add_argument("--ipc", choices=("isolated",), default="isolated")
    parser.add_argument("--net", choices=("none",), default="none")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-query-gpu", action="store_true", help="Always true in preview")
    parser.add_argument("--no-check-char-device", action="store_true", help="Always true in preview")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" not in raw:
        if raw in (["--help"], ["-h"]):
            parser.print_help()
            return 0
        parser.error("Missing --")
    separator = raw.index("--")
    args = parser.parse_args(raw[:separator])
    if not args.dry_run:
        print("Execution blocked. Trusted site projection and lease unavailable.", file=sys.stderr)
        return 2
    try:
        spec = build_task_sandbox_command(
            args.task_root, None, (), raw[separator + 1:], job_id=args.job_id,
            gpus=args.gpus, ipc_mode=args.ipc, net_mode=args.net, dry_run=True,
        )
    except (ValueError, OSError, KeyError, TypeError, IndexError, RuntimeError):
        print("Preview rejected. Check job, policy and payload.", file=sys.stderr)
        return 2
    print(json.dumps(spec, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
