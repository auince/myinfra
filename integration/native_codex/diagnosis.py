"""macOS startup diagnostics. No preferences, account records or raw log output."""

import json
import subprocess
import tomllib

from . import isolation, launch


def explicit_command(prefix, scope, py, port):
    """Use the controller's explicit flags with only the temporary task configuration."""
    args = [*prefix, "-a", "never", "-s", "read-only", "-C", str(scope / "work"),
            "exec", "--strict-config", "--ignore-user-config", "--ignore-rules",
            "--skip-git-repo-check", "--json"]

    def append(key, value):
        if isinstance(value, dict):
            for field, item in value.items():
                append(f"{key}.{field}", item)
        else:
            args.extend(["-c", f"{key}={json.dumps(value)}"])

    config = tomllib.loads(launch.configuration(scope, py, port))
    for key, value in config.items():
        append(key, value)
    return [*args, "Inspect the offline method catalog."]


# Match kernel denials only. These are event suffixes, never paths opened by this program.
DENIALS = {
    "directory_lookup": "mach-lookup com.apple.system.opendirectoryd.libinfo",
    "account_read": "file-read-data /private/etc/passwd",
    "account_stat": "file-read-metadata /private/etc/passwd",
}


def predicate(pid):
    isolation.require(type(pid) is int and pid > 0, "invalid process")
    suffixes = " OR ".join(f'eventMessage ENDSWITH "{v}"' for v in DENIALS.values())
    return (f'process == "kernel" AND eventMessage BEGINSWITH "Sandbox: codex({pid}) deny" '
            f'AND ({suffixes})')


def summary(lines, pid):
    counts = dict.fromkeys(DENIALS, 0)
    for line in lines:
        entry = json.loads(line)
        if not isinstance(entry, dict):
            continue
        message = entry.get("eventMessage", "")
        if not isinstance(message, str) or not message.startswith(f"Sandbox: codex({pid}) deny"):
            continue
        for key, suffix in DENIALS.items():
            if message.endswith(suffix):
                counts[key] += 1
    return counts if any(counts.values()) else None


def denials(pid, start, end, scope):
    """After the child exits, count only its own denials. Never enlarge the query on failure."""
    try:
        raw = subprocess.run(
            ["/usr/bin/log", "show", "--start", f"@{int(start)}", "--end", f"@{int(end) + 1}",
             "--style", "ndjson", "--predicate", predicate(pid)],
            env=isolation.environment(scope), cwd=scope / "work", stdin=subprocess.DEVNULL,
            capture_output=True, timeout=15, check=True).stdout
        return summary(raw.splitlines(), pid)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
