"""Independent checks for the test-only dual-session CPU host."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from tests.optimizer_acceptance.client import McpStdioClient
from tests.optimizer_acceptance.validators import validate_mcp_call_result


OUTPUTS = ([2, 3], [5, 3], [5, 7], [5, 3], [2, 3])
TOOLS = set("""
    task_status request_status source_status source_list source_read source_search source_diff
    source_apply source_rollback env_build env_verify profile_run check_run bench_run compare_runs
    skills_list skills_read recipe_match recipe_register recipe_feedback kernel_util_analyze
""".split())


class ContractError(ValueError):
    """A failed invariant, safe to include in the public report."""


def require(condition, message):
    if not condition:
        raise ContractError(message)


def field(record, *keys):
    values = [record[key] for key in keys if key in record]
    require(values and all(v == values[0] for v in values), f"missing or conflicting {keys[0]}")
    return values[0]


def identifier(record, key):
    value = record.get(key)
    require(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:@-]{0,159}", value),
            f"invalid {key}")
    return value


def parse_init(data, sandbox):
    require(isinstance(data, dict), "init must return one JSON object")
    root = Path(field(data, "root", "ROOT"))
    require(root.is_absolute() and root.is_dir() and not root.is_symlink()
            and sandbox in root.resolve().parents, "init must create a private attempt under TMPDIR")
    patches = data.get("patches")
    if "patch1" in data or "patch2" in data:
        pair = [data.get("patch1"), data.get("patch2")]
        require("patches" not in data or patches == pair, "conflicting preset patches")
        patches = pair
    require(isinstance(patches, list) and len(patches) == 2
            and all(isinstance(p, str) and p.strip() for p in patches)
            and patches[0] != patches[1], "expected two distinct preset patches")
    return root, patches


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def call(client, name, **args):
    result = client.call_tool(name, args)
    require(not validate_mcp_call_result(result), f"{name}: invalid MCP envelope")
    # Python equality alone treats True and 1 as equal. Compare typed JSON values.
    raw = result.raw_mcp_result
    for item in raw["content"]:
        if item["type"] == "text":
            require(canonical(json.loads(item["text"])) == canonical(raw["structuredContent"]),
                    f"{name}: inconsistent MCP channels")
    return result.envelope


def success(client, name, **args):
    reply = call(client, name, **args)
    require(reply["ok"] is True, f"{name}: expected success")
    return reply["data"]


def snapshot(data):
    repo, = data["repos"]
    require(repo["repo_id"] == "micro", "unexpected repository")
    return dict(revision_id=identifier(data, "revision_id"), repo_id=identifier(repo, "repo_id"),
                commit=identifier(repo, "commit"), tree=identifier(repo, "tree"))


def check_policy(client):
    status = success(client, "task_status")
    require(status["capabilities"]["bench_run"]["available"] is False, "bench_run authorized")
    for item in (status, status.get("progress", {})):
        require(item.get("accepted", False) is False and item.get("formal_measurement", False) is False
                and not item.get("references")
                and item.get("final_review") in (None, False, "pending", "blocked", "invalid", "unavailable"),
                "unexpected formal acceptance")
    return tuple(identifier(status, key) for key in ("task_id", "run_id", "attempt_id"))


def authorized_state(client):
    status = success(client, "task_status")
    for tool in ("env_build", "env_verify"):
        cap = status["capabilities"][tool]
        require(cap["available"] is True and cap["state"] == "authorized", "inactive runtime grant")
    require(status["progress"]["verified"] is True, "verified build lost")
    return status["revision_id"], status["progress"]["build_id"]


def drive(a, b, patches, workload):
    states, rejected, receipts = [], {}, []

    def deny(client, name, request_id, expected=None, **args):
        reply = call(client, name, request_id=request_id, **args)
        require(reply["ok"] is False, f"{request_id}: unexpectedly accepted")
        error = reply["error"]
        require(not expected or error["code"] == expected, f"{request_id}: expected {expected}")
        require(error["retryable"] is False, f"{request_id}: retryable denial")
        rejected[request_id] = error["code"]

    for client in (a, b):
        listing = client.list_tools()
        require(len(listing) == 21 and {tool["name"] for tool in listing} == TOOLS,
                "expected identical 21-tool catalogs")
    identity = check_policy(a)
    require(check_policy(b) == identity, "sessions bound to different attempts")
    for i in range(5):
        writer, reader = (a, b) if i % 2 == 0 else (b, a)
        if i == 0:
            current = snapshot(success(writer, "source_status"))
        else:
            last = states[-1]
            change = dict(expected_revision_id=last["revision_id"], request_id=f"change-{i}")
            if i <= 2:
                changed = success(writer, "source_apply", repo_id=last["repo_id"],
                                  patch=patches[i - 1], **change)
            else:
                changed = success(writer, "source_rollback",
                                  target_revision_id=states[4 - i]["revision_id"], **change)
            current = snapshot(changed)
            require(current["repo_id"] == last["repo_id"], "repository changed")
            if i >= 3:
                require(current["tree"] == states[4 - i]["tree"], "wrong rollback tree")
            deny(reader, "env_verify", f"stale-{i}", "stale_revision",
                 revision_id=last["revision_id"], build_id=last["build_id"])
            deny(writer, "env_verify", f"old-{i}", "unverified_build",
                 revision_id=current["revision_id"], build_id=last["build_id"])

        source = snapshot(success(reader, "source_status"))
        require(source == current, "clients disagree on snapshot")
        revision = current["revision_id"]
        built = success(reader, "env_build", request_id=f"build-{i}", revision_id=revision)
        require(built["revision_id"] == revision, "build revision mismatch")
        current.update(build_id=identifier(built, "build_id"), request_id=f"verify-{i}")
        verify = {key: current[key] for key in ("revision_id", "build_id", "request_id")}
        proof = success(writer, "env_verify", **verify)
        require(proof["verified"] is True and proof["revision_id"] == revision
                and proof["build_id"] == current["build_id"], "verify binding mismatch")
        current["proof_id"] = identifier(proof, "proof_id")
        saved = success(reader, "request_status", request_id=current["request_id"])
        require(saved["tool"] == "env_verify"
                and canonical(saved["receipt"]) == canonical({"ok": True, "data": proof}),
                "other client could not recover the same verification receipt")
        receipts.append(saved["receipt"])
        states.append(current)
        deny(reader, "bench_run", f"bench-{i}", "unavailable", revision_id=revision,
             build_id=current["build_id"], workload_id=workload)

        if i == 0:
            edit = dict(expected_revision_id=revision, repo_id=current["repo_id"])
            # Only change the new numeric literal. Keep the old lines and hunk sizes valid.
            other = re.sub(r"(?m)^(\+(?!\+).*?)\b5\b", r"\g<1>6", patches[0], count=1)
            require(other != patches[0] and other != patches[1], "cannot construct unreviewed patch")
            before = authorized_state(a)
            require(before == (revision, current["build_id"]), "wrong active build before rejection")
            deny(b, "source_apply", "unreviewed", "unavailable", patch=other, **edit)
            require(authorized_state(b) == before and snapshot(success(a, "source_status")) == source,
                    "denied edit changed source, build or grant")
            deny(a, "env_build", "cross-attempt", revision_id=revision, attempt_id="foreign-attempt")
            require(authorized_state(b) == before, "cross-attempt override changed state")

    require(check_policy(a) == check_policy(b) == identity, "attempt changed")
    for key in ("revision_id", "commit", "build_id", "proof_id"):
        require(len({state[key] for state in states}) == 5, f"reused {key}")
    require(len({state["tree"] for state in states}) == 3, "expected three distinct source trees")
    return states, rejected, receipts


def check_modules(root, modules, builds):
    require(set(modules) == {"micro", "micro._value"}, "incomplete loaded modules")
    folders, digests = set(), {}
    for name, module in modules.items():
        relative = Path(module["path"])
        require(not relative.is_absolute() and ".." not in relative.parts, "module path escapes ROOT")
        path = root / relative
        resolved = path.resolve()
        require(resolved == path and root in resolved.parents and path.is_file(),
                "invalid module path or symlink")
        # #44 installs each wheel in its own build-local venv. Source checkouts are ineligible.
        require(re.fullmatch(r"(?:[^/]+/)*runtime/build-[^/]+/venv/lib/python[^/]+/site-packages/micro",
                             relative.parent.as_posix()), "expected isolated load from build venv")
        require(path.name == "__init__.py" if name == "micro"
                else re.fullmatch(r"_value(?:\.[^/]+)?\.so", path.name), "unexpected module file")
        folders.add(relative.parent)
        content = path.read_bytes()
        require(content, "empty module")
        digest = sha256(content).hexdigest()
        require(digest == module["sha256"], f"{name}: SHA-256 mismatch")
        digests[name] = digest
    require(len(folders) == 1 and not folders & builds, "mixed or reused build directories")
    builds.update(folders)
    return digests


def check_events(path, states, rejected, receipts):
    require(path.is_file() and not path.is_symlink(), "missing private events.jsonl")
    lifecycle, denials = [], set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            event = json.loads(line)
            kind = field(event, "event", "kind", "type")
            if kind == "reject":
                key = identifier(event, "request_id")
                require(key in rejected and key not in denials and event["code"] == rejected[key],
                        "unmatched reject")
                if key == "unreviewed":
                    require(len(lifecycle) == 2 and event.get("grant_id") == lifecycle[0][1]["grant_id"],
                            "rejection did not preserve the active grant")
                denials.add(key)
            else:
                lifecycle.append((kind, event))
    require("unreviewed" in denials, "missing patch reject")
    require([kind for kind, _ in lifecycle] == ["grant", "run", "revoke"] * 5,
            "invalid grant/run/revoke order")
    pids, builds, grants = set(), set(), set()
    for i, state in enumerate(states):
        start = 3 * i
        (_, grant), (_, run), (_, revoke) = lifecycle[start:start + 3]
        grant_id = identifier(grant, "grant_id")
        require(grant_id not in grants and grant_id == run["grant_id"] == revoke["grant_id"],
                f"state {i}: grant mismatch")
        grants.add(grant_id)
        for record in (grant, revoke):
            require(record["revision_id"] == state["revision_id"], f"state {i}: grant binding")
            for key in ("commit", "tree"):
                require(key not in record or record[key] == state[key], f"state {i}: grant {key}")
        for key in ("revision_id", "build_id", "proof_id", "request_id"):
            require(run[key] == state[key], f"state {i}: run {key} mismatch")
        pid = run["pid"]
        require(type(pid) is int and pid > 0 and pid not in pids, f"state {i}: invalid or reused PID")
        pids.add(pid)
        receipt = canonical(receipts[i])
        require(canonical(run["receipt"]) == receipt or run["receipt"] == sha256(receipt.encode()).hexdigest(),
                f"state {i}: receipt mismatch")
        digests = check_modules(path.parent, run["modules"], builds)
        output = run["actual"]
        require(output == OUTPUTS[i] and all(type(x) is int for x in output),
                f"state {i}: wrong child output")
        state.update(pid=pid, output=output, grant_id=grant_id, module_sha256=digests)
    return len(denials)


def run_five(script, python, version):
    """Only the host can grant execution. Never inherit caller credentials or remove a host-selected path."""
    report = dict(mode="STDIO_FIVE", version_label=version, harness_label="EXTERNAL_CPU_STDIO",
                  passed=False, accepted=False, formal_measurement=False)
    try:
        interpreter = shutil.which(python)
        require(interpreter, "host interpreter not found")
        command = [os.path.abspath(interpreter), "-I", "-B", str(Path(script).resolve(strict=True))]
        with TemporaryDirectory(prefix="five-") as tmp:
            sandbox = Path(tmp).resolve()
            env = dict(HOME=tmp, TMPDIR=tmp, PATH=os.defpath, LANG="C",
                       GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="")
            init = subprocess.run([*command, "init"], cwd=tmp, env=env, timeout=60,
                                  capture_output=True, check=True)
            data = json.loads(init.stdout)
            if isinstance(data, dict) and data.get("simulated") is True:
                report["harness_label"] = "SIMULATED"
            root, patches = parse_init(data, sandbox)
            root = root.resolve()

            def session(label):
                return McpStdioClient([*command, "serve", label, str(root)], cwd=tmp,
                                      caller=label, env=env, inherit_env=False, timeout_sec=90)

            # Constructor waits for initialize. A owns the service until B has exited.
            with session("A") as a, session("B") as b:
                states, rejected, receipts = drive(a, b, patches, data.get("workload_id", "local"))
            require(a.returncode == b.returncode == 0, "unclean stdio shutdown")
            count = check_events(root / "events.jsonl", states, rejected, receipts)
            report.update(states=states, rejections=rejected, reject_events=count, bench_run="unavailable",
                          tools_per_session=len(TOOLS))
        report["passed"] = True
    except ContractError as exc:
        report["error"] = str(exc)
    except (OSError, subprocess.SubprocessError, RuntimeError, KeyError, IndexError,
            ValueError, TypeError, AttributeError) as exc:
        # Transport exceptions may contain arbitrary server stderr and local paths.
        report["error"] = f"invalid host response or execution failure ({type(exc).__name__})"
    return report
