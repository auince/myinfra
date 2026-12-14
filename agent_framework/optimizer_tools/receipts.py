"""Only publish v1 data. Never reflect backend exceptions, paths or diagnostics."""

import json
import re

from .registry import MESSAGES, valid_id, valid_path


def failure(code, message=None):
    return {"ok": False, "error": {"code": code, "message": message or MESSAGES[code],
                                   "retryable": code == "busy"}}


def success(**data):
    return {"ok": True, "data": data}


def _identifier(value):
    if not valid_id(value):
        raise ValueError
    return value


def _snapshot(data, repos):
    public = []
    for repo in data["repos"]:
        if any(not re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", repo[k]) for k in ("commit", "tree")):
            raise ValueError
        public.append({k: repo[k] for k in ("repo_id", "commit", "tree")})
    if len(public) != len(repos) or {r["repo_id"] for r in public} != repos.keys():
        raise ValueError
    return success(revision_id=_identifier(data["revision_id"]), repos=public)


def _listing(data):
    for key in ("entries", "paths", "files"):
        if key not in data:
            continue
        if not isinstance(data[key], list):
            raise ValueError
        entries = []
        for entry in data[key]:
            if valid_path(entry):
                entries.append(entry)
            elif isinstance(entry, dict):
                item = {k: entry[k] for k in ("name", "path") if k in entry}
                if not item or not all(map(valid_path, item.values())):
                    raise ValueError
                for field in ("type", "kind"):
                    if entry.get(field) in ("file", "directory", "dir", "tree", "blob", "symlink"):
                        item[field] = entry[field]
                entries.append(item)
            else:
                raise ValueError
        return success(entries=entries)
    raise ValueError


def project(name, args, result, repos):
    if result["ok"] is False:
        code = result["error"]["code"]
        return failure(code if code in MESSAGES else "backend_error")
    if result["ok"] is not True or type(data := result["data"]) is not dict:
        raise ValueError
    if name in ("source_status", "source_apply", "source_rollback"):
        return _snapshot(data, repos)
    if name == "source_list":
        return _listing(data)
    if name == "skills_list":
        return success(skills=[{"skill_id": _identifier(s["skill_id"]), "summary": s["summary"]}
                               for s in data["skills"] if isinstance(s["summary"], str)
                               and len(s["summary"]) <= 256])
    if name == "skills_read":
        if not isinstance(data["content"], str) or len(data["content"]) > 65536:
            raise ValueError
        return success(content=data["content"])
    if name == "source_read":
        if not isinstance(data["content"], str):
            raise ValueError
        data["content"].encode("utf-8")
        return success(content=data["content"], start_line=args.get("start_line", 1))
    if name == "env_build":
        if data["revision_id"] != args["revision_id"]:
            return failure("stale_revision")
        return success(build_id=_identifier(data["build_id"]), revision_id=args["revision_id"])
    if name == "env_verify":
        if data["verified"] is not True or any(data.get(k, args[k]) != args[k]
                                               for k in ("revision_id", "build_id")):
            return failure("unverified_build")
        return success(verified=True, proof_id=_identifier(data["proof_id"]),
                       revision_id=args["revision_id"], build_id=args["build_id"])
    if name == "compare_runs":
        if data["decision"] not in ("keep", "revert", "pending"):
            raise ValueError
        # Free-form judge logs may contain host paths. Only publish a reason code.
        return success(decision=data["decision"], reason=_identifier(data["reason"]))
    summary = {k: v for k, v in data.get("summary", {}).items()
               if valid_id(k) and type(v) in (int, float, bool)}
    if len(json.dumps(summary, allow_nan=False)) > 4096:
        raise ValueError
    if name in ("profile_run", "kernel_util_analyze") and not any(
            type(value) in (int, float) for value in summary.values()):
        # Flags or redacted diagnostics alone cannot establish a measurement.
        return failure("invalid_evidence")
    if name == "kernel_util_analyze":
        return success(summary=summary)
    return success(evidence_id=_identifier(data["evidence_id"]), summary=summary)
