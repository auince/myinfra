"""Attempt-bound Git backend for the shared optimization tool service."""

import subprocess

from . import git
from .policy import MAX_CONTENT, SourceError, allowed, require, safe_name
from .store import Store


def public(record):
    data = {key: record[key] for key in ("revision_id", "operation", "request_id",
                                        "parent_revision_id", "target_revision_id")}
    data["repos"] = [{key: item[key] for key in ("repo_id", "commit", "tree")}
                     for item in record["repos"]]
    return data


def error(code, message):
    return {"ok": False, "error": {"code": code, "message": message, "retryable": False}}


def list_files(files, roots, path):
    require(isinstance(path, str))
    if path in ("", "."):
        path = ""
    require(not path or safe_name(path), "path_denied", "Invalid directory")
    prefix = path + "/" if path else ""
    entries = {}
    for name, item in files.items():
        if item.file and name.startswith(prefix) and allowed(name, roots):
            child, separator, _ = name[len(prefix):].partition("/")
            entries[child] = {"name": child, "path": prefix + child,
                              "type": "directory" if separator else "file"}
    require(entries or not path, "path_denied", "No readable sources in this directory")
    require(len(entries) <= 2048, "limit_exceeded", "Directory exceeds listing limit")
    return {"path": path, "entries": [entries[key] for key in sorted(entries)]}


def read_file(repo, files, roots, path, start_line, max_lines):
    require(allowed(path, roots) and path in files, "path_denied", "Not a readable source path")
    require(type(start_line) is int and start_line >= 1 and type(max_lines) is int
            and 1 <= max_lines <= 1000)
    lines = git.read_blob(repo, files[path]).splitlines(keepends=True)
    require(start_line <= len(lines) + 1)
    end = min(len(lines), start_line + max_lines - 1)
    content = "".join(lines[start_line - 1:end])
    require(len(content.encode()) <= MAX_CONTENT, "limit_exceeded", "Request fewer lines")
    return {"path": path, "content": content, "start_line": start_line, "end_line": end,
            "next_line": end + 1 if end < len(lines) else None, "total_lines": len(lines)}


_STORAGE_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError)


class SourceBackend:
    def __init__(self, context: dict):
        self.store = Store(context)

    def call(self, tool_name: str, arguments: dict) -> dict:
        try:
            require(isinstance(arguments, dict))
            with self.store.locked() as state:
                data = self._dispatch(state, tool_name, arguments)
            return {"ok": True, "data": data}
        except SourceError as exc:
            return error(exc.code, str(exc))
        except _STORAGE_ERRORS:
            return error("unavailable", "Source storage or pinned Git objects unavailable")

    def _dispatch(self, state, tool, args):
        keys = args.keys()
        if tool == "source_status":
            require(not keys)
            return public(state["history"][-1])
        if tool in ("source_apply", "source_rollback"):
            required = {"request_id", "expected_revision_id"}
            required.update({"repo_id", "patch"} if tool == "source_apply" else {"target_revision_id"})
            require(keys == required)
            return public(self.store.change(state, tool, **args))
        require(tool in ("source_list", "source_read"), "unavailable", "Unknown source tool")
        required = {"repo_id", "revision_id"}
        if tool == "source_list":
            require(required <= keys <= required | {"path"})
        else:
            required.add("path")
            require(required <= keys <= required | {"start_line", "max_lines"})
        name = args["repo_id"]
        repo = self.store.repo(name)
        record = self.store.find(state, args["revision_id"])
        info = next(item for item in record["repos"] if item["repo_id"] == name)
        files = git.entries(repo, info["tree"])
        roots = self.store.roots[name]
        if tool == "source_list":
            result = list_files(files, roots, args.get("path", ""))
        else:
            result = read_file(repo, files, roots, args["path"], args.get("start_line", 1),
                               args.get("max_lines", 200))
        return {"repo_id": name, "revision_id": record["revision_id"], **result}

    def resolve_revision(self, revision_id: str) -> dict:
        """Trusted runtime only. Do not register or forward these paths to clients."""
        try:
            with self.store.locked() as state:
                record = self.store.find(state, revision_id)
                self.store.verify(record)
                result = public(record)
                for item, info in zip(result["repos"], record["repos"], strict=True):
                    item["path"] = str(self.store.tree(info))
                    item["submodules"] = sorted(info["submodules"], key=lambda mod: mod["path"])
                return result
        except _STORAGE_ERRORS:
            raise SourceError("unavailable", "Cannot verify source checkout") from None


def create_backend(context: dict) -> SourceBackend:
    """Trusted configuration only. Initial import is deferred to the first call."""
    try:
        return SourceBackend(context)
    except _STORAGE_ERRORS:
        raise SourceError("unavailable", "Invalid source configuration") from None
