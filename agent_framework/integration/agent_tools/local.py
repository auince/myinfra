"""Controller-only checks for the reviewed local exercise. No model-callable entry."""

from pathlib import Path
import stat


_INPUTS = {"task_id", "run_id", "attempt_id", "state_dir", "repos"}


def check_cold_start(context):
    """Before first use only. Never strip an inherited permission or reuse a prior attempt."""
    if context.keys() != _INPUTS:
        raise ValueError("Expected a fresh source-only context")
    root = Path(context["state_dir"])
    if (not root.is_absolute() or root.is_symlink() or not root.is_dir()
            or root.stat().st_mode & 0o077 or any(root.iterdir())):
        raise ValueError("Expected a fresh private state directory")


def _check_export(path, root):
    if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_relative_to(root):
        raise ValueError("Unexpected checkout location")
    # The local fixture has no symlinks. General checkouts need site review.
    for item in (path, *path.rglob("*")):
        info = item.lstat()
        if (item.name.casefold() == ".git" or info.st_mode & 0o222
                or not (stat.S_ISDIR(info.st_mode)
                        or stat.S_ISREG(info.st_mode) and info.st_nlink == 1)):
            raise ValueError("Invalid read-only export")


def bind_runtime(context, expected):
    """Reopen the same attempt, use only independent controller pins, pass the real resolver."""
    from . import preflight

    modules = preflight()["modules"]
    if any(modules[key]["files"] != "match" for key in ("source_revisions", "source_runtime")):
        raise ValueError("Missing pinned local backends")
    from agent_framework import source_revisions, source_runtime

    if context.keys() != _INPUTS | {"runtime"} or context["runtime"].keys() != {"policy"}:
        raise ValueError("Unexpected exercise context")
    policy = context["runtime"]["policy"]
    if type(policy) is not source_runtime.TrustedLocal:
        raise ValueError("Missing trusted policy")
    source = source_revisions.create_backend(context)
    private = source.resolve_revision(expected["revision_id"])
    public = {**private, "repos": [
        {k: v for k, v in item.items() if k not in ("path", "submodules")} for item in private["repos"]
    ]}
    if public != expected:
        raise ValueError("Wrong source snapshot")
    policy.check({item["repo_id"]: item["commit"] for item in private["repos"]})
    root = Path(context["state_dir"]).resolve() / "revisions"
    for item in private["repos"]:
        for entry in item["submodules"]:
            if policy.exported_trees.get(entry["commit"]) != entry["tree"]:
                raise ValueError("Missing independent gitlink approval")
        if policy.exported_trees.get(item["commit"]) != item["tree"]:
            raise ValueError("Missing independent commit/tree approval")
        _check_export(Path(item["path"]), root)
    return source_runtime.create_backend({**context, "resolve_revision": source.resolve_revision})
