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


def read_local_process(service, job, *, verify_request_id, slot, binding_sha256, target=None):
    """Host-only observation outside dispatch, after run() and before the handle closes.

    The operator supplies the frozen slot, target and binding. No caller-supplied
    process data, re-execution, evidence registration or measurement authority.
    """
    from . import preflight, profile_name, unavailable

    try:
        pins = preflight()["modules"]
        if profile_name() == "legacy" or any(pins[k]["files"] != "match" for k in (
                "mcp_service", "source_runtime", "source_revisions")):
            raise ValueError
        from agent_framework.optimizer_tools.service import Service
        from agent_framework.schemas import canonical_digest
        from agent_framework.source_runtime.backend import Backend, Job

        if (not isinstance(service, Service) or type(service.backends.get("runtime")) is not Backend
                or type(job) is not Job
                or type(slot) is not str or type(binding_sha256) is not str
                or (target is not None and type(target) is not str)):
            raise ValueError

        def current():
            # #34 rechecks the current grant, snapshot, build inventory and latest proof.
            reply = service.call("request_status", {"request_id": verify_request_id})
            saved = reply["data"]
            if (reply["ok"] is not True or saved["tool"] != "env_verify"
                    or saved["receipt"]["ok"] is not True):
                raise ValueError
            data = saved["receipt"]["data"]
            if data["verified"] is not True:
                raise ValueError
            return data

        proof = current()
        ids = {k: proof[k] for k in ("revision_id", "build_id", "proof_id")}
        # The owning backend looks up this exact live handle, re-resolves #43,
        # verifies the build and proof, and challenges the child again.
        live = service.backends["runtime"]._evidence(job)
        expected = dict(service.journal.identity, **ids, slot=slot, target=target,
                        binding_sha256=binding_sha256)
        if any(live[k] != v for k, v in expected.items()) or current() != proof:
            raise ValueError
        return {"ok": True, "data": {
            "scope": "local_execution_only", **ids,
            "identity_sha256": canonical_digest(service.journal.identity),
            "snapshot_sha256": canonical_digest(proof["snapshot"]),
            "binding_sha256": binding_sha256, "process_sha256": canonical_digest(live),
        }}
    except Exception:
        return unavailable("Current verified local process unavailable")
