"""Private council references. Persist IDs and hashes only, never a second editable prompt store."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from .observe import event, sha
from .planner import load

_RUN = re.compile(r"[A-Z][0-9]{1,4}")
MAX_RUNS = 6


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def scope_key(sites, inputs, index, layered):
    """Bind workload, version, attested code, devices and trusted site implementations.

    Do not include trial IDs, process IDs or observations. A new baseline may be collected
    under another observation name. Only an exact match can share implementation examples.
    """
    group = []
    for site in sites:
        context = site.root / "scratch" / site.first / "run-context.json"
        ctx = load(context) if context.is_file() else {}
        group.append(
            dict(
                site=str(site.root),
                device=site.device,
                context={
                    k: ctx.get(k)
                    for k in ("framework_commit", "workload_sha256", "deployment_sha256")
                },
                host={
                    k: sha(site.root / k)
                    for k in ("bin/run.py", "bin/server.py")
                    if (site.root / k).is_file()
                },
            )
        )
    return digest(
        dict(
            schema=1,
            pilot="qwen3-vllm",
            layered=layered,
            controls=inputs,
            code=index,
            group=sorted(group, key=lambda x: x["device"]),
        )
    )


def _private(folder):
    folder.mkdir(mode=0o700, exist_ok=True)
    if (
        folder.is_symlink()
        or not folder.is_dir()
        or folder.stat().st_uid != os.getuid()
        or folder.stat().st_mode & 0o077
    ):
        raise PermissionError("unsafe council memory directory")
    return folder


def _reference(folder, scope):
    if (
        not _RUN.fullmatch(folder.name)
        or folder.is_symlink()
        or not folder.is_dir()
        or folder.stat().st_uid != os.getuid()
        or folder.stat().st_mode & 0o077
    ):
        raise ValueError("invalid memory origin")
    hashes = {}
    for name in ("sites.json", "summary.json", "tree.db"):
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing memory evidence")
        hashes[name] = sha(path)
    summary = load(folder / "summary.json")
    if type(summary) is not dict or summary.get("termination") in ("operator", "director_failed"):
        raise ValueError("invalid memory summary")
    if "memory" in summary:
        policy = summary["memory"]
        if (
            type(policy) is not dict
            or policy.get("enabled") is not True
            or policy.get("scope") != scope
        ):
            raise ValueError("different memory policy")
    return dict(version=1, run=folder.name, scope=scope, hashes=hashes)


class Library:
    """A sibling run cannot supply content through the index. Revalidate the original evidence."""

    def __init__(self, dest, sites, inputs, index, layered, recall=(), *, cold_memory=False):
        if type(cold_memory) is not bool or (cold_memory and recall):
            raise ValueError("invalid cold memory selection")
        self.dest = dest
        self.cold_memory = cold_memory
        self.scope = scope_key(sites, inputs, index, layered)
        self.path = _private(_private(dest.parent / ".council-memory") / self.scope)
        self.sources = []
        self.ignored = 0
        # Keep publication and the ordinary scope, but never enumerate a historical index.
        if cold_memory:
            return
        if (
            len(recall) > MAX_RUNS
            or len(set(recall)) != len(recall)
            or any(not _RUN.fullmatch(k) or k == dest.name for k in recall)
        ):
            raise ValueError("invalid recall list")
        automatic = sorted(
            (
                p
                for p in self.path.glob("*.json")
                if _RUN.fullmatch(p.stem) and p.stem != dest.name and p.stem not in recall
            ),
            key=lambda p: p.lstat().st_mtime_ns,
            reverse=True,
        )
        for run in list(recall) + [p.stem for p in automatic[: MAX_RUNS - len(recall)]]:
            try:
                folder = dest.parent / run
                ref = self.path / (run + ".json")
                before = _reference(folder, self.scope)
                if ("current_layer" in load(folder / "summary.json")) != layered:
                    raise ValueError("different council mode")
                if ref.is_symlink():
                    raise ValueError("invalid memory link")
                existed = ref.exists()
                if existed:
                    if not ref.is_file() or ref.stat().st_size > 4096 or load(ref) != before:
                        raise ValueError("changed memory source")
                elif run not in recall:
                    raise ValueError("missing memory reference")
                from .recall import read_council

                state, patches = read_council(folder, sites, index)
                if _reference(folder, self.scope) != before:
                    raise ValueError("memory source changed during replay")
                if existed:
                    if ref.is_symlink() or not ref.is_file() or load(ref) != before:
                        raise ValueError("memory reference revoked")
                else:
                    self.publish(folder, before)
                self.sources.append((state, patches))
                event(dest, "memory.replayed", run=run, measured=len(patches))
            except (OSError, ValueError, KeyError, TypeError):
                if run in recall:
                    raise ValueError("requested council history could not be verified") from None
                self.ignored += 1
                event(dest, "memory.ignored", run=run)

    def publish(self, folder, ref=None):
        # Only closed runs are visible. An interrupted writer cannot publish a partial record.
        if self.cold_memory and (folder != self.dest or ref is not None):
            raise ValueError("cold memory can only publish the current run")
        record = ref or _reference(folder, self.scope)
        target = self.path / (folder.name + ".json")
        with tempfile.NamedTemporaryFile(mode="w", dir=self.path, delete=False) as f:
            tmp = Path(f.name)
            json.dump(record, f, sort_keys=True)
        try:
            try:
                os.link(tmp, target)
            except FileExistsError:
                # Even an obsolete same-name entry must stay unread by a cold control.
                if self.cold_memory or target.is_symlink() or load(target) != record:
                    raise ValueError("conflicting memory reference") from None
        finally:
            tmp.unlink(missing_ok=True)
