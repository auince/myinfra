"""Host-selected excerpts of reviewed methods for the vLLM inference pilot."""

from pathlib import Path

from agent_framework import skills_loader

from .layers import LAYERS
from .planner import _check_disclosure

_ROOT = Path(__file__).resolve().parents[3] / "skills"
# Line numbers refer to this specific revision. Re-review the selections when the
# source catalog changes, even if the loader already accepts the new revision.
_REVIEWED_INDEX = "6cf81943c9f6e80f38ef31001f88506eacb37bdf6c36edef439a43e9a31d8951"

_TIMING = ("measurement-and-fingerprints", 22, 22)
_DIRECTOR = {
    "flat": ("tiered-profiling", 9, 9),
    "logic": ("tiered-profiling", 13, 14),
    "semantics": ("numerics-validation", 9, 9),
    "graph": ("tiered-profiling", 22, 22),
    "subgraph": ("kernel-utilization-analysis", 24, 26),
    "operator": ("tiered-profiling", 28, 30),
    "hardware": ("kernel-utilization-analysis", 47, 49),
}
_OPTIMIZER = {
    "flat": (("action-ladder", 23, 24), ("fusion-patterns", 27, 28)),
    "logic": (("tiered-profiling", 21, 21), ("measurement-and-fingerprints", 15, 16)),
    "semantics": (("numerics-validation", 27, 27), ("fusion-patterns", 28, 28)),
    "graph": (("tiered-profiling", 15, 15), ("measurement-and-fingerprints", 28, 30)),
    "subgraph": (("fusion-patterns", 13, 15), ("kernel-utilization-analysis", 37, 39)),
    "operator": (("action-ladder", 24, 24), ("fusion-patterns", 27, 28)),
    "hardware": (("kernel-utilization-analysis", 27, 31), ("fusion-patterns", 14, 14)),
}


def select_methods(role: str, layer: str) -> list[dict]:
    """Return source-bound guidance, never an executable skill or a trial outcome.

    The allowlist is code-owned. A layer key conveys no site or stage authority.
    This path has no attestation for local inventory cards, so it only grants
    generic material reviewed for the fixed vLLM inference workload.
    """
    if type(role) is not str or role not in ("director", "optimizer"):
        raise ValueError("unknown method role")
    if type(layer) is not str or layer not in ("flat", *(item.key for item in LAYERS)):
        raise ValueError("unknown method layer")
    if skills_loader.INDEX_SHA256 != _REVIEWED_INDEX:
        raise ValueError("method excerpts require catalog review")

    selections = (_TIMING, _DIRECTOR[layer]) if role == "director" else _OPTIMIZER[layer]
    context = skills_loader.SkillContext(
        f"kernel-loop-{role}", "generic", "pilot-vllm-infer", layer
    )
    grant = skills_loader.SkillGrant(context, frozenset(name for name, _, _ in selections))
    cards = {
        entry["name"]: entry
        for entry in skills_loader.list_skills(_ROOT, context=context, grant=grant)
        if entry["scope"] == "generic"
    }
    if cards.keys() != grant.names:
        raise PermissionError("missing authorized method")
    result = []
    for name, start, end in selections:
        source = skills_loader.read_skill(_ROOT, name, context=context, grant=grant)
        lines = source.splitlines()
        if not 1 <= start <= end <= len(lines):
            raise ValueError("invalid method selection")
        text = "\n".join(lines[start - 1 : end])
        _check_disclosure(text)
        result.append(
            dict(skill_id=name, sha256=cards[name]["sha256"], lines=[start, end], text=text)
        )
    return result
