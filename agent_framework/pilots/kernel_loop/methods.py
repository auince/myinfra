"""Host-selected excerpts of reviewed methods for the vLLM inference pilot."""

from pathlib import Path

from agent_framework import skills_loader

from .layers import LAYERS
from .planner import _check_disclosure

_ROOT = Path(__file__).resolve().parents[3] / "skills"
# The loader verifies the catalog, card bytes and declared scripts. These line
# ranges also require review whenever their source card changes.
_REVIEWED_SHA256 = {
    "action-ladder": "1396e271991dfa86cff4073bcc8ed6eccdf9d5494ef6f0a471b05a89f508c6d1",
    "fusion-patterns": "e5f5d013c636c376e7303145411fbfd96ef5d12e16cbcbe1da876217ed09b848",
    "kernel-utilization-analysis": "44a1d56631a09c1eac5f6e2a7aa3b0c9b41cc02593c69a3a5f87fa29b28b3038",
    "measurement-and-fingerprints": "3b77030d2dc52134573e8ffbd1d751e198c302b2ac20cfd708b10018ef0bbdc4",
    "numerics-validation": "9383f5501af9fd6467e4e4d68d5022d662470de4b166ecd79b72f13773ecf620",
    "tiered-profiling": "177e3ef1f9941ece3967af3ff6ed2362bffc5043bd501ff23219c6608d45db4f",
}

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

    selections = (_TIMING, _DIRECTOR[layer]) if role == "director" else _OPTIMIZER[layer]
    context = skills_loader.SkillContext(
        f"kernel-loop-{role}", "generic", "pilot-vllm-infer", layer
    )
    grant = skills_loader.SkillGrant(context, frozenset(name for name, _, _ in selections))
    entries = skills_loader.list_skills(_ROOT, context=context, grant=grant)
    hashes = {item["name"]: item["sha256"] for item in entries if item["scope"] == "generic"}
    if hashes.keys() != grant.names or len(entries) != len(hashes):
        raise PermissionError("missing or ambiguous authorized method")

    result = []
    for name, start, end in selections:
        if hashes[name] != _REVIEWED_SHA256.get(name):
            raise ValueError("method excerpts require card review")
        source = skills_loader.read_skill(_ROOT, name, context=context, grant=grant)
        lines = source.splitlines()
        if not 1 <= start <= end <= len(lines):
            raise ValueError("invalid method selection")
        text = "\n".join(lines[start - 1 : end])
        _check_disclosure(text)
        result.append(
            dict(skill_id=name, sha256=hashes[name], lines=[start, end], text=text)
        )
    return result
