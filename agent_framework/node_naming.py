"""Canonical, task-local node IDs and a replayable lineage ledger."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

from .env_snapshot import write_env_snapshot


def generation_label(depth: int) -> str:
    if type(depth) is not int or depth < 0:
        raise ValueError("expected a nonnegative depth")
    if depth == 0:
        return "base"
    label = ""
    while depth:
        depth, digit = divmod(depth - 1, 26)
        label = chr(ord("A") + digit) + label
    return label


def parse_node_id(node_id: str) -> tuple[int, int]:
    if node_id == "base":
        return 0, 0
    if not isinstance(node_id, str) or not (m := re.fullmatch(r"([A-Z]+)([1-9][0-9]*)", node_id)):
        raise ValueError(f"invalid node ID: {node_id!r}")
    depth = 0
    for letter in m[1]:
        depth = depth * 26 + ord(letter) - ord("A") + 1
    return depth, int(m[2])


def is_canonical_node_id(node_id: str) -> bool:
    try:
        parse_node_id(node_id)
    except ValueError:
        return False
    return True


class NodeIdAllocator:
    """One ledger per task. All parents at the same depth share a child counter."""

    def __init__(self, task_id: str = "default"):
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("expected a task ID")
        self.task_id = task_id
        self._nodes = {}
        self._last = {}
        self._record("base", [], 0, 0, {})

    def _record(self, node_id, parents, depth, index, metadata):
        self._nodes[node_id] = dict(
            task_id=self.task_id, node_id=node_id, parent_ids=list(parents), depth=depth,
            generation=generation_label(depth), branch_index=index, metadata=deepcopy(metadata),
        )
        self._last[depth] = index

    def allocate(self, parent_ids=("base",), count=1, metadata=None) -> list[str]:
        parents = [parent_ids] if isinstance(parent_ids, str) else list(parent_ids)
        if (not parents or not all(isinstance(p, str) and p in self._nodes for p in parents)
                or len(set(parents)) != len(parents)):
            raise ValueError("expected distinct existing parents")
        if type(count) is not int or count < 1:
            raise ValueError("expected a positive branch count")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("expected metadata object")
        depth = 1 + max(self._nodes[p]["depth"] for p in parents)
        label = generation_label(depth)
        ids = []
        for _ in range(count):
            index = self._last.get(depth, 0) + 1
            node_id = f"{label}{index}"
            self._record(node_id, parents, depth, index, metadata or {})
            ids.append(node_id)
        return ids

    def lineage(self, node_id: str) -> dict:
        return deepcopy(self._nodes[node_id])

    def to_dict(self) -> dict:
        return dict(task_id=self.task_id, nodes=deepcopy(self._nodes))

    @classmethod
    def from_dict(cls, payload: dict) -> NodeIdAllocator:
        """Replay in numeric order, deriving counters and checking parent/depth consistency."""
        allocator = cls(payload["task_id"])
        nodes = payload["nodes"]
        if nodes.get("base") != allocator.lineage("base"):
            raise ValueError("missing or invalid base")
        for name in sorted(nodes.keys() - {"base"}, key=parse_node_id):
            row = nodes[name]
            allocated, = allocator.allocate(row["parent_ids"], metadata=row["metadata"])
            if allocated != name or row != allocator.lineage(name):
                raise ValueError(f"inconsistent lineage for {name}")
        return allocator

    def write_lineage(self, path) -> None:
        write_env_snapshot(Path(path), self.to_dict())

    def branch_context(self, parent_id, slot, width, path, *, metadata=None):
        """Allocate on admission, keeping a wave's parent fixed even after a sibling passes."""
        node_id, = self.allocate([parent_id], metadata=dict(metadata or {}, slot=slot, branches_per_wave=width))
        self.write_lineage(path)
        return dict(task_id=self.task_id, node_id=node_id, parent_id=parent_id,
                    parent_ids=[parent_id], branch_index=self._nodes[node_id]["branch_index"],
                    branch_focus=f"Branch {slot}/{width} from {parent_id}. Explore a distinct hypothesis.")
