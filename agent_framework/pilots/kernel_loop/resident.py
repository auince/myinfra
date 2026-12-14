"""Process-local syntax indexes for the trusted original Python text only.

Optimizer threads share an index, never a Git checkout, tree, candidate, or
validation result. The caller supplies freshly read source and retains every
source attestation and candidate check. No data is sent to a worker process.
"""

import ast
import threading
from collections import Counter, OrderedDict
from sys import getsizeof


def _scan(text, triton_paths):
    tree = ast.parse(text)
    seen = Counter(
        ast.dump(node)
        for node in ast.walk(tree)
        if isinstance(node, (ast.stmt, ast.expr, ast.alias))
    )
    names = frozenset(
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    return seen, names, frozenset(triton_paths(tree))


def _size(text, facts):
    """Bound retained payload, charging shared strings and integers on each use."""
    pairs, names, paths = facts
    return (
        getsizeof(text)
        + getsizeof(facts)
        + sum(map(getsizeof, facts))
        + sum(getsizeof(p) + getsizeof(p[0]) + getsizeof(p[1]) for p in pairs)
        + sum(map(getsizeof, names))
        + sum(map(getsizeof, paths))
    )


class BaselineIndex:
    """One analyzer per host process. Keep at most 32 entries and 32 MiB of payload."""

    def __init__(self, triton_paths, *, entries=32, capacity=32 << 20):
        if (
            type(entries) is not int
            or type(capacity) is not int
            or not (1 <= entries <= 32 and 1 <= capacity <= 32 << 20)
        ):
            raise ValueError("invalid baseline index bounds")
        self._triton_paths = triton_paths
        self._entries = entries
        self._capacity = capacity
        self._used = 0
        self._records = OrderedDict()
        self._lock = threading.Lock()
        # Serialize equal-text misses without holding the global LRU lock while
        # parsing. The fixed stripe count also bounds concurrent index creation.
        self._stripes = tuple(threading.Lock() for _ in range(8))

    def __call__(self, text):
        # Only ordinary strings within the planner's catalog size are retained.
        if type(text) is not str or len(text) > 180_000 or getsizeof(text) > self._capacity:
            return _scan(text, self._triton_paths)
        with self._stripes[hash(text) % len(self._stripes)]:
            # Full text equality, never an inode, mtime, path or truncated digest.
            with self._lock:
                hit = self._records.get(text)
                if hit is not None:
                    self._records.move_to_end(text)
            if hit is not None:
                pairs, names, paths = hit[1]
                # _guard consumes counts while inspecting each edited module.
                return Counter(dict(pairs)), names, paths

            seen, names, paths = _scan(text, self._triton_paths)
            facts = (tuple(seen.items()), names, paths)
            cost = _size(text, facts)
            if cost <= self._capacity:
                with self._lock:
                    while len(self._records) >= self._entries or self._used + cost > self._capacity:
                        _, (size, _) = self._records.popitem(last=False)
                        self._used -= size
                    self._records[text] = (cost, facts)
                    self._used += cost
            return seen, names, paths
