"""Gate 0 for trusted, JSON-serializable observations from the replay harness."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import re

from agent_framework.schemas import COMPILE_CACHE_STATES, canonical_digest


def entry_fingerprint(source: str, entry: str) -> str:
    """Pin the whole entry module including decorators, aliases and module-level calls."""
    tree = ast.parse(source)
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)
    if sum(isinstance(n, functions) and n.name == entry for n in tree.body) != 1:
        raise ValueError("expected one top-level entry")
    return canonical_digest({"entry": entry, "module": ast.dump(tree, include_attributes=False)})


def _count(value, minimum=0):
    return type(value) is int and value >= minimum


def loader_probe(rank: int, *, batches: list[list], cursor_start: int, cursor_end: int,
                 step_ids: list[int], metadata, rng) -> dict:
    """Fingerprint consumed samples in order. Step IDs refer to completed updates."""
    if not _count(rank) or not _count(cursor_start) or not _count(cursor_end):
        raise ValueError("invalid rank or sample cursor")
    if not batches or not all(isinstance(b, list) and b for b in batches):
        raise ValueError("expected nonempty batches")
    batch = len(batches[0])
    if any(len(b) != batch for b in batches) or cursor_end - cursor_start != len(batches) * batch:
        raise ValueError("batch or sample count mismatch")
    if not step_ids or any(not _count(s) or s != step_ids[0] + i
                           for i, s in enumerate(step_ids)):
        raise ValueError("missing, repeated or skipped step")
    if metadata is None or rng is None:
        raise ValueError("metadata and RNG evidence required")
    return {
        "rank": rank, "per_rank_batch": batch, "first_step": step_ids[0],
        "steps": len(step_ids), "cursor_start": cursor_start, "cursor_end": cursor_end,
        "order_sha256": canonical_digest({"batches": batches}),
        "metadata_sha256": canonical_digest({"metadata": metadata}),
        "rng_sha256": canonical_digest({"rng": rng}),
    }


_OUTCOMES = ("successful", "failed", "timed_out")


def request_counts(records: list[dict]) -> dict:
    """Count observed zero outputs separately, including explicitly measured failures."""
    counts = {key + "_requests": 0 for key in (*_OUTCOMES, "zero_token")}
    for record in records:
        status, tokens = record["status"], record["output_tokens"]
        if status not in _OUTCOMES or not _count(tokens):
            raise ValueError("invalid request outcome or output length")
        counts[status + "_requests"] += 1
        counts["zero_token_requests"] += int(tokens == 0)
    return {"offered_requests": len(records), **counts}


# Log hits supplement counters. Silence in a log does not establish a zero count.
_PATTERNS = {
    "compile_eager_fallback": r"(?:dynamo|compile|inductor).*(?:fall(?:ing)?[ _-]?back|revert).*eager",
    "window_recompile_detected": r"\brecompiling function\b|\[__recompiles\]",
    "recompile_limit_hit": (r"(?:hit|exceeded|reached).*(?:recompile|cache_size)_limit"
                            r"|recompile_limit.*(?:hit|exceeded|reached)"),
    "cuda_graph_miss": r"cuda[ _-]?graph.*(?:miss|failed to capture|fallback|not captured)",
    "dispatch_poisoned": r"(?:TorchDispatchMode|\bSAC\b).*(?:poison|fallback|eager|disabled compile)",
    "attention_fallback": (r"(?:attention|sdpa|flash_attn).*(?:fallback|falling back)"
                           r"|falling back to .*attention"),
}
SIGNATURES = tuple(_PATTERNS)


@dataclass
class GateReport:
    invalid: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    ranks: list[dict] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.invalid and not self.missing

    def check(self, key: str, value, valid) -> None:
        if value is None:
            self.missing.append(key)
        elif not valid(value):
            self.invalid.append(key)


def scan_signatures(counters: dict | None, log: str = "") -> GateReport:
    report = GateReport()
    if not isinstance(counters, dict):
        report.check("counters", counters, lambda _: False)
        counters = {}
    if not isinstance(log, str):
        report.invalid.append("log")
        log = ""
    for key, pattern in _PATTERNS.items():
        report.check(key, counters.get(key), lambda x: _count(x) and x == 0)
        if re.search(pattern, log, re.IGNORECASE) and key not in report.invalid:
            report.invalid.append(key)
    return report


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _rank_reports(plan: dict, run: dict, report: GateReport):
    def indexed(rows, name):
        result = {}
        if not isinstance(rows, list) or not rows:
            report.check(name, rows, lambda _: False)
            return result
        for row in rows:
            if not isinstance(row, dict) or not _count(row.get("rank")) or row["rank"] in result:
                report.invalid.append(name + ".rank")
            else:
                result[row["rank"]] = row
        return result

    expected = indexed(plan.get("ranks"), "plan.ranks")
    actual = indexed(run.get("ranks"), "ranks")
    if set(expected) != set(range(len(expected))):
        report.invalid.append("plan.rank_set")
    for rank in sorted(expected.keys() | actual.keys()):
        ref, row = expected.get(rank), actual.get(rank)
        sub = GateReport()
        if ref is None:
            sub.invalid.append("unexpected")
        elif row is None:
            sub.missing.append("absent")
        else:
            for key in ("per_rank_batch", "steps", "cursor_start", "cursor_end", "first_step",
                        "order_sha256", "metadata_sha256", "rng_sha256"):
                value = ref.get(key)
                valid = _digest(value) if key.endswith("_sha256") else _count(value)
                if key in ("per_rank_batch", "steps") and value != plan.get(key):
                    valid = False
                if not valid:
                    sub.invalid.append("plan." + key)
                sub.check(key, row.get(key), lambda x: type(x) is type(value) and x == value)
            if not sub.invalid and not sub.missing:
                count = row["cursor_end"] - row["cursor_start"]
                if count <= 0 or not row["per_rank_batch"] or count % row["per_rank_batch"]:
                    sub.invalid.append("sample_count")
        report.ranks.append({"rank": rank, "observed": row, "invalid": sub.invalid,
                             "missing": sub.missing, "passed": sub.passed})
        report.invalid.extend(f"rank[{rank}].{key}" for key in sub.invalid)
        report.missing.extend(f"rank[{rank}].{key}" for key in sub.missing)


def _requests(plan: dict, section, report: GateReport):
    if not isinstance(section, dict):
        report.check("inference", section, lambda _: False)
        return
    keys = [key + "_requests" for key in ("offered", *_OUTCOMES, "zero_token")]
    for key in keys:
        report.check(key, section.get(key), _count)
    if all(_count(section.get(key)) for key in keys):
        offered = section["offered_requests"]
        if not _count(plan.get("offered_requests"), 1) or offered != plan["offered_requests"]:
            report.invalid.append("offered_requests")
        if sum(section[k] for k in keys[1:4]) != offered:
            report.invalid.append("request_conservation")
        if section["zero_token_requests"] > offered:
            report.invalid.append("zero_token_requests")


def _bf16(value):
    return isinstance(value, str) and value.lower() in ("bf16", "bfloat16", "torch.bfloat16")


def check_run(plan: dict, run: dict) -> GateReport:
    """Compare against the external frozen plan. Neither input is modified."""
    report = scan_signatures(run.get("counters"), run.get("window_log", ""))
    hits = run.get("invalid_run_signatures_hit", [])
    if isinstance(hits, list) and all(isinstance(s, str) and s.strip() for s in hits):
        report.invalid.extend(hits)
    else:
        report.invalid.append("invalid_run_signatures_hit")
    if "skipped_steps" in run:
        report.check("skipped_steps", run["skipped_steps"], lambda x: _count(x) and not x)
    # A trace can contradict a zero counter even when the runtime emitted no warning.
    for field_name, hit in (("attention_backend", "attention_fallback"),
                            ("execution_mode", "compile_eager_fallback")):
        if field_name in plan:
            expected = plan[field_name]
            actual = run.get(field_name)
            if not isinstance(expected, str) or not expected.strip():
                report.invalid.append("plan." + field_name)
            elif actual is None:
                report.missing.append(field_name)
            elif actual != expected and hit not in report.invalid:
                report.invalid.append(hit)
    if plan.get("kind") not in ("training", "inference"):
        report.invalid.append("plan.kind")
    for key in ("entry_sha256", "workload_sha256", "gpu_uuids", "compile_cache_state",
                "per_rank_batch", "steps"):
        value = plan.get(key)
        if key.endswith("_sha256"):
            valid = _digest(value)
        elif key == "gpu_uuids":
            valid = (isinstance(value, list) and value
                     and all(isinstance(v, str) and v.strip() for v in value)
                     and len(value) == len(set(value)))
        elif key == "compile_cache_state":
            valid = value in COMPILE_CACHE_STATES
        else:
            valid = _count(value, 1)
        if not valid:
            report.invalid.append("plan." + key)
        report.check(key, run.get(key), lambda x: type(x) is type(value) and x == value)
    report.check("status", run.get("status"), lambda x: x == "succeeded")
    report.check("quantized", run.get("quantized"), lambda x: x is False)
    dtypes = run.get("dtypes")
    if not isinstance(dtypes, dict):
        report.check("dtypes", dtypes, lambda _: False)
    else:
        for key in sorted({"weights", "kv", "ops"}.union(dtypes)):
            values = dtypes.get(key)
            report.check("dtypes." + key, values, lambda x: _bf16(x) or (
                isinstance(x, list) and x and all(_bf16(v) for v in x)))
    _rank_reports(plan, run, report)
    if plan.get("kind") == "inference":
        _requests(plan, run.get("inference"), report)
    return report
