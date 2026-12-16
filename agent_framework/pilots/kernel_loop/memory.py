"""Bounded role-specific learning from closed batches and re-judged council runs."""

import ast
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .layers import LAYERS
from .library import digest
from .materialize import _IMPORTS, _apply, _guard, bundle_sha256
from .methods import select_methods
from .observe import sha
from .planner import _check_disclosure, _feedback, decode, fetch, load


def _terms(source):
    # Keep operation names, not raw code, arguments, literals, comments or paths.
    result = Counter()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            op = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        elif isinstance(node, (ast.If, ast.For, ast.While, ast.Subscript, ast.ListComp, ast.IfExp)):
            op = type(node).__name__
        else:
            continue
        if op and re.fullmatch(r"[a-zA-Z_]\w{0,55}", op, re.ASCII):
            result[op] += 1
    return result


def _idea(text):
    # A provider hypothesis is untrusted data, even when its associated edit ran.
    try:
        _check_disclosure(text)
    except PermissionError:
        return ""
    if re.search(
        r"(?i)(?:https?://|ignore (?:all|prior|previous)|system prompt|忽略.{0,12}指令|绕过.{0,10}限制|[\x00-\x08\x0b-\x1f\ud800-\udfff])",
        text,
    ):
        return ""
    return " ".join(text.split())[:280]


def _same_layer(names, layer):
    return any(
        (layer is None or layer == item.key)
        and all(name.startswith(item.prefixes) for name in names)
        for item in LAYERS
    )


def replay_bundle(root, label, meta, decision, *, index=None, layer=None):
    """Rebuild every component. A partial joint action is never a usable observation."""
    from .multi_evidence import entries

    source = root.parents[1] / "vllm"
    parts = entries(root / ("build-" + label), meta, source)
    names = [row["file"] for row, _, _ in parts]
    if (
        decision.get("action") != "edit"
        or "changes" not in decision
        or sorted(c["file"] for c in decision["changes"]) != names
        or not _same_layer(names, layer)
    ):
        raise ValueError("invalid joint edit scope")
    pins = {row["file"]: row["base_sha256"] for row, _, _ in parts}
    if index is not None and (not layer or any(index.get(k) != v for k, v in pins.items())):
        raise ValueError("unattested joint source")
    originals = fetch(source, pins, names)
    by_name = {c["file"]: c["edits"] for c in decision["changes"]}
    rebuilt = []
    for row, _, edited in parts:
        name = row["file"]
        original = originals[name]
        changed = _apply(original, by_name[name])
        if changed.encode() != edited.read_bytes():
            raise ValueError("joint edit replay mismatch")
        _guard(original, changed)
        rebuilt.append((row, original, changed, len(by_name[name])))
    return rebuilt


def _joint_technique(root, label, meta, decision):
    parts = []
    for row, original, changed, count in replay_bundle(root, label, meta, decision):
        before, after = _terms(original), _terms(changed)
        parts.append(
            dict(
                file=row["file"],
                base_sha256=row["base_sha256"],
                source_sha256=row["source_sha256"],
                edits=count,
                removed=dict((before - after).most_common(8)),
                added=dict((after - before).most_common(8)),
            )
        )
    return dict(
        base=meta["base_sha256"],
        edits=sum(p["edits"] for p in parts),
        parts=parts,
        hypothesis=_idea(decision["diagnosis"]),
        change=_idea(decision["rationale"]),
    )


def bound_change(root, label, meta):
    """Rebuild the exact edit from the digest-bound proposal. Never reuse summary prose."""
    joint = "files" in meta
    if "response_sha256" not in meta:
        if joint:
            raise ValueError("missing joint response")
        return None
    reply = root / (label + ".json")
    if reply.is_symlink() or sha(reply) != meta["response_sha256"]:
        raise ValueError("changed edit response")
    decision = decode(load(reply)["text"], max_files=3 if joint else 1)
    if joint:
        return _joint_technique(root, label, meta, decision)
    path = root.parents[1] / "vllm" / meta["file"]
    if (
        not re.fullmatch(r"vllm/(?:\w+/)*\w+\.py", meta["file"], re.ASCII)
        or decision.get("action") != "edit"
        or decision.get("file") != meta["file"]
        or path.resolve() != path
        or sha(path) != meta["base_sha256"]
    ):
        raise ValueError("changed edit source")
    original = path.read_bytes().decode()
    changed = _apply(original, decision["edits"])
    if hashlib.sha256(changed.encode()).hexdigest() != meta["source_sha256"]:
        raise ValueError("edit replay mismatch")
    before, after = _terms(original), _terms(changed)
    return dict(
        base=meta["base_sha256"],
        edits=len(decision["edits"]),
        removed=dict((before - after).most_common(8)),
        added=dict((after - before).most_common(8)),
        hypothesis=_idea(decision["diagnosis"]),
        change=_idea(decision["rationale"]),
    )


@dataclass(frozen=True)
class Delivery:
    role: str
    payload: str

    def read(self, role):
        if role != self.role:
            raise ValueError("wrong memory role")
        return json.loads(self.payload)

    def receipt(self):
        content = self.read(self.role)
        return dict(
            sha256=digest(content),
            methods=[m["skill_id"] for m in content["methods"]],
            records=len(content["lessons"]),
            layer=content["layer"],
        )


def _strategy(group, layer, action, run):
    counts = Counter(x["status"] for x in group)
    tested = [x for x in group if x["status"] in ("PASS", "REJECT")]
    if not tested:
        guidance = "只有可行性反馈，不能推断方向收益。"
    elif counts["PASS"]:
        guidance = "有复判通过记录，重新衡量分支的边际收益与可组合性。"
    else:
        guidance = "已测方案未过门槛，若继续，应区分新假设与重复试验。"
    # Summarize how this method was deployed without disclosing task text.
    widths = Counter(x["decision_id"] for x in group)
    return dict(
        assignments=len(widths),
        max_workers_per_assignment=max(widths.values()),
        from_root=sum(x.get("parents") == ["root"] for x in group),
        run=run,
        layer=layer,
        action=action,
        attempts=len(group),
        measured=len(tested),
        passed=counts["PASS"],
        build_rejected=counts["BUILD_REJECT"],
        invalid=counts["INVALID"],
        best_margin=round(
            max(x["metrics"]["speedup"] - x["metrics"]["threshold"] for x in tested), 6
        )
        if tested
        else None,
        guidance=guidance,
    )


def _joint_identity(node, patch, files, layer):
    names = patch["files"]
    tech = patch["technique"]
    parts = tech.get("parts")
    if not (
        type(names) is list
        and "file" not in patch
        and 2 <= len(names) <= 3
        and all(type(name) is str and name in files for name in names)
        and names == node["files"] == sorted(names)
        and _same_layer(names, layer)
        and type(parts) is list
        and [part["file"] for part in parts] == names
        and all(part["base_sha256"] == files[part["file"]] for part in parts)
        and tech["base"] == bundle_sha256(parts, "base_sha256")
        and patch["source_sha256"] == bundle_sha256(parts, "source_sha256")
    ):
        return None
    return tuple(names)


def _examples(rows, files, layer="flat"):
    grouped = defaultdict(list)
    constraints = Counter()
    for node, patch in rows:
        feedback = _feedback(node, files)
        if node["status"] in ("BUILD_REJECT", "INVALID"):
            constraints.update(feedback.get("reasons", []))
            continue
        if not patch or not patch.get("technique"):
            continue
        change = patch["technique"]
        if "files" in patch:
            try:
                names = _joint_identity(node, patch, files, layer)
            except (TypeError, KeyError, ValueError):
                # A malformed advisory record must never fall back to one file.
                continue
            if not names:
                continue
        else:
            if (
                "parts" in change
                or patch.get("file") not in files
                or change["base"] != files[patch["file"]]
            ):
                continue
            names = (patch["file"],)
        grouped[(names, patch["source_sha256"])].append((node, patch, feedback))
    examples = []
    for (names, source), items in grouped.items():
        outcomes = {n["status"] for n, _, _ in items}
        kind = (
            "conflicting"
            if len(outcomes) > 1
            else ("retest" if "PASS" in outcomes else "counterexample")
        )
        node, patch, feedback = items[0]
        tech = patch["technique"]
        if len(names) > 1:
            # One proof for the entire bundle. No component is credited with its measured gain.
            fields = ("file", "edits", "removed", "added")
            scope = dict(
                files=list(names), parts=[{k: p[k] for k in fields} for p in tech["parts"]]
            )
        else:
            scope = dict(file=names[0], removed=tech["removed"], added=tech["added"])
        examples.append(
            dict(
                reference=node["review"]["verdict_sha256"],
                source_sha256=source,
                use=kind,
                observations=len(items),
                reasons=feedback["reasons"],
                speedup=node["metrics"]["speedup"],
                threshold=node["metrics"]["threshold"],
                edits=tech["edits"],
                hypothesis=tech["hypothesis"],
                change=tech["change"],
                **scope,
            )
        )
    # Reserve room for both successes and counterexamples, then fill by recency.
    chosen = []
    for kind in ("conflicting", "retest", "counterexample"):
        match = next((r for r in examples if r["use"] == kind), None)
        if match:
            chosen.append(match)
    for item in examples:
        if len(chosen) == 4:
            break
        if item not in chosen:
            chosen.append(item)
    return chosen, dict(constraints.most_common(6))


def is_fast_rejected(node):
    """A skipped rollback has an explicit review marker instead of a verdict."""
    proof = node.get("review") or {}
    return (
        node["status"] == proof.get("status") == "REJECT"
        and proof.get("fast_rejected") is True
        and proof.get("replayed") is False
        and "verdict_sha256" not in proof
    )


def transition_records(snapshot):
    """Project sealed directives without turning a layer skip into measured evidence."""
    records = []
    for decision in snapshot["decisions"]:
        if decision["action"] not in ("advance", "stop"):
            continue
        evidence = decision.get("evidence")
        basis = "review" if evidence else "flat"
        if evidence in (["scope"], ["time_budget"], ["low_headroom"]):
            basis = evidence[0]
        records.append(dict(run=snapshot["run_id"], layer=decision.get("layer", "flat"),
                            action=decision["action"], basis=basis))
    return records


def deliveries(state, patches, sources, stage, index):
    """One immutable pair per decision barrier. No sibling can observe in-flight work."""
    layer = stage["key"] if stage else "flat"
    files = {f: index[f] for f in stage["eligible_files"]} if stage else index
    groups = defaultdict(list)
    rows = []
    seen = set()
    transitions = []
    for snapshot, records in [(state, patches), *sources]:
        run = snapshot["run_id"]
        decisions = {d["decision_id"]: d for d in snapshot["decisions"]}
        transitions.extend(reversed(transition_records(snapshot)))
        for node in sorted(
            snapshot["nodes"], key=lambda n: n.get("outcome_seq") or 0, reverse=True
        ):
            decision = decisions.get(node["decision_id"])
            if not decision or node.get("history") or node["status"] == "UNTESTED":
                continue
            status = node["status"]
            if status in ("PASS", "REJECT"):
                proof = node.get("review") or {}
                if node.get("fast_rejected") is True or proof.get("fast_rejected") is True:
                    continue
                key = proof.get("verdict_sha256")
                if (
                    not key
                    or key in seen
                    or proof.get("replayed") is not True
                    or proof.get("status") != status
                ):
                    continue
                seen.add(key)
            phase = decision.get("layer", "flat")
            groups[(phase, decision["action"], run)].append(node)
            if phase == layer:
                rows.append((node, records.get(node["node_id"])))
    ordered = sorted(groups, key=lambda k: k[0] != layer)
    strategies = [_strategy(groups[k], *k) for k in ordered[:10]]
    examples, constraints = _examples(rows, files, layer)

    def make(role, lessons, **details):
        body = dict(
            layer=layer,
            methods=select_methods(role, layer),
            lessons=lessons,
            advisory_only=True,
            retest_required=True,
            **details,
        )
        raw = json.dumps(body, ensure_ascii=False, allow_nan=False, sort_keys=True)
        _check_disclosure(raw)
        return Delivery(role, raw)

    limits = {}
    if "unsupported import" in constraints:
        limits["allowed_new_imports"] = sorted(_IMPORTS)
    if "unsupported symbol" in constraints:
        limits["symbols"] = "新增代码请避免双下划线名称、动态反射和系统接口。"
    return (
        make("director", strategies, transitions=transitions[:6]),
        make("optimizer", examples, unmeasured_reasons=constraints, build_constraints=limits),
    )
