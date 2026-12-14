"""Project reviewed expression changes as data. Never import or run a patch."""

from dataclasses import dataclass
import json

from agent_framework.schemas import canonical_digest, validate_sha256

from .evidence import OPERATIONS, identifier, require


# The input symbol and all output tokens are local constants. No literal,
# variable, callable name or expression is taken from a configuration or trial.
_STEPS = {
    "sort": "sorted({})", "first": "{}[0]", "last": "{}[-1]",
    "min": "min({})", "max": "max({})", "sum": "sum({})", "length": "len({})",
    "unique": "set({})", "list": "list({})", "tuple": "tuple({})",
    "scan_counts": "{{k: xs.count(k) for k in set({})}}",
    "group_counts": "dict(Counter({}))",
}
_LEGACY_PROFILE = {
    "hardware": "cpu", "topology": "single", "precision": "int",
    "engine_refs": {"execution": "toy@1"}, "dependencies": "stdlib-v1",
    "task": "count", "goal": "lower_latency", "timing_boundary": "compute_only",
    "cache_state": "warm", "bottleneck": "repeated_scans", "site_ref": "local@1",
}


@dataclass(frozen=True)
class ApprovedEdit:
    method: str
    before: str
    after: str

    @property
    def digest(self):
        return canonical_digest({"before": self.before, "after": self.after})


def _expression(steps):
    require(isinstance(steps, list) and 1 <= len(steps) <= 4)
    expression = "xs"
    for op in steps:
        require(isinstance(op, str) and op in _STEPS)
        if op in ("scan_counts", "group_counts"):
            require(len(steps) == 1)
        expression = _STEPS[op].format(expression)
    return expression


def approved_edits(cfg, profile_hash):
    """Freeze the effective receiver policy at authorization, including revocation."""
    if cfg.get("allow_code") is not True or cfg.get("purpose") != "development":
        return ()
    entries = cfg.get("approved_edits")
    if "approved_edits" not in cfg:
        # Preserve the original isolated rehearsal profile only. An explicit
        # empty list withdraws this grant as well.
        if not all(cfg["profile"].get(k) == v for k, v in _LEGACY_PROFILE.items()):
            return ()
        entries = [{"profile_sha256": profile_hash, "method": "group",
                    "before": ["scan_counts"], "after": ["group_counts"]}]
    require(isinstance(entries, list))
    edits = []
    for entry in entries:
        require(isinstance(entry, dict)
                and entry.keys() == {"profile_sha256", "method", "before", "after"})
        validate_sha256(entry["profile_sha256"])
        require(entry["method"] in OPERATIONS)
        if entry["profile_sha256"] != profile_hash or entry["method"] not in cfg["methods"]:
            continue
        edit = ApprovedEdit(entry["method"], _expression(entry["before"]), _expression(entry["after"]))
        require(edit.before != edit.after)
        edits.append(edit)
    return tuple(edits)


def public_environment(profile):
    if all(profile.get(k) == v for k, v in _LEGACY_PROFILE.items()):
        return {**_LEGACY_PROFILE, "engine_refs": dict(_LEGACY_PROFILE["engine_refs"]),
                "shape": profile["shape"].copy()}
    # Arbitrary site, package and framework labels can contain private values.
    return {"shape": profile["shape"].copy(),
            "software_sha256": canonical_digest({k: profile[k] for k in ("engine_refs", "dependencies")}),
            "profile_sha256": canonical_digest(profile)}


def target(cfg):
    current = cfg.get("current")
    require(isinstance(current, dict)
            and current.keys() == {"revision_id", "build_id", "workload_sha256"})
    require(identifier(current["revision_id"]) and identifier(current["build_id"]))
    validate_sha256(current["workload_sha256"])
    return canonical_digest(current)


def offer(db, row, binding, profile):
    if not binding.target or row["label"] != "supported":
        return None
    historical = db.execute(
        """SELECT facts FROM observations WHERE skill=? AND version=? AND source=?
           AND label='supported'""", (row["skill"], row["version"], row["source"])
    ).fetchone()
    require(historical)
    facts = json.loads(historical["facts"])
    if facts.get("share_code") is not True:
        return None
    edit = next((e for e in binding.edits if e.method == row["method"]
                 and e.digest == facts.get("edit_sha256")), None)
    if not edit:
        return None
    identity = {"skill_id": row["skill"], "version": str(row["version"]),
                "source_ref": row["source"], "profile_sha256": binding.profile,
                "edit_sha256": edit.digest, "target_sha256": binding.target}
    candidate_id = canonical_digest({**identity, "actor": binding.actor, "epoch": row["epoch"]})
    return {**identity, "candidate_id": candidate_id, "before": edit.before, "after": edit.after,
            "environment": public_environment(profile),
            "adoption_allowed": False, "retest_required": True}


def check_retest(obs, current, offered_digest):
    # candidate_id already binds the offered target. Applying the change
    # must produce a different revision and build on that same workload.
    require(offered_digest and obs.facts.get("edit_sha256") == offered_digest
            and obs.facts["share_code"] is False)
    for key in ("revision_id", "build_id", "workload_sha256"):
        unchanged = obs.facts[key] == canonical_digest({key: current[key]})
        require(unchanged == (key == "workload_sha256"))
    return obs.label == "supported"
