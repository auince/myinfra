"""Explicit opt-in for one reviewed synthetic change. Never import or run a patch."""

import json

from agent_framework.schemas import canonical_digest, validate_sha256

from .evidence import identifier, require


# The synthetic example is a closed projection. Arbitrary code supplied in a
# draft, a configuration file or an observation never reaches the consumer.
_EDIT = {
    "before": "{k: xs.count(k) for k in set(xs)}",
    "after": "dict(Counter(xs))",
}
EDIT_DIGEST = canonical_digest(_EDIT)
_ENVIRONMENT = {
    "hardware": "cpu", "topology": "single", "precision": "int",
    "engine_refs": {"execution": "toy@1"}, "dependencies": "stdlib-v1",
    "task": "count", "goal": "lower_latency", "timing_boundary": "compute_only",
    "cache_state": "warm", "bottleneck": "repeated_scans", "site_ref": "local@1",
}


def public_environment(profile):
    if any(profile.get(k) != v for k, v in _ENVIRONMENT.items()):
        return None
    return {**_ENVIRONMENT, "engine_refs": dict(_ENVIRONMENT["engine_refs"]),
            "shape": profile["shape"].copy()}


def target(cfg):
    if (cfg.get("allow_code") is not True or cfg.get("purpose") != "development"
            or not public_environment(cfg["profile"])):
        return None
    current = cfg.get("current")
    require(isinstance(current, dict)
            and current.keys() == {"revision_id", "build_id", "workload_sha256"})
    require(identifier(current["revision_id"]) and identifier(current["build_id"]))
    validate_sha256(current["workload_sha256"])
    return canonical_digest(current)


def offer(db, row, binding, profile):
    if not binding.target or row["label"] != "supported" or row["method"] != "group":
        return None
    historical = db.execute(
        """SELECT facts FROM observations WHERE skill=? AND version=? AND source=?
           AND label='supported'""", (row["skill"], row["version"], row["source"])
    ).fetchone()
    require(historical)
    facts = json.loads(historical["facts"])
    if facts.get("share_code") is not True or facts.get("edit_sha256") != EDIT_DIGEST:
        return None
    identity = {"skill_id": row["skill"], "version": str(row["version"]),
                "source_ref": row["source"], "profile_sha256": binding.profile,
                "edit_sha256": EDIT_DIGEST, "target_sha256": binding.target}
    candidate_id = canonical_digest({**identity, "actor": binding.actor, "epoch": row["epoch"]})
    return {**identity, "candidate_id": candidate_id, **_EDIT,
            "environment": public_environment(profile),
            "adoption_allowed": False, "retest_required": True}


def check_retest(obs, current):
    # candidate_id already binds the offered target. Applying the change
    # must produce a different revision and build on that same workload.
    require(obs.facts.get("edit_sha256") == EDIT_DIGEST and obs.facts["share_code"] is False)
    for key in ("revision_id", "build_id", "workload_sha256"):
        unchanged = obs.facts[key] == canonical_digest({key: current[key]})
        require(unchanged == (key == "workload_sha256"))
    return obs.label == "supported"
