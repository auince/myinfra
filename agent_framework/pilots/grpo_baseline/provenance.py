"""Bind normalized receipts from the site's source verifier. No environment probing."""

from pathlib import Path
import re

from agent_framework.schemas import canonical_digest, validate_sha256

from .config import label, require


def validate_lock(lock, commits, rollout_build, trainer_dp_size):
    """The same framework identities are frozen for every arm and process."""
    require(isinstance(lock, dict), "missing source_lock from the site verifier")
    frameworks, processes = lock.get("frameworks"), lock.get("processes")
    require(isinstance(frameworks, dict) and set(frameworks) == {"trl", "torch", "vllm"},
            "expected source identities for trl, torch and vllm")
    for name, identity in frameworks.items():
        require(isinstance(identity, dict), f"missing source identity for {name}")
        root = Path(label(identity.get("source_root"), name + ".source_root"))
        require(root.is_absolute(), "expected local source_root")
        commit = label(identity.get("commit"), name + ".commit")
        require(re.fullmatch("[a-f0-9]{40}", commit), f"expected full {name} commit")
        if name in commits:
            require(commit == commits[name], f"unexpected {name} commit")
        validate_sha256(identity.get("build_sha256"), field=name + ".build_sha256")
    require(frameworks["vllm"]["build_sha256"] == rollout_build, "rollout build mismatch")
    require(isinstance(processes, dict), "missing expected processes")
    roles = set()
    for slot, packages in processes.items():
        role, _, suffix = slot.partition(":")
        require(role in ("trainer", "rollout") and suffix, "expected trainer:<id> or rollout:<id>")
        roles.add(role)
        required = {"trl", "torch"} if role == "trainer" else set(frameworks)
        require(isinstance(packages, list) and required <= set(packages) <= frameworks.keys(),
                f"incomplete source lock for {slot}")
    require(roles == {"trainer", "rollout"}, "trainer and rollout process locks required")
    require(sum(k.startswith("trainer:") for k in processes) >= trainer_dp_size,
            "missing training rank source locks")


def bind_processes(plan, run_id, attempt_id, receipts):
    """Validate coverage and identity only. The common verifier owns attestation."""
    if plan["data_kind"] == "simulated":
        require(receipts is None, "simulated capture cannot present site receipts")
        return None
    inputs = plan["spec"]["task_profile"]["inputs"]
    lock = inputs.get("source_lock")
    validate_lock(lock, plan["git_commits"], inputs["sha256"]["rollout_build"],
                  inputs["params"]["trainer_dp_size"])
    require(isinstance(receipts, dict) and receipts.keys() == lock["processes"].keys(),
            "missing or unexpected process receipts")
    binding = canonical_digest(plan)
    seen = set()
    for slot, packages in lock["processes"].items():
        item = receipts[slot]
        require(isinstance(item, dict) and item.get("verified") is True,
                f"unverified source receipt for {slot}")
        pid = label(item.get("process_id"), "process_id")
        require(pid not in seen, "duplicate process_id")
        seen.add(pid)
        require((item.get("run_id"), item.get("attempt_id"), item.get("binding_sha256"))
                == (run_id, attempt_id, binding), f"stale source receipt for {slot}")
        expected = {name: lock["frameworks"][name] for name in packages}
        require(item.get("frameworks") == expected, f"source or build mismatch for {slot}")
        validate_sha256(item.get("proof_sha256"), field=slot + ".proof_sha256")
    return canonical_digest(receipts)
