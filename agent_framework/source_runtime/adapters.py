"""Local format projections for B0 integration. Never issue a SiteRunner attestation."""

from agent_framework.schemas import canonical_digest
from .policy import require


def deployment_fields(manifest):
    """Source-derived fragment for the #4 deployment, before freezing a workload."""
    fields = {}
    for name in ("torch", "vllm"):
        item = manifest["packages"][name]
        fields[name + "_commit"] = item["commit"]
        fields[name + "_source_sha256"] = item["source_sha256"]
        fields["torch" if name == "torch" else "vllm_version"] = item["version"]
        fields["torch_build_sha256" if name == "torch" else "build_sha256"] = item["build_sha256"]
    return fields


def _checked(backend, job, revision, build_id, binding):
    # Always ask the owner of the live channel. Never trust job.evidence() on an input object.
    observed = backend._evidence(job)
    expected = {**backend.scope, "revision_id": revision,
                "build_id": build_id, "binding_sha256": binding}
    require(all(observed[k] == v for k, v in expected.items()), "foreign execution")
    return observed


def inference_projection(backend, job, revision_id, build_id, frozen, target):
    """Only the source proof. An independent site must control service identity and lifetime."""
    workload = frozen["workload"]
    binding = canonical_digest(workload)
    require(frozen["mode"] == "service" and binding == frozen["workload_sha256"], "workload")
    observed = _checked(backend, job, revision_id, build_id, binding)
    require(observed["slot"].startswith("inference:") and observed["target"] == target,
            "wrong service")
    manifest = backend.inspect(revision_id, build_id)
    dep = workload["task_profile"]["deployment"]
    require(deployment_fields(manifest).items() <= dep.items(), "deployment mismatch")
    process = canonical_digest({k: observed[k] for k in (
        "task_id", "run_id", "attempt_id", "slot", "pid", "instance")})
    packages = {}
    for name in ("vllm", "torch"):
        require(name in observed["packages"], "missing service import")
        package = manifest["packages"][name]
        packages[name] = {
            "task_id": observed["task_id"], "target": target, "service_process_sha256": process,
            "workload_sha256": binding, "install_mode": "local_source", "loaded": True,
            **{k: package[k] for k in ("version", "commit", "source_sha256", "build_sha256")},
        }
    return {"kind": "local_exercise", "source_proof": {
        "packages": packages, "evidence_sha256": canonical_digest(observed),
    }}


def source_lock(manifest, processes):
    """Expected #5 identities. This lock alone contains no observation."""
    frameworks = {
        name: {key: manifest["packages"][name][key]
               for key in ("source_root", "commit", "build_sha256")}
        for name in ("trl", "torch", "vllm")
    }
    roles = set()
    for slot, names in processes.items():
        role, _, index = slot.partition(":")
        require(index and role in ("trainer", "rollout"), "invalid slot")
        roles.add(role)
        required = {"torch", "trl"} if role == "trainer" else set(frameworks)
        require(isinstance(names, list) and len(names) == len(set(names))
                and required <= set(names) <= frameworks.keys(), "slot coverage")
    require(roles == {"trainer", "rollout"}, "missing trainer or rollout")
    return {"frameworks": frameworks, "processes": processes}


def grpo_projection(backend, jobs, revision_id, build_id, plan):
    """One independently checked trainer or rollout child per frozen slot."""
    require(plan["data_kind"] == "replay", "expected B0 replay format")
    inputs = plan["spec"]["task_profile"]["inputs"]
    lock = inputs["source_lock"]
    slots = lock["processes"]
    manifest = backend.inspect(revision_id, build_id)
    require(lock == source_lock(manifest, slots) and slots.keys() == jobs.keys(), "lock or slots")
    require(sum(slot.startswith("trainer:") for slot in slots) >= inputs["params"]["trainer_dp_size"],
            "missing rank")
    require(lock["frameworks"]["vllm"]["build_sha256"] == inputs["sha256"]["rollout_build"]
            and all(item["commit"] == plan["git_commits"][name]
                    for name, item in lock["frameworks"].items()), "plan mismatch")
    binding = canonical_digest(plan)
    seen, receipts = set(), {}
    for slot, job in jobs.items():
        evidence = _checked(backend, job, revision_id, build_id, binding)
        pid = evidence["pid"]
        require(evidence["slot"] == slot and pid not in seen and
                set(slots[slot]) <= evidence["packages"].keys(), "wrong role or missing imports")
        seen.add(pid)
        receipts[slot] = {
            "process_id": f"local-{pid}-{evidence['instance']}", "verified": True,
            "run_id": evidence["run_id"], "attempt_id": evidence["attempt_id"],
            "binding_sha256": binding, "proof_sha256": canonical_digest(evidence),
            "frameworks": {name: lock["frameworks"][name] for name in slots[slot]},
        }
    return {"kind": "local_exercise", "receipts": receipts}
