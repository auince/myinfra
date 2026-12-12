"""Join two trusted SiteRunner exports. Source inspection belongs to the site."""

from dataclasses import dataclass
from pathlib import Path
import re

from agent_framework.schemas import canonical_digest, validate_sha256
from .freeze import load, require


@dataclass(frozen=True)
class Binding:
    attestation: Path
    proof: Path
    workload_sha256: str
    evidence: dict

    def check(self):
        """The site must retire these records when the leased process exits or changes."""
        for path, key in ((self.attestation, "attestation_sha256"), (self.proof, "source_proof_sha256")):
            require(canonical_digest(load(path)) == self.evidence[key], "service instance changed")


def bind_source(frozen, target, task_id, attestation, proof):
    """Match the service owner to both in-process imports, never the client environment."""
    require(attestation and proof and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", task_id or ""),
            "task and source proof")
    dep = frozen["workload"]["task_profile"]["deployment"]
    site, observed = load(attestation), load(proof)
    process = validate_sha256(site.get("service_process_sha256"))
    identity = {
        "task_id": task_id, "target": target, "service_process_sha256": process,
        "workload_sha256": frozen["workload_sha256"],
    }
    packages = {}
    for name in ("vllm", "torch"):
        packages[name] = {
            **identity, "install_mode": "local_source", "loaded": True,
            "version": dep["vllm_version" if name == "vllm" else "torch"],
            "commit": dep[name + "_commit"], "source_sha256": dep[name + "_source_sha256"],
            "build_sha256": dep["build_sha256" if name == "vllm" else "torch_build_sha256"],
        }
    evidence = validate_sha256(observed.get("evidence_sha256"))
    expected = {"packages": packages, "evidence_sha256": evidence}
    digest = canonical_digest(expected)
    require(canonical_digest(observed) == digest, "loaded framework proof")
    approval = {**identity, "deployment": dep, "exclusive": True, "bwrap": True,
                "worker_start": "spawn", "source_proof_sha256": digest}
    require(canonical_digest(site) == canonical_digest(approval), "site attestation")
    return Binding(attestation, proof, frozen["workload_sha256"], {
        "task_sha256": canonical_digest({"task_id": task_id}), "service_process_sha256": process,
        "attestation_sha256": canonical_digest(site), "source_proof_sha256": digest,
        "evidence_sha256": evidence,
    })
