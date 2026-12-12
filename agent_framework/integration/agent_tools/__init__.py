"""Offline integration preflight. This module never starts agents or dispatches tools."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Callable

from .observations import Capture, check_connections, unavailable


# Fingerprints cover selected Python sources in a composition without a .git directory.
_ROOT = Path(__file__).parents[2]
_PINS = {
    "registry": (
        "335c3c950b5f92c923050accd22797047a03a585", ("core/registry.py",),
        "82e1a20da98d110861c60c3973e7983c521240eca1f853bfb9ab08c1e18c448b",
    ),
    "inference": (
        "b2f78060ace165bfcdbfba270d521f82067e313f", ("pilots/vllm_baseline/*.py",),
        "8f6565edff1c14623548ef448e81eca60d3d4ddfc6ccdc17186773525c5ac81a",
    ),
    "training": (
        "d14482db4fb81a6e438e95d3cb7bc2b91653f7ad", ("pilots/grpo_baseline/*.py",),
        "e1e8a8d554c9fa405e29067329553b79e698a37ef9db189311367b921eace2b9",
    ),
    "timing": (
        "7ab42b7675b8411aea51d5c0ac24e3fb62767aaa",
        ("bench/gate0.py", "bench/timing.py", "bench/telemetry.py"),
        "28f37a85b2f2163dc02efe65bb390d7973620a8e9285be9995561d89109993d7",
    ),
    "measurements": (
        "e19f1edb58c8869b1dd4267ff585738f7b9e3f83", ("integration/measurements/*.py",),
        "41d5cb44cb150616c628ebbf632c636db0653f66a52db97bf8b632ee2d72ea14",
    ),
    "mcp_service": (
        "6fb3ebb7941bba340d2d00dd1d8a899e0684ca68",
        ("optimizer_tools/*.py", "optimizer_tools/examples/codex.toml",
         "optimizer_tools/examples/pi-mcp.json"),
        "9d6de17b30c8698105ae3633932a8f73d816b881b1c4f3601ec4bde775a3b745",
    ),
    "api_agent": (
        "9b95026a486bf46cccbebb0ba13890420d0c9d21",
        ("agents/api-optimizer/src/*.js", "agents/api-optimizer/cli.js",
         "agents/api-optimizer/package.json", "agents/api-optimizer/package-lock.json"),
        "b0df8c4f9c0a37290b6a1d83f8355de864abf3afc9e28975b72ea6f2ff34e36e",
    ),
    "source_revisions": (
        "b929be3cf92f56c7c7ace7e2276291f68ad7e37f", ("source_revisions/*.py",),
        "731d6b6e596b468d8e0f8ea60ac62a948f22c2a77d24be590dc7b97e77256479",
    ),
    "source_runtime": (
        "b4b04b6ff363b766352d1bf235b37fcd2514f231", ("source_runtime/*.py",),
        "fb5198bac965d24977c6270082128817ab19fc21a3cb8da207462278a225f346",
    ),
}


def _files(patterns, expected):
    digest = sha256()
    try:
        root = _ROOT.parent if patterns[0].startswith("agents/") else _ROOT
        selected = []
        for pattern in patterns:
            directory = root
            for part in Path(pattern).parent.parts:
                directory /= part
                if directory.is_symlink():
                    return "unverified"
            paths = sorted(directory.glob(Path(pattern).name))
            if not paths:
                return "missing"
            selected.extend(paths)
        for path in sorted(selected):
            if path.is_symlink() or not path.is_file():
                return "unverified"
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(sha256(path.read_bytes()).digest())
    except OSError:
        return "unverified"
    return "match" if digest.hexdigest() == expected else "mismatch"


@dataclass(frozen=True, repr=False)
class VersionRef:
    """Controller-held immutable reference. Never inferred from an Agent's response."""

    task_id: str
    revision_id: str
    evidence_id: str


def _role(ref, context):
    if ref is None:
        return {"status": "missing"}
    if (not isinstance(context, dict) or not isinstance(ref, VersionRef)
            or not all(isinstance(v, str) and v.strip() for v in
                       (ref.task_id, ref.revision_id, ref.evidence_id))
            or ref.task_id != context.get("task_id")):
        return {"status": "rejected"}
    try:
        return {"status": "reference_only",
                "revision_sha256": sha256(ref.revision_id.encode()).hexdigest(),
                "evidence_sha256": sha256(ref.evidence_id.encode()).hexdigest()}
    except UnicodeError:
        return {"status": "rejected"}


def _blocked(*missing, mock_call=None):
    return {**unavailable("Required backend or evidence unavailable"),
            "backend_delivered": False, "real_call": False,
            "selftest_mock_call": mock_call, "missing": list(missing)}


def preflight(*, context: dict | None = None, source: dict | None = None,
              build_id: str | None = None, compose: Callable[[dict], Capture] | None = None,
              api: Capture | None = None, codex: Capture | None = None,
              original: VersionRef | None = None, best: VersionRef | None = None,
              candidate: VersionRef | None = None) -> dict:
    """Report local sources and optional capture parity separately from real readiness."""
    modules = {
        name: {"pin": pin, "files": _files(patterns, digest)}
        for name, (pin, patterns, digest) in _PINS.items()
    }
    missing_sources = [name for name in ("mcp_service", "source_revisions", "source_runtime")
                       if modules[name]["files"] != "match"]

    return {
        **unavailable("Shared optimization service and clients have no verified integration"),
        "modules": modules,
        "blocked": {
            "composition": [*missing_sources, "trusted_runtime_policy_binding"],
            "api": (["api_agent"] if modules["api_agent"]["files"] != "match" else [])
                   + ["composition", "independent_measurement_and_check"],
            "native_codex": ["native_session_unverified", "composition"],
            "development_reuse": ["experience_backend", "authorized_candidate", "retest_receipt"],
            "execution": ["trusted_isolation", "engine", "verified_workload_process"],
        },
        "observations": check_connections(context=context, source=source, build_id=build_id,
                                          compose=compose, api=api, codex=codex),
        "roles": {"original": _role(original, context), "best": _role(best, context),
                  "candidate": _role(candidate, context)},
        "measurement": _blocked("execution", "measurement_backend", "verified_workload_process",
                                "independent_validation", mock_call="bench_run"),
        "kernel_analysis": {**_blocked("execution", "profiler", "kernel_trace", mock_call="profile_run"),
                            "optimization_potential": "unknown"},
        "skill_cards": _blocked("method_index", "task_isolation"),
        "experience": {"mode": "cold_start", "project_read": False, "project_write": False,
                       "reuse_matches": False, "builtin_skills": "separate",
                       "service_tested": False},
        "numerics": _blocked("execution", "frozen_workload_and_rules", "numerical_validator",
                             mock_call="check_run"),
        "real_path": _blocked("execution", "inference_concurrency_and_cache_or_training_resume"),
        "comparison": _blocked("registered_measurements", "independent_validation"),
        "final_review": _blocked("independent_process", "same_task_run_attempt_revision_build",
                                 "frozen_inputs_rules_evaluator", "original_candidate_original",
                                 "numerics", "real_path"),
    }
