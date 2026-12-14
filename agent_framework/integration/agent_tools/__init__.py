"""Offline integration preflight. This module never starts agents or dispatches tools."""

from dataclasses import dataclass
from hashlib import sha256
import os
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
        "f675c8f7261d65e78415652f4b11dde81cbe2775", ("pilots/vllm_baseline/*.py",),
        "7b39f4986676cc31913913e40eb657f0b13fba9de2251f589a01d243e53fec36",
    ),
    "training": (
        "9087b44783f4892103d2f54206bee4063aec04ca", ("pilots/grpo_baseline/*.py",),
        "e1e8a8d554c9fa405e29067329553b79e698a37ef9db189311367b921eace2b9",
    ),
    "timing": (
        "464fb9cc2fe70f9bc1f9daa0b2ba70a2b4ff9f40",
        ("bench/gate0.py", "bench/timing.py", "bench/telemetry.py"),
        "28f37a85b2f2163dc02efe65bb390d7973620a8e9285be9995561d89109993d7",
    ),
    "measurements": (
        "6f5816051335bf081a65deae969121c5c983a04d", ("integration/measurements/*.py",),
        "6c464829b67413a093df415934ffbcc3fbada9d03e514a7ee40e037f3304dbe5",
    ),
    "mcp_service": (
        "107c2a08d1892e54a4814f2780bb020a2f63bec3",
        ("optimizer_tools/*.py", "optimizer_tools/examples/codex.toml",
         "optimizer_tools/examples/pi-mcp.json"),
        "d83a6ac11eb7c5f8be1d239d53bad57a81bf2588ac93bcfa8561b1042551a4ee",
    ),
    "experience": (
        "549e298d224aee63f23b0eb4c0b7d97a24c0fe70", ("experience/*.py",),
        "8ba20ec058e0f9c6dcd9e9da0d2144f40471104a172f6f950862575ef24ec257",
    ),
    "methods": (
        "416f97d1e8745f79a2af8ff74ae05c539a2bcdff", ("skills_loader.py",),
        "d4ec789e5a6ea3d49b159f4dc3311abb61fb2049653bf8f5493359ceb66bb14e",
    ),
    "kernel": (
        "416f97d1e8745f79a2af8ff74ae05c539a2bcdff",
        ("skills/kernel-utilization-analysis/scripts/kernel_util.py", "skills/index.json"),
        "f4f4d7d0df98d67cbc3a155f026a7bb61a052551cbb5558d57dfb687fa2da0f5",
    ),
    "api_agent": (
        "9b95026a486bf46cccbebb0ba13890420d0c9d21",
        ("agents/api-optimizer/src/*.js", "agents/api-optimizer/cli.js",
         "agents/api-optimizer/package.json", "agents/api-optimizer/package-lock.json"),
        "b0df8c4f9c0a37290b6a1d83f8355de864abf3afc9e28975b72ea6f2ff34e36e",
    ),
    "source_revisions": (
        "de13841e588669063b11e88c3c9d13e541e0463f", ("source_revisions/*.py",),
        "c20bc17f0ea07a7275890b60056799392c2f5345e78db004163cba63fd6ef1e1",
    ),
    "source_runtime": (
        "a0a557c54d9c4b172f7aadc3f0f4091e1a38396a", ("source_runtime/*.py",),
        "5966e65e736d9a84ff5ceb0668d121b40beaf1974b55230789a20d48b83c1937",
    ),
}


# Choose a whole reviewed set. Never select a version from observed file contents.
PROFILE_ENV = "MYINFRA_AGENT_TOOLS_PROFILE"
ROLLBACK_PROFILES = ("edit-rollback", "edit-rollback-confirmed")
SEARCH_PROFILES = ("profile-search", *ROLLBACK_PROFILES)
TIME_PROFILE = "time-inspector"
TREE_PROFILE = "optimization-tree"
LOOP_PROFILE = "continuous-loop"
PAUSE_PROFILE = "continuous-pause"
DIAGNOSTIC_PROFILE = "continuous-diagnostic"
SYNC_PROFILE = "continuous-20261214"
PARALLEL_PROFILE = "continuous-200"
PROFILES = ("legacy", "grant-count", "grant-select", *SEARCH_PROFILES, TIME_PROFILE,
            TREE_PROFILE, LOOP_PROFILE, PAUSE_PROFILE, DIAGNOSTIC_PROFILE, SYNC_PROFILE, PARALLEL_PROFILE)
_TREE = {
    "source_revisions": (
        "6dc5a9a68be09756e57ed53132d6c2cc3bedf500", _PINS["source_revisions"][1],
        "8891ff41f04c2870f3574f3185117a4c33078ccb262b425156159eb9a8060307",
    ),
    "mcp_service": (
        "359f3aa213a66575e13607c75d14c01331970511", _PINS["mcp_service"][1],
        "1fc966471147bf8fce2d4bdc22f10868a77dd3122be5d4ba63a26e378d7c7590",
    ),
    "optimization_tree": (
        "40d24df6ba99890a3faa06c261a3c8b8374ab7dc", ("optimization_tree/*.py",),
        "b3d81d32f57641e11e6650fedc27f2a6abd1bb40377f99244f353effbf574458",
    ),
    "api_agent": (
        "f231fc3f679fe2c7a8d56796ef4b229fbf7fae2e",
        (*_PINS["api_agent"][1], "agents/api-optimizer/test/fixture.js",
         "agents/api-optimizer/test/tree-fixture.js", "agents/api-optimizer/test/tree-loopback.js"),
        "26000688f5624a624034cbadaaaa7d39b547daeb742d717bb488b01ba29483ca",
    ),
}
_LOOP = {
    "api_agent": (
        "55d88c9c04a648e83328192fb00e0e384d5621a0", _PINS["api_agent"][1],
        "2647f24dbc6e7ec1efba3b0b909d441047002d0888fbe6750981b95d195e55b7",
    ),
    "optimization_tree": (
        "9c4bc90ccd2afd8c3b909caa8819f9d0af9f0201", _TREE["optimization_tree"][1],
        "e281d5f9345b9aa7b84b53e72df3e0d8166627f5231e5a6984db5c176971b074",
    ),
    "mcp_service": (
        "e2a871bbc1923d5d8fab2f4d8daf52eca477feb8", _PINS["mcp_service"][1],
        "01d0aef682872d36e00cb7d934fd2611d0feb12945c65682b1809ad10011e0c2",
    ),
}
_GRANT = {
    "mcp_service": (
        "43083a9da5613f6d097fda298c9da35b917eb251", _PINS["mcp_service"][1],
        "d3b1692d7ab51571a7e4991177d5b7551b82ef2e411630ca45dea3914a5d60fa",
    ),
    "api_agent": (
        "91a2ed33dc001dce8931d1dfabd1b3b21aa072b4", _PINS["api_agent"][1],
        "94b323113731a778513005e65842490dffb6f1dac79b0ed3e74cd97265ed5ccb",
    ),
}
_CONFIRMED_API = (
    "accf9e4a057ecc1725f3ed81b52e9dccb37b0358", _PINS["api_agent"][1],
    "ef8c9313c6c465a83e6668fdc701f6089395c0c1697a18f49b5b56a18026a5c2",
)
_TIME_MEASUREMENTS = (
    "f56672ac867d4df4e4ee522e6bd68e77d9bd7867", _PINS["measurements"][1],
    "2689dbef09ff4c23e6ade85277a1215840f6e0d814f78c8391e9b2386b0fcb2d",
)
_SEARCH_SERVICE = (
    "e692e967067c8bac3e9e65853064983779482ecb", _PINS["mcp_service"][1],
    "0f42d12818e364e31a9672a5a74298ebb712675c2c928b2d76544c40d4f8df47",
)
_SELECT = (
    "36f44e828ee669437bc906fd5aa09020d5522583", _PINS["experience"][1],
    "d79aefd1e1348f42cd68f5de997525ca367b66fa8564660bad6fef8c4c399976",
)


def profile_name(profile=None):
    name = os.environ.get(PROFILE_ENV, "legacy") if profile is None else profile
    if name not in PROFILES:
        raise ValueError("Unknown integration profile")
    return name


def _pins(profile):
    if profile == PARALLEL_PROFILE:
        return {**_pins(SYNC_PROFILE), "api_agent": (
            "d7c4e4588a4778f148fbaf8d47b0708dc954aaf4", _LOOP["api_agent"][1],
            "ba8e77dfa910c27b491f884b1465b3bde1048fbecd564687f1a68e6be6d213c7",
        )}
    if profile == SYNC_PROFILE:
        pins = _pins(DIAGNOSTIC_PROFILE)
        # The tree and MCP commits only add tests/docs. Their source digests stay pinned.
        pins["optimization_tree"] = ("07b6848664e9f30db9ae538aa35c362f321e87e3",
                                     *pins["optimization_tree"][1:])
        pins["mcp_service"] = ("2c10bdcc9070e23b45c987c3bacf41cc5e7925b0",
                               *pins["mcp_service"][1:])
        pins["api_agent"] = (
            "b3238e1c0a1a0a9216580fb47efb679b369c2f42", pins["api_agent"][1],
            "989059619ddbf1a30b4a019091635836094b5cfb2408f02180abc757b721f133",
        )
        pins["experience"] = (
            "b5cfdbefc95f6589b91d1a206d5861af4a1e4919", pins["experience"][1],
            "4cdc799e20eff2b96ed889da33c9ef0908e5d5e1789f23498b2170742b1be383",
        )
        return pins
    if profile == DIAGNOSTIC_PROFILE:
        return {**_pins(PAUSE_PROFILE), "api_agent": (
            "d08f08d9113c70fd327a06420d3f2706bbb30fd7", _LOOP["api_agent"][1],
            "2e3618760c330c5050f3a8f93da705882627cd883e7358044b6e6c5cabfd786b",
        )}
    if profile == PAUSE_PROFILE:
        return {**_pins(LOOP_PROFILE), "optimization_tree": (
            "c6ebc708bee22b5b6dd6a2ce4795314723003231", _TREE["optimization_tree"][1],
            "7a979e784ac92a9b6340e14aa368a29b29e4af5a3819b73f1ebc726e1e09d028",
        )}
    if profile == LOOP_PROFILE:
        return {**_pins(TREE_PROFILE), **_LOOP}
    if profile == TREE_PROFILE:
        return {**_pins(TIME_PROFILE), **_TREE}
    if profile == "legacy":
        return _PINS
    pins = {**_PINS, **_GRANT}
    if profile == "grant-select":
        pins["experience"] = _SELECT
    if profile in (*SEARCH_PROFILES, TIME_PROFILE):
        pins["mcp_service"] = _SEARCH_SERVICE
    if profile in ("edit-rollback-confirmed", TIME_PROFILE):
        pins["api_agent"] = _CONFIRMED_API
    if profile == TIME_PROFILE:
        pins["measurements"] = _TIME_MEASUREMENTS
    return pins


def _files(patterns, expected):
    digest = sha256()
    try:
        root = _ROOT.parent if patterns[0].startswith(("agents/", "skills/")) else _ROOT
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


def preflight(*, profile: str | None = None, context: dict | None = None, source: dict | None = None,
              build_id: str | None = None, compose: Callable[[dict], Capture] | None = None,
              api: Capture | None = None, codex: Capture | None = None,
              original: VersionRef | None = None, best: VersionRef | None = None,
              candidate: VersionRef | None = None) -> dict:
    """Report local sources and optional capture parity separately from real readiness."""
    profile = profile_name(profile)
    modules = {
        name: {"pin": pin, "files": _files(patterns, digest)}
        for name, (pin, patterns, digest) in _pins(profile).items()
    }
    missing_sources = [name for name in ("mcp_service", "source_revisions", "source_runtime")
                       if modules[name]["files"] != "match"]

    return {
        **unavailable("Shared optimization service and clients have no verified integration"),
        **({"profile": profile} if profile != "legacy" else {}),
        "modules": modules,
        "blocked": {
            "composition": [*missing_sources, "trusted_runtime_policy_binding"],
            "api": (["api_agent"] if modules["api_agent"]["files"] != "match" else [])
                   + ["composition", "independent_measurement_and_check"],
            "native_codex": ["native_session_unverified", "composition"],
            "development_reuse": (
                (["experience_backend"] if modules["experience"]["files"] != "match" else [])
                + ["authorized_candidate", "retest_receipt"]
            ),
            "execution": ["trusted_isolation", "engine", "verified_workload_process"],
        },
        "observations": check_connections(context=context, source=source, build_id=build_id,
                                          compose=compose, api=api, codex=codex),
        "roles": {"original": _role(original, context), "best": _role(best, context),
                  "candidate": _role(candidate, context)},
        "measurement": _blocked("execution", "measurement_backend", "verified_workload_process",
                                "independent_validation", mock_call="bench_run"),
        "kernel_analysis": {**_blocked("execution", "profiler", "kernel_trace", mock_call="profile_run"),
                            "backend_delivered": modules["kernel"]["files"] == "match",
                            "optimization_potential": "unknown"},
        "skill_cards": {**_blocked("trusted_grant", "task_isolation"),
                        "backend_delivered": modules["methods"]["files"] == "match"},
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
