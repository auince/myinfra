"""SQLite metadata ledger and SHA-256 content-addressed artifact registry."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any
from uuid import uuid4

from agent_framework.schemas.contracts import (
    ContractError,
    _validate_json_tree,
    canonical_digest,
    parallel_topology,
    validate_benchmark_result,
    validate_ref,
    validate_site_profile,
    validate_workload_spec,
)
from agent_framework.store import Store


_INFERENCE_METRICS: tuple[tuple[str, bool | None], ...] = (
    ("output_tok_s", True),
    ("ttft_p50_ms", False),
    ("ttft_p95_ms", False),
    ("ttft_p99_ms", False),
    ("tpot_p50_ms", False),
    ("tpot_p95_ms", False),
    ("tpot_p99_ms", False),
    ("itl_p95_ms", False),
    ("error_rate", False),
    ("zero_token_requests", None),
    ("greedy_exact_match_rate", None),
    ("logprob_cos_sim_min", None),
)

_TRAINING_METRICS: tuple[tuple[str, bool | None], ...] = (
    ("effective_completion_tok_s", True),
    ("rollouts_per_s", True),
    ("wall_s", False),
    ("step_mean_s", False),
    ("step_p90_s", False),
    ("stale_drop_fraction", False),
    ("clip_fraction", None),
    ("gpu_active_concurrency_frac", True),
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical_json(doc: dict[str, Any]) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_file(path: Path) -> tuple[str, int]:
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            hasher.update(chunk)
            total += len(chunk)
    return hasher.hexdigest(), total


def _compare_metric(
    baseline_val: Any,
    candidate_val: Any,
    *,
    higher_is_better: bool | None,
    comparable: bool,
) -> dict[str, Any]:
    result = {
        "baseline": baseline_val,
        "candidate": candidate_val,
        "delta": None,
        "speedup": None,
    }
    if (
        not comparable
        or type(baseline_val) not in (int, float)
        or type(candidate_val) not in (int, float)
    ):
        return result

    try:
        delta = candidate_val - baseline_val
    except OverflowError:
        delta = None
    if isinstance(delta, int) or (delta is not None and math.isfinite(delta)):
        result["delta"] = delta

    if higher_is_better is None:
        return result
    numerator, denominator = (
        (candidate_val, baseline_val) if higher_is_better else (baseline_val, candidate_val)
    )
    if denominator <= 0:
        return result
    try:
        speedup = numerator / denominator
    except OverflowError:
        return result
    if math.isfinite(speedup):
        result["speedup"] = speedup
    return result


def _compare_section(
    base_section: dict[str, Any] | None,
    cand_section: dict[str, Any] | None,
    metric_specs: tuple[tuple[str, bool | None], ...],
    *,
    comparable: bool,
) -> dict[str, dict[str, Any]] | None:
    if base_section is None and cand_section is None:
        return None
    base_map = base_section or {}
    cand_map = cand_section or {}
    compared: dict[str, dict[str, Any]] = {}
    for metric, higher_is_better in metric_specs:
        b_val = base_map.get(metric)
        c_val = cand_map.get(metric)
        if b_val is not None or c_val is not None:
            compared[metric] = _compare_metric(
                b_val, c_val, higher_is_better=higher_is_better, comparable=comparable
            )
    return compared


def _primary(spec: dict) -> tuple[str, bool | None]:
    metric = spec["primary_metric"]
    known = dict(_INFERENCE_METRICS if spec["kind"] == "inference" else _TRAINING_METRICS)
    if isinstance(metric, str):
        return metric, known.get(metric)
    if metric["name"] in known and known[metric["name"]] != metric["higher_is_better"]:
        raise ContractError("primary metric direction conflicts with a built-in metric")
    return metric["name"], metric["higher_is_better"]


def _validate_bindings(doc: dict, spec: dict | None, site: dict | None) -> None:
    """Bind measurements to the frozen recipe, not to a mutable candidate checkout."""
    provenance = doc["provenance"]
    devices = provenance["gpu_uuids"]
    if site is not None:
        registered = {d["uuid"]: d for d in site["devices"]}
        if not set(devices) <= registered.keys():
            raise ContractError("gpu_uuids are not in the registered site")
        if doc["status"] == "succeeded" and any(registered[d].get("protected") for d in devices):
            raise ContractError("protected site device cannot receive a benchmark score")
    if spec is None:
        if "workload_sha256" in provenance:
            raise ContractError("workload_sha256 requires a registered workload")
        return
    if spec["site_ref"] != doc["site_ref"]:
        raise ContractError("site_ref does not match the registered workload")
    if "workload_sha256" in provenance and provenance["workload_sha256"] != canonical_digest(spec):
        raise ContractError("workload_sha256 does not match the frozen WorkloadSpec")
    if doc["status"] != "succeeded":
        return
    if "task_profile" in spec and "workload_sha256" not in provenance:
        raise ContractError("workload_sha256 is required for a frozen task_profile")
    if site is None and ("task_profile" in spec or "workload_sha256" in provenance):
        raise ContractError("successful runs with a workload digest require a registered site")
    if doc["engine_refs"] != spec["engine_refs"]:
        raise ContractError("engine_refs differ from the registered workload")
    if len(devices) != spec["target_world_size"]:
        raise ContractError("GPU count differs from target_world_size")
    for key in ("timing_boundary", "target_world_size", "global_batch_size", "per_rank_batch",
                "train_token_budget", "steps"):
        if spec.get(key) is not None and doc["workload"].get(key) != spec[key]:
            raise ContractError(f"workload.{key} differs from the registered workload")
    if parallel_topology(doc["workload"]) != parallel_topology(spec):
        raise ContractError("parallel topology differs from the registered workload")
    section = doc[spec["kind"]] or {}
    metric, _ = _primary(spec)
    value = section.get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise ContractError(f"expected a nonnegative primary metric {spec['kind']}.{metric}")


def _comparison_reasons(baseline: dict, candidate: dict) -> list[str]:
    reasons = []
    if baseline["run_id"] == candidate["run_id"]:
        reasons.append("run_id must differ")
    if candidate.get("comparison_run_id") not in (None, baseline["run_id"]):
        reasons.append("candidate.comparison_run_id mismatch")
    for role, result in (("baseline", baseline), ("candidate", candidate)):
        judge = result["judge"]
        if result["status"] != "succeeded":
            reasons.append(f"{role}.status={result['status']}")
        if judge["verdict"] != "PASS":
            reasons.append(f"{role}.verdict={judge['verdict']}")
        if (judge.get("window_spread_pct") or 0) > 10:
            reasons.append(f"{role}.window_spread_pct>10")
        if (result["inference"] or {}).get("slo_passed") is False:
            reasons.append(f"{role}.slo_failed")
        if judge.get("real_path_passed") is False:
            reasons.append(f"{role}.real_path_failed")
        if result["stability"].get("oom_hang_nan"):
            reasons.append(f"{role}.unstable")
    for key in ("site_ref", "workload_ref", "engine_refs"):
        if baseline[key] != candidate[key]:
            reasons.append(f"{key} mismatch")
    if any(bool(baseline[k]) != bool(candidate[k]) for k in ("training", "inference")):
        reasons.append("kind mismatch")
    for section, keys in (
        ("workload", ("timing_boundary", "target_world_size", "global_batch_size",
                      "per_rank_batch", "steps", "train_token_budget", "cache_state")),
        ("provenance", ("gpu_uuids", "workload_sha256", "compile_cache_state",
                        "workload_snapshot", "dataset_hash", "seeds", "env_manifest",
                        "constraints_file")),
        ("judge", ("evaluator_sha256", "final_mode")),
    ):
        for key in keys:
            if baseline[section].get(key) != candidate[section].get(key):
                reasons.append(f"{section}.{key} mismatch")
    return reasons


class ArtifactRegistry:
    """SQLite-backed v2.0 contract ledger with content-addressed artifact blobs."""

    def __init__(
        self, root_dir: str | Path, *, a0_store_dir: str | Path | None = None
    ) -> None:
        self.root_dir = Path(root_dir)
        self.db_path = self.root_dir / "registry.sqlite3"
        self.blobs_dir = self.root_dir / "blobs"
        self.a0_store_dir = Path(a0_store_dir) if a0_store_dir is not None else None

        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.db_path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def _init_db(self) -> None:
        with self.connect() as db:
            db.execute(
                """CREATE TABLE IF NOT EXISTS site_profiles (
                    site_ref TEXT PRIMARY KEY,
                    site_id TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    runner TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS workload_specs (
                    workload_ref TEXT PRIMARY KEY,
                    workload_id TEXT NOT NULL,
                    revision TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    site_ref TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS benchmark_results (
                    run_id TEXT PRIMARY KEY,
                    schema_version TEXT NOT NULL,
                    sop_step TEXT NOT NULL,
                    site_ref TEXT NOT NULL,
                    workload_ref TEXT NOT NULL,
                    experiment_id TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    tier_measured TEXT,
                    status TEXT NOT NULL,
                    digest TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                )"""
            )
            db.execute(
                """CREATE TABLE IF NOT EXISTS artifacts (
                    artifact_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    run_id TEXT,
                    filename TEXT,
                    sha256 TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    blob_relpath TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )"""
            )

    def register_site_profile(self, doc: dict[str, Any]) -> dict[str, str]:
        validate_site_profile(doc)
        site_ref = f"{doc['site_id']}@{doc['revision']}"
        digest = canonical_digest(doc)
        payload = _canonical_json(doc)
        created_at = _timestamp()

        with self.connect() as db:
            # Serialize the identity lookup and insert across concurrent writers.
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT digest FROM site_profiles WHERE site_ref = ?",
                (site_ref,),
            ).fetchone()
            if existing is not None:
                if existing["digest"] == digest:
                    return {"site_ref": site_ref, "digest": digest}
                raise ContractError(
                    f"Conflicting revision overwrite for site_ref {site_ref!r}: "
                    f"existing digest {existing['digest']}, got {digest}"
                )
            db.execute(
                """INSERT INTO site_profiles
                   (site_ref, site_id, revision, runner, digest, payload_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    site_ref,
                    doc["site_id"],
                    doc["revision"],
                    doc["runner"],
                    digest,
                    payload,
                    created_at,
                ),
            )
        return {"site_ref": site_ref, "digest": digest}

    def get_site_profile(self, site_ref: str) -> dict[str, Any] | None:
        validate_ref(site_ref, field="site_ref")
        with self.connect() as db:
            row = db.execute(
                "SELECT payload_json FROM site_profiles WHERE site_ref = ?",
                (site_ref,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def register_workload_spec(
        self, doc: dict[str, Any], *, require_site: bool = False
    ) -> dict[str, str]:
        validate_workload_spec(doc)
        _primary(doc)
        workload_ref = f"{doc['workload_id']}@{doc['revision']}"
        digest = canonical_digest(doc)
        payload = _canonical_json(doc)
        created_at = _timestamp()

        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if require_site:
                site_row = db.execute(
                    "SELECT 1 FROM site_profiles WHERE site_ref = ?",
                    (doc["site_ref"],),
                ).fetchone()
                if site_row is None:
                    raise ContractError(
                        f"Referenced site_ref {doc['site_ref']!r} is not registered"
                    )
            existing = db.execute(
                "SELECT digest FROM workload_specs WHERE workload_ref = ?",
                (workload_ref,),
            ).fetchone()
            if existing is not None:
                if existing["digest"] == digest:
                    return {"workload_ref": workload_ref, "digest": digest}
                raise ContractError(
                    f"Conflicting revision overwrite for workload_ref {workload_ref!r}: "
                    f"existing digest {existing['digest']}, got {digest}"
                )
            db.execute(
                """INSERT INTO workload_specs
                   (workload_ref, workload_id, revision, kind, site_ref, digest, payload_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    workload_ref,
                    doc["workload_id"],
                    doc["revision"],
                    doc["kind"],
                    doc["site_ref"],
                    digest,
                    payload,
                    created_at,
                ),
            )
        return {"workload_ref": workload_ref, "digest": digest}

    def get_workload_spec(self, workload_ref: str) -> dict[str, Any] | None:
        validate_ref(workload_ref, field="workload_ref")
        with self.connect() as db:
            row = db.execute(
                "SELECT payload_json FROM workload_specs WHERE workload_ref = ?",
                (workload_ref,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def record_benchmark_result(
        self,
        doc: dict[str, Any],
        *,
        kind: str | None = None,
        require_refs: bool = False,
    ) -> dict[str, str]:
        validate_benchmark_result(doc, kind=kind)
        run_id = doc["run_id"]
        digest = canonical_digest(doc)
        payload = _canonical_json(doc)
        recorded_at = _timestamp()

        spec = self.get_workload_spec(doc["workload_ref"])
        site = self.get_site_profile(doc["site_ref"])
        if require_refs and (spec is None or site is None):
            raise ContractError("Both site_ref and workload_ref must be registered")
        if spec is not None and kind is not None and spec["kind"] != kind:
            raise ContractError("kind does not match registered WorkloadSpec")
        _validate_bindings(doc, spec, site)
        if require_refs:
            self._check_evidence(doc)

        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute(
                "SELECT digest, recorded_at FROM benchmark_results WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if existing is not None:
                if existing["digest"] == digest:
                    return {
                        "run_id": run_id,
                        "digest": digest,
                        "recorded_at": existing["recorded_at"],
                    }
                raise ContractError(
                    f"Conflicting benchmark result for run_id {run_id!r}: "
                    f"existing digest {existing['digest']}, got {digest}"
                )

            db.execute(
                """INSERT INTO benchmark_results
                   (run_id, schema_version, sop_step, site_ref, workload_ref,
                    experiment_id, verdict, tier_measured, status, digest,
                    payload_json, recorded_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    run_id,
                    doc["schema_version"],
                    doc["sop_step"],
                    doc["site_ref"],
                    doc["workload_ref"],
                    doc["experiment_id"],
                    doc["judge"]["verdict"],
                    doc["judge"]["tier_measured"],
                    doc["status"],
                    digest,
                    payload,
                    recorded_at,
                ),
            )
        return {"run_id": run_id, "digest": digest, "recorded_at": recorded_at}

    def get_benchmark_result(self, run_id: str) -> dict[str, Any] | None:
        if not isinstance(run_id, str) or not run_id.strip():
            raise ContractError(f"run_id: expected non-empty string, got {run_id!r}")
        with self.connect() as db:
            row = db.execute(
                "SELECT payload_json FROM benchmark_results WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row is not None else None

    def list_benchmark_results(
        self,
        *,
        workload_ref: str | None = None,
        experiment_id: str | None = None,
        site_ref: str | None = None,
        verdict: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[str] = []
        filters = (
            ("workload_ref", workload_ref),
            ("experiment_id", experiment_id),
            ("site_ref", site_ref),
            ("verdict", verdict),
            ("status", status),
        )
        for column, value in filters:
            if value is not None:
                clauses.append(f"{column} = ?")
                params.append(value)

        sql = "SELECT payload_json FROM benchmark_results"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY rowid ASC"

        with self.connect() as db:
            rows = db.execute(sql, params).fetchall()
        return [json.loads(row["payload_json"]) for row in rows]

    def put_artifact(
        self,
        source: bytes | Path,
        kind: str,
        *,
        run_id: str | None = None,
        filename: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(kind, str) or not kind.strip():
            raise ContractError(f"kind: expected non-empty string, got {kind!r}")
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ContractError(f"run_id: expected non-empty string, got {run_id!r}")
        if filename is not None and (
            not isinstance(filename, str) or not filename.strip()
        ):
            raise ContractError(
                f"filename: expected non-empty string, got {filename!r}"
            )

        meta = {} if metadata is None else metadata
        if not isinstance(meta, dict):
            raise ContractError(
                f"metadata: expected dict or None, got {type(meta).__name__}"
            )
        _validate_json_tree(meta, "metadata")

        if isinstance(source, (bytes, bytearray)):
            stream = io.BytesIO(source)
        elif isinstance(source, Path):
            if not source.is_file():
                raise FileNotFoundError(f"Artifact source file not found: {source}")
            stream = source.open("rb")
            if filename is None:
                filename = source.name
        else:
            raise TypeError(
                f"source: expected bytes or pathlib.Path, got {type(source).__name__}"
            )

        # Hash exactly the bytes being staged, including for multi-GB profiler traces.
        with stream:
            hasher = hashlib.sha256()
            size_bytes = 0
            fd, tmp_name = tempfile.mkstemp(dir=self.blobs_dir, prefix=".upload.")
            try:
                with os.fdopen(fd, "wb") as handle:
                    while chunk := stream.read(1024 * 1024):
                        hasher.update(chunk)
                        size_bytes += len(chunk)
                        handle.write(chunk)
                sha256 = hasher.hexdigest()
                blob_relpath = str(Path("blobs") / sha256[:2] / sha256)
                blob_path = self.root_dir / blob_relpath
                blob_path.parent.mkdir(parents=True, exist_ok=True)
                if not blob_path.is_file() or _sha256_file(blob_path) != (sha256, size_bytes):
                    os.replace(tmp_name, blob_path)
            finally:
                Path(tmp_name).unlink(missing_ok=True)

        artifact_id = str(uuid4())
        created_at = _timestamp()
        metadata_json = _canonical_json(meta)

        with self.connect() as db:
            db.execute(
                """INSERT INTO artifacts
                   (artifact_id, kind, run_id, filename, sha256, size_bytes,
                    blob_relpath, metadata_json, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    artifact_id,
                    kind,
                    run_id,
                    filename,
                    sha256,
                    size_bytes,
                    blob_relpath,
                    metadata_json,
                    created_at,
                ),
            )

        return {
            "artifact_id": artifact_id,
            "sha256": sha256,
            "size_bytes": size_bytes,
            "path": str(blob_path),
            "kind": kind,
            "run_id": run_id,
            "filename": filename,
            "created_at": created_at,
        }

    def get_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            raise ContractError(
                f"artifact_id: expected non-empty string, got {artifact_id!r}"
            )
        with self.connect() as db:
            row = db.execute(
                """SELECT artifact_id, kind, run_id, filename, sha256, size_bytes,
                          blob_relpath, metadata_json, created_at
                   FROM artifacts WHERE artifact_id = ?""",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "artifact_id": row["artifact_id"],
            "kind": row["kind"],
            "run_id": row["run_id"],
            "filename": row["filename"],
            "sha256": row["sha256"],
            "size_bytes": row["size_bytes"],
            "path": str(self.root_dir / row["blob_relpath"]),
            "rel_path": row["blob_relpath"],
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    def verify_artifact(self, artifact_id: str) -> bool:
        if not isinstance(artifact_id, str) or not artifact_id.strip():
            return False
        with self.connect() as db:
            row = db.execute(
                "SELECT sha256, size_bytes, blob_relpath FROM artifacts WHERE artifact_id = ?",
                (artifact_id,),
            ).fetchone()
        if row is None:
            return False
        blob_path = self.root_dir / row["blob_relpath"]
        try:
            if not blob_path.is_file():
                return False
            actual_sha256, actual_size = _sha256_file(blob_path)
        except OSError:
            return False
        return actual_size == row["size_bytes"] and actual_sha256 == row["sha256"]

    def _check_evidence(self, doc: dict) -> None:
        for ref in doc["evidence_refs"]:
            # Legacy strings are external references. Only registry IDs are local.
            if not isinstance(ref, dict) or "artifact_id" not in ref:
                continue
            artifact = self.get_artifact(ref["artifact_id"])
            if artifact is None or not self.verify_artifact(ref["artifact_id"]):
                raise ContractError("missing or corrupt evidence artifact")
            if artifact["run_id"] not in (None, doc["run_id"]):
                raise ContractError("evidence artifact belongs to a different run")
            for key in (
                "sha256", "size_bytes", "path", "rel_path", "run_id", "kind",
                "filename", "metadata", "created_at",
            ):
                if key in ref and (
                    type(ref[key]) is not type(artifact[key]) or ref[key] != artifact[key]
                ):
                    raise ContractError(f"evidence artifact {key} mismatch")

    def compare_runs(
        self, baseline_run_id: str, candidate_run_id: str
    ) -> dict[str, Any]:
        baseline = self.get_benchmark_result(baseline_run_id)
        if baseline is None:
            raise ValueError(f"Unknown baseline_run_id: {baseline_run_id!r}")
        candidate = self.get_benchmark_result(candidate_run_id)
        if candidate is None:
            raise ValueError(f"Unknown candidate_run_id: {candidate_run_id!r}")

        reasons = _comparison_reasons(baseline, candidate)
        metrics = {"inference": dict(_INFERENCE_METRICS), "training": dict(_TRAINING_METRICS)}
        for role, result in (("baseline", baseline), ("candidate", candidate)):
            # Read old rows for diagnosis, but recheck them before crediting any speedup.
            spec = self.get_workload_spec(result["workload_ref"])
            site = self.get_site_profile(result["site_ref"])
            if spec is None:
                reasons.append(f"{role}: workload_ref is not registered")
            if site is None:
                reasons.append(f"{role}: site_ref is not registered")
            try:
                validate_benchmark_result(result)
                _validate_bindings(result, spec, site)
                self._check_evidence(result)
            except ContractError as error:
                reasons.append(f"{role}: {error}")
                continue
            if spec is not None:
                name, direction = _primary(spec)
                metrics[spec["kind"]][name] = direction
                if (
                    spec["kind"] == "inference"
                    and spec.get("slo")
                    and (result["inference"] or {}).get("slo_passed") is None
                ):
                    reasons.append(f"{role}.slo_unverified")
        return {
            "comparable": not reasons,
            "reasons": reasons,
            "baseline_run_id": baseline_run_id,
            "candidate_run_id": candidate_run_id,
            "site_ref": {
                "baseline": baseline["site_ref"],
                "candidate": candidate["site_ref"],
                "matched": baseline["site_ref"] == candidate["site_ref"],
            },
            "workload_ref": {
                "baseline": baseline["workload_ref"],
                "candidate": candidate["workload_ref"],
                "matched": baseline["workload_ref"] == candidate["workload_ref"],
            },
            "status": {
                "baseline": baseline["status"],
                "candidate": candidate["status"],
            },
            "verdicts": {
                "baseline": baseline["judge"]["verdict"],
                "candidate": candidate["judge"]["verdict"],
            },
            "tier_measured": {
                "baseline": baseline["judge"].get("tier_measured"),
                "candidate": candidate["judge"].get("tier_measured"),
            },
            "window_spread_pct": {
                "baseline": baseline["judge"].get("window_spread_pct"),
                "candidate": candidate["judge"].get("window_spread_pct"),
            },
            "inference": _compare_section(
                baseline.get("inference"),
                candidate.get("inference"),
                tuple(metrics["inference"].items()),
                comparable=not reasons,
            ),
            "training": _compare_section(
                baseline.get("training"),
                candidate.get("training"),
                tuple(metrics["training"].items()),
                comparable=not reasons,
            ),
        }

    def get_a0_status(self, job_id: str) -> dict[str, Any] | None:
        """Read-only delegation to A0 Store.status(job_id)."""
        if self.a0_store_dir is None:
            raise ValueError("a0_store_dir is not configured on this ArtifactRegistry")
        return Store(self.a0_store_dir).status(job_id)
