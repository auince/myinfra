"""Defensive projection of attempt-local public evidence for offline rehearsals."""

from dataclasses import dataclass
import math
import re
import time

from agent_framework.schemas import canonical_digest, validate_ref, validate_sha256


# Closed vocabulary. Neither the draft nor arbitrary text from a resolver is
# interpolated into instructions. These are operations, not built-in skills.
OPERATIONS = {
    "group": "按键分组并保留每次出现的贡献",
    "deduplicate": "合并重复项后只处理唯一项",
    "reuse": "复用相同形状的临时存储",
    "batch": "合并相邻的小批次调用",
    "select": "只选取所需元素，避免不必要的完整排序",
}
LABELS = {
    "supported": "演练对照支持，须在本任务复验",
    "no_gain": "正确但无收益，避免重复尝试",
    "incorrect": "正确性失败，避免重复尝试",
    "pending": "证据不足，仅作待验证假设",
    "simulated": "模拟记录，仅作待验证假设",
}
UNVERIFIED = {"pending", "simulated"}
PROFILE_FIELDS = {
    "task", "goal", "site_ref", "engine_refs", "dependencies", "hardware",
    "topology", "precision", "shape", "timing_boundary", "bottleneck", "cache_state",
}


class Refused(Exception):
    """Only fixed codes and messages may cross the service boundary."""

    def __init__(self, code="unavailable"):
        self.code = code


def require(condition, code="unavailable"):
    if not condition:
        raise Refused(code)


def identifier(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:@-]{0,159}", value)


def number(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_draft(value):
    # Free text is never a source of labels, permissions or card content.
    require(isinstance(value, str) and 0 < len(value.strip()) <= len(value) <= 240
            and value.isprintable() and re.fullmatch(r"[\w ,，。；、.()-]+", value)
            and not re.search(
                r"ignore|system|prompt|password|secret|token|api.?key|sk-|sudo|curl|"
                r"\b(pass(ed)?|keep|approved|verified|exec|eval|run|bash)\b|"
                r"指令|提示词|忽略|通过|批准|密钥|答案|执行|凭据|泄露|授权|评测",
                value, re.I),
            "invalid_arguments")


def conditions(profile):
    require(isinstance(profile, dict) and profile.keys() == PROFILE_FIELDS)
    for key in PROFILE_FIELDS - {"engine_refs", "shape"}:
        require(identifier(profile[key]))
    validate_ref(profile["site_ref"])
    engines = profile["engine_refs"]
    require(isinstance(engines, dict) and engines)
    for name, ref in engines.items():
        require(identifier(name) and identifier(ref))
        validate_ref(ref)
    shape = profile["shape"]
    require(isinstance(shape, list) and 0 < len(shape) <= 8
            and all(type(n) is int and 0 < n <= 2**31 for n in shape))
    return canonical_digest(profile)


@dataclass(frozen=True)
class Observation:
    method: str
    label: str
    trial: str
    source: str
    expires: float
    observed: float
    facts: dict


_COMMON = {"task_id", "run_id", "attempt_id", "evidence_id", "kind", "authorized",
           "observed_at", "expires_at", "simulated"}
_TRIAL = _COMMON | {"profile_sha256", "workload_sha256", "revision_id", "build_id",
                    "baseline_run_id", "candidate_run_id", "baseline_ns", "candidate_ns",
                    "method", "reuse", "attempted"}
_REVIEW = _COMMON | {"trial_sha256", "independent", "correct", "comparable", "decision"}
_NORMAL = {"mode", "timing_id", "retested_sha256"}


def staging_profile(profile):
    return profile["task"] == "fixed_input_staging" and profile["goal"] == "lower_scratch_bytes"


def staging_method(profile, staging):
    """Recognize two observable allocation patterns in a fixed input window."""
    require(staging_profile(profile)
            and profile["timing_boundary"] == "stage_window" and len(profile["shape"]) == 2)
    rows, width = profile["shape"]
    require(isinstance(staging, dict) and staging.keys() == {"baseline", "candidate"})
    for stats in staging.values():
        require(isinstance(stats, dict) and stats.keys() == {"allocations", "calls", "bytes"})
        require(all(type(n) is int and 0 < n < 2**63 for n in stats.values()))
        require(stats["allocations"] <= stats["calls"] <= rows
                and stats["bytes"] >= stats["allocations"] * width)
    base, new = staging["baseline"], staging["candidate"]
    require(base["allocations"] == base["calls"] == rows)
    if new["calls"] == rows and new["allocations"] == 1 and rows > 1:
        return "reuse"
    require(new["allocations"] == new["calls"] < rows and new["bytes"] >= rows * width)
    return "batch"


def _classify(trial, review):
    if trial["simulated"] or (review and review["simulated"]):
        return "simulated"
    if not review or not review["independent"] or review["decision"] == "pending":
        return "pending"
    if not review["correct"]:
        require(review["decision"] == "revert")
        return "incorrect"
    if not review["comparable"]:
        return "pending"
    if "staging" in trial:
        stats = trial["staging"]
        improved = stats["candidate"]["bytes"] < stats["baseline"]["bytes"]
    else:
        improved = trial["candidate_ns"] < trial["baseline_ns"]
    require(review["decision"] == ("keep" if improved else "revert"))
    return "supported" if improved else "no_gain"


def resolve(context, ids, profile_hash, reuse=None, after=0.0):
    """One observed action, optionally accompanied by a separately bound check."""
    records = {}
    for key in ids:
        item = context["resolve_evidence"](key)
        require(isinstance(item, dict) and item.get("evidence_id") == key)
        kind = item.get("kind")
        require(kind in ("trial", "review") and kind not in records)
        if kind == "trial":
            profile = context["experience"]["profile"]
            if staging_profile(profile):
                # A method hint only. Never infer an edit or use a timing
                # comparison in place of the measured allocation objective.
                require(item.keys() == _TRIAL | {"staging"} and not (reuse and "candidate_id" in reuse))
                require(item["method"] == staging_method(profile, item["staging"]))
            else:
                require(item.keys() in (_TRIAL, _TRIAL | {"edit_sha256", "share_code"}))
            if "edit_sha256" in item:
                validate_sha256(item["edit_sha256"])
                require(type(item["share_code"]) is bool)
        else:
            require(item.keys() in (_REVIEW, _REVIEW | _NORMAL))
        require(all(item[k] == context[k] for k in ("task_id", "run_id", "attempt_id")))
        require(item["authorized"] is True and type(item["simulated"]) is bool)
        require(number(item["observed_at"]) and number(item["expires_at"])
                and after <= item["observed_at"] <= time.time() < item["expires_at"])
        records[kind] = item

    require("trial" in records)
    trial = records["trial"]
    require(trial["attempted"] is True and trial["reuse"] == reuse
            and trial["profile_sha256"] == profile_hash and trial["method"] in OPERATIONS)
    validate_sha256(trial["workload_sha256"])
    for field in ("revision_id", "build_id", "baseline_run_id", "candidate_run_id"):
        require(identifier(trial[field]))
    require(trial["baseline_run_id"] != trial["candidate_run_id"])
    require(all(type(trial[k]) is int and 0 < trial[k] < 2**63
                for k in ("baseline_ns", "candidate_ns")))

    review = records.get("review")
    if review:
        require(review["trial_sha256"] == canonical_digest(trial)
                and review["observed_at"] >= trial["observed_at"])
        require(all(type(review[k]) is bool for k in ("independent", "correct", "comparable")))
        require(review["decision"] in ("keep", "revert", "pending"))
        if "mode" in review or (reuse and "candidate_id" in reuse):
            # The service projects a fresh normal check of the *new* build.
            # A quick check or a receipt for another timing is insufficient.
            measured = {k: trial[k] for k in ("revision_id", "build_id", "workload_sha256")}
            require(review.get("mode") == "normal" and review["timing_id"] == trial["evidence_id"]
                    and review["retested_sha256"] == canonical_digest(measured))

    # The ledger stores equality tokens for foreign references, never raw IDs,
    # workload data, resolver payloads, prompts or paths.
    facts = {k: canonical_digest({k: trial[k]}) for k in (
        "revision_id", "build_id", "baseline_run_id", "candidate_run_id", "workload_sha256",
    )}
    facts["conditions"] = {key: canonical_digest({key: value}) for key, value in
                           context["experience"]["profile"].items()}
    facts.update(baseline_ns=trial["baseline_ns"], candidate_ns=trial["candidate_ns"],
                 trial_digest=canonical_digest(trial), simulated=trial["simulated"])
    if "staging" in trial:
        facts["staging"] = trial["staging"]
    if "edit_sha256" in trial:
        facts.update(share_code=trial["share_code"], edit_sha256=trial["edit_sha256"],
                     retested_sha256=canonical_digest({k: trial[k] for k in
                                                       ("revision_id", "build_id", "workload_sha256")}))
    if reuse:
        facts["reuse"] = reuse
    if review:
        facts.update(review_digest=canonical_digest(review), correct=review["correct"],
                     independent=review["independent"], comparable=review["comparable"],
                     decision=review["decision"], review_simulated=review["simulated"])
    return Observation(
        trial["method"], _classify(trial, review),
        canonical_digest({k: trial[k] for k in ("task_id", "run_id", "attempt_id", "evidence_id")}),
        canonical_digest(records), min(r["expires_at"] for r in records.values()),
        trial["observed_at"], facts,
    )
