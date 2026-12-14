"""The single v1 tool catalog used for both discovery and dispatch."""

from dataclasses import dataclass
import re


# Recognize trusted allow-list entries even on a legacy installation. The
# optional descriptors are added to a service instance only after host binding.
TREE_NAMES = ("tree_status", "tree_propose", "tree_claim_analysis",
              "tree_submit_analysis", "tree_control")


MESSAGES = {
    "invalid_arguments": "Check the tool schema, identifiers and relative paths.",
    "unavailable": "Operation unavailable for this attempt.",
    "conflict": "Request ID is already bound to a different intent.",
    "interrupted": "Unresolved write. Reconcile the attempt before further changes.",
    "cancelled": "Operation cancelled.",
    "stale_revision": "Refresh the current source snapshot.",
    "unverified_build": "Build and verify the current revision before measuring.",
    "invalid_evidence": "Trusted matching process or comparison evidence is missing.",
    "rematch": "Match the current skill version again.",
    "not_found": "No matching record in this attempt.",
    "backend_error": "The backend failed or returned an invalid receipt.",
    "busy": "Attempt is busy. Retry the same request.",
}


ID = {"type": "string", "pattern": r"^[a-zA-Z0-9][a-zA-Z0-9._:@-]*$", "maxLength": 160}
FIELDS = {
    "query": {"type": "string", "minLength": 1, "maxLength": 256},
    "limit": {"type": "integer", "minimum": 1, "maximum": 20},
    "lesson": {"type": "string", "minLength": 1, "maxLength": 1024},
    "evidence_ids": {"type": "array", "minItems": 1, "maxItems": 32,
                     "uniqueItems": True, "items": ID},
    "mode": {"type": "string", "enum": ["quick", "normal"], "default": "normal"},
    "request_id": {**ID, "description": "Unique per intent in this attempt. Reuse on replay."},
    "path": {"type": "string", "minLength": 1, "maxLength": 1024,
             "description": "Repository-relative path. Omit for root."},
    "start_line": {"type": "integer", "minimum": 1, "maximum": 2**31 - 1},
    "max_lines": {"type": "integer", "minimum": 1, "maximum": 1000},
    "patch": {"type": "string", "minLength": 1, "maxLength": 262144,
              "description": "Git unified diff for one repository, with a/ and b/ prefixes."},
}


def valid_id(value):
    return (isinstance(value, str) and len(value) <= ID["maxLength"]
            and re.fullmatch(ID["pattern"], value) is not None)


def valid_path(path):
    return (isinstance(path, str) and len(path) <= FIELDS["path"]["maxLength"]
            and not re.search(r"[\x00-\x1f\x7f\\:]", path)
            and all(part.casefold() not in ("", ".", "..", ".git")
                    for part in path.split("/")))


def _valid_patch(patch):
    # Early rejection of host paths. The source backend must independently parse
    # the diff, enforce its file policy and reject links at the actual checkout.
    if not patch.startswith(("diff --git ", "--- a/")):
        return False
    for line in patch.split("\n"):
        if line.startswith("diff --git "):
            paths = line[11:].split(" b/", 1)
            if len(paths) != 2 or not paths[0].startswith("a/"):
                return False
            if not valid_path(paths[0][2:]) or not valid_path(paths[1]):
                return False
        if line.startswith(("--- ", "+++ ")):
            path = line[4:].split("\t", 1)[0]
            if path != "/dev/null" and not (path.startswith(("a/", "b/")) and valid_path(path[2:])):
                return False
        if line.startswith(("rename from ", "rename to ", "copy from ", "copy to ")):
            if not valid_path(line.split(" ", 2)[2]):
                return False
    return True


def receipt_schema(data, codes=MESSAGES):
    error = {"type": "object", "required": ["code", "message", "retryable"],
             "properties": {"code": {"enum": list(codes)}, "message": {"type": "string"},
                            "retryable": {"type": "boolean"}}}
    return {"type": "object", "oneOf": [
        {"properties": {"ok": {"const": True}, "data": data}, "required": ["ok", "data"]},
        {"properties": {"ok": {"const": False}, "error": error}, "required": ["ok", "error"]},
    ]}


@dataclass(frozen=True)
class Tool:
    backend: str
    description: str
    outputs: tuple[str, ...]
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    operation: str | None = None
    optional_outputs: tuple[str, ...] = ()

    @property
    def writes(self):
        return self.backend != "local" and "request_id" in self.required

    @property
    def output_schema(self):
        data = {"type": "object", "required": list(self.outputs),
                "properties": {k: OUTPUT_TYPES.get(k, ID) for k in self.outputs + self.optional_outputs}}
        return receipt_schema(data)

    @property
    def schema(self):
        return {"type": "object", "additionalProperties": False,
                "properties": {k: FIELDS.get(k, ID).copy() for k in self.required + self.optional},
                "required": list(self.required)}

    def valid(self, arguments):
        if type(arguments) is not dict or not set(self.required) <= arguments.keys():
            return False
        fields = self.schema["properties"]
        for key, value in arguments.items():
            if key not in fields:
                return False
            spec = fields[key]
            if spec["type"] == "integer":
                if type(value) is not int or not spec["minimum"] <= value <= spec["maximum"]:
                    return False
            elif spec["type"] == "array":
                if (type(value) is not list or not spec["minItems"] <= len(value) <= spec["maxItems"]
                        or not all(map(valid_id, value)) or len(set(value)) != len(value)):
                    return False
            elif "enum" in spec:
                if value not in spec["enum"]:
                    return False
            elif "pattern" in spec:
                if not valid_id(value):
                    return False
            else:
                if (not isinstance(value, str) or not spec["minLength"] <= len(value) <= spec["maxLength"]
                        or "\0" in value or re.search(r"[\ud800-\udfff]", value)):
                    return False
                if key in ("lesson", "query") and (not value.strip() or "\n" in value or "\r" in value):
                    return False
                if key == "path" and not valid_path(value):
                    return False
                if key == "patch" and not _valid_patch(value):
                    return False
        return True


DIGEST = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
FRAGMENT = {"type": "string", "pattern": r"^[ -~]{1,1024}$"}
CANDIDATE = {
    "skill_id": ID, "version": ID, "before": FRAGMENT, "after": FRAGMENT,
    **{k: DIGEST for k in ("candidate_id", "profile_sha256", "target_sha256", "source_ref", "edit_sha256")},
    "adoption_allowed": {"const": False}, "retest_required": {"const": True},
}
OUTPUT_TYPES = {
    "candidate": {"type": "object", "properties": CANDIDATE, "required": list(CANDIDATE),
                  "additionalProperties": False},
    "adoption_allowed": {"type": "boolean"},
    **{k: {"type": "object"} for k in ("summary", "capabilities", "progress", "receipt")},
    **{k: {"type": "array"} for k in ("repos", "entries", "skills", "matches")},
    "revision_id": {"anyOf": [ID, {"type": "null"}]},
    "items": {"type": "array", "items": {"type": "object",
              "required": ["skill_id", "version", "description", "reason"],
              "properties": {"skill_id": ID, "version": ID, "description": {"type": "string"},
                             "reason": {"type": "string"}}}},
    "content": {"type": "string"},
    "submitted": {"const": True},
    "verified": {"const": True},
    "decision": {"enum": ["keep", "revert", "pending"]},
}
SNAPSHOT = ("revision_id", "repos")
RUN = ("request_id", "revision_id", "build_id", "workload_id")
EVIDENCE = ("evidence_id", "summary", "revision_id", "build_id")
TOOLS = {
    "task_status": Tool("local", "Inspect the bound attempt, revision, capabilities and progress.",
                        ("task_id", "run_id", "attempt_id", "revision_id", "capabilities", "progress")),
    "request_status": Tool("local", "Recover an authorized write receipt without repeating it.",
                           ("tool", "receipt"), ("request_id",)),
    "source_status": Tool("source", "Get the current cross-repository Git snapshot.", SNAPSHOT),
    "source_list": Tool("source", "List a directory in a recorded snapshot.", ("entries",),
                        ("repo_id", "revision_id"), ("path",)),
    "source_read": Tool("source", "Read lines from a snapshot, starting at line 1 by default.",
                        ("content",), ("repo_id", "revision_id", "path"), ("start_line", "max_lines")),
    "source_search": Tool("source", "Find literal matches in one authorized source window.",
                          ("matches",), ("repo_id", "revision_id", "path", "query"),
                          ("start_line", "max_lines")),
    "source_diff": Tool("source", "Compare the same visible file window in two snapshots.",
                        ("content",), ("repo_id", "base_revision_id", "revision_id", "path"),
                        ("start_line", "max_lines")),
    "source_apply": Tool("source", "Commit a Git patch if the current snapshot still matches.",
                         SNAPSHOT, ("request_id", "repo_id", "expected_revision_id", "patch")),
    "source_rollback": Tool("source", "Restore a snapshot from this attempt in a new revision.",
                            SNAPSHOT, ("request_id", "expected_revision_id", "target_revision_id")),
    "env_build": Tool("runtime", "Build a local source environment for the current snapshot.",
                      ("build_id", "revision_id"), ("request_id", "revision_id")),
    "env_verify": Tool("runtime", "Verify the build. Does not attest a workload process.",
                       ("verified", "proof_id"), ("request_id", "revision_id", "build_id")),
    "profile_run": Tool("measurement", "Profile a verified build under trusted isolation.",
                        EVIDENCE, RUN, operation="profile"),
    "check_run": Tool("measurement", "Check quickly or normally. Normal requires matching timing. "
                      "Final evaluation is external only.", EVIDENCE, RUN, ("mode",), "check"),
    "bench_run": Tool("measurement", "Time the verified build against the original reference.",
                      EVIDENCE, RUN, operation="time"),
    "compare_runs": Tool("judge", "Compare original timing to a candidate with matching normal check.",
                         ("decision", "reason"), ("request_id", "baseline_id", "candidate_id")),
    "skills_list": Tool("skills", "List approved skill IDs and summaries on demand.", ("skills",)),
    "skills_read": Tool("skills", "Read a matched card. Optional edits require independent retesting.",
                        ("content",), ("skill_id",), optional_outputs=("skill_id", "version", "candidate")),
    "recipe_match": Tool("experience", "Find authorized experience cards for this task.",
                         ("items",), (), ("query", "limit")),
    "recipe_register": Tool("experience", "Submit a short unverified candidate against local evidence.",
                            ("submitted",), ("request_id", "evidence_ids", "lesson")),
    "recipe_feedback": Tool("experience", "Record evidence for a matched skill version.",
                            ("submitted",), ("request_id", "skill_id", "version", "evidence_ids"),
                            optional_outputs=("candidate_id", "feedback_id", "adoption_allowed")),
    "kernel_util_analyze": Tool("kernel", "Analyze registered profile evidence from this build.",
                                ("summary",), ("request_id", "evidence_id")),
}
