"""The four v1 experience calls. No transport, registry or implicit store."""

from dataclasses import dataclass
import json
from threading import Lock
import time

from agent_framework.schemas import canonical_digest

from . import candidate, library
from .evidence import Refused, identifier, require, resolve, staging_profile, validate_draft
from .storage import authorize, transaction


@dataclass
class _Grant:
    version: str
    epoch: int
    source: str
    deadline: float
    viewed_at: float = 0.0
    candidate_id: str | None = None
    edit_sha256: str | None = None


def _error(code):
    messages = {
        "unavailable": "Experience unavailable. Check authorization and current evidence.",
        "invalid_arguments": "Invalid experience arguments.",
        "conflict": "Request or revision conflict.",
        "cancelled": "Attempt cancelled.",
        "rematch": "Index expired or changed. Match again.",
    }
    return {"ok": False, "error": {"code": code, "message": messages[code],
                                   "retryable": code == "rematch"}}


def _validate(tool, args):
    require(isinstance(args, dict), "invalid_arguments")
    if tool == "recipe_match":
        query, limit = args.get("query", ""), args.get("limit", 10)
        require(args.keys() <= {"query", "limit"} and isinstance(query, str)
                and len(query) <= 256 and query.isprintable()
                and type(limit) is int and 1 <= limit <= 20, "invalid_arguments")
    elif tool == "skills_read":
        require(args.keys() == {"skill_id"}, "invalid_arguments")
        library.validate_skill(args["skill_id"])
    else:
        fields = {"request_id", "evidence_ids"}
        if tool == "recipe_register":
            require(args.keys() == fields | {"lesson"}, "invalid_arguments")
            validate_draft(args["lesson"])
        elif tool == "recipe_feedback":
            require(args.keys() == fields | {"skill_id", "version"}
                    and isinstance(args["version"], str) and args["version"], "invalid_arguments")
            library.validate_skill(args["skill_id"])
        else:
            raise Refused()
        ids = args["evidence_ids"]
        require(identifier(args["request_id"]) and isinstance(ids, list) and 1 <= len(ids) <= 2
                and all(identifier(k) for k in ids) and len(set(ids)) == len(ids),
                "invalid_arguments")


class _Backend:
    def __init__(self, context):
        self._context = context
        self._lock = Lock()
        self._grants = {}
        try:
            self._binding = authorize(context, "")
        except Exception:
            self._binding = None

    def _check(self, tool):
        require(authorize(self._context, tool) == self._binding)

    def call(self, tool_name: str, arguments: dict) -> dict:
        with self._lock:
            try:
                self._check(tool_name)
                _validate(tool_name, arguments)
                with transaction(self._binding) as db:
                    self._check(tool_name)
                    data = self._dispatch(db, tool_name, arguments)
                    self._check(tool_name)
                return {"ok": True, "data": data}
            except Refused as exc:
                self._grants.clear()
                return _error(exc.code)
            except Exception:
                # Resolver exceptions and database diagnostics may contain paths.
                self._grants.clear()
                return _error("unavailable")

    def _authorized_row(self, db, skill):
        grant = self._grants.get(skill)
        require(grant and time.monotonic() < grant.deadline, "rematch")
        row = library.head(db, self._binding, skill)
        require(library.available(row, self._binding) and row["epoch"] == grant.epoch
                and row["source"] == grant.source and str(row["version"]) == grant.version,
                "rematch")
        return row, grant

    def _dispatch(self, db, tool, args):
        binding = self._binding
        if tool == "recipe_match":
            matches = library.index(db, binding, args.get("query", "").strip(), args.get("limit", 10))
            deadline = time.monotonic() + binding.ttl
            self._grants = {i["skill_id"]: _Grant(i["version"], epoch, source, deadline)
                            for i, epoch, source in matches}
            return {"items": [item for item, _, _ in matches]}
        if tool == "skills_read":
            skill = args["skill_id"]
            row, grant = self._authorized_row(db, skill)
            profile = self._context["experience"]["profile"]
            content = library.render(row, candidate.public_environment(profile), staging=staging_profile(profile))
            if not grant.viewed_at:
                grant.viewed_at = time.time()
            library.event(db, binding, skill, row["version"], "viewed", source=row["source"])
            self._authorized_row(db, skill)
            data = {"skill_id": skill, "version": grant.version, "content": content}
            edit = candidate.offer(db, row, binding, profile)
            if edit:
                grant.candidate_id = edit["candidate_id"]
                grant.edit_sha256 = edit["edit_sha256"]
                data["candidate"] = edit
            return data

        request = canonical_digest({"request_id": args["request_id"]})
        intent = canonical_digest({"tool": tool, "args": {**args, "evidence_ids": sorted(args["evidence_ids"])},
                                   "profile": binding.profile, "group": binding.group, "target": binding.target,
                                   "methods": sorted(binding.methods), "policy": binding.policy})
        previous = db.execute("SELECT * FROM private.receipts WHERE actor=? AND request_hash=?",
                              (binding.actor, request)).fetchone()
        if previous:
            require(intent == previous["intent"], "conflict")
            receipt = json.loads(previous["result"])
            if not receipt.get("adoption_allowed"):
                return receipt

        if tool == "recipe_feedback":
            skill = args["skill_id"]
            row, grant = self._authorized_row(db, skill)
            require(grant.viewed_at and grant.version == args["version"], "rematch")
            reuse = {"skill_id": skill, "version": grant.version}
            if grant.candidate_id:
                reuse["candidate_id"] = grant.candidate_id
            obs = resolve(self._context, args["evidence_ids"], binding.profile, reuse,
                          0 if previous else grant.viewed_at)
            require(row["method"] == obs.method)
            self._authorized_row(db, skill)
            adopt = bool(grant.candidate_id and
                         candidate.check_retest(obs, self._context["experience"]["current"],
                                                grant.edit_sha256))
            if previous:
                require(adopt and receipt["source_ref"] == obs.source)
                return receipt
            result = library.record(db, binding, obs, feedback=True)
            if grant.candidate_id:
                result.update(candidate_id=grant.candidate_id, adoption_allowed=adopt,
                              retested_sha256=obs.facts["retested_sha256"])
        else:
            obs = resolve(self._context, args["evidence_ids"], binding.profile)
            draft = canonical_digest({"draft": args["lesson"]})
            result = library.record(db, binding, obs, draft=draft)

        db.execute("INSERT INTO private.receipts VALUES (?,?,?,?)",
                   (binding.actor, request, intent, json.dumps(result)))
        return result


def create_backend(context: dict):
    return _Backend(context)
