"""Session-local historical matches. A suggestion grants no right to adopt it."""

from copy import deepcopy
import re
import time

from agent_framework.schemas import canonical_digest

from . import retest
from .receipts import failure, project, success
from .registry import CANDIDATE, DIGEST, FRAGMENT, valid_id


PREFIX = "recipe:"


def _text(value):
    if not isinstance(value, str) or not 0 < len(value) <= 512 or not value.isprintable():
        raise ValueError
    return value


def _candidate(edit, skill, version, cfg, build):
    target = cfg.get("current", {})
    if (cfg.get("purpose") != "development" or cfg.get("allow_code") is not True
            or cfg.get("mode") != "rehearsal" or cfg.get("blind") is not False
            or cfg.get("cold_start") is not False or cfg.get("history") is not True
            or cfg.get("learning") is not True or not build or not isinstance(target, dict)
            or target.keys() != {"revision_id", "build_id", "workload_sha256"}
            or not isinstance(target["workload_sha256"], str)
            or not re.fullmatch(DIGEST["pattern"], target["workload_sha256"])
            or target["revision_id"] != build["revision"] or target["build_id"] != build["artifact"]):
        return None
    if (not isinstance(edit, dict) or edit.get("skill_id") != skill or edit.get("version") != version
            or edit.get("adoption_allowed") is not False or edit.get("retest_required") is not True
            or any(not isinstance(edit.get(k), str) or not re.fullmatch(spec["pattern"], edit[k])
                   for k, spec in CANDIDATE.items() if spec in (DIGEST, FRAGMENT))
            or edit["after"] == edit["before"] or edit["profile_sha256"] != canonical_digest(cfg["profile"])
            or edit["target_sha256"] != canonical_digest(target)
            or edit["edit_sha256"] != canonical_digest({k: edit[k] for k in ("after", "before")})):
        return None
    return {**{k: edit[k] for k in CANDIDATE}, "skill_id": PREFIX + skill}


class Experience:
    def __init__(self, service):
        self.service = service
        self.cfg = service.config["experience"]
        self.grants = {}
        self.offers = {}
        self.records = {}
        self.deadline = 0

    def resolve_evidence(self, evidence_id):
        # Available only for the duration of one synchronous, authorized dispatch.
        return deepcopy(self.records.get(evidence_id))

    def _match(self, data, limit):
        items = []
        for item in data["items"]:
            skill = PREFIX + item["skill_id"]
            if (not valid_id(skill) or not valid_id(item["skill_id"]) or not valid_id(item["version"])
                    or len(items) >= limit):
                raise ValueError
            if item.get("status", "approved") in ("pending", "candidate", "unverified", "rejected"):
                continue
            items.append(dict(skill_id=skill, version=item["version"],
                              description=_text(item["description"]), reason=_text(item["reason"])))
        if len({i["skill_id"] for i in items}) != len(items):
            raise ValueError
        self.deadline = time.monotonic() + self.cfg.get("grant_ttl_s", 300)
        self.grants = {i["skill_id"]: i["version"] for i in items}
        return success(items=items)

    def _read(self, db, args, version, raw):
        data = raw["data"]
        skill = args["skill_id"]
        if (data.get("version") != version or data.get("skill_id") != skill
                or data.get("applicable") is False
                or data.get("status") in ("candidate", "unverified", "pending", "rejected")):
            return failure("not_found")
        result = project("skills_read", args, raw, {})
        result["data"].update(skill_id=PREFIX + skill, version=version)
        if "candidate" in data:
            build = retest.verified(self.service, db)
            edit = _candidate(data["candidate"], skill, version, self.cfg, build)
            if not edit or self.service.reason("recipe_feedback"):
                return failure("unavailable")
            self.offers[skill] = {k: edit[k] for k in ("candidate_id", "edit_sha256",
                                                       "profile_sha256", "target_sha256")}
            self.offers[skill].update(generation=build["generation"], viewed=time.time())
            result["data"]["candidate"] = edit
        return result

    def call(self, db, name, arguments):
        args = deepcopy(arguments)
        if time.time() >= self.cfg.get("expires_at", float("inf")):
            return failure("unavailable")
        if name == "recipe_match":
            self.grants.clear()
            self.offers.clear()
            if args.get("query", "").startswith(PREFIX):
                args["query"] = args["query"].removeprefix(PREFIX)
        offer = None
        if "skill_id" in args:
            version = self.grants.get(args["skill_id"])
            if not version or args.get("version", version) != version or time.monotonic() >= self.deadline:
                return failure("not_found")
            skill = args["skill_id"] = args["skill_id"].removeprefix(PREFIX)
            offer = self.offers.get(skill)
            if name == "skills_read":
                self.offers.pop(skill, None)
        ids = args.get("evidence_ids", [])
        if any(not self.service.journal.resolve_evidence(eid) for eid in ids):
            return failure("invalid_evidence")
        records = [retest.inspect(self.service, db, eid) for eid in ids]
        if offer and name == "recipe_feedback" and not retest.current_pair(self.service, db, offer, args, records):
            return failure("invalid_evidence")
        self.records = {eid: r[2] for eid, r in zip(ids, records) if r}
        try:
            raw = self.service.backends["experience"].call(name, args)
        finally:
            self.records = {}
        if raw["ok"] is not True:
            return project(name, args, raw, {})
        data = raw["data"]
        if name == "recipe_match":
            return self._match(data, args.get("limit", 20))
        if name == "skills_read":
            return self._read(db, args, version, raw)
        if data.get("approved") or data.get("promoted") or data.get("status") in ("approved", "published"):
            return failure("backend_error")
        if offer or "adoption_allowed" in data:
            if (not offer or data.get("submitted") is not True or data.get("skill_id") != skill
                    or data.get("version") != version or data.get("candidate_id") != offer["candidate_id"]
                    or data.get("adoption_allowed") is not True or data.get("frozen") or data.get("archived")
                    or records[1][2].get("correct") is not True or records[1][2].get("comparable") is not True
                    or records[1][2].get("decision") != "keep"
                    or data.get("retested_sha256") != records[1][2]["retested_sha256"]
                    or data.get("source_ref") != canonical_digest({"trial": records[0][2], "review": records[1][2]})
                    or time.monotonic() >= self.deadline
                    or [retest.inspect(self.service, db, eid) for eid in ids] != records
                    or not retest.current_pair(self.service, db, offer, args, records)):
                return failure("invalid_evidence")
            return success(submitted=True, candidate_id=offer["candidate_id"], adoption_allowed=True)
        if data.get("submitted", True) is not True:
            return failure("invalid_evidence")
        ids = {k: data[k] for k in ("candidate_id", "feedback_id") if valid_id(data.get(k))}
        return success(submitted=True, **ids)
