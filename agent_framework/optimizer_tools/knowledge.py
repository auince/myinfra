"""Keep authorized historical cards separate from built-ins and new candidates."""

from copy import deepcopy

from .receipts import failure, project, success
from .registry import valid_id


PREFIX = "recipe:"


def _text(value):
    if not isinstance(value, str) or not 0 < len(value) <= 512 or "\n" in value or "\r" in value:
        raise ValueError
    return value


def _grant(db, scope, skill_id):
    return db.execute("SELECT version FROM grants WHERE scope=? AND skill=?",
                      (scope, skill_id)).fetchone()


def experience(db, journal, backend, name, arguments):
    args = deepcopy(arguments)
    scope = journal.experience_scope
    version = None
    if "skill_id" in args:
        external = args["skill_id"]
        granted = _grant(db, scope, external)
        if not granted or args.get("version", granted[0]) != granted[0]:
            return failure("not_found")
        version = granted[0]
        args["skill_id"] = external.removeprefix(PREFIX)
    if "evidence_ids" in args:
        if any(not journal.resolve_evidence(eid) for eid in args["evidence_ids"]):
            return failure("invalid_evidence")
    raw = backend.call(name, args)
    if raw["ok"] is not True:
        return project(name, args, raw, {})
    data = raw["data"]
    if name == "recipe_match":
        items = []
        for item in data["items"]:
            skill = PREFIX + item["skill_id"]
            if (not valid_id(skill) or not valid_id(item["skill_id"]) or not valid_id(item["version"])
                    or len(items) >= args.get("limit", 20)):
                raise ValueError
            if item.get("status", "approved") in ("pending", "candidate", "unverified", "rejected"):
                continue
            items.append(dict(skill_id=skill, version=item["version"],
                              description=_text(item["description"]), reason=_text(item["reason"])))
        if len({i["skill_id"] for i in items}) != len(items):
            raise ValueError
        with db:
            db.executemany("INSERT OR REPLACE INTO grants VALUES (?, ?, ?)",
                           [(scope, i["skill_id"], i["version"]) for i in items])
        return success(items=items)
    if name == "skills_read":
        if (data.get("version", version) != version or data.get("skill_id", args["skill_id"]) != args["skill_id"]
                or data.get("status") in ("candidate", "unverified", "pending", "rejected")):
            return failure("not_found")
        return project(name, args, raw, {})
    if data.get("approved") or data.get("promoted") or data.get("status") in ("approved", "published"):
        return failure("backend_error")
    ids = {k: data[k] for k in ("candidate_id", "feedback_id") if valid_id(data.get(k))}
    return success(submitted=True, **ids)
