"""Trusted local maintenance only. None of these operations is a service tool."""

import json
import time

from . import library
from .evidence import UNVERIFIED, identifier, require, resolve
from .storage import authorize, transaction


def audit(context, skill_id):
    binding = authorize(context)
    with transaction(binding) as db:
        row = library.head(db, binding, skill_id)
        require(row)
        versions = db.execute("SELECT * FROM versions WHERE skill=? ORDER BY version", (skill_id,))
        events = db.execute("SELECT * FROM events WHERE skill=? ORDER BY seq", (skill_id,))
        observations = db.execute("SELECT * FROM observations WHERE skill=? ORDER BY rowid",
                                  (skill_id,))
        result = {
            "version": str(row["version"]), "epoch": row["epoch"], "archived": bool(row["archived"]),
            "versions": [dict(v) for v in versions],
            "events": [{**e, "details": json.loads(e["details"])} for e in events],
            "observations": [{**o, "facts": json.loads(o["facts"])} for o in observations],
        }
        require(binding == authorize(context))
        return result


def maintain(context, skill_id, expected_epoch, action, *, evidence_ids=None, target=None):
    """Compare-and-swap the active pointer, retaining evidence and all versions."""
    binding = authorize(context)
    with transaction(binding) as db:
        row = library.head(db, binding, skill_id)
        require(row and type(expected_epoch) is int and row["epoch"] == expected_epoch, "conflict")
        version = row["version"]
        archived = row["archived"]
        if action == "revise":
            require(target is None and isinstance(evidence_ids, list) and len(evidence_ids) == 2
                    and all(identifier(i) for i in evidence_ids))
            obs = resolve(context, evidence_ids, binding.profile)
            require(obs.method == row["method"])
            library.record(db, binding, obs, revision=True)
        else:
            require(evidence_ids is None and (target is None or action == "rollback"))
            if action == "archive":
                require(not archived)
                archived = 1
            elif action == "restore":
                # Clearing the archive bit never clears a freeze or changes expiry.
                require(archived)
                archived = 0
            elif action == "rollback":
                require(not archived and isinstance(target, str) and target.isdecimal())
                version = int(target)
                require(0 < version < row["version"])
                old = db.execute("SELECT * FROM versions WHERE skill=? AND version=?",
                                 (skill_id, version)).fetchone()
                require(old and not old["frozen"] and old["expires"] > time.time()
                        and old["profile"] == binding.profile and old["label"] not in UNVERIFIED)
            else:
                require(False)
            db.execute("UPDATE heads SET version=?, archived=?, epoch=epoch+1 WHERE skill=?",
                       (version, archived, skill_id))
            library.event(db, binding, skill_id, version, action, previous=row["version"])
        require(binding == authorize(context))
        updated = library.head(db, binding, skill_id)
        return {"version": str(updated["version"]), "epoch": updated["epoch"],
                "available": bool(library.available(updated, binding))}
