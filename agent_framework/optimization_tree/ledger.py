"""One transaction over a bounded tree. Large patches and receipts live off the hot path."""

import json
import time
from uuid import uuid4

from .continuous import Planning, public_parent
from .contract import (
    PARENT, PROPOSAL, ROOT_NODE_ID, VERSION, digest, encode, fields, require, validate, validate_projection,
    validate_result,
)

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS state (plan TEXT PRIMARY KEY, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS proposals (node TEXT PRIMARY KEY, data TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS intents (proposal TEXT PRIMARY KEY, fingerprint TEXT, node TEXT)",
    "CREATE INDEX IF NOT EXISTS by_change ON intents(fingerprint)",
    "CREATE TABLE IF NOT EXISTS requests (actor TEXT, id TEXT, fingerprint TEXT, response TEXT,"
    " PRIMARY KEY(actor, id))",
    "CREATE TABLE IF NOT EXISTS work (id TEXT PRIMARY KEY, payload TEXT, receipt TEXT)",
    "CREATE TABLE IF NOT EXISTS evidence (id TEXT PRIMARY KEY, node TEXT)",
)


def uid(prefix):
    return prefix + "-" + uuid4().hex


def node_summary(now, node_id, parent=None, proposal=None, source=None):
    return dict(
        node_id=node_id, parent_node_id=parent and parent["node_id"],
        parent_revision_id=parent and parent["revision_id"], source_node_id=source,
        revision_id=None, proposal_id=proposal and proposal["proposal_id"],
        hypothesis=proposal and proposal["hypothesis"], depth=parent["depth"] + 1 if parent else 0,
        priority=proposal["priority"] if proposal else 0, run_id=uid("run") if parent else None,
        attempt_id=None, execution_state="queued", analysis_state="none",
        adoption="trial" if parent else "baseline", score=None, gain_vs_root=None,
        gain_vs_parent=None, analysis=None, created_at=now, updated_at=now,
    )


class Ledger:
    def __init__(self, db, plan, key, *, initialize=False):
        self.db = db
        self.plan = plan
        self.now = time.time()
        self.changed = False
        self.identity = dict(version=VERSION, task_id=plan["task_id"], tree_id=plan["tree_id"])
        self.limits = plan["budget"]
        row = db.execute("SELECT plan,data FROM state").fetchone()
        if row is None:
            require(initialize, "unavailable")
            root = node_summary(self.now, ROOT_NODE_ID)
            root["revision_id"] = plan["root_revision_id"]
            if "continuous" in plan:
                root["run_id"] = plan["root_run_id"] or uid("run")
            else:
                root.update(execution_state="succeeded", score=plan["baseline_score"], gain_vs_root=0)
            self.data = dict(state="running", deadline=self.now + self.limits["wall_seconds"],
                             best=ROOT_NODE_ID, nodes={ROOT_NODE_ID: root}, gpu_used=0, model_used=0,
                             holds={}, failures={}, limited=False)
            db.execute("INSERT INTO state VALUES (?,?)", (key, encode(self.data)))
            self.emit("created", root)
            if "continuous" in plan:
                self.emit("queued", root)
        else:
            require(row[0] == key, "conflict")
            self.data = json.loads(row[1])
        self.nodes = self.data["nodes"]
        self.holds = self.data["holds"]
        self.loop = Planning(self) if "continuous" in plan else None

    def emit(self, kind, node=None):
        self.changed = True
        if node:
            node["updated_at"] = self.now
        event = dict(kind=kind, at=self.now, task_id=self.plan["task_id"], tree_id=self.plan["tree_id"])
        for key in ("node_id", "parent_node_id", "run_id", "attempt_id"):
            event[key] = node[key] if node else None
        self.db.execute("INSERT INTO events(data) VALUES (?)", (encode(event),))

    def budget(self):
        runs = [h for h in self.holds.values() if h["kind"] == "run"]
        return dict(
            nodes=self.limits["nodes"] - (len(self.nodes) - 1), depth=self.limits["depth"],
            parallel=self.limits["parallel"] - len(runs),
            analyses=self.limits["analyses"] - (len(self.holds) - len(runs)),
            wall_seconds=max(0, self.data["deadline"] - self.now),
            gpu_seconds=max(0, self.limits["gpu_seconds"] - self.data["gpu_used"]
                            - sum(h["cost"] for h in runs)),
            model_calls=self.limits["model_calls"] - self.data["model_used"]
            - (len(self.holds) - len(runs)),
        )

    def path(self, node):
        chain = []
        while node:
            chain.append(node)
            node = self.nodes.get(node["parent_node_id"])
        return list(reversed(chain))

    def status(self, args):
        node_id = args.get("node_id")
        require(node_id is None or node_id in self.nodes, "not_found")
        high = self.db.execute("SELECT max(seq) FROM events").fetchone()[0]
        start = args.get("cursor", 0)
        require(start <= high)
        page = self.db.execute("SELECT seq,data FROM events WHERE seq>? ORDER BY seq LIMIT 100", (start,))
        events = [dict(cursor=seq, **json.loads(body)) for seq, body in page]
        cursor = events[-1]["cursor"] if events else start
        nodes = [self.nodes[node_id]] if node_id else sorted(
            self.nodes.values(), key=lambda n: (n["depth"], n["created_at"], n["node_id"]))
        result = dict(self.identity, root_node_id=ROOT_NODE_ID, best_node_id=self.data["best"],
                      state=self.data["state"], budget=self.budget(), nodes=nodes, events=events,
                      cursor=cursor, snapshot_cursor=high, has_more=cursor < high)
        if self.loop:
            result["loop"] = self.loop.view()
        return result

    def unknown(self, key):
        hold = self.holds.get(key)
        if hold and not hold["unknown"]:
            hold["unknown"] = True
            if hold["kind"] == "planning":
                self.emit("planning_unknown")
                return
            node = self.nodes[hold["node_id"]]
            node["execution_state" if hold["kind"] == "run" else "analysis_state"] = "unknown"
            self.emit("unknown", node)

    def gpu_exhausted(self):
        # Outstanding holds can still refund unused time. Only settled spending is final.
        cheapest = min(map(len, self.plan["resources"])) * self.plan["run_seconds"]
        return self.limits["gpu_seconds"] - self.data["gpu_used"] < cheapest

    def advance(self):
        """Reap expired leases without assuming an external operation did not happen."""
        if self.data["state"] in ("completed", "exhausted"):
            return
        late = self.now >= self.data["deadline"]
        for key, hold in self.holds.items():
            if late or self.now >= hold["expires_at"]:
                self.unknown(key)
        if self.loop:
            self.loop.advance(late)
            return
        if self.data["state"] == "stopped" and not late:
            return
        gpu_empty = self.gpu_exhausted()
        model_empty = self.limits["model_calls"] <= self.data["model_used"]
        for node in self.nodes.values():
            if (late or gpu_empty) and node["execution_state"] == "queued":
                node["execution_state"] = "cancelled"
                self.data["limited"] = True
                self.emit("cancelled", node)
            if (late or model_empty) and node["analysis_state"] == "pending":
                node["analysis_state"] = "skipped"
                self.data["limited"] = True
                self.emit("skipped", node)
        if late and self.holds:
            if self.data["state"] != "stopped":
                self.data["state"] = "stopped"
                self.emit("stopped")
            return
        if self.holds or any(n["execution_state"] == "queued" or n["analysis_state"] == "pending"
                             for n in self.nodes.values()):
            return
        if late or len(self.nodes) > 1 or self.data["limited"]:
            self.data["state"] = "exhausted" if late or self.data["limited"] else "completed"
            self.emit(self.data["state"])

    def control(self, action):
        require(self.data["state"] in ("running", "stopped") and self.now < self.data["deadline"],
                "stopped")
        require(not self.loop or not self.loop.reached(), "stopped")
        if action == "stop" and self.data["state"] == "running":
            self.data["state"] = "stopped"
            for key, hold in self.holds.items():
                hold["revoked"] = True
                self.unknown(key)
            self.emit("stopped")
        elif action == "resume" and self.data["state"] == "stopped":
            self.data["state"] = "running"
            self.emit("resumed")
            self.advance()
        return {"state": self.data["state"]}

    def enqueue(self, items, parent, source=None):
        replies = []
        for item in items:
            proposal = {key: item[key] for key in PROPOSAL}
            change = item["change"]
            pid = item["proposal_id"]
            reply = dict(proposal_id=pid, node_id=None, status="rejected", reason=None)
            replies.append(reply)
            if any(item.get(k, parent[k]) != parent[k] for k in PARENT):
                reply["reason"] = "stale_revision"
                continue
            base = self.nodes.get(parent["parent_node_id"])
            if not base or base["execution_state"] != "succeeded" or (
                base["revision_id"] != parent["parent_revision_id"]
            ):
                reply["reason"] = "stale_revision"
                continue
            if change["kind"] == "patch":
                allowed = change["repo_id"] in self.plan["repos"]
            else:
                values = self.plan["configs"].get(change["key"], ())
                allowed = any(type(v) is type(change["value"]) and v == change["value"] for v in values)
            if not allowed:
                reply["reason"] = "unavailable"
                continue
            fingerprint = digest([parent, change])
            old = self.db.execute("SELECT fingerprint,node FROM intents WHERE proposal=?", (pid,)).fetchone()
            if old and old[0] != fingerprint:
                reply["reason"] = "conflict"
                continue
            duplicate = self.db.execute("SELECT node FROM intents WHERE fingerprint=? LIMIT 1",
                                        (fingerprint,)).fetchone()
            if duplicate:
                reply.update(status="duplicate", node_id=duplicate[0])
            elif (len(self.nodes) > self.limits["nodes"] or base["depth"] >= self.limits["depth"]
                  or self.gpu_exhausted()):
                if len(self.nodes) > self.limits["nodes"]:
                    reply["reason"] = "node_limit"
                elif base["depth"] >= self.limits["depth"]:
                    reply["reason"] = "depth_limit"
                else:
                    reply["reason"] = "gpu_limit"
                self.data["limited"] = True
                self.emit("limited", base)
                continue
            else:
                node_id = uid("node")
                node = node_summary(self.now, node_id, base, proposal, source)
                self.nodes[node_id] = node
                self.db.execute("INSERT INTO proposals VALUES (?,?)", (node_id, encode(proposal)))
                self.emit("queued", node)
                reply.update(status="queued", node_id=node_id)
            if not old:
                self.db.execute("INSERT INTO intents VALUES (?,?,?)", (pid, fingerprint, reply["node_id"]))
        if self.loop:
            self.loop.record(items, replies, parent)
        return replies

    def proposal(self, node_id):
        return json.loads(self.db.execute("SELECT data FROM proposals WHERE node=?", (node_id,)).fetchone()[0])

    def reserve(self, kind, node, seconds, **details):
        if (kind == "run" and node["node_id"] == ROOT_NODE_ID and node["attempt_id"] is None
                and self.plan["root_attempt_id"] is not None):
            key = self.plan["root_attempt_id"]
        else:
            key = uid("attempt" if kind == "run" else kind)
        self.holds[key] = dict(kind=kind, node_id=node and node["node_id"], unknown=False, revoked=False,
                               expires_at=min(self.data["deadline"], self.now + seconds), **details)
        return key, self.holds[key]["expires_at"]

    def take_run(self):
        budget = self.budget()
        if self.data["state"] != "running" or not budget["parallel"]:
            return None
        used = {r for h in self.holds.values() for r in h.get("resources", [])}
        seconds = self.plan["run_seconds"]
        resources = next((g for g in self.plan["resources"] if used.isdisjoint(g)
                          and len(g) * seconds <= budget["gpu_seconds"]
                          and self.data["failures"].get(encode(g), 0) <= self.now), None)
        if not resources:
            return None
        # One extra priority point per minute waited. Arrival order breaks ties.
        queued = [n for n in self.nodes.values() if n["execution_state"] == "queued"]
        if not queued:
            return None
        node = max(queued, key=lambda n: (n["priority"] + (self.now - n["created_at"]) // 60,
                                          -n["created_at"]))
        attempt, until = self.reserve("run", node, seconds, resources=resources, cost=len(resources) * seconds)
        node.update(execution_state="running", attempt_id=attempt)
        self.emit("started", node)
        job = {k: node[k] for k in ("node_id", "parent_node_id", "parent_revision_id", "run_id", "attempt_id")}
        job.update(self.identity, resources=list(resources), expires_at=until)
        if self.loop:
            job["origin"] = self.loop.data["origins"].get(node["node_id"])
        if node["node_id"] == ROOT_NODE_ID:
            job.update(proposal=None, revision_id=node["revision_id"], evidence_id=uid("evidence"))
        else:
            job["proposal"] = self.proposal(node["node_id"])
        self.db.execute("INSERT INTO work VALUES (?,?,NULL)", (attempt, encode(job)))
        return job

    def take_analysis(self, actor):
        budget = self.budget()
        if self.data["state"] != "running" or not budget["analyses"] or not budget["model_calls"]:
            return None
        pending = [n for n in self.nodes.values() if n["analysis_state"] == "pending"
                   and not (self.loop and self.loop.waiting(n["node_id"]))]
        if not pending:
            return self.loop.take(actor) if self.loop else None
        node = min(pending, key=lambda n: n["updated_at"])
        key, until = self.reserve("analysis", node, self.plan["analysis_seconds"], actor=actor)
        node["analysis_state"] = "claimed"
        self.emit("claimed", node)
        path = self.path(node)
        parent = node if node["execution_state"] == "succeeded" else path[-2]
        context = {k: self.plan[k] for k in ("goal", "rules", "workload", "acceptance", "policy_version")}
        result = self.payload(node["attempt_id"])["result"]
        context.update(budget=self.budget(), root=path[0], best=self.nodes[self.data["best"]],
                       path=path, node=node, proposal=self.proposal(node["node_id"]), result=result,
                       parent_node_id=parent["node_id"], parent_revision_id=parent["revision_id"])
        claim = dict(analysis_id=key, node_id=node["node_id"], context=context, expires_at=until,
                     result_digest=digest([self.identity, node["node_id"], node["attempt_id"], result]))
        if self.loop:
            claim["kind"] = "analysis"
            if context["best"] not in path:
                context["best"] = public_parent(context["best"])
        self.db.execute("INSERT INTO work VALUES (?,?,NULL)", (key, encode(claim)))
        return claim

    def payload(self, key):
        return json.loads(self.db.execute("SELECT payload FROM work WHERE id=?", (key,)).fetchone()[0])

    def close_hold(self, key, outcome):
        self.db.execute("UPDATE work SET receipt=? WHERE id=?", (digest(outcome), key))
        del self.holds[key]

    def seal(self, key, outcome, *, reconcile=False):
        hold = self.holds.get(key)
        require(hold and hold["kind"] == "run" and hold["unknown"] == reconcile, "stale_lease")
        node = self.nodes[hold["node_id"]]
        if outcome is None:
            # The site confirmed that it did not launch, or could not acquire its lease.
            node["execution_state"] = "queued"
            if not reconcile:
                self.data["failures"][encode(hold["resources"])] = self.now + 0.5
            self.close_hold(key, outcome)
            self.emit("requeued", node)
            return
        require(type(outcome) is dict)
        result = outcome.copy()
        projection = result.pop("projection", {})
        validate_result(result)
        validate_projection(projection, result, self.path(node)[:-1])
        cost = result.pop("gpu_seconds")
        require(reconcile or cost <= hold["cost"], "invalid_evidence")
        for evidence_id in result["evidence_ids"]:
            existing = self.db.execute("SELECT 1 FROM evidence WHERE id=?", (evidence_id,)).fetchone()
            require(not existing, "invalid_evidence")
            self.db.execute("INSERT INTO evidence VALUES (?,?)", (evidence_id, node["node_id"]))
        self.data["gpu_used"] += cost
        job = self.payload(key)
        root = node["node_id"] == ROOT_NODE_ID
        if root and result["status"] == "succeeded":
            require(result["revision_id"] == job["revision_id"], "stale_revision")
            require(job["evidence_id"] in result["evidence_ids"], "invalid_evidence")
        job["result"] = result
        job["gpu_seconds"] = cost
        self.db.execute("UPDATE work SET payload=? WHERE id=?", (encode(job), key))
        self.close_hold(key, outcome)
        node.update(projection, revision_id=job["revision_id"] if root else result["revision_id"],
                    score=result["score"], execution_state=result["status"],
                    analysis_state="none" if root else "pending")
        if root:
            if result["status"] == "succeeded":
                node["gain_vs_root"] = 0
        elif result["status"] == "succeeded":
            score = result["score"]
            node["gain_vs_root"] = score / self.nodes[ROOT_NODE_ID]["score"] - 1
            node["gain_vs_parent"] = score / self.nodes[node["parent_node_id"]]["score"] - 1
            if score > self.nodes[self.data["best"]]["score"]:
                self.data["best"] = node["node_id"]
        self.emit("sealed", node)

    def submit(self, actor, args, *, reconcile=False):
        key = args["analysis_id"]
        hold = self.holds.get(key)
        require(hold and hold["kind"] == "analysis" and hold["unknown"] == reconcile
                and hold["actor"] == actor and args["node_id"] == hold["node_id"], "stale_lease")
        claim = self.payload(key)
        require(args["result_digest"] == claim["result_digest"], "invalid_evidence")
        require(hold.get("call_index", 1) == args.get("call_index", 1), "stale_lease")
        node = self.nodes[args["node_id"]]
        if self.loop and "outcome" in args:
            self.data["model_used"] += 1
            self.close_hold(key, {"outcome": args["outcome"], "proposals": []})
            node["analysis_state"] = "pending"
            self.loop.delay(args["outcome"], node)
            return dict(analysis_id=key, node_id=node["node_id"], items=[])
        analysis = args["analysis"]
        refs = set(claim["context"]["result"]["evidence_ids"])
        cited = set(analysis["evidence_ids"])
        require(cited <= refs and (not refs or cited), "invalid_evidence")
        if self.loop:
            self.loop.data["retries"].pop(node["node_id"], None)
        node.update(analysis=analysis, analysis_state="submitted")
        self.data["model_used"] += 1
        self.close_hold(key, {"analysis": analysis, "proposals": args["proposals"]})
        self.emit("submitted", node)
        parent = {p: claim["context"][p] for p in PARENT}
        items = self.enqueue(args["proposals"], parent, node["node_id"])
        if self.loop:
            self.loop.link(key, hold, None if reconcile else args["request_id"], items)
        return dict(analysis_id=key, node_id=node["node_id"], items=items)

    def reconcile(self, key, outcome):
        hold = self.holds.get(key)
        if not hold:
            receipt = self.db.execute("SELECT receipt FROM work WHERE id=?", (key,)).fetchone()
            require(receipt, "not_found")
            require(receipt[0] == digest(outcome), "conflict")
            return
        require(hold["unknown"], "busy")
        if hold["kind"] == "run":
            self.seal(key, outcome, reconcile=True)
        elif hold["kind"] == "planning":
            self.loop.reconcile(key, hold, outcome)
        elif (outcome is None or outcome == {"charged": True} or hold["revoked"]
              or self.now >= self.data["deadline"]):
            # Stopping the tree fences proposals even if a later audit finds a valid response.
            node = self.nodes[hold["node_id"]]
            if outcome is None:
                node["analysis_state"] = "pending"
            else:
                self.data["model_used"] += 1
                node["analysis_state"] = "skipped"
            self.close_hold(key, outcome)
            self.emit(node["analysis_state"], node)
        else:
            if self.loop and isinstance(outcome, dict) and "outcome" in outcome:
                fields(outcome, {"outcome", "proposals"})
                args = dict(outcome, request_id=key, analysis_id=key, node_id=hold["node_id"],
                            result_digest=self.payload(key)["result_digest"])
            else:
                args = submission(self.payload(key), outcome)
            if "call_index" in hold:
                args["call_index"] = hold["call_index"]
            validate("tree_submit_analysis", args, {"analyze", "propose"}, continuous=bool(self.loop))
            self.submit(hold["actor"], args, reconcile=True)
        self.emit("reconciled", self.nodes.get(hold["node_id"]))

    def dispatch(self, actor, tool, args, fingerprint):
        rid = args["request_id"]
        old = self.db.execute("SELECT fingerprint,response FROM requests WHERE actor=? AND id=?",
                              (actor, rid)).fetchone()
        if old:
            require(old[0] == fingerprint, "conflict")
            response = json.loads(old[1])
            if claim := response.get("claim"):
                hold = self.holds.get(claim.get("planning_id") or claim["analysis_id"])
                require(hold and not hold["unknown"], "stale_lease")
            if grant := response.get("continuation"):
                if grant["granted"]:
                    hold = self.holds.get(grant["continue_id"])
                    require(hold and not hold["unknown"] and hold["call_index"] == grant["call_index"],
                            "stale_lease")
            return response
        if tool == "tree_control":
            data = self.control(args["action"])
        elif tool == "tree_claim_analysis" and "continue_id" in args:
            require(self.data["state"] == "running", "stopped")
            data = self.loop.extend(actor, args)
        elif tool == "tree_claim_analysis" and self.data["state"] in ("completed", "exhausted"):
            data = {"claim": None}
        else:
            require(self.data["state"] == "running", "stopped")
            if tool == "tree_propose" and self.loop:
                data = self.loop.submit(actor, args)
            elif tool == "tree_propose":
                parent = {p: args[p] for p in PARENT}
                data = {"items": self.enqueue(args["proposals"], parent)}
            elif tool == "tree_claim_analysis":
                claim = self.take_analysis(actor)
                if self.loop and claim:
                    key = claim.get("planning_id") or claim["analysis_id"]
                    self.holds[key]["claim_request_id"] = rid
                data = {"claim": claim}
            else:
                data = self.submit(actor, args)
        response = dict(self.identity, **data)
        self.db.execute("INSERT INTO requests VALUES (?,?,?,?)", (actor, rid, fingerprint, encode(response)))
        return response


def submission(claim, response):
    fields(response, {"analysis", "proposals"})
    return dict(response, request_id=claim["analysis_id"], analysis_id=claim["analysis_id"],
                node_id=claim["node_id"], result_digest=claim["result_digest"])
