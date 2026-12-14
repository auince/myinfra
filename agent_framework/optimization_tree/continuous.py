"""Opt-in planning policy. All transitions run inside the owning Ledger transaction."""

from .contract import PARENT, ROOT_NODE_ID, digest, encode, fields, require, validate


def public_parent(node):
    # Only verified metadata crosses branches. Do not propagate model-authored prose.
    return dict(node, hypothesis=None, analysis=None)


class Planning:
    def __init__(self, ledger):
        self.ledger = ledger
        self.options = ledger.plan["continuous"]
        self.data = ledger.data.setdefault("loop", dict(
            round=0, pending=False, reason=None, retries={}, history=[], feedback=[], origins={},
        ))

    def reached(self):
        target = self.ledger.plan["target_score"]
        score = self.ledger.nodes[self.ledger.data["best"]]["score"]
        return target is not None and score is not None and score >= target

    def view(self):
        ledger = self.ledger
        state = ledger.data["state"]
        phase, reason, retry_at = "working", None, None
        if state in ("completed", "exhausted"):
            phase, reason = state, self.data["reason"]
        elif any(h["unknown"] for h in ledger.holds.values()):
            phase, reason = "reconcile", "unknown"
        elif state == "stopped":
            phase, reason = "stopped", "stopped"
        elif any(h["kind"] == "planning" for h in ledger.holds.values()):
            phase, reason = "planning_claimed", self.data["reason"]
        elif self.data["pending"]:
            phase, reason = "planning_pending", self.data["reason"]
        if phase in ("working", "planning_pending"):
            waits = [r for r in self.data["retries"].values() if r["at"] is not None]
            if waits:
                retry = min(waits, key=lambda r: r["at"])
                phase, reason, retry_at = "backoff", retry["reason"], retry["at"]
        unknown = [h for h in ledger.holds.values() if h["unknown"]]
        runs = sum(h["kind"] == "run" for h in unknown)
        return dict(version="continuous-v1", phase=phase, round=max(1, self.data["round"]),
                    reason=reason, retry_at=retry_at, unresolved_runs=runs,
                    unresolved_model_calls=len(unknown) - runs)

    def delay(self, reason, node=None):
        ledger = self.ledger
        key = node["node_id"] if node else "planning"
        previous = self.data["retries"].get(key, {}).get("count", 0)
        delay = self.options["backoff_seconds"] * 2 ** min(6, previous)
        self.data["retries"][key] = dict(reason=reason, count=previous + 1,
                                        at=min(ledger.data["deadline"], ledger.now + delay))
        ledger.emit("analysis_backoff" if node else "planning_backoff", node)

    def waiting(self, key):
        return self.data["retries"].get(key, {}).get("at") is not None

    def advance(self, late):
        ledger = self.ledger
        state = ledger.data
        target = self.reached()
        if state["state"] == "stopped" and not (late or target):
            return
        # Only settled charges count as exhausted. Other claims can still be refunded.
        model_empty = state["model_used"] >= ledger.limits["model_calls"]
        gpu_empty = ledger.gpu_exhausted()
        if late or target:
            for key, hold in ledger.holds.items():
                hold["revoked"] = True
                ledger.unknown(key)
            if ledger.holds and state["state"] != "stopped":
                state["state"] = "stopped"
                ledger.emit("stopped")
        for node in ledger.nodes.values():
            if (late or target or model_empty or gpu_empty) and node["execution_state"] == "queued":
                node["execution_state"] = "cancelled"
                ledger.emit("cancelled", node)
            if (late or target or model_empty) and node["analysis_state"] == "pending":
                node["analysis_state"] = "skipped"
                self.data["retries"].pop(node["node_id"], None)
                ledger.emit("skipped", node)
        for key, retry in self.data["retries"].items():
            if retry["at"] is not None and retry["at"] <= ledger.now and not (late or target):
                retry["at"] = None
                ledger.emit("planning_pending" if key == "planning" else "pending", ledger.nodes.get(key))
        if ledger.holds or any(n["execution_state"] == "queued" or n["analysis_state"] == "pending"
                               for n in ledger.nodes.values()):
            return
        # A branch depth rejection does not imply that other parents are unusable.
        root_failed = ledger.nodes[ROOT_NODE_ID]["execution_state"] == "failed"
        limits = ((root_failed, "baseline_failed"), (target, "target"), (late, "wall_limit"),
                  (model_empty, "model_limit"),
                  (len(ledger.nodes) > ledger.limits["nodes"], "node_limit"), (gpu_empty, "gpu_limit"))
        reason = next((reason for hit, reason in limits if hit), None)
        if reason:
            self.data.update(pending=False, reason=reason)
            state["state"] = "completed" if target else "exhausted"
            ledger.emit(state["state"])
        elif not self.data["pending"]:
            self.data["round"] += 1
            self.data["pending"] = True
            if self.waiting("planning"):
                self.data["reason"] = self.data["retries"]["planning"]["reason"]
            else:
                self.data["reason"] = "initial" if self.data["round"] == 1 else "drained"
                ledger.emit("planning_pending")

    def link(self, key, hold, request_id, items):
        for item in items:
            if item["status"] == "queued":
                self.data["origins"][item["node_id"]] = dict(
                    kind=hold["kind"], actor_id=hold["actor"], continue_id=key,
                    claim_request_id=hold["claim_request_id"], submit_request_id=request_id,
                    call_index=hold.get("call_index", 1),
                    continuation_request_ids=hold.get("continuation_request_ids", []),
                )

    def record(self, proposals, items, parent):
        for proposal, item in zip(proposals, items, strict=True):
            change_digest = digest(proposal["change"])
            if item["status"] == "queued":
                self.data["history"].append(dict(parent, node_id=item["node_id"],
                                                 proposal_id=item["proposal_id"], change_digest=change_digest))
            else:
                self.data["feedback"].append(dict(proposal_id=item["proposal_id"], status=item["status"],
                                                  reason=item["reason"], change_digest=change_digest))
        self.data["history"] = self.data["history"][-32:]
        self.data["feedback"] = self.data["feedback"][-32:]

    def take(self, actor):
        if not self.data["pending"] or self.waiting("planning"):
            return None
        ledger = self.ledger
        require(actor == self.options["api_actor_id"], "unavailable")
        self.data["pending"] = False
        key, until = ledger.reserve("planning", None, ledger.plan["analysis_seconds"], actor=actor)
        context = {k: ledger.plan[k] for k in ("goal", "rules", "workload", "acceptance", "policy_version")}
        parents = [public_parent(n) for n in ledger.nodes.values()
                   if n["execution_state"] == "succeeded" and n["depth"] < ledger.limits["depth"]]
        parents.sort(key=lambda n: (n["depth"], n["created_at"], n["node_id"]))
        history = [dict(h, execution_state=ledger.nodes[h["node_id"]]["execution_state"])
                   for h in self.data["history"]]
        context.update(root=public_parent(ledger.nodes[ROOT_NODE_ID]), budget=ledger.budget(),
                       best=public_parent(ledger.nodes[ledger.data["best"]]), parents=parents,
                       history=history, feedback=self.data["feedback"])
        claim = dict(kind="planning", planning_id=key, round=self.data["round"], expires_at=until,
                     context=context, context_digest=digest([ledger.identity, key, self.data["round"], context]))
        ledger.db.execute("INSERT INTO work VALUES (?,?,NULL)", (key, encode(claim)))
        ledger.emit("planning_claimed")
        return claim

    def submit(self, actor, args, *, reconcile=False):
        ledger = self.ledger
        key = args["planning_id"]
        hold = ledger.holds.get(key)
        require(hold and hold["kind"] == "planning" and hold["actor"] == actor
                and hold["unknown"] == reconcile and hold.get("call_index", 1) == args.get("call_index", 1),
                "stale_lease")
        claim = ledger.payload(key)
        require(args["context_digest"] == claim["context_digest"], "invalid_evidence")
        parent = {p: args[p] for p in PARENT}
        require(any(n["node_id"] == parent["parent_node_id"] and n["revision_id"] == parent["parent_revision_id"]
                    for n in claim["context"]["parents"]), "stale_revision")
        outcome = dict(parent, outcome=args["outcome"], proposals=args["proposals"])
        ledger.close_hold(key, outcome)
        ledger.data["model_used"] += 1
        ledger.emit("planning_submitted")
        items = ledger.enqueue(args["proposals"], parent)
        self.link(key, hold, None if reconcile else args["request_id"], items)
        if any(item["status"] == "queued" for item in items):
            self.data["retries"].pop("planning", None)
        else:
            reason = args["outcome"]
            if items:
                reason = "rejected" if any(i["status"] == "rejected" for i in items) else "duplicate"
            self.delay(reason)
        return dict(planning_id=key, round=claim["round"], items=items)

    def extend(self, actor, args):
        ledger = self.ledger
        key, index = args["continue_id"], args["call_index"]
        hold = ledger.holds.get(key)
        require(hold and hold["kind"] in ("planning", "analysis") and not hold["unknown"]
                and hold["actor"] == actor and index == hold.get("call_index", 1) + 1, "stale_lease")
        # The previous response is confirmed. Transfer the existing reservation to
        # the next call only when another credit is available. Never extend time.
        granted = ledger.budget()["model_calls"] > 0
        ledger.data["model_used"] += 1
        node = ledger.nodes.get(hold["node_id"])
        if granted:
            hold["call_index"] = index
            hold.setdefault("continuation_request_ids", []).append(args["request_id"])
            ledger.emit("continued", node)
        else:
            ledger.close_hold(key, {"charged": True})
            if node:
                node["analysis_state"] = "skipped"
            ledger.emit("continuation_denied", node)
        return dict(claim=None, continuation=dict(continue_id=key, call_index=index, granted=granted,
                                                   expires_at=hold["expires_at"]))

    def reconcile(self, key, hold, outcome):
        ledger = self.ledger
        if (outcome is None or outcome == {"charged": True} or hold["revoked"]
                or ledger.now >= ledger.data["deadline"]):
            ledger.close_hold(key, outcome)
            if outcome is not None:
                ledger.data["model_used"] += 1
                if not hold["revoked"]:
                    self.delay("temporary")
            elif not hold["revoked"]:
                # No transmission took place. Keep the same opportunity, fence the old ID.
                self.data["pending"] = True
                ledger.emit("planning_pending")
            return
        fields(outcome, PARENT | {"outcome", "proposals"})
        claim = ledger.payload(key)
        args = dict(outcome, request_id=key, planning_id=key, context_digest=claim["context_digest"])
        if "call_index" in hold:
            args["call_index"] = hold["call_index"]
        validate("tree_propose", args, {"propose"}, continuous=True)
        self.submit(hold["actor"], args, reconcile=True)
