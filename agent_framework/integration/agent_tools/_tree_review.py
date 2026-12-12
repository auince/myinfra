"""Recheck the one scripted CPU trace. No scheduling or acceptance authority."""

from ._tree_cpu import EXPECTED, digest, require
from .tree import ACCEPT, ALLOWED, GOAL, SCOPES, WORKLOAD


def one(rows, **match):
    item, = (r for r in rows if all(r[k] == v for k, v in match.items()))
    return item


def _wire(trial):
    """Use real call arguments and receipts, never the outer request ID digest."""
    seen = {}
    writes = []
    discovery = status = False
    for row in trial["calls"]:
        name, args, reply = row["name"], row["arguments"], row["reply"]
        require(row["reply_sha256"] == digest(reply)
                and row["request_sha256"] == digest([name, args]), "receipt")
        if name == "tools/list":
            require(len(set(reply)) == 26 and set(ALLOWED) | {"tree_control"} <= set(reply),
                    "discovery")
            discovery = True
            continue
        require(discovery and reply["ok"] is True, "unavailable")
        data = reply["data"]
        if name == "task_status":
            caps = data["capabilities"]
            require(all(data[k] == v for k, v in trial["controller"].items())
                    and all(caps[k]["available"] is True for k in ALLOWED)
                    and caps["tree_control"]["available"] is False, "wrong authorization")
            status = True
            continue
        require(status and name in ALLOWED and all(data[k] == trial["status"][k]
                for k in ("version", "tree_id", "task_id")), "wrong grant")
        if name == "tree_status":
            continue
        key = args["request_id"]
        signature = digest([name, args, reply])
        if key in seen:
            require(seen[key] == signature, "conflicting replay")
            continue
        seen[key] = signature
        writes.append(row)
    return writes


def _process(trial, node, key):
    entry = trial["evidence"][key]
    bind, proc = entry["binding"], entry["process"]
    current = bind["snapshot"]
    require(digest(entry) == key and digest(bind) == proc["binding_sha256"]
            and proc["instance"] == one(trial["timeline"], node_id=node["node_id"],
                                        event="live")["instance"]
            and proc["returncode"] == 0 and proc["cpu_ns"] > 0
            and proc["actual"] == proc["expected"] == EXPECTED
            and proc["loaded_sha256"] == current["module_sha256"]
            and node["revision_id"] == current["revision_id"] == proc["revision_id"]
            and node["score"] == 1e9 / (proc["end_ns"] - proc["begin_ns"])
            and all(bind[k] == trial["status"][k] for k in ("task_id", "tree_id"))
            and all(proc[k] == bind[k] for k in ("task_id", "run_id", "attempt_id"))
            and bind["node_id"] == node["node_id"], "process evidence")
    return entry


def _overlap(trial, a, b, child, claim, submit, model, process):
    status, log = trial["status"], trial["timeline"]
    events = status["events"]
    sealed = one(events, node_id=a, kind="sealed")
    claimed = one(events, node_id=a, kind="claimed")
    submitted = one(events, node_id=a, kind="submitted")
    queued = one(events, node_id=child, kind="queued")
    require(submitted["at"] == queued["at"] and sealed["cursor"] < claimed["cursor"]
            < min(submitted["cursor"], queued["cursor"])
            and max(submitted["cursor"], queued["cursor"])
            < one(events, node_id=child, kind="started")["cursor"], "transaction")
    exit_a = one(log, node_id=a, event="exit")
    verified = one(log, node_id=a, event="verified")
    release = one(log, node_id=a, event="released")
    require(exit_a["returncode"] == 0 and exit_a["after_ns"] <= verified["before_ns"]
            <= release["before_ns"] < claim["returned"]["before_ns"]
            <= submit["received"]["before_ns"], "host order")
    points = [exit_a, verified, release, claim["returned"], submit["received"], submit["returned"]]
    require(all(t["active"].get(b) == process["instance"] for t in points), "B not alive")
    # Python and Node monotonic clocks are local. Compare wall timestamps only
    # across processes, accounting for Date.now()'s one millisecond resolution.
    first, last = model["received"], model["returned"]
    t0 = first["unix_ms"] * 1_000_000
    t1 = (last["unix_ms"] + 1) * 1_000_000
    duration = int(last["monotonic_ns"]) - int(first["monotonic_ns"])
    require(0 <= duration <= t1 - t0 and duration >= t1 - t0 - 2_000_000
            and process["start"]["unix_ns"] < min(t0, exit_a["unix_ns"])
            and max(t1, submit["returned"]["unix_ns"]) < process["finish"]["unix_ns"]
            and release["unix_ns"] <= sealed["at"] * 1e9 <= claimed["at"] * 1e9
            <= claim["returned"]["unix_ns"] < t0 + 1_000_000
            and t1 - 1_000_000 <= submit["received"]["unix_ns"]
            <= queued["at"] * 1e9 <= submit["returned"]["unix_ns"], "work window")
    for start, finish in ((process["start"], process["finish"]),
                          (exit_a, submit["returned"])):
        elapsed = finish["unix_ns"] - start["unix_ns"]
        require(finish["before_ns"] - start["after_ns"] - 1_000_000 <= elapsed
                <= finish["after_ns"] - start["before_ns"] + 1_000_000, "wall clock discontinuity")


def verify(trial):
    status = trial["status"]
    wire = {k: trial[k] for k in ("controller", "actor", "scopes", "status", "calls", "timeline",
                                   "evidence", "baseline", "errors", "outstanding", "held")}
    require(digest(wire) == trial["resume"]["wire_sha256"], "changed trace")
    require(status["state"] == "completed" and not trial["outstanding"] and not trial["held"]
            and not trial["errors"] and set(trial["scopes"]) == SCOPES
            and status["task_id"] == trial["controller"]["task_id"], "incomplete")
    nodes = {n["node_id"]: n for n in status["nodes"]}
    writes = _wire(trial)
    initial = one(writes, name="tree_propose")
    root = status["root_node_id"]
    require(initial["arguments"]["parent_node_id"] == root
            and initial["arguments"]["parent_revision_id"] == nodes[root]["revision_id"]
            and len(nodes) == len(trial["evidence"]) == 4, "root")
    by_tile = {}
    for row in writes:
        if row["name"] not in ("tree_propose", "tree_submit_analysis"):
            continue
        for p, r in zip(row["arguments"]["proposals"], row["reply"]["data"]["items"], strict=True):
            require(r["status"] == "queued" and p["proposal_id"] == r["proposal_id"]
                    == nodes[r["node_id"]]["proposal_id"], "proposal")
            by_tile[p["change"]["value"]] = r["node_id"]
    a, b, child = (by_tile[v] for v in (16, 32, 64))
    require({r["node_id"] for r in initial["reply"]["data"]["items"]} == {a, b}
            and nodes[child]["source_node_id"] == a, "lineage")
    _models(trial, writes, root)
    entries = {root: _process(trial, nodes[root], trial["baseline"]["evidence_ids"][0])}
    records = {}
    for tile, node_id, parent in ((16, a, root), (32, b, root), (64, child, a)):
        node = nodes[node_id]
        claim_row, = (c for c in writes if c["name"] == "tree_claim_analysis"
                      and (c["reply"]["data"]["claim"] or {}).get("node_id") == node_id)
        claim = claim_row["reply"]["data"]["claim"]
        ctx = claim["context"]
        result = ctx["result"]
        ids = {k: status[k] for k in ("version", "task_id", "tree_id")}
        require(digest([ids, node_id, node["attempt_id"], result]) == claim["result_digest"]
                and ctx["goal"] == GOAL and ctx["workload"] == WORKLOAD
                and ctx["acceptance"] == ACCEPT and ctx["node"]["node_id"] == node_id
                and result["revision_id"] == node["revision_id"] and result["score"] == node["score"]
                and [n["node_id"] for n in ctx["path"]] ==
                ([root, a, child] if parent == a else [root, node_id]), "claim")
        key, = result["evidence_ids"]
        entry = entries[node_id] = _process(trial, node, key)
        bind = entry["binding"]
        previous = entries[parent]["binding"]["snapshot"]
        require(node["execution_state"] == "succeeded" and node["analysis_state"] == "submitted"
                and node["adoption"] == "trial" and bind["snapshot"]["tile"] == tile
                and bind["parent_node_id"] == node["parent_node_id"] == parent
                and bind["parent_revision_id"] == node["parent_revision_id"] == previous["revision_id"]
                and bind["snapshot"]["git_parent"] == previous["commit"]
                and all(bind["baseline"]["repos"][0][k] == previous[k] for k in ("commit", "tree"))
                and all(bind[k] == node[k] for k in ("run_id", "attempt_id")), "source binding")
        submit, = (c for c in writes if c["name"] == "tree_submit_analysis"
                   and c["arguments"]["analysis_id"] == claim["analysis_id"])
        args = submit["arguments"]
        require(all(args[k] == claim[k] for k in ("analysis_id", "node_id", "result_digest"))
                and node["analysis"] == args["analysis"] and node["analysis"]["evidence_ids"] == [key]
                and len(args["proposals"]) == int(node_id == a)
                and all(p[k] == ctx[k] for p in args["proposals"]
                        for k in ("parent_node_id", "parent_revision_id")), "analysis")
        model, = (m for m in trial["model"] if m["input"]["current"]["node_id"] == node_id
                  and m["input"]["current"]["result_digest"] == claim["result_digest"])
        records[node_id] = (claim_row, submit, model)
    for field in ("instance", "build_id", "proof_id"):
        require(len({e["process"][field] for e in entries.values()}) == 4, "reused process or build")
    _overlap(trial, a, b, child, *records[a], entries[b]["process"])


def _models(trial, writes, root):
    """Cross-check #31's request-side digests with the actual scripted send hook."""
    import json
    from hashlib import sha256

    def ordered(value):
        # Fixed script emits UTF-8 JSON, insertion order, ordinary finite scores.
        text = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        return sha256(text.encode()).hexdigest()

    report = trial["report"]
    require(report["status"] == "stopped" and report["reason"] == "tree_completed"
            and not report["accepted"] and report["final_review"] == report["real_path"] == "pending"
            and report["tree"]["tree_id"] == trial["status"]["tree_id"]
            and all(report[k] == v for k, v in trial["controller"].items())
            and report["used"]["model_calls"] == len(trial["model"]) == len(report["tree"]["contexts"]) == 4
            and trial["resume"]["report_sha256"] == digest(report)
            and trial["resume"]["new_model_requests"] == 0, "controller state")
    names = [c["name"] for c in trial["calls"] if c["name"] != "tools/list"]
    require(len(names) == report["used"]["tool_calls"]
            and sorted(names) == sorted(r["name"] for r in report["requests"]
                                       if r["name"] != "responses"), "call counts")
    for call in writes:
        row = one(report["requests"], name=call["name"], request_id=call["arguments"]["request_id"])
        require(row["outcome"] == "confirmed", "write not confirmed")
    for index, model in enumerate(trial["model"], start=1):
        request = model["request_id"]
        facts, output = model["input"], model["output"]
        node = facts["current"]["node_id"]
        context = one(report["tree"]["contexts"], request_id=request)
        row = one(report["requests"], name="responses", request_id=request)
        response = dict(status="completed", id=f"resp-{index}",
                        usage=dict(input_tokens=300, output_tokens=30), output=output)
        require(row["node_id"] == context["node_id"] == node and row["outcome"] == "received"
                and all(context[k] == model[k] for k in ("input_digest", "request_digest"))
                and ordered([facts, output]) == model["projection_digest"]
                and ordered(response) == model["response_digest"]
                and facts["ancestors"] == [a["node_id"] for a in context["ancestors"]],
                "model trace")
        action, = output
        change = json.loads(action["arguments"])
        if node == root:
            require(index == 1 and action["name"] == "tree_propose" and not facts["evidence_ids"],
                    "initial batch")
            call = one(writes, name="tree_propose")
        else:
            call, = (c for c in writes if c["name"] == "tree_submit_analysis"
                     and c["arguments"]["node_id"] == node)
            args = call["arguments"]
            claim, = (c["reply"]["data"]["claim"] for c in writes if c["name"] == "tree_claim_analysis"
                      and (c["reply"]["data"]["claim"] or {}).get("analysis_id") == args["analysis_id"])
            ctx = claim["context"]
            require(action["name"] == call["name"] and change["analysis"] == args["analysis"]
                    and context["analysis_id"] == claim["analysis_id"]
                    and context["result_digest"] == claim["result_digest"]
                    and facts["result_ref"] == ordered(ctx["result"]["summary"])
                    and facts["evidence_ids"] == ctx["result"]["evidence_ids"]
                    and facts["base"] == dict(node_id=ctx["parent_node_id"],
                                               revision_id=ctx["parent_revision_id"])
                    and facts["ancestors"] == [n["node_id"] for n in ctx["path"][:-1]],
                    "unbound script")
        require(change["proposals"] == [
            {k: v for k, v in p.items() if k not in ("parent_node_id", "parent_revision_id")}
            for p in call["arguments"]["proposals"]], "script and MCP intents differ")
