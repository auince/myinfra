import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { optimize, status } from "../src/index.js";
import { digest, Fault } from "../src/policy.js";
import { route } from "../src/responses.js";
import { fixture, response } from "./fixture.js";
import { scripted } from "./loop-script.js";

const read = { repo_id: "fixture", path: "marker.py" };
function setup(t, variant = {}, script = body => scripted(body)) {
  const f = fixture(t, variant);
  f.task.goal = "Fixture scope";
  f.task.budget.tool_calls = 240;
  f.task.budget.model_calls = 20;
  f.task.tree = { tree_id: "tree1", continuous: true, acceptance: ["Match"], analysis_concurrency: 1,
    repos: ["fixture"], configs: { symbol: ["A", "B", "C", "D"] } };
  f.task.mcp.args[0] = fileURLToPath(new URL("./loop-service.js", import.meta.url));
  f.options.target = route("synthetic", [
    'model_provider="local"', '[model_providers.local]', 'wire_api="responses"',
    'base_url="https://localhost.invalid/v1"',
  ].join("\n"));
  f.options.env = { MYINFRA_API_KEY: randomUUID() };
  f.options.send = async (target, key, body, signal, id) => {
    const n = f.requests.push({ body, id });
    const action = await script(body, n, f);
    return Array.isArray(action) ? response(action, n) : action;
  };
  f.run = mode => optimize({ ...f.options, mode });
  f.child = (mode, drop) => {
    const child = spawnSync(process.execPath, ["test/loop-loopback.js"], {
      input: JSON.stringify({ mode, task: f.task, stateDir: f.root, read, drop }),
      encoding: "utf8", timeout: 25000, env: { HOME: f.root },
    });
    assert.equal(child.status, 0);
    return JSON.parse(child.stdout);
  };
  return f;
}

function audit(result, ids) {
  assert.equal(result.reason, "tree_node_limit");
  assert.equal(result.accepted, false);
  const grants = result.rounds.flatMap(r => r.reservations);
  assert.equal(grants.length, ids.length);
  assert.equal(result.used.model_calls, ids.length);
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(new Set(grants.map(g => g.request_id)).size, ids.length);
  for (const { reservations, claim_request_id, request_id } of result.rounds) {
    assert.equal(reservations[0].request_id, claim_request_id);
    assert.ok(result.requests.some(r => r.request_id === request_id && r.outcome === "confirmed"));
    for (const [index, grant] of reservations.entries()) {
      assert.equal(grant.call_index, index + 1);
      assert.ok(ids.includes(grant.model_request_id));
      const selected = result.tree.contexts.find(c => c.request_id === grant.model_request_id);
      assert.equal(selected.reservation_id, grant.request_id);
      assert.equal(selected.call_index, grant.call_index);
    }
  }
}

test("continuous controller runs from sealed root through two drains under one owner", async t => {
  const f = setup(t, { waitRoot: true });
  const result = await f.run();
  const { calls, models } = f.tools();
  audit(result, f.requests.map(r => r.id));
  assert.equal(models, 7);
  assert.equal(calls.filter(c => c.name === "tree_propose").length, 3);
  assert.equal(calls.filter(c => c.name === "tree_control").length, 0);
  assert.equal(calls.filter(c => c.name === "tree_status").at(1).args.cursor > 0, true);
  for (const { body, id } of f.requests) {
    const facts = JSON.parse(body.input[0].content);
    const selected = result.tree.contexts.find(c => c.request_id === id);
    assert.equal(digest(body), selected.request_digest);
    assert.doesNotMatch(JSON.stringify(body), /continue_id|claim_request_id|planning_id|actor_id|analysis_id|tree_claim_analysis|task-20/);
    if (facts.kind === "planning") {
      assert.doesNotMatch(JSON.stringify(body), /sibling-only|current-only/);
      assert.equal(facts.history.length, [0, 2, 3][facts.planning_round - 1]);
    }
  }
  assert.equal((await f.run("resume")).used.model_calls, 7);
  assert.equal(f.tools().calls.length, calls.length);
});

test("script entry recovers lost grant and settlement receipts in a new process without repeated payment", async t => {
  for (const drop of ["continuation", "tree_propose", "tree_submit_analysis"]) {
    const f = setup(t);
    const before = f.child("run", drop);
    assert.equal(before.report.status, "reconciliation_required");
    const after = f.child("resume");
    const models = [...before.model, ...after.model];
    assert.equal(models.length, 10);
    audit(after.report, models.map(m => m.request_id));
    assert.equal(f.tools().models, models.length);
    for (const m of models) {
      assert.equal(m.projection_digest, digest([m.input, m.output]));
      assert.ok(BigInt(m.received.monotonic_ns) <= BigInt(m.returned.monotonic_ns));
    }
    const submissions = f.tools().calls.filter(c => c.name === "tree_propose");
    assert.ok(submissions.every(c => c.args.call_index === 2));
    assert.deepEqual(f.child("resume").model, []);
  }
});

test("settle known empty, invalid and temporary answers, duplicate and rejected batches without a restart", async t => {
  const f = setup(t, { problems: [null, null, null, "duplicate", "rejected"] }, (body, n) => {
    if (n === 1) return { output: [] };
    if (n === 2) return ["tree_propose", { proposals: [], actor_id: "foreign" }];
    if (n === 3) throw new Fault("rate_limited", true);
    if (n === 7) return { status: "completed", output: [] };
    return scripted(body);
  });
  const result = await f.run();
  audit(result, f.requests.map(m => m.id));
  assert.deepEqual(result.rounds.slice(0, 3).map(r => r.outcome), ["empty", "invalid", "temporary"]);
  assert.equal(result.rounds[3].items[0].status, "duplicate");
  assert.equal(result.rounds[4].items[0].status, "rejected");
  assert.equal(result.rounds[6].outcome, "empty");
  assert.equal(result.rounds[7].node_id, "A");
  assert.notEqual(result.rounds[6].analysis_id, result.rounds[7].analysis_id);
  const calls = f.tools().calls.filter(c => c.name === "tree_propose");
  assert.ok(calls[1].at - calls[0].at >= 60);
  assert.ok(!JSON.stringify(calls).includes("foreign"));
});

test("unsupported host, failed or unknown baseline, revoked or stopped never reach a model", async t => {
  for (const [flag, reason] of [["old", "continuous_unavailable"], ["baselineFailed", "tree_baseline_failed"],
    ["unknown", "reconcile"], ["revoked", "unavailable"], ["stopped", "tree_stopped"]]) {
    const f = setup(t, { [flag]: true });
    assert.equal((await f.run()).reason, reason);
    assert.equal(f.requests.length, 0);
    assert.ok(f.tools().calls.every(c => ["task_status", "tree_status"].includes(c.name)));
  }
});

test("deny stale, refused or cross-claim continuation and never pay again for an unknown transport", async t => {
  for (const flag of ["stale", "deny", "other", "lost"]) {
    const f = setup(t, { [flag]: true }, (body, n) => {
      if (n === 2) throw new Error("connection lost");
      return scripted(body, read);
    });
    const result = await f.run();
    assert.equal(f.requests.length, flag === "lost" ? 2 : 1);
    if (flag === "lost") {
      assert.equal(result.reason, "unknown_model");
      assert.equal((await f.run("resume")).reason, "unknown_model");
      assert.equal(f.requests.length, 2);
    }
    if (flag === "deny") assert.equal(result.reason, "tree_model_limit");
    assert.ok(!f.tools().calls.some(c => c.name === "tree_propose"));
  }
});

test("host reconciliation after a grant blocks both first and continuation transports", async t => {
  for (const unresolvedAfterGrant of [1, 2]) {
    const f = setup(t, { unresolvedAfterGrant }, body => scripted(body, read));
    const result = await f.run();
    assert.equal(result.reason, "reconcile");
    assert.equal(result.status, "reconciliation_required");
    assert.equal((await f.run("resume")).reason, "reconcile");
    assert.equal(f.requests.length, unresolvedAfterGrant - 1);
    assert.equal(f.tools().models, unresolvedAfterGrant);
  }
});

test("an injected failure cannot forge an HTTP diagnostic", async t => {
  const f = setup(t, {}, () => {
    throw Object.assign(new Fault("provider_rejected"), {
      status: 401, diagnostic: { http_status: 401, http_kind: "untrusted" },
    });
  });
  const result = await f.run();
  assert.equal(result.status, "reconciliation_required");
  assert.equal(result.reason, "provider_rejected");
  assert.doesNotMatch(JSON.stringify(result), /untrusted|http_kind|http_status/);
  assert.throws(() => status(f.root, f.requests[0].id), { code: "unavailable" });
  await f.run("resume");
  assert.equal(f.requests.length, 1);
});

test("cannot read a parent then submit against another parent", async t => {
  const f = setup(t, {}, body => {
    const facts = JSON.parse(body.input[0].content);
    const action = scripted(body, facts.planning_round === 2 ? read : undefined);
    if (facts.planning_round === 2 && body.input.length > 1) action[1].parent_index = 1;
    return action;
  });
  const result = await f.run();
  const attempt = f.tools().calls.find(c => c.args.planning_id === "plan-2");
  assert.equal(attempt.args.outcome, "invalid");
  assert.deepEqual(attempt.args.proposals, []);
  assert.equal(attempt.args.parent_revision_id, "r0");
  assert.equal(result.reason, "tree_node_limit");
});
