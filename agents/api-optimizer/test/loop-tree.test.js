import assert from "node:assert/strict";
import { createHash, randomUUID } from "node:crypto";
import { spawnSync } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import { optimize, status, readProposalPlan } from "../src/index.js";
import { Tools } from "../src/mcp.js";
import { archiveStatus, interruptedRead } from "../src/received-recovery.js";
import { itemsFor } from "../src/tree-wire.js";
import { digest, Fault } from "../src/policy.js";
import { route } from "../src/responses.js";
import { fixture, response } from "./fixture.js";
import { scripted } from "./loop-script.js";

const read = { repo_id: "fixture", path: "marker.py" };
function setup(t, variant = {}, script = body => scripted(body)) {
  const f = fixture(t, variant);
  if (variant.slowStartup) Object.assign(f.task.budget, { wall_ms: 900000, timeout_ms: 90000 });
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
      encoding: "utf8", timeout: variant.slowStartup ? 600000 : 25000, env: { HOME: f.root },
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

const labels = [
  { stage: "输入整理", change: "调整顺序", purpose: "减少等待" },
  { stage: "输出整理", change: "调整粒度", purpose: "减少重复工作" },
];

test("private proposal plan requires receipt proposal_id at the same position before binding", () => {
  const proposals = [{ proposal_id: "left" }, { proposal_id: "right" }];
  const items = proposals.map((p, i) => ({ ...p, status: "queued", reason: null, node_id: "n" + i }));
  for (const identity of [{ planning_id: "plan", round: 1 }, { analysis_id: "analysis", node_id: "parent" }]) {
    const job = { ...identity, pending: { args: { proposals } } };
    assert.deepEqual(itemsFor(job, { ...identity, items }), items);
    assert.throws(() => itemsFor(job, { ...identity, items: [...items].reverse() }), { code: "receipt_mismatch" });
    assert.throws(() => itemsFor(job, { ...identity, items: [items[1], items[1]] }), { code: "receipt_mismatch" });
  }
});

function planBinding(result, round, index) {
  const { proposal_id, node_id } = round.items[index];
  return { task_id: result.task_id, task_run_id: result.run_id, task_attempt_id: result.attempt_id,
    tree_id: result.tree.tree_id, node_id, proposal_id, kind: round.kind,
    continue_id: round.planning_id ?? round.analysis_id, claim_request_id: round.claim_request_id,
    submit_request_id: round.request_id, call_index: round.reservations.length,
    continuation_request_ids: round.reservations.slice(1).map(r => r.request_id),
    parent_node_id: round.parent_node_id, parent_revision_id: round.parent_revision_id };
}

function planCLI(f, binding) {
  const result = spawnSync(process.execPath, ["cli.js", "proposal-plan", "--state", f.root],
    { input: JSON.stringify(binding), encoding: "utf8", env: { HOME: f.root } });
  assert.equal(result.status, 0);
  return JSON.parse(result.stdout);
}

test("private proposal plan follows the exact queued sibling after lost receipt and process restart", async t => {
  const f = setup(t, { slowStartup: true }, body => {
    const action = scripted(body, read);
    if (action[0] === "tree_propose") {
      action[1].proposals.forEach((p, i) => { p.plan = labels[i]; });
    }
    return action;
  });
  class Drop extends Tools {
    async call(name, args, options) {
      const receipt = await super.call(name, args, options);
      if (name === "tree_propose") throw new Error("synthetic disconnect");
      return receipt;
    }
  }
  f.options.tools = new Drop();
  const first = await f.run();
  assert.equal(first.status, "reconciliation_required");
  assert.equal(f.requests.length, 2);
  const path = join(f.root, "api-optimizer", "checkpoint.json");
  const before = readFileSync(path, "utf8");
  const saved = JSON.parse(before);
  const [job] = saved.privateState.tree.jobs;
  const received = f.tools().receipts[job.pending.args.request_id];
  const pending = planBinding(first, { ...job, items: received.items, claim_request_id: job.claim_id,
    request_id: job.pending.args.request_id, parent_node_id: job.parent.node_id,
    parent_revision_id: job.parent.revision_id }, 0);
  assert.equal(planCLI(f, pending), null);
  assert.equal(readFileSync(path, "utf8"), before);
  const { report, model } = f.child("resume");
  assert.equal(model.length + f.requests.length, report.used.model_calls);
  assert.equal(report.used.model_calls, 10);
  const calls = f.tools().calls.filter(c => c.name === "tree_propose");
  assert.deepEqual(calls[0].args, calls[1].args);
  assert.doesNotMatch(JSON.stringify([calls, first, report]), /输入整理|输出整理|调整顺序|"plan":/);
  const round = report.rounds[0];
  const a = planBinding(report, round, 0);
  const b = planBinding(report, round, 1);
  assert.deepEqual(a, pending);
  assert.equal(a.call_index, 2);
  assert.deepEqual(planCLI(f, a), { version: "api-proposal-plan-v1", phase: "planned",
    binding_sha256: digest(Object.fromEntries(Object.keys(a).sort().map(k => [k, a[k]]))), plan: labels[0] });
  assert.deepEqual(readProposalPlan(f.root, b).plan, labels[1]);
  for (const k of Object.keys(a)) {
    const changed = k === "call_index" ? 1 : k === "continuation_request_ids" ? [] : "other";
    assert.equal(readProposalPlan(f.root, { ...a, [k]: changed }), null, k);
  }
  assert.equal(readProposalPlan(f.root, { ...a, node_id: b.node_id }), null);
  assert.equal(readProposalPlan(f.root, { ...a, proposal_id: b.proposal_id }), null);
  assert.equal(readProposalPlan(f.root, { ...a, actor_id: "other" }), null);
  assert.equal(readProposalPlan(f.root, planBinding(report, report.rounds.find(r => r.planning_id === "plan-2"), 0)), null);
  const checkpoint = JSON.parse(readFileSync(path, "utf8"));
  assert.equal(checkpoint.privateState.tree.jobs.length, 0);
  assert.equal(Object.keys(checkpoint.privateState.tree.plans).length, 2);
  const swapped = structuredClone(checkpoint);
  const plans = swapped.privateState.tree.plans;
  const [x, y] = Object.keys(plans);
  [plans[x], plans[y]] = [plans[y], plans[x]];
  writeFileSync(path, JSON.stringify(swapped));
  assert.equal(readProposalPlan(f.root, a), null);
  assert.equal(readProposalPlan(f.root, b), null);
  const altered = structuredClone(checkpoint);
  altered.rounds[0].items[1].node_id = a.node_id;
  writeFileSync(path, JSON.stringify(altered));
  assert.equal(readProposalPlan(f.root, a), null);
  delete checkpoint.privateState.tree.plans;
  writeFileSync(path, JSON.stringify(checkpoint));
  assert.equal(readProposalPlan(f.root, a), null);
});

test("private proposal plan ignores rejection, duplication, unsafe and absent labels without extra calls", async t => {
  const invalid = [
    { ...labels[0], stage: "path-canary/old.txt" },
    { ...labels[1], extra: "text-canary" }, "analysis-canary", { purpose: labels[0].purpose },
  ];
  const f = setup(t, { slowStartup: true, problems: ["rejected", "duplicate"] }, (body, n) => {
    const action = scripted(body);
    const items = action[1].proposals;
    if (items.length) {
      const schema = body.tools.find(x => x.name === action[0]).parameters.properties.proposals.items;
      assert.ok(schema.properties.plan);
      assert.ok(!schema.required.includes("plan"));
    }
    items.forEach((p, i) => { p.plan = n <= 2 ? labels[i] : invalid.shift(); });
    return action;
  });
  const result = await f.run();
  assert.equal(result.reason, "tree_node_limit");
  assert.equal(f.requests.length, 9);
  assert.deepEqual(result.rounds.slice(0, 3).map(r => r.items[0].status), ["rejected", "duplicate", "queued"]);
  for (const round of result.rounds) {
    for (const i of round.items.keys()) assert.equal(readProposalPlan(f.root, planBinding(result, round, i)), null);
  }
  const checkpoint = readFileSync(join(f.root, "api-optimizer", "checkpoint.json"), "utf8");
  assert.doesNotMatch(checkpoint + JSON.stringify(f.tools().calls),
    /path-canary|analysis-canary|text-canary|输入整理|调整顺序|减少等待|输出整理|调整粒度|减少重复工作/);
});

test("unsafe_source yields a fixed error and never grants patch access without another verified read", async t => {
  for (const retryRead of [false, true]) {
    const f = setup(t, {}, (body, n) => {
      if (n === 1 || (n === 2 && retryRead)) return ["source_read", read];
      const action = scripted(body);
      if (n === (retryRead ? 3 : 2)) {
        action[1].proposals = action[1].proposals.slice(0, retryRead ? 2 : 1);
        action[1].proposals[0].change = { kind: "patch", repo_id: "fixture",
          patch: "diff --git a/marker.py b/marker.py\n--- a/marker.py\n+++ b/marker.py\n@@ -1 +1 @@\n-x = 'r0'\n+x = 'A'\n" };
      }
      return action;
    });
    class BlockFirst extends Tools {
      async call(name, args, options) {
        const result = await super.call(name, args, options);
        if (name === "source_read" && !this.blocked) {
          this.blocked = true;
          result.data.content = "https://example.invalid/blocked-canary";
        }
        return result;
      }
    }
    f.options.tools = new BlockFirst();
    const result = await f.run();
    audit(result, f.requests.map(r => r.id));
    const pair = f.requests[1].body.input;
    assert.equal(pair.at(-1).call_id, pair.at(-2).call_id);
    assert.deepEqual(JSON.parse(pair.at(-1).output), { ok: false, error: { code: "unsafe_source" } });
    assert.doesNotMatch(JSON.stringify([result, f.requests]) + readFileSync(join(f.root, "api-optimizer", "checkpoint.json")),
      /blocked-canary/);
    const { calls } = f.tools();
    const claim = calls.find(c => c.name === "tree_claim_analysis");
    const submit = calls.find(c => c.name === "tree_propose");
    assert.equal(submit.args.call_index, retryRead ? 3 : 2);
    assert.ok(calls.some(c => c.args.continue_id === submit.args.planning_id && c.args.call_index === 2));
    assert.equal(result.rounds[0].claim_request_id, claim.args.request_id);
    assert.equal(submit.args.outcome, retryRead ? "proposed" : "invalid");
    if (retryRead) assert.equal(submit.args.proposals[0].change.kind, "patch");
    else assert.deepEqual(submit.args.proposals, []);
  }
});

test("unsafe_source legacy recovery requires a private charged handshake before any save or reservation", async t => {
  const f = setup(t, {}, () => ["source_read", read]);
  class MissingContent extends Tools {
    async call(name, args, options) {
      const r = await super.call(name, args, options);
      if (name === "source_read") delete r.data.content;
      return r;
    }
  }
  f.options.tools = new MissingContent();
  const failed = await f.run();
  assert.equal(failed.reason, "unsafe_source");
  const file = join(f.root, "api-optimizer", "checkpoint.json");
  // This fixture uses an injected transport. Build the old post-receipt shape
  // with synthetic HTTP evidence and an expired lease, on disposable state only.
  const old = JSON.parse(readFileSync(file));
  const model = old.requests.find(r => r.name === "responses");
  model.diagnostic = { http_status: 200, http_kind: "success" };
  const [job] = old.privateState.tree.jobs;
  job.expires_at = Date.now() / 1000 - 1;
  const raw = JSON.stringify(old) + "\n";
  writeFileSync(file, raw);
  const checkpoint_sha256 = createHash("sha256").update(raw).digest("hex");
  const receipt = { version: "api-received-recovery-v1", disposition: "charged", checkpoint_sha256 };
  const binding = { version: "api-received-archive-v1", planning_id: job.planning_id,
    checkpoint_sha256, signature: old.privateState.signature };
  assert.equal(interruptedRead(old), true);
  for (const mutate of [
    s => s.privateState.tree.jobs[0].reads[0].ref = digest("other"),
    s => s.privateState.tree.jobs[0].intent = {},
    s => s.privateState.tree.jobs[0].pending = {},
    s => s.privateState.tree.jobs[0].next = { pending: {} },
    s => s.tree.unsettled[0].reservation.call_index = 2,
    s => s.tree.contexts[0].request_id = randomUUID(),
    s => s.requests.find(r => r.name === "responses").outcome = "sent",
    s => s.requests.push({ name: "tree_propose", outcome: "confirmed" }),
    s => s.reason = "provider_rejected",
  ]) {
    const copy = structuredClone(old);
    mutate(copy);
    assert.equal(interruptedRead(copy), false);
  }
  const cli = (input, args = []) => {
    const result = spawnSync(process.execPath, ["src/received-recovery.js", f.root, ...args],
      { input: JSON.stringify(input), encoding: "utf8", env: { HOME: f.root } });
    assert.equal(result.status, 0);
    return JSON.parse(result.stdout);
  };
  assert.deepEqual(cli(receipt), { eligible: true });
  assert.deepEqual(cli(binding, ["--archived"]), { archived: false, before_claim: false });
  const stages = [];
  class Host extends Tools {
    constructor(proof, bad) { super(); this.proof = proof; this.bad = bad; }
    async call(name, args, options) {
      if (this.checked) throw new Error("synthetic disconnect after archive");
      stages.push(name);
      assert.equal(readFileSync(file, "utf8"), raw);
      const reply = await super.call(name, args, options);
      if (name === "task_status") {
        assert.deepEqual(args, {});
        if (this.proof) reply.data.received_recovery = this.proof;
      } else {
        assert.equal(name, "tree_status");
        const d = reply.data;
        d.cursor = d.snapshot_cursor = old.tree.cursor + 4;
        d.budget.model_calls = old.tree.limits.model_calls;
        Object.assign(d.loop, { round: 2, phase: "planning_pending", reason: "temporary" });
        if (this.bad === "repeat") d.received_recovery = receipt;
        if (this.bad === "unknown") d.loop.unresolved_model_calls = 1;
        this.checked = true;
      }
      return reply;
    }
  }
  for (const [proof, bad] of [
    [undefined], [{ ...receipt, checkpoint_sha256: digest("other") }], [{ ...receipt, extra: true }],
    [{ ...receipt, version: "wrong" }], [{ ...receipt, disposition: "active" }],
    [receipt, "repeat"], [receipt, "unknown"],
  ]) {
    f.options.tools = new Host(proof, bad);
    await assert.rejects(f.run("resume"), { code: "recovery_rejected" });
    assert.equal(readFileSync(file, "utf8"), raw);
  }
  stages.length = 0;
  f.options.tools = new Host(receipt);
  const result = await f.run("resume");
  assert.deepEqual(stages, ["task_status", "tree_status"]);
  assert.equal(result.status, "failed_retryable");
  assert.equal(f.requests.length, 1);
  assert.equal(result.used.tokens, failed.used.tokens);
  assert.equal(result.deadline, failed.deadline);
  assert.doesNotMatch(JSON.stringify(result), /received_recovery|checkpoint_sha256/);
  const saved = JSON.parse(readFileSync(file));
  assert.deepEqual(saved.privateState.tree.recoveredRead.job, job);
  assert.deepEqual(cli(binding, ["--archived"]), { archived: true, before_claim: true });
  assert.deepEqual(cli(receipt), { eligible: false });
  for (const key of Object.keys(binding)) {
    assert.deepEqual(archiveStatus(saved, { ...binding, [key]: "other" }), { archived: false, before_claim: false });
  }
  saved.requests.push({ name: "tree_claim_analysis", outcome: "sent" });
  assert.deepEqual(archiveStatus(saved, binding), { archived: true, before_claim: false });
});

test("unsafe_source recovery never converts a stale sibling or revision read into patch authority", async t => {
  for (const [node, revision] of [["sibling", "r0"], ["root", "old"]]) {
    const f = setup(t, {}, body => scripted(body, read));
    class Interrupt extends Tools {
      async call(name, args, options) {
        const reply = await super.call(name, args, options);
        if (name === "tree_claim_analysis" && args.continue_id) throw new Error("lost continuation");
        return reply;
      }
    }
    f.options.tools = new Interrupt();
    const before = await f.run();
    assert.equal(before.status, "reconciliation_required");
    const file = join(f.root, "api-optimizer", "checkpoint.json");
    const state = JSON.parse(readFileSync(file));
    const [job] = state.privateState.tree.jobs;
    const [action] = job.reads;
    assert.ok(action.proof && action.ref);
    action.proof = digest([job.planning_id, node, revision, action.args.repo_id, action.args.path, action.callId, action.ref]);
    writeFileSync(file, JSON.stringify(state));
    delete f.options.tools;
    const after = await f.run("resume");
    assert.equal(after.reason, "stale_revision");
    assert.equal(f.requests.length, 1);
    assert.equal(f.tools().calls.filter(c => c.name === "source_read").length, 1);
    assert.ok(!f.tools().calls.some(c => c.name === "tree_propose"));
  }
});
