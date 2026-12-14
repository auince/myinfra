import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { optimize, steer, stop } from "../src/index.js";
import { digest, validateTask } from "../src/policy.js";
import { fixture, response, read, apply } from "./fixture.js";
import { decide, proposal, useTree } from "./tree-fixture.js";

function sample(t, config = {}, script = decide) {
  const f = useTree(fixture(t, config));
  f.options.send = async (_target, _key, body) => {
    const facts = JSON.parse(body.input[0].content);
    const index = f.requests.push(body);
    return response(await script(facts, f, index), index);
  };
  f.run = mode => optimize({ ...f.options, mode });
  return f;
}

test("tree analysis concurrency accepts 1 through 200 in both modes", t => {
  const { task } = sample(t);
  delete task.tree.analysis_concurrency;
  for (const mode of [{}, { continuous: true }]) {
    const tree = { ...task.tree, ...mode };
    assert.doesNotThrow(() => validateTask({ ...task, tree }));
    for (const analysis_concurrency of [1, 2, 8, 9, 199, 200]) {
      assert.doesNotThrow(() => validateTask({ ...task, tree: { ...tree, analysis_concurrency } }));
    }
    for (const analysis_concurrency of [-1, 0, 1.5, 201, "200", true, null]) {
      assert.throws(() => validateTask({ ...task, tree: { ...tree, analysis_concurrency } }),
        { code: "invalid_task" });
    }
  }
});

test("width 200 waits for the host's single analysis slot before claiming a sibling", async t => {
  const f = sample(t, { analysisSlots: 1 });
  f.task.tree.analysis_concurrency = 200;
  const result = await f.run();
  assert.equal(result.reason, "tree_completed");
  assert.equal(result.used.model_calls, 4);
  assert.equal(f.requests.length, 4);
  const actions = f.tools().calls.map(c => c.name).filter(name => name.endsWith("_analysis"));
  assert.deepEqual(actions, Array(3).fill(["tree_claim_analysis", "tree_submit_analysis"]).flat());
});

test("offline host entry uses Pi, discovers five tools and runs with only four grants", t => {
  const f = sample(t);
  const child = spawnSync(process.execPath, ["test/tree-loopback.js"], {
    input: JSON.stringify({ task: f.task, stateDir: f.root }), encoding: "utf8", timeout: 18000,
    env: { HOME: f.root },
  });
  assert.equal(child.status, 0);
  const { model, report } = JSON.parse(child.stdout);
  assert.equal(report.reason, "tree_completed");
  assert.equal(model.length, 4);
  for (const m of model) {
    assert.equal(m.projection_digest, digest([m.input, m.output]));
    const context = report.tree.contexts.find(c => c.input_digest === m.input_digest);
    assert.equal(context.request_digest, m.request_digest);
    assert.equal(context.bytes <= context.limit, true);
    assert.ok(report.requests.some(r => r.name === "responses" && r.request_id === m.request_id));
    assert.ok(Number.isInteger(m.received.unix_ms) && m.returned.unix_ms >= m.received.unix_ms);
    assert.match(m.received.monotonic_ns, /^\d+$/);
    assert.ok(BigInt(m.received.monotonic_ns) <= BigInt(m.returned.monotonic_ns));
    assert.equal(m.response_digest, digest(response(decide(m.input.current.status
      ? { current: { ...m.input.current, change: { value: m.input.current.tile } }, evidence_ids: m.input.evidence_ids }
      : m.input), model.indexOf(m) + 1)));
  }
  assert.equal(f.tools().calls.some(c => c.name === "tree_control"), false);
  assert.equal(report.accepted, false);
});

test("every rejected item reaches the next planning turn and steering discards a stale intent", async t => {
  const f = sample(t, { reject: true, single: true }, (facts, f, index) => {
    if (index === 1) steer(f.root, { goal: "Use a smaller working set", note: "Keep precision" });
    return decide(facts);
  });
  f.task.budget.rounds = 2;
  const result = await f.run();
  assert.equal(result.reason, "tree_completed");
  assert.equal(result.used.model_calls, 3);
  assert.equal(result.rounds.length, 2);
  assert.equal(result.rounds[0].guidance_revision, 1);
  const latest = JSON.parse(f.requests[2].input[0].content);
  assert.equal(latest.goal, "Use a smaller working set");
  assert.deepEqual(latest.corrections, ["Keep precision"]);
  assert.deepEqual(latest.previous_items.map(i => i.reason), ["capacity", "capacity"]);
  assert.ok(f.requests.slice(1).every(body => !JSON.stringify(body).includes(f.task.goal)));
});

test("limited window drops distant history with a trace and keeps the parent decision", async t => {
  const f = sample(t, { depth: 14 });
  f.task.context_bytes = 9000;
  const result = await f.run();
  assert.equal(result.reason, "tree_completed");
  const body = f.requests.find(b => JSON.parse(b.input[0].content).current.node_id === "A1");
  const facts = JSON.parse(body.input[0].content);
  const selection = result.tree.contexts.find(c => c.node_id === "A1");
  assert.equal(facts.ancestors.at(-1).node_id, "A");
  assert.equal(facts.ancestors.at(-1).advice.decision, "explore");
  assert.equal(facts.omitted.some(o => o.reason === "distant_ancestors" && o.count > 1 && o.ref.length === 64), true);
  assert.deepEqual(selection.omitted, facts.omitted);
  assert.ok(result.compactions >= 2);
  assert.ok(Buffer.byteLength(JSON.stringify(body)) + body.max_output_tokens <= f.task.context_bytes);
  assert.doesNotMatch(JSON.stringify(result), /isolated-result|sibling-B-private|Measured small/);
});

test("lost analysis receipt reuses the exact intent once with no second payment", async t => {
  const f = sample(t, { drop: "tree_submit_analysis" });
  f.task.tree.analysis_concurrency = 1;
  const first = await f.run();
  assert.equal(first.status, "reconciliation_required");
  assert.equal(first.used.model_calls, 2);
  f.configure({});
  const recovered = await f.run("resume");
  assert.equal(recovered.reason, "tree_completed");
  assert.equal(f.requests.length, 4);
  const attempts = f.tools().calls.filter(c => c.name === "tree_submit_analysis" && c.args.node_id === "A");
  assert.equal(attempts.length, 2);
  assert.deepEqual(attempts[0].args, attempts[1].args);
  assert.equal(recovered.rounds.filter(r => r.node_id === "A").length, 1);
});

test("reopening rechecks grants before replay or model access", async t => {
  const f = sample(t, { drop: "tree_claim_analysis" });
  const first = await f.run();
  assert.equal(first.status, "reconciliation_required");
  const before = f.tools().calls.length;
  f.configure({ revoked: "tree_submit_analysis" });
  const blocked = await f.run("resume");
  assert.equal(blocked.reason, "unavailable");
  assert.deepEqual(f.tools().calls.slice(before).map(c => c.name), ["task_status"]);
  f.configure({});
  const recovered = await f.run("resume");
  assert.equal(recovered.reason, "tree_completed");
  assert.equal(f.requests.length, 4);
  const calls = f.tools().calls.filter(c => c.name === "tree_claim_analysis");
  assert.equal(calls[0].args.request_id, calls[1].args.request_id);
});

test("a timed-out model is never automatically retried", async t => {
  const f = sample(t, {}, () => { throw new Error("lost response"); });
  for (const mode of ["run", "run", "resume"]) {
    const result = await f.run(mode);
    assert.equal(result.reason, "unknown_model");
    assert.equal(result.status, "reconciliation_required");
  }
  assert.equal(f.requests.length, 1);
  assert.ok(!f.tools().calls.some(c => c.name === "tree_propose"));
});

test("shared model and token limits do not grant new allowances to siblings", async t => {
  for (const [budget, expected, count] of [[{ model_calls: 2 }, "model_calls_limit", 2],
    [{ tokens: 80 }, "tokens_limit", 0]]) {
    const f = sample(t);
    Object.assign(f.task.budget, budget);
    const result = await f.run();
    assert.equal(result.reason, expected);
    assert.equal(f.requests.length, count);
    assert.ok(!f.tools().calls.some(c => c.name === "tree_control"));
    assert.equal((await f.run("resume")).used.model_calls, count);
  }
});

test("stop discards late decisions, with and without explicit host control", async t => {
  for (const control of [false, true]) {
    const f = sample(t, { control }, (facts, f) => {
      stop(f.root);
      return decide(facts);
    });
    const result = await f.run();
    assert.ok(!f.tools().calls.some(c => c.name === "tree_propose"));
    assert.equal(f.tools().calls.filter(c => c.name === "tree_control").length, Number(control));
    assert.equal(result.accepted, false);
  }
});

test("refuse inconsistent acceptance, foreign claims, stale parents and invented evidence", async t => {
  for (const config of [{ acceptance: "Different" }, { stale: true }, { foreign: "tree_claim_analysis" }, {}]) {
    const f = sample(t, config, facts => {
      const action = decide(facts);
      if (action[1].analysis) action[1].analysis.evidence_ids = ["ev-other"];
      return action;
    });
    const result = await f.run();
    assert.ok(result.reason !== "tree_completed");
    assert.equal(f.requests.length, Object.keys(config).length ? 1 : 2);
    assert.ok(!f.tools().calls.some(c => c.name === "tree_submit_analysis"));
  }
});

test("branch reads are paired and pinned to the selected revision before a patch", async t => {
  const f = sample(t, { source: true, single: true }, (_facts, _f, i) => {
    if (i === 1) return read;
    const change = { kind: "patch", repo_id: "torch", patch: apply()[1].patch };
    return ["tree_propose", { proposals: [{ ...proposal("P", 16), change }] }];
  });
  f.task.tree.repos = ["torch"];
  const result = await f.run();
  assert.equal(result.reason, "tree_completed");
  const [, call, output] = f.requests[1].input;
  assert.equal(call.call_id, output.call_id);
  assert.match(output.output, /def hot/);
  assert.equal(f.tools().calls.find(c => c.name === "source_read").args.revision_id, "r0");
  assert.doesNotMatch(JSON.stringify(result), /hot\.py|def hot/);
});

test("resume reconstructs the claimed path and the interrupted source pair before paying again", async t => {
  const f = sample(t, { source: true, drop: "source_read" }, (facts, _f, i) => i === 2 ? read : decide(facts));
  f.task.tree.analysis_concurrency = 1;
  f.task.tree.repos = ["torch"];
  assert.equal((await f.run()).status, "failed_retryable");
  f.configure({ source: true });
  const recovered = await f.run("resume");
  assert.equal(recovered.reason, "tree_completed");
  assert.equal(f.requests.length, 5);
  const [message, call, result] = f.requests[2].input;
  assert.equal(JSON.parse(message.content).current.node_id, "A");
  assert.equal(call.call_id, result.call_id);
  assert.match(result.output, /def hot/);
  const claims = f.tools().calls.filter(c => c.name === "tree_claim_analysis");
  assert.deepEqual(claims[0], claims[1]);
  assert.ok(f.tools().calls.filter(c => c.name === "source_read").every(c => c.args.revision_id === "rA"));
  assert.ok(f.requests.slice(3).every(req => req.input.length === 1));
});

test("one invalid branch does not prevent its sibling from submitting", async t => {
  const f = sample(t, {}, facts => {
    const action = decide(facts);
    if (facts.current.node_id === "B") action[1].analysis.evidence_ids = ["ev-A"];
    return action;
  });
  const result = await f.run();
  assert.equal(result.status, "reconciliation_required");
  assert.deepEqual(result.tree.blocked, [{ node_id: "B", reason: "invalid_evidence" }]);
  assert.equal(result.rounds.at(-1).node_id, "A1");
  assert.equal(result.rounds.at(-1).decision, "stop");
});
