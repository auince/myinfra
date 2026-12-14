import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { optimize, status, stop, steer } from "../src/index.js";
import { Fault } from "../src/policy.js";
import { apply, fixture, read, response } from "./fixture.js";

test("profile best across rounds but never replace the frozen reference", async t => {
  const changed = "def hot(): return 1+2";
  const f = fixture(t, { decisions: ["keep", "keep"] },
    [read, apply(), read, apply("def hot(): return 3", changed)]);
  f.task.budget.rounds = 2;
  const state = await optimize(f.options);
  assert.equal(state.original.revision_id, "r0");
  assert.equal(state.best.revision_id, "r2");
  assert.equal(state.current.revision_id, "r2");
  assert.deepEqual(f.tools().calls.filter(c => c.name === "profile_run").map(c => c.args.revision_id),
    ["r0", "r1"]);
  assert.deepEqual(f.tools().calls.filter(c => c.name === "compare_runs").map(c => c.args.baseline_id),
    ["bench-r0", "bench-r0"]);
  assert.equal(state.accepted, false);
  assert.equal(state.final_review, "pending");
  assert.equal(state.real_path, "pending");
  assert.equal(state.reason, "rounds_limit");
  assert.match(f.requests[2].input[0].content, /candidate_retained/);
});

test("an independent receipt against the wrong baseline cannot promote a later candidate", async t => {
  const f = fixture(t, { decisions: ["keep", "keep"], wrongBaseline: true }, [
    read, apply(), read, apply("def hot(): return 3", "def hot(): return 1+2"),
  ]);
  f.task.budget.rounds = 2;
  const result = await optimize(f.options);
  assert.equal(result.reason, "receipt_mismatch");
  assert.equal(result.best.revision_id, "r1");
  assert.equal(result.current.revision_id, "r3");
  assert.equal(result.rounds[1].reverified, true);
  assert.equal(result.current.repos[0].tree, result.best.repos[0].tree);
});

test("quick pass and keep with goal_met and spurious accepted=true stay pending", async t => {
  const f = fixture(t, { goalMet: true, textOnly: true });
  const state = await optimize(f.options);
  assert.equal(state.reason, "external_review_required");
  assert.equal(state.status, "pending");
  assert.equal(state.accepted, false);
  assert.equal(state.rounds[0].decision, "keep");
  assert.deepEqual(status(f.root), state);
  assert.deepEqual(await optimize({ ...f.options, mode: "resume", env: {} }), state);
  assert.equal(f.requests.length, 2);
});

for (const [name, config, reason, last] of [
  ["comparison pending", { decisions: ["pending"] }, "comparison_pending", "compare_runs"],
  ["build rejected", { fail: "env_build", at: "r1", code: "build_failed" }, "build_failed", "env_build"],
  ["proof failed", { unverified: "r1" }, "verify_failed", "env_verify"],
  ["incorrect", { incorrect: "r1" }, "incorrect", "check_run"],
  ["normal check rejected", { normalFailure: "r1" }, "incorrect", "check_run"],
  ["quick substituted for normal", { quickOnly: "r1" }, "receipt_mismatch", "check_run"],
  ["normal references stale timing", { staleTiming: "r1" }, "receipt_mismatch", "check_run"],
  ["failed normal references stale timing", { staleTiming: "r1", normalFailure: "r1" }, "receipt_mismatch", "check_run"],
  ["judge references wrong check", { wrongCheck: "r1" }, "receipt_mismatch", "compare_runs"],
  ["judge references wrong best", { wrongBest: "r1" }, "receipt_mismatch", "compare_runs"],
  ["no explicit correctness", { missingCheck: "r1" }, "unverified_check", "check_run"],
  ["judge unavailable", { fail: "compare_runs" }, "unavailable", "compare_runs"],
  ["fatal judge rejection", { fail: "compare_runs", code: "judge_rejected" }, "judge_rejected", "compare_runs"],
]) {
  test(name + " rolls back and re-verifies in a new revision", async t => {
    const f = fixture(t, config);
    f.task.budget.no_gain = 1;
    const result = await optimize(f.options);
    assert.equal(result.best.revision_id, "r0");
    assert.equal(result.current.revision_id, "r2");
    assert.equal(result.current.proof_id, "proof-r2");
    assert.equal(result.rounds[0].reason, reason);
    assert.equal(result.rounds[0].reverified, true);
    assert.equal(result.no_gain, 0);
    if (last === "check_run") {
      const { candidate, comparison } = result.rounds[0];
      const request = f.tools().calls.at(-7);
      const receipt = result.requests.find(r => r.request_id === request.args.request_id);
      assert.equal(comparison, undefined);
      if (reason === "incorrect") {
        assert.equal(receipt.outcome, "confirmed");
        assert.equal(result.reason, "rounds_limit");
        const quick = request.args.mode === "quick";
        const verdict = quick ? candidate.quick : candidate.check;
        assert.equal(verdict.passed, false);
        assert.equal(verdict.mode, request.args.mode);
        assert.equal(verdict.timing_id, quick ? null : candidate.bench.evidence_id);
        if (quick) assert.equal(candidate.bench, undefined);
      } else {
        assert.equal(receipt.outcome, "invalid_receipt");
        assert.equal(result.status, "pending");
      }
    }
    if (reason === "comparison_pending") assert.equal(result.status, "pending");
    if (reason === "judge_rejected") assert.equal(result.status, "failed_fatal");
    assert.deepEqual(f.tools().calls.slice(-7).map(c => c.name),
      [last, "source_rollback", "env_build", "env_verify", "check_run", "bench_run", "check_run"]);
    assert.equal(result.current.check.timing_id, result.current.bench.evidence_id);
    assert.doesNotMatch(JSON.stringify([result, f.events]), /private|secret|hot\.py|Reduce allocation/);
  });
}

test("no gain cap after rollback, never trust a mismatched rollback tree", async t => {
  for (const badRollback of [false, true]) {
    const f = fixture(t, { decisions: ["revert"], badRollback });
    f.task.budget.no_gain = 1;
    const state = await optimize(f.options);
    assert.equal(state.reason, badRollback ? "rollback_mismatch" : "no_gain");
    assert.equal(state.rounds[0].reason, "no_benefit");
    assert.equal(state.rounds[0].comparison.candidate_id, state.rounds[0].candidate.bench.evidence_id);
    assert.equal(state.no_gain, badRollback ? 0 : 1);
    if (badRollback) assert.equal(state.status, "reconciliation_required");
  }
});

test("reconciled negative check confirms the original request without repeating it", async t => {
  const f = fixture(t, { incorrect: "r0", drop: "check_run" });
  const lost = await optimize(f.options);
  assert.equal(lost.status, "reconciliation_required");
  f.configure({ receipts: true });
  const result = await optimize({ ...f.options, mode: "resume" });
  assert.equal(result.reason, "incorrect");
  assert.equal(result.current.quick.passed, false);
  assert.equal(result.requests.find(r => r.request_id === lost.pending.request_id).outcome, "confirmed");
  assert.equal(f.tools().calls.filter(c => c.name === "check_run").length, 1);
  assert.equal(result.used.model_calls, 0);
});

for (const [name, config, reason] of [
  ["wrong task", { identity: { task_id: "other" } }, "identity_mismatch"],
  ["missing tool", { omit: "bench_run" }, "unavailable"],
  ["disabled comparison", { capabilities: { compare_runs: { available: false } } }, "unavailable"],
  ["unresolved earlier write", { unresolved: 1 }, "reconcile"],
  ["unavailable profile", { fail: "profile_run" }, "unavailable"],
  ["unverified baseline", { unverified: "r0" }, "verify_failed"],
]) {
  test(name + " stops before the first paid call", async t => {
    const f = fixture(t, config);
    assert.equal((await optimize(f.options)).reason, reason);
    assert.equal(f.requests.length, 0);
  });
}

for (const [name, actions] of [
  ["shell", [["bash", { command: "forbidden" }]]],
  ["task override", [["source_read", { ...read[1], task_id: "other" }]]],
  ["arbitrary file", [["source_read", { ...read[1], path: "../other" }]]],
  ["self-reported decision", [["compare_runs", { decision: "keep" }]]],
  ["premature patch", [apply()]],
  ["different file", [read, apply().map(v => typeof v === "object"
    ? { ...v, patch: v.patch.replaceAll("hot.py", "other.py") } : v)]],
  ["embedded private data", [read, apply("API_KEY='not-for-tools'")]],
  ["embedded key", [read, apply("print('synthetic-key-0001')")]],
]) {
  test("refuse " + name, async t => {
    const f = fixture(t, {}, actions);
    const result = await optimize(f.options);
    assert.equal(result.status, "failed_fatal");
    assert.equal(result.best.revision_id, "r0");
    assert.equal(f.tools().calls.some(c => ["source_apply", "bash"].includes(c.name)), false);
    assert.doesNotMatch(JSON.stringify(result), /synthetic|forbidden|other\.py/);
  });
}

test("source secrets never reach Responses or reports", async t => {
  const f = fixture(t, { source: "api_key='do-not-share'" });
  assert.equal((await optimize(f.options)).reason, "unsafe_source");
  assert.equal(f.requests.length, 1);
  const checkpoint = readFileSync(f.root + "/api-optimizer/checkpoint.json", "utf8");
  assert.doesNotMatch(checkpoint, /do-not-share|synthetic-key|Reduce allocation|hot\.py/);
});

for (const [field, value, sent] of [["model_calls", 1, 1], ["tokens", 100, 0], ["tool_calls", 12, 2]]) {
  test("enforce " + field + " cap before committing a patch", async t => {
    const f = fixture(t);
    f.task.budget[field] = value;
    const result = await optimize(f.options);
    assert.equal(result.reason, field + "_limit");
    assert.equal(f.requests.length, sent);
    assert.equal(f.tools().revision, 0);
  });
}

test("single owner, passive status, cancelled at the paid proposal checkpoint then resumed once", async t => {
  const f = fixture(t);
  let release;
  const held = new Promise(resolve => { release = resolve; });
  let entered;
  const started = new Promise(resolve => { entered = resolve; });
  const send = f.options.send;
  const active = optimize({ ...f.options,
    send: async (...args) => { entered(); await held; return send(...args); },
    emit: event => { if (event.phase === "apply" && !event.request_id) stop(f.root); } });
  await started;
  assert.equal(status(f.root).pending.name, "responses");
  await assert.rejects(optimize(f.options), /busy/);
  release();
  const cancelled = await active;
  assert.equal(cancelled.status, "cancelled");
  assert.equal(cancelled.phase, "apply");
  assert.equal(f.tools().revision, 0);
  assert.equal((await optimize(f.options)).status, "cancelled");
  const resumed = await optimize({ ...f.options, mode: "resume" });
  assert.equal(resumed.best.revision_id, "r1");
  assert.equal(f.requests.length, 2);
  assert.equal(f.tools().calls.filter(c => c.name === "source_apply").length, 1);
  await assert.rejects(optimize({ ...f.options, task: { ...f.task, goal: "changed" } }), /attempt_conflict/);
});

test("unknown write needs a matching receipt and source snapshot, never blind replay", async t => {
  const f = fixture(t, { drop: "source_apply" });
  const lost = await optimize(f.options);
  assert.equal(lost.status, "reconciliation_required");
  assert.equal(lost.pending.name, "source_apply");
  const options = { ...f.options, mode: "resume" };
  assert.equal((await optimize(options)).reason, "reconcile");
  f.configure({ receipts: true });
  const recovered = await optimize(options);
  assert.equal(recovered.best.revision_id, "r1");
  assert.deepEqual(f.tools().calls.filter(c => c.name === "request_status").map(c => c.args.request_id),
    [lost.pending.request_id, lost.pending.request_id]);
  assert.equal(f.requests.length, 2);
  assert.equal(f.tools().calls.filter(c => c.name === "source_apply").length, 1);
});

test("ambiguous model timeout is never automatically recharged", async t => {
  const f = fixture(t);
  f.task.budget.timeout_ms = 600;
  let requests = 0;
  const state = await optimize({ ...f.options, send: async (_target, _key, _body, signal) => {
    requests++;
    await new Promise((_, reject) => signal.addEventListener("abort", () => reject(new Error("private"))));
  } });
  assert.equal(state.status, "reconciliation_required");
  assert.equal(state.reason, "model_timeout");
  assert.deepEqual(await optimize({ ...f.options, mode: "resume" }), state);
  assert.equal(requests, 1);
  assert.equal(f.requests.length, 0);
});

test("a correction during proposal invalidates it before commit without rerunning the read", async t => {
  const f = fixture(t, {}, [read, apply(), apply("def hot(): return 3")]);
  const send = f.options.send;
  const result = await optimize({ ...f.options, send: async (...args) => {
    if (f.requests.length === 1) steer(f.root, { note: "Use constant folding" });
    return send(...args);
  } });
  assert.equal(result.guidance_revision, 1);
  assert.match(f.requests[2].input[0].content, /Use constant folding/);
  assert.equal(f.tools().calls.filter(c => c.name === "source_read").length, 1);
  assert.equal(f.tools().revision, 1);
  assert.match(f.tools().contents[1], /return 3/);
});

test("a known rate limit needs explicit resume after backoff", async t => {
  const f = fixture(t);
  let count = 0;
  const refused = await optimize({ ...f.options, send: async () => {
    count++;
    throw new Fault("rate_limited", true);
  } });
  assert.equal(refused.status, "failed_retryable");
  assert.equal(count, 1);
  const options = { ...f.options, mode: "resume" };
  assert.deepEqual(await optimize(options), refused);
  await new Promise(resolve => setTimeout(resolve, Math.max(0, refused.retry_after - Date.now() + 10)));
  const recovered = await optimize(options);
  assert.equal(recovered.best.revision_id, "r1");
  assert.equal(recovered.used.model_calls, 3);
  assert.equal(f.tools().calls.filter(c => c.name === "profile_run").length, 1);
});

test("duplicate call id cannot be re-bound to a new action", async t => {
  const f = fixture(t);
  let n = 0;
  const outcome = await optimize({ ...f.options, send: async () => response(n++ ? apply() : read, 1) });
  assert.equal(outcome.reason, "duplicate_call");
  assert.equal(f.tools().revision, 0);
});

test("cap the reservation by cards and wall time before any paid operation", async t => {
  const f = fixture(t);
  f.task.allocation = { cards: 8, card_seconds: 1 };
  f.task.budget.wall_ms = 1;
  const result = await optimize(f.options);
  assert.equal(result.reason, "wall_limit");
  assert.equal(result.used.model_calls, 0);
  assert.equal(result.deadline - result.started_at, 1);
});

test("malformed parallel actions never dispatch, even when one is allowed", async t => {
  const f = fixture(t);
  const reply = response(read, 1);
  reply.output.push(response(apply(), 2).output[0]);
  assert.equal((await optimize({ ...f.options, send: async () => reply })).reason, "invalid_action");
  assert.equal(f.tools().calls.at(-1).name, "profile_run");
});

test("tool-provided private identifiers are blocked before publication", async t => {
  const f = fixture(t, { identity: { revision_id: "r0", note: "synthetic-key-0001" } });
  const result = await optimize(f.options);
  assert.equal(result.reason, "invalid_receipt");
  assert.equal(result.used.model_calls, 0);
  assert.doesNotMatch(JSON.stringify(result), /synthetic-key/);
});
