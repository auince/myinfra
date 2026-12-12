import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { optimize } from "../src/index.js";
import { fixture as baseFixture, apply, read, response } from "./fixture.js";
import { digest } from "../src/policy.js";

function fixture(...args) {
  const f = baseFixture(...args);
  f.task.experience = { purpose: "development" };
  return f;
}

const select = ["skills_read", { skill_id: "recipe:eliminate-temp" }];
const reuse = { skill_id: "recipe:eliminate-temp", version: "v1",
  fit: "same allocation in current measured hotspot" };

test("independent session B uses a scoped lesson from A, then feeds back B's own evidence", async t => {
  const a = fixture(t);
  const store = join(a.root, "isolated-draft");
  a.configure({ store, decisions: ["revert"] });
  const first = await optimize(a.options);
  assert.equal(first.rounds[0].lesson.outcome, "recorded");
  const lesson = readFileSync(store, "utf8");
  assert.match(lesson, /reduce_allocations.*no_benefit.*check correctness/);
  assert.doesNotMatch(lesson, /task-20|run-1|hot\.py|diff|Reduce allocation latency/);
  const b = fixture(t, { store, allowFixture: true, taskId: "session-B" });
  b.task.task_id = "session-B";
  const requests = [];
  const result = await optimize({ ...b.options, send: async (_target, _key, body) => {
    const index = JSON.parse(body.input[0].content).skills;
    requests.push(body);
    if (requests.length === 1) {
      assert.equal(index[0].skill_id, "recipe:eliminate-temp");
      assert.doesNotMatch(JSON.stringify(body), /rolled back after/);
      return response(select, 1);
    }
    if (requests.length === 2) return response(read, 2);
    // Choose a different edit only if the model context actually contains
    // the earlier negative lesson and the new session's own source.
    const text = JSON.stringify(body.input);
    if (!text.includes("rolled back after no_benefit") || !text.includes("def hot")) {
      return response(["stop_search", {}], 3);
    }
    const change = apply("def hot(): return 3");
    change[1].reuse = reuse;
    change[1].method = "remove_redundant_work";
    return response(change, 3);
  } });
  assert.equal(result.rounds[0].change.method, "remove_redundant_work");
  assert.equal(result.rounds[0].feedback.outcome, "recorded");
  const calls = b.tools().calls;
  const lookup = calls.find(c => c.name === "skills_read");
  assert.deepEqual(lookup.args, { skill_id: "recipe:eliminate-temp" });
  const feedback = calls.find(c => c.name === "recipe_feedback");
  assert.equal(feedback.args.version, "v1");
  assert.deepEqual(feedback.args.evidence_ids, ["bench-r1", "check-r1"]);
  assert.equal(calls.filter(c => c.name === "recipe_match").length, 2);
  assert.doesNotMatch(JSON.stringify(calls), /same allocation|fit_digest|rolled back after/);
  assert.equal(result.accepted, false);
});

test("explicit selection reads only a matched id, version drift and denial allow fresh work", async t => {
  const a = fixture(t);
  const store = join(a.root, "draft");
  a.configure({ store });
  await optimize(a.options);
  for (const variant of [{}, { denied: true }, { stale: true }, { fail: "recipe_match" }]) {
    const b = fixture(t, { store, allowFixture: true, ...variant });
    b.task.skills = ["recipe:eliminate-temp"];
    const result = await optimize(b.options);
    const context = JSON.parse(b.requests[0].input[0].content);
    assert.equal(result.best.revision_id, "r1");
    if (!Object.keys(variant).length) assert.match(context.loaded[0].content, /reduce_allocations/);
    else assert.deepEqual(context.loaded, []);
    assert.equal(b.tools().calls.some(c => c.name === "recipe_feedback"), false);
    if (variant.denied) assert.equal(b.tools().calls.some(c => c.name === "skills_read"), false);
  }
});

test("never send feedback for an unread skill or let a model register its own evidence", async t => {
  const change = apply();
  change[1].reuse = reuse;
  const f = fixture(t, {}, [read, change]);
  f.configure({ store: join(f.root, "draft") });
  const result = await optimize(f.options);
  assert.equal(result.reason, "unmatched_skill");
  assert.equal(f.tools().calls.some(c => ["recipe_feedback", "recipe_register", "source_apply"].includes(c.name)), false);
  assert.equal(f.requests[0].tools.some(t => t.name.startsWith("recipe_")), false);
});

function development(t, config = {}, options = {}) {
  const after = "def hot(): return 1 + 2";
  const before = "def hot(): return sum([1,2])";
  const proposal = apply(after);
  proposal[1].reuse = reuse;
  const f = fixture(t, {}, options.actions ?? [read, proposal]);
  const store = join(f.root, "reviewed-example");
  writeFileSync(store, "Previous controlled experiment. Retest in the current build.");
  const policy = { purpose: "development", allow_code: true, workload_sha256: digest("workload"),
    profile_sha256: digest("matching-environment") };
  const offer = {
    skill_id: reuse.skill_id, version: reuse.version, source_ref: digest("history"),
    before, after, edit_sha256: digest({ after, before }), candidate_id: digest("candidate"),
    profile_sha256: policy.profile_sha256, adoption_allowed: false, retest_required: true,
    target_sha256: digest({ build_id: "build-r0", revision_id: "r0", workload_sha256: policy.workload_sha256 }),
    ...options.offer,
  };
  f.task.experience = policy;
  f.task.skills = [reuse.skill_id];
  const service = { store, allowFixture: true, offer, retest: true, ...config };
  f.configure(service);
  return { ...f, service, offer };
}

test("a matched development edit must earn a fresh normal check, feedback and comparison", async t => {
  const f = development(t);
  const result = await optimize(f.options);
  const context = JSON.parse(f.requests[0].input[0].content);
  assert.equal(context.loaded[0].candidate.after, f.offer.after);
  assert.equal(context.loaded[0].candidate.retest_required, true);
  assert.equal(result.rounds[0].change.reuse.adoption, "retested_candidate");
  assert.equal(result.best.revision_id, "r1");
  assert.equal(result.accepted, false);
  const calls = f.tools().calls;
  const start = calls.findIndex(c => c.name === "source_apply");
  assert.deepEqual(calls.slice(start, start + 8).map(c => c.args.mode ?? c.name), [
    "source_apply", "env_build", "env_verify", "quick", "bench_run", "normal", "recipe_feedback", "compare_runs",
  ]);
  assert.deepEqual(calls[start + 6].args.evidence_ids, ["bench-r1", "check-r1"]);
  assert.equal(calls.filter(c => c.name === "recipe_feedback").length, 1);
  assert.doesNotMatch(JSON.stringify(result), /def hot|Previous controlled/);
});

for (const [name, config, reason] of [
  ["normal failure", { normalFailure: "r1" }, "incorrect"],
  ["missing reauthorization", { retest: false }, "unverified_retest"],
  ["no independent benefit", { decisions: ["revert"] }, "no_benefit"],
]) {
  test("a previously successful example cannot survive " + name, async t => {
    const f = development(t, config);
    const result = await optimize(f.options);
    assert.equal(result.best.revision_id, "r0");
    assert.equal(result.rounds[0].reason, reason);
    assert.equal(result.rounds[0].change.reuse.adoption, "not_adopted");
    assert.equal(result.rounds[0].reverified, true);
    if (reason !== "no_benefit") assert.ok(!f.tools().calls.some(c => c.name === "compare_runs"));
  });
}

test("blind and unspecified tasks cannot discover or request historical answers", async t => {
  for (const purpose of ["blind", undefined]) {
    const f = development(t, {}, { actions: [read, apply()] });
    if (purpose) f.task.experience = { purpose };
    else delete f.task.experience;
    const state = await optimize(f.options);
    assert.equal(state.best.revision_id, "r1");
    assert.ok(!f.tools().calls.some(c => /^(recipe_|skills_)/.test(c.name)));
    assert.doesNotMatch(JSON.stringify(f.requests), /eliminate-temp|Previous controlled|skills_read|1 \+ 2/);
  }
});

test("a mismatched profile, stale build, tampered edit or denied grant cannot disclose code", async t => {
  for (const [config, offer] of [
    [{}, { profile_sha256: digest("other") }], [{}, { target_sha256: digest("old-build") }],
    [{}, { edit_sha256: digest("changed") }], [{ denied: true }, {}], [{ applicable: false }, {}],
    [{ capabilities: { skills_read: { available: false } } }, {}],
  ]) {
    const f = development(t, config, { offer, actions: [read, apply()] });
    const state = await optimize(f.options);
    assert.equal(state.best.revision_id, "r1");
    assert.equal(state.rounds[0].change.reuse, null);
    assert.doesNotMatch(JSON.stringify(f.requests), /Previous controlled|1 \+ 2/);
  }
});

test("revocation after proposing an edit discards it and continues without history", async t => {
  const f = development(t);
  let proposed = false;
  const send = f.options.send;
  const state = await optimize({ ...f.options, send: async (...args) => {
    if (proposed) {
      assert.doesNotMatch(JSON.stringify(args[2]), /Previous controlled|1 \+ 2/);
      return response(["stop_search", {}], 3);
    }
    const result = await send(...args);
    if (result.output[0].name === "source_apply") {
      proposed = true;
      f.configure({ ...f.service, denied: true });
    }
    return result;
  } });
  assert.equal(state.reason, "search_stopped");
  assert.equal(f.tools().revision, 0);
});
