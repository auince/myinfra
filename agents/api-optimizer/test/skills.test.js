import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { optimize } from "../src/index.js";
import { fixture, apply, read, response } from "./fixture.js";

const select = ["skills_read", { skill_id: "eliminate-temp" }];
const reuse = { skill_id: "eliminate-temp", version: "v1",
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
      assert.equal(index[0].skill_id, "eliminate-temp");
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
  assert.deepEqual(lookup.args, { skill_id: "eliminate-temp" });
  const feedback = calls.find(c => c.name === "recipe_feedback");
  assert.equal(feedback.args.version, "v1");
  assert.deepEqual(feedback.args.evidence_ids, ["profile-r0", "check-r1", "bench-r1"]);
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
    b.task.skills = ["eliminate-temp"];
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
