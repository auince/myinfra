import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { optimize, steer, stop } from "../src/index.js";
import { apply, fixture, read, response } from "./fixture.js";

const first = { skill_id: "example-locality", summary: "Improve locality", body: "Unselected example" };
const second = { skill_id: "example-alloc", summary: "Reduce allocation", body: "Selected example" };
const methods = [first, second];
const select = item => ["skills_read", { skill_id: item.skill_id }];
const lookups = f => f.tools().calls.filter(c => c.name === "skills_read").map(c => c.args);
const facts = request => JSON.parse(request.input[0].content);

test("ordinary search selects one authorized summary for the measured hotspot before reading source", async t => {
  const f = fixture(t, { methods });
  f.options.send = async (_route, _key, body) => {
    const { methods, goal, profile } = facts(body);
    f.requests.push(body);
    const match = methods?.find(item => goal.startsWith(item.summary) && profile.hotspots.length);
    const action = match ? select(match) : f.requests.length === 2 ? read : apply();
    return response(action, f.requests.length);
  };
  const result = await optimize(f.options);
  assert.equal(result.best.revision_id, "r1");
  assert.deepEqual(facts(f.requests[0]).methods, methods.map(({ skill_id, summary }) => ({ skill_id, summary })));
  assert.doesNotMatch(JSON.stringify(f.requests[0]), /Selected example/);
  assert.equal(JSON.parse(f.requests[1].input.at(-1).output).content, second.body);
  assert.deepEqual(lookups(f), [select(second)[1]]);
  assert.ok(f.tools().calls.filter(c => c.name === "skills_list").every(c => !Object.keys(c.args).length));
  assert.ok(!f.tools().calls.some(c => c.name.startsWith("recipe_")));
  assert.doesNotMatch(JSON.stringify(f.requests), /Unselected example/);
  assert.doesNotMatch(JSON.stringify([result, f.events]), /example-alloc|Selected example/);
});

test("missing service, no match, unavailable capability, denied listing and blind tasks skip cards", async t => {
  for (const variant of [{}, { methods: [] }, { methods, omit: "skills_read" },
    { methods, capabilities: { skills_list: false } }, { methods, fail: "skills_list" },
    { methods, capabilities: { skills_read: { available: false } } }, { methods, blind: true }]) {
    const f = fixture(t, variant);
    if (variant.blind) f.task.experience = { purpose: "blind" };
    f.task.skills = [second.skill_id];
    assert.equal((await optimize(f.options)).best.revision_id, "r1");
    assert.deepEqual(lookups(f), []);
    assert.doesNotMatch(JSON.stringify(f.requests), /example-alloc|skills_read/);
  }
});

test("no eager reads or fallback to unlisted, forged history or additional built-ins", async t => {
  const forged = { ...second, skill_id: "recipe:forged", summary: "Hidden summary" };
  const f = fixture(t, { methods: [...methods, forged] }, [
    select(forged), select({ skill_id: "outside" }), select(second), select(first), read, apply(),
  ]);
  f.task.skills = [first.skill_id];
  assert.equal((await optimize(f.options)).best.revision_id, "r1");
  assert.deepEqual(lookups(f), [select(second)[1]]);
  assert.doesNotMatch(JSON.stringify(f.requests), /Hidden summary|Unselected example/);
  assert.doesNotMatch(JSON.stringify(f.requests.slice(0, 3)), /Selected example/);
});

test("a built-in cannot confer historical reuse, even alongside a recipe grant", async t => {
  const change = apply();
  change[1].reuse = { skill_id: second.skill_id, version: "v1", fit: "same allocation" };
  const f = fixture(t, {}, [select(second), read, change]);
  const store = join(f.root, "draft");
  writeFileSync(store, "History-only text");
  f.configure({ methods, store, allowFixture: true });
  f.task.experience = { purpose: "development" };
  f.task.skills = [second.skill_id];
  assert.equal((await optimize(f.options)).reason, "unmatched_skill");
  assert.doesNotMatch(JSON.stringify(f.requests), /History-only text/);
  assert.deepEqual(lookups(f), [select(second)[1]]);
  assert.ok(f.tools().calls.filter(c => c.name === "recipe_match").every(c => !c.args.query));
  assert.ok(!f.tools().calls.some(c => ["source_apply", "recipe_feedback"].includes(c.name)));
});

test("a different task in the same process cannot use the previous task's method", async t => {
  const a = fixture(t, { methods }, [select(second), read, apply()]);
  assert.equal((await optimize(a.options)).best.revision_id, "r1");
  const b = fixture(t, { taskId: "next-task", methods: [first] }, [select(second), read, apply()]);
  b.task.task_id = "next-task";
  assert.equal((await optimize(b.options)).best.revision_id, "r1");
  assert.deepEqual(lookups(b), []);
  assert.doesNotMatch(JSON.stringify(b.requests), /example-alloc|Selected example/);
});

test("denied reads, injected historical offers and sensitive bodies are not projected", async t => {
  for (const config of [{ methods, fail: "skills_read" },
    { methods: [{ ...second, reply: { content: second.body, candidate: {} } }] },
    { methods: [{ ...second, body: "training_data=Selected example" }] }]) {
    const f = fixture(t, config, [select(second), read, apply()]);
    assert.equal((await optimize(f.options)).best.revision_id, "r1");
    assert.doesNotMatch(JSON.stringify(f.requests), /Selected example/);
    assert.deepEqual(lookups(f), [select(second)[1]]);
  }
});

test("live revocation removes the method and its proposed plan from the next input", async t => {
  const f = fixture(t, { methods }, [select(second), ["update_plan", { steps: [second.body] }], read, apply()]);
  const send = f.options.send;
  f.options.send = async (...args) => {
    const answer = await send(...args);
    if (f.requests.length === 2) f.configure({ methods: [first] });
    return answer;
  };
  assert.equal((await optimize(f.options)).best.revision_id, "r1");
  assert.match(JSON.stringify(f.requests[1]), /Selected example/);
  assert.doesNotMatch(JSON.stringify(f.requests.slice(2)), /example-alloc|Selected example/);
});

test("resume renews only the index, preserves authorized pairs and never repeats a paid selection", async t => {
  for (const mode of ["renew", "revoke", "new-goal"]) {
    const f = fixture(t, { methods }, [select(second), read, apply()]);
    const checkpoint = join(f.root, "api-optimizer", "checkpoint.json");
    const state = await optimize({ ...f.options, emit(event) {
      if (event.status === "running" && event.phase === "search"
        && JSON.parse(readFileSync(checkpoint)).privateState.method) stop(f.root);
    } });
    assert.equal(state.status, "cancelled");
    assert.equal(f.requests.length, 1);
    if (mode === "revoke") f.configure({ methods: [first] });
    if (mode === "new-goal") steer(f.root, { goal: "Reduce memory pressure" });
    const resume = { ...f.options, mode: "resume" };
    await assert.rejects(optimize({ ...resume, task: { ...f.task, task_id: "other" } }), /attempt_conflict/);
    assert.equal((await optimize(resume)).best.revision_id, "r1");
    if (mode === "renew") assert.match(JSON.stringify(f.requests[1]), /Selected example/);
    else assert.doesNotMatch(JSON.stringify(f.requests.slice(1)), /example-alloc|Selected example/);
    assert.equal((await optimize(resume)).used.model_calls, 3);
    assert.equal(f.requests.length, 3);
    assert.deepEqual(lookups(f), [select(second)[1]]);
  }
});

test("revocation before applying invalidates an unsubmitted proposal", async t => {
  const f = fixture(t, { methods }, [select(second), read, apply(), ["stop_search", {}]]);
  const paused = await optimize({ ...f.options, emit(event) {
    if (event.phase === "apply" && !event.request_id) stop(f.root);
  } });
  assert.equal(paused.status, "cancelled");
  f.configure({ methods: [first] });
  const resumed = await optimize({ ...f.options, mode: "resume" });
  assert.equal(resumed.reason, "search_stopped");
  assert.equal(f.tools().revision, 0);
  assert.doesNotMatch(JSON.stringify(f.requests.at(-1)), /example-alloc|Selected example/);
});

test("a selection interrupted before dispatch cannot reveal its old id on narrower resume", async t => {
  const f = fixture(t, { methods }, [select(second), read, apply()]);
  const checkpoint = join(f.root, "api-optimizer", "checkpoint.json");
  const paused = await optimize({ ...f.options, emit(event) {
    if (event.phase === "search" && event.status === "running"
      && JSON.parse(readFileSync(checkpoint)).privateState.inflight?.name === "skills_read") stop(f.root);
  } });
  assert.equal(paused.status, "cancelled");
  f.configure({ methods: [first] });
  const result = await optimize({ ...f.options, mode: "resume" });
  assert.equal(result.best.revision_id, "r1");
  assert.equal(result.used.model_calls, 3);
  assert.deepEqual(lookups(f), []);
  assert.doesNotMatch(JSON.stringify(f.requests.slice(1)), /example-alloc|Selected example/);
});

test("an optional list never borrows the mandatory build and restore budget", async t => {
  const f = fixture(t, { methods });
  f.task.budget.tool_calls = 22;
  assert.equal((await optimize(f.options)).best.revision_id, "r1");
  assert.ok(!f.tools().calls.some(c => c.name.startsWith("skills_")));
  const exact = fixture(t, { methods }, [select(second), read, apply()]);
  exact.task.budget.tool_calls = 27;
  assert.equal((await optimize(exact.options)).best.revision_id, "r1");
  assert.deepEqual(lookups(exact), [select(second)[1]]);
  assert.equal(exact.requests.length, 3);
});

test("optional index yields to a small window and long card is bounded with a reference", async t => {
  const large = Array.from({ length: 80 }, (_, i) => ({
    skill_id: "example-" + i, summary: "界".repeat(256), body: "Unselected example" }));
  const f = fixture(t, { methods: [...large, { ...second, body: "字".repeat(60000) }] },
    [select(second), read, apply()]);
  Object.assign(f.task, { context_bytes: 7000, skills: [second.skill_id] });
  assert.equal((await optimize(f.options)).best.revision_id, "r1");
  assert.equal(facts(f.requests[0]).methods[0].skill_id, second.skill_id);
  assert.ok(facts(f.requests[0]).methods.length < large.length);
  const result = JSON.parse(f.requests[1].input.at(-1).output);
  assert.ok(result.truncated && result.content.length && result.ref.length === 64);
  assert.ok(f.requests.every(req => Buffer.byteLength(JSON.stringify(req)) <= f.task.context_bytes));
  assert.deepEqual(lookups(f), [select(second)[1]]);
});
