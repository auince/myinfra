import assert from "node:assert/strict";
import { execFile, execFileSync } from "node:child_process";
import { createServer } from "node:https";
import { once } from "node:events";
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import test from "node:test";
import { promisify } from "node:util";
import { apply, fixture, list, read, response } from "./fixture.js";

function certificate(root) {
  const key = join(root, "localhost.key");
  const cert = join(root, "localhost.pem");
  const config = join(root, "openssl.cnf");
  writeFileSync(config, [
    "[req]", "prompt = no", "distinguished_name = dn", "x509_extensions = v3",
    "[dn]", "CN = localhost", "[v3]", "subjectAltName = IP:127.0.0.1",
    "basicConstraints = critical,CA:TRUE", "",
  ].join("\n"));
  execFileSync("openssl", ["req", "-new", "-x509", "-newkey", "rsa:2048", "-nodes",
    "-days", "1", "-keyout", key, "-out", cert, "-config", config], { stdio: "ignore" });
  return { cert, key };
}

async function cliFixture(t, handler, configure = () => {}, timeout = 25000) {
  const f = fixture(t, { decisions: ["revert", "keep"] });
  f.task.budget.rounds = 2;
  configure(f);
  const { key, cert } = certificate(f.root);
  const server = createServer({ key: readFileSync(key), cert: readFileSync(cert) }, handler);
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const task = join(f.root, "task.json");
  writeFileSync(task, JSON.stringify(f.task));
  const provider = join(f.root, "provider.toml");
  const base = "https://127.0.0.1:" + server.address().port + "/v1";
  writeFileSync(provider, [
    'model_provider="local"', 'model="synthetic"', 'service_tier="fast"',
    "[model_providers.local]", 'wire_api="responses"', 'base_url="' + base + '"',
  ].join("\n"));
  const env = { HOME: f.root, PATH: "/usr/bin:/bin", NODE_EXTRA_CA_CERTS: cert,
    MYINFRA_API_KEY: "local-test-credential", OPENAI_API_KEY: "unrelated-credential",
    OTHER_PRIVATE: "canary" };
  const cli = (mode, extra = []) => promisify(execFile)(process.execPath,
    ["cli.js", mode, "--state", f.root, ...extra], { env, timeout });
  const crash = () => promisify(execFile)(process.execPath,
    ["test/crash-owner.js", f.root, task, provider], { env, timeout: 20000 });
  return { ...f, cli, crash, run: (mode = "run") => cli(mode, ["--task", task, "--api-config", provider, "--events"]) };
}

test("CLI → real Pi session → loopback TLS Responses → stdio MCP, revert then keep", async t => {
  const actions = [list, read, apply(), read, apply("def hot(): return 3")];
  const requests = [];
  const f = await cliFixture(t, async (req, res) => {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    requests.push({ path: req.url, headers: req.headers, body: JSON.parse(raw) });
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(response(actions[requests.length - 1], requests.length)));
  });
  const { stdout, stderr } = await f.run();
  const result = JSON.parse(stdout);
  assert.equal(result.status, "stopped");
  assert.equal(result.reason, "rounds_limit");
  assert.equal(result.accepted, false);
  assert.equal(result.original.revision_id, "r0");
  assert.equal(result.current.revision_id, "r3");
  assert.equal(result.best.revision_id, "r3");
  assert.deepEqual(result.rounds.map(r => r.decision), ["revert", "keep"]);
  assert.equal(result.rounds[0].restored.revision_id, "r2");
  assert.equal(result.rounds[0].reverified, true);
  assert.equal(result.rounds[1].start.proof_id, "proof-r2");
  assert.equal(result.used.model_calls, 5);
  assert.equal(result.used.tokens, 1650);
  assert.match(stderr, /"phase":"restore_verify"/);
  const calls = f.tools().calls;
  assert.equal(f.tools().leak, false);
  assert.equal(calls.length, result.used.tool_calls);
  assert.deepEqual(calls.map(c => c.name), [
    "task_status", "source_status", "env_build", "env_verify", "check_run", "bench_run", "check_run",
    "profile_run", "source_list", "source_read", "source_apply", "env_build", "env_verify",
    "check_run", "bench_run", "check_run", "compare_runs",
    "source_rollback", "env_build", "env_verify", "check_run", "bench_run", "check_run",
    "profile_run", "source_read", "source_apply", "env_build", "env_verify", "check_run",
    "bench_run", "check_run", "compare_runs",
  ]);
  for (const revision of ["r0", "r1", "r2", "r3"]) {
    const steps = calls.filter(c => c.args.revision_id === revision && ["check_run", "bench_run"].includes(c.name));
    assert.deepEqual(steps.map(c => c.args.mode ?? c.name), ["quick", "bench_run", "normal"]);
  }
  assert.deepEqual(calls.filter(c => c.name === "compare_runs").map(c => c.args.baseline_id),
    ["bench-r0", "bench-r0"]);
  assert.equal(calls.every(c => !c.name.endsWith("_run") || c.args.workload_id === "work-1"), true);
  assert.deepEqual(calls.filter(c => c.name === "source_apply").map(c => c.args.expected_revision_id),
    ["r0", "r2"]);
  assert.doesNotMatch(JSON.stringify(calls), /credential|hypothesis|Reduce allocation|private-canary|task-20/);
  for (const { path, headers, body } of requests) {
    assert.equal(path, "/v1/responses");
    assert.equal(headers.authorization, "Bearer local-test-credential");
    assert.equal(body.service_tier, "fast");
    assert.equal(body.store, false);
    assert.equal(body.parallel_tool_calls, false);
    assert.equal(body.model, "synthetic");
    assert.equal(body.max_output_tokens, 2000);
    assert.deepEqual(body.tools.map(tool => tool.name).sort(),
      ["source_apply", "source_list", "source_read", "stop_search", "update_plan"]);
    assert.doesNotMatch(JSON.stringify(body),
      /credential|task-20|\/private\/|\/Users\/|AGENTS\.md|request_id|expected_revision_id|train.jsonl/);
  }
  assert.match(requests[2].body.input.at(-1).output, /def hot/);
  assert.match(requests[3].body.input[0].content, /no_benefit/);
  const dir = join(f.root, "api-optimizer");
  const final = readFileSync(join(dir, "FINAL.json"), "utf8");
  const log = readFileSync(join(dir, "WORK_LOG.md"), "utf8");
  assert.deepEqual(JSON.parse(final), result);
  assert.match(log, /第 2 轮/);
  assert.match(log, /no_benefit/);
  assert.doesNotMatch(stdout + stderr + log + final,
    /private-canary|credential|\/private\/|hot\.py|Reduce allocation|diff --git/);
  assert.deepEqual(JSON.parse((await f.cli("status")).stdout), result);
  assert.deepEqual(JSON.parse((await f.run()).stdout), result);
  assert.equal(requests.length, 5);
  assert.equal(f.tools().calls.length, calls.length);
});

test("never follow a Responses redirect, log a body, or silently retry", async t => {
  let count = 0;
  const f = await cliFixture(t, (_req, res) => {
    count++;
    res.writeHead(307, { Location: "/other-account" });
    res.end("private-canary");
  });
  await assert.rejects(f.run(), error => {
    const result = JSON.parse(error.stdout);
    assert.equal(result.reason, "provider_rejected");
    assert.doesNotMatch(error.stdout + error.stderr, /private-canary|credential/);
    return true;
  });
  assert.equal(count, 1);
});

test("two compactions, correction, hard process exit and resume without replaying completed operations", async t => {
  const requests = [];
  const f = await cliFixture(t, async (req, res) => {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    requests.push(JSON.parse(raw));
    const n = requests.length;
    const action = n === 1 ? ["update_plan", { steps: ["Investigate launches"] }]
      : n <= 9 ? ["source_read", { ...read[1], start_line: n }]
      : apply();
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(response(action, n)));
  }, f => {
    f.task.budget.rounds = 1;
    f.task.instructions = ["Preserve model semantics", "Only inspect hot path"];
    f.task.context_bytes = 9000;
    f.task.tool_output_bytes = 1200;
    f.configure({ source: "def hot(): return sum([1,2])\n" + "# bounded\n".repeat(3000) });
  });
  await assert.rejects(f.crash(), error => error.code === 77);
  const before = JSON.parse((await f.cli("status")).stdout);
  assert.ok(before.compactions >= 2);
  assert.equal(before.guidance_revision, 1);
  assert.equal(before.plan_revision, 2);
  assert.equal(before.pending, null);
  const boundary = requests.length;
  const after = JSON.parse((await f.run("resume")).stdout);
  assert.equal(after.best.revision_id, "r1");
  assert.equal(after.used.model_calls, 10);
  assert.equal(requests.length, 10);
  const args = f.tools().calls.filter(c => c.name === "source_read").map(c => c.args.start_line);
  assert.deepEqual(args, [2, 3, 4, 5, 6, 7, 8, 9]);
  assert.equal(f.tools().calls.filter(c => c.name === "profile_run").length, 1);
  for (const body of requests.slice(boundary)) {
    assert.ok(Buffer.byteLength(JSON.stringify(body)) <= f.task.context_bytes);
    const state = JSON.parse(body.input[0].content);
    assert.equal(state.goal, "Prioritize memory traffic");
    assert.deepEqual(state.project_instructions, f.task.instructions);
    assert.equal(state.plan[1], "Keep dtype fixed");
    assert.equal(state.corrections[0], "Preserve deterministic output");
    assert.equal(state.original.time, "bench-r0");
    assert.equal(state.current.proof_id, "proof-r0");
    assert.equal(state.best.revision_id, "r0");
    assert.ok(state.compacted.length);
    assert.ok(body.input.length > 1);
    for (let i = 1; i < body.input.length; i += 2) {
      const call = body.input[i];
      const out = body.input[i + 1];
      assert.equal(call.call_id, out.call_id);
      assert.equal(out.type, "function_call_output");
      assert.ok(Buffer.byteLength(out.output) <= 1200);
      assert.ok(JSON.parse(out.output).ref);
      assert.ok(JSON.parse(out.output).truncated);
    }
  }
  assert.doesNotMatch(JSON.stringify(after), /def hot|memory traffic|bounded|Preserve deterministic/);
});

test("tree CLI sends isolated Pi requests and submits A1 while B is still running", async t => {
  const { decide, useTree, proposal } = await import("./tree-fixture.js");
  const { digest } = await import("../src/policy.js");
  const requests = new Map();
  const both = Promise.withResolvers();
  const f = await cliFixture(t, async (req, res) => {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = JSON.parse(raw);
    const facts = JSON.parse(body.input[0].content);
    const id = facts.current.node_id;
    requests.set(id, { body, facts, raw });
    const index = requests.size;
    const action = decide(facts);
    if (id === "root") action[1].proposals.push(proposal("D", 16), proposal("R", 64));
    if (id === "B" || id === "A1") {
      if (requests.has("B") && requests.has("A1")) both.resolve();
      await both.promise;
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(response(action, index)));
  }, f => { useTree(f); f.configure({ empty: true }); });
  const result = JSON.parse((await f.run()).stdout);
  assert.equal(result.reason, "tree_completed");
  assert.deepEqual(result.rounds[0].items.map(i => i.status), ["queued", "queued", "duplicate", "rejected"]);
  assert.equal(result.rounds[0].items.at(-1).reason, "capacity");
  assert.equal(result.used.model_calls, 4);
  const { overlap, calls } = f.tools();
  assert.equal(overlap, true);
  const submissions = calls.filter(c => c.name === "tree_submit_analysis");
  assert.equal(submissions.length, 3);
  const a = submissions[0].args;
  assert.deepEqual(a.analysis.evidence_ids, ["ev-A"]);
  assert.deepEqual(a.proposals[0], { ...proposal("A1", 64), parent_node_id: "A", parent_revision_id: "rA" });
  assert.equal(requests.get("A").facts.current.result_digest, a.result_digest);
  assert.equal(requests.get("A1").facts.ancestors.at(-1).advice.findings, a.analysis.findings);
  assert.equal(requests.get("A1").facts.ancestors.at(-1).revision_id, "rA");
  assert.equal(requests.get("A1").facts.original.revision_id, "r0");
  assert.deepEqual(requests.get("B").facts.base, { node_id: "root", revision_id: "r0" });
  assert.doesNotMatch(requests.get("B").raw, /Measured small tile|ev-A|isolated-result-A/);
  for (const [id, { body, raw }] of requests) {
    assert.doesNotMatch(raw, /tree_control|canary|task-20|run-1|try-1/);
    if (id !== "B") assert.doesNotMatch(raw, /sibling-B-private|ev-B|isolated-result-B/);
    assert.equal(result.tree.contexts.find(c => c.node_id === id).input_digest, digest(body.input));
    assert.deepEqual(body.tools.map(t => t.name), [id === "root" ? "tree_propose" : "tree_submit_analysis"]);
  }
  assert.equal(JSON.parse((await f.run("resume")).stdout).used.model_calls, 4);
  assert.equal(f.tools().calls.length, calls.length);
});

test("continuous CLI uses real Pi requests across drains and pins the chosen non-root source", async t => {
  const { scripted } = await import("./loop-script.js");
  const { fileURLToPath } = await import("node:url");
  const bodies = [];
  const f = await cliFixture(t, async (req, res) => {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = JSON.parse(raw);
    const facts = JSON.parse(body.input[0].content);
    bodies.push({ raw, body, facts, id: req.headers["x-client-request-id"] });
    const action = scripted(body);
    if (facts.planning_round === 2) {
      const parent_index = facts.parents.findIndex(p => p.node_id === "B");
      if (body.input.length === 1) {
        action.splice(0, 2, "source_read", { repo_id: "fixture", path: "marker.py", parent_index });
      } else {
        action[1].parent_index = parent_index;
        const current = JSON.parse(body.input.at(-1).output).content.trim();
        action[1].proposals[0].change = { kind: "patch", repo_id: "fixture", patch: [
          "diff --git a/marker.py b/marker.py", "--- a/marker.py", "+++ b/marker.py",
          "@@ -1 +1 @@", "-" + current, "+x = 'C'", "",
        ].join("\n") };
      }
    }
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify(response(action, bodies.length)));
  }, f => {
    f.task.mcp.args[0] = fileURLToPath(new URL("./loop-service.js", import.meta.url));
    f.task.tree = { continuous: true, tree_id: "tree1", acceptance: ["Match"], analysis_concurrency: 1,
      repos: ["fixture"], configs: { symbol: ["A", "B", "C", "D"] } };
    f.task.goal = "Fixture scope";
    f.task.budget.tool_calls = 160;
  });
  const args = ["--continuous", "--task", join(f.root, "task.json")];
  await assert.rejects(f.cli("run", args), e => e.stderr.includes("continuous_required"));
  args.push("--api-config", join(f.root, "provider.toml"));
  const result = JSON.parse((await f.cli("run", args)).stdout);
  assert.equal(result.reason, "tree_node_limit");
  assert.equal(bodies.length, 8);
  const [first, second] = bodies.filter(r => r.facts.planning_round === 2);
  assert.equal(first.facts.parents.length, 2);
  assert.equal(first.facts.base.revision_id, undefined);
  assert.deepEqual(second.facts.base, { node_id: "B", revision_id: "rB" });
  assert.match(second.raw, /x = 'rB'/);
  assert.equal(second.body.input[1].call_id, second.body.input[2].call_id);
  for (const { raw, id, facts } of bodies) {
    assert.doesNotMatch(raw, /actor_id|tree_claim_analysis|continue_id|analysis_id|planning_id|claim_request_id|context_digest|MYINFRA_API_KEY/);
    if (facts.current.node_id !== "B" && !facts.ancestors.some(a => a.node_id === "B")) {
      assert.doesNotMatch(raw, /sibling-only-B|current-only-B|x = 'rB'/);
    }
    assert.ok(result.requests.some(r => r.name === "responses" && r.request_id === id));
  }
  const { calls } = f.tools();
  const read = calls.find(c => c.name === "source_read");
  assert.deepEqual(read.args, { repo_id: "fixture", path: "marker.py", revision_id: "rB", continue_id: "plan-2" });
  const submitted = calls.find(c => c.args.planning_id === "plan-2").args;
  assert.equal(submitted.parent_node_id, "B");
  assert.equal(submitted.parent_revision_id, "rB");
  assert.equal(submitted.call_index, 2);
  assert.match(submitted.proposals[0].change.patch, /-x = 'rB'/);
  assert.equal(result.rounds.find(r => r.planning_id === "plan-2").reservations[1].model_request_id, second.id);
  await f.cli("resume", args);
  assert.equal(bodies.length, 8);
});

for (const [http_status, http_kind, reason] of [
  [403, "forbidden", "provider_rejected"], [503, "server_error", "unknown_model"],
  [null, "no_response", "unknown_model"], [200, "success", "unknown_model"],
]) {
  test("continuous HTTP diagnostic and host reconciliation after " + http_kind, async t => {
    const { fileURLToPath } = await import("node:url");
    const ids = [];
    const f = await cliFixture(t, (req, res) => {
      ids.push(req.headers["x-client-request-id"]);
      if (http_status === null) return req.socket.destroy();
      if (http_status === 200) {
        res.writeHead(200, { "Content-Length": "200" });
        res.write("body-canary", () => res.destroy());
        return;
      }
      res.writeHead(http_status, "private-canary", { "X-Private": "private-canary" });
      res.end(JSON.stringify({ http_status: 200, message: "body-canary",
        usage: { input_tokens: 0, output_tokens: 0 } }));
    }, f => {
      f.task.mcp.args[0] = fileURLToPath(new URL("./loop-service.js", import.meta.url));
      f.task.tree = { continuous: true, tree_id: "tree1", acceptance: ["Match"],
        configs: { symbol: ["A", "B", "C", "D"] } };
      f.task.goal = "Fixture scope";
    });
    const run = async mode => {
      const { code, stdout, stderr } = await f.run(mode).catch(e => e);
      const result = JSON.parse(stdout);
      assert.equal(result.reason, reason);
      assert.equal(result.status, "reconciliation_required");
      assert.equal(code, 1);
      const dir = join(f.root, "api-optimizer");
      const files = ["checkpoint.json", "FINAL.json", "WORK_LOG.md"].map(p => readFileSync(join(dir, p), "utf8"));
      assert.doesNotMatch(stdout + stderr + files.join(""), /private-canary|body-canary|credential|127\.0\.0\.1|X-Private/);
      return result;
    };
    const result = await run("run");
    const [request_id] = ids;
    const entry = result.requests.find(r => r.name === "responses");
    assert.ok(request_id && entry.request_id === request_id);
    assert.deepEqual(entry.diagnostic, { http_status, http_kind });
    assert.equal(entry.tokens, undefined);
    assert.ok(entry.reserved_tokens > 0 && result.used.tokens === entry.reserved_tokens);
    assert.equal(result.used.model_calls, 1);
    const [open] = result.tree.unsettled;
    assert.equal(open.reservation.model_request_id, request_id);
    assert.equal(open.reservation.request_id, entry.reservation_id);
    assert.equal(open.reservation.call_index, entry.call_index);
    assert.equal(open.planning_id, entry.planning_id);
    const { calls } = f.tools();
    assert.equal(calls.filter(c => c.name === "tree_claim_analysis").length, 1);
    assert.ok(!calls.some(c => ["tree_control", "tree_propose", "tree_submit_analysis"].includes(c.name)));
    const status = await f.cli("status", ["--request-id", request_id]);
    assert.deepEqual(JSON.parse(status.stdout), { request_id, http_status, http_kind });
    if (http_status === 403) {
      const wrong = ["--request-id", open.claim_request_id];
      await assert.rejects(f.cli("status", wrong), e => e.code === 2 && e.stderr.includes("not_found") && !e.stdout);
      await assert.rejects(f.cli("run", wrong), e => e.code === 2 && e.stderr.includes("invalid_arguments"));
    }
    assert.deepEqual(await run("run"), result);
    const resumed = await run("resume");
    assert.deepEqual(resumed.tree.unsettled, result.tree.unsettled);
    assert.deepEqual(resumed.requests, result.requests);
    assert.deepEqual(resumed.used, result.used);
    assert.deepEqual(f.tools().calls, calls);
    assert.deepEqual(ids, [request_id]);
  });
}

test("CLI keeps the optional proposal plan from this analysis response private and bound to its child", async t => {
  const { fileURLToPath } = await import("node:url");
  const { scripted } = await import("./loop-script.js");
  const plan = { stage: "输入整理", change: "调整顺序", purpose: "减少等待" };
  let count = 0;
  const f = await cliFixture(t, async (req, res) => {
    let raw = "";
    for await (const chunk of req) raw += chunk;
    const body = JSON.parse(raw);
    const facts = JSON.parse(body.input[0].content);
    const action = scripted(body);
    const schema = body.tools.find(x => x.name === action[0]).parameters.properties.proposals.items;
    assert.deepEqual(schema.properties.plan.required, ["stage", "change", "purpose"]);
    assert.doesNotMatch(JSON.stringify(body.input), /输入整理|调整顺序|减少等待/);
    if (facts.current.node_id === "B") {
      action[1].analysis.decision = "explore";
      action[1].proposals.push({ hypothesis: "Synthetic marker", expected: "Fixture", risk: "Fixture",
        validation: "Fixture", priority: 1, change: { kind: "config", key: "symbol", value: "C" }, plan });
    }
    res.end(JSON.stringify(response(action, ++count)));
  }, f => {
    f.task.goal = "Fixture scope";
    f.task.mcp.args[0] = fileURLToPath(new URL("./loop-service.js", import.meta.url));
    f.task.tree = { continuous: true, tree_id: "tree1", acceptance: ["Match"],
      analysis_concurrency: 1, configs: { symbol: ["A", "B", "C", "D"] } };
    f.task.budget.tool_calls = 160;
    Object.assign(f.task.budget, { wall_ms: 900000, timeout_ms: 90000 });
    f.configure({ acceptChild: true, slowStartup: true });
  }, 600000);
  const { stdout, stderr } = await f.run();
  const report = JSON.parse(stdout);
  assert.equal(report.reason, "tree_node_limit");
  assert.equal(count, 4);
  const { calls, nodes } = f.tools();
  const claim = calls.filter(c => c.name === "tree_claim_analysis")[2];
  const submit = calls.find(c => c.name === "tree_submit_analysis" && c.args.node_id === "B");
  const { node_id, proposal_id, parent_node_id, parent_revision_id } = nodes.C;
  assert.deepEqual([parent_node_id, parent_revision_id], ["B", "rB"]);
  const binding = { task_id: f.task.task_id, task_run_id: f.task.run_id, task_attempt_id: f.task.attempt_id,
    tree_id: f.task.tree.tree_id, node_id, proposal_id, parent_node_id, parent_revision_id,
    kind: "analysis", continue_id: submit.args.analysis_id, call_index: 1, continuation_request_ids: [],
    claim_request_id: claim.args.request_id, submit_request_id: submit.args.request_id };
  const { readProposalPlan } = await import("../src/proposal-plan.js");
  const result = readProposalPlan(f.root, binding);
  assert.deepEqual(result?.plan, plan);
  assert.equal(result.phase, "planned");
  assert.equal(readProposalPlan(f.root, { ...binding, node_id: "B" }), null);
  assert.doesNotMatch(JSON.stringify(result), /Synthetic|Fixture|proposal_id|evidence|claim_id|task_id/);
  const artifacts = ["FINAL.json", "WORK_LOG.md"].map(p => readFileSync(join(f.root, "api-optimizer", p), "utf8"));
  assert.doesNotMatch(stdout + stderr + artifacts.join("") + JSON.stringify(calls),
    /输入整理|调整顺序|减少等待|"plan":/);
});
