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

async function cliFixture(t, handler) {
  const f = fixture(t, { decisions: ["revert", "keep"] });
  f.task.budget.rounds = 2;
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
    ["cli.js", mode, "--state", f.root, ...extra], { env, timeout: 25000 });
  return { ...f, cli, run: () => cli("run", ["--task", task, "--api-config", provider, "--events"]) };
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
    "task_status", "source_status", "env_build", "env_verify", "check_run", "bench_run",
    "profile_run", "source_list", "source_read", "source_apply", "env_build", "env_verify",
    "check_run", "bench_run", "compare_runs", "source_rollback", "env_build", "env_verify", "check_run",
    "profile_run", "source_read", "source_apply", "env_build", "env_verify", "check_run",
    "bench_run", "compare_runs",
  ]);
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
      ["source_apply", "source_list", "source_read", "stop_search"]);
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
