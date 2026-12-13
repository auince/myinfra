import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import test from "node:test";
import { route, credential, post } from "../src/responses.js";
import { search } from "../src/pi.js";

export const config = 'model_provider="p"\nmodel="m"\nservice_tier="fast"\n[model_providers.p]\n'
  + 'wire_api="responses"\nbase_url="https://example.invalid/v1/"';

test("explicit provider and default are disjoint", () => {
  const target = route(undefined, config);
  assert.deepEqual(target, { model: "m", tier: "fast", env: "MYINFRA_API_KEY",
    endpoint: "https://example.invalid/v1/responses" });
  assert.equal(route("override", config).model, "override");
  assert.equal(route("direct").env, "OPENAI_API_KEY");
  assert.throws(() => credential(target, { OPENAI_API_KEY: "unrelated" }), /missing_MYINFRA/);
  assert.throws(() => credential(route("direct"), { MYINFRA_API_KEY: "unrelated" }), /missing_OPENAI/);
  for (const base of ["http://host", "https://user@host", "https://host#x", "https://host/?x",
    "https://host:0", "https://host:foo", "https://", "https://host\\path"]) {
    assert.throws(() => route(null, config.replace("https://example.invalid/v1/", base)));
  }
  assert.throws(() => route(null, config.replace("responses", "completions")));
});

test("Pi dispatches only explicit tools, supplies prior receipts and stops at the gate", async () => {
  const requests = [];
  const calls = [];
  const definitions = ["source_list", "stop_search"].map(name => ({ name, description: name,
    parameters: { type: "object", properties: {}, additionalProperties: false, required: [] } }));
  await search({
    target: route(undefined, config), key: "synthetic", definitions, prompt: { goal: "optimize" },
    async request(body) {
      requests.push(body);
      const name = definitions[requests.length - 1].name;
      return { status: "completed", id: "test", output: [{ type: "function_call", name,
        arguments: "{}", call_id: "call-" + requests.length }] };
    },
    async act(name) {
      calls.push(name);
      return { output: { entries: ["kernel.py"] }, terminate: name === "stop_search" };
    },
  });
  assert.deepEqual(calls, ["source_list", "stop_search"]);
  assert.deepEqual(requests[1].tools.map(t => t.name).sort(), calls);
  assert.equal(requests[1].input.at(-1).type, "function_call_output");
  assert.match(requests[1].input.at(-1).output, /kernel.py/);
  assert.doesNotMatch(JSON.stringify(requests), /synthetic|AGENTS.md|<cwd>|\/Users\//);
  assert.equal(requests.length, 2);
});

test("HTTP diagnostics use only fetch status, never follow redirects or trust error payloads", async t => {
  const cases = [
    [301, "redirect"], [307, "redirect"], [399, "redirect"], [400, "bad_request"],
    [401, "unauthorized"], [403, "forbidden"], [404, "not_found"], [422, "client_error"],
    [408, "request_timeout", "unknown_model"], [429, "rate_limited", "rate_limited"],
    [500, "server_error", "unknown_model"], [599, "server_error", "unknown_model"],
    [null, "no_response", "unknown_model"],
    [200, "success", null],
  ];
  let count = 0;
  const server = createServer((req, res) => {
    const [code] = cases[count++];
    if (code === null) return req.socket.destroy();
    res.writeHead(code, "untrusted", { Location: "/do-not-follow", "X-Request-Id": "untrusted" });
    res.end(JSON.stringify({ http_status: 418, http_kind: "untrusted" }));
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  t.after(() => server.close());
  const target = { endpoint: "http://127.0.0.1:" + server.address().port };
  for (const [http_status, http_kind, reason = "provider_rejected"] of cases) {
    const observed = [];
    const reply = post(target, "fixture", {}, AbortSignal.timeout(3000), "local", false, x => observed.push(x));
    if (reason) await assert.rejects(reply, { code: reason });
    else await reply;
    assert.deepEqual(observed, [{ http_status, http_kind }]);
  }
  assert.equal(count, cases.length);
});
