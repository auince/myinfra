// No provider config, network transport or real credentials. Run only on a
// trusted synthetic host. The controller still uses Pi and the actual MCP SDK.
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { optimize } from "../src/index.js";
import { digest, requireThat } from "../src/policy.js";
import { route } from "../src/responses.js";
import { response } from "./fixture.js";
import { decide } from "./tree-fixture.js";

const { task, stateDir, mode } = JSON.parse(readFileSync(0, "utf8"));
requireThat(task.tree && !task.tree.repos?.length, "invalid_task");
const model = [];
const stamp = () => ({ unix_ms: Date.now(), monotonic_ns: process.hrtime.bigint().toString() });
const report = await optimize({
  task, stateDir, mode, target: route("synthetic", [
    'model_provider="local"', '[model_providers.local]', 'wire_api="responses"',
    'base_url="https://localhost.invalid/v1"',
  ].join("\n")), env: { MYINFRA_API_KEY: randomUUID() },
  async send(_target, _key, body, _signal, request_id) {
    const received = stamp();
    const facts = JSON.parse(body.input[0].content);
    const reply = response(decide(facts), model.length + 1);
    const { version, current, base, evidence_ids, ancestors, guidance_revision } = facts;
    const { node_id, revision_id, status, score, result_digest, change } = current;
    const input = { version, guidance_revision, base: { node_id: base.node_id, revision_id: base.revision_id },
      current: { node_id, revision_id, status, score, result_digest, tile: change?.value },
      evidence_ids, ancestors: ancestors.map(a => a.node_id), result_ref: digest(current.result ?? null) };
    const output = reply.output;
    const entry = { request_id, input, output, projection_digest: digest([input, output]),
      input_digest: digest(body.input), request_digest: digest(body), response_digest: digest(reply) };
    model.push(entry);
    entry.received = received;
    entry.returned = stamp();
    return reply;
  },
});
console.log(JSON.stringify({ report, model }));
