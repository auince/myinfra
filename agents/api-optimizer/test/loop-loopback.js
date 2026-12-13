// Isolated synthetic integration only. There is no provider configuration,
// secret lookup or fallback network transport in this entry.
import { readFileSync } from "node:fs";
import { randomUUID } from "node:crypto";
import { optimize } from "../src/index.js";
import { Tools } from "../src/mcp.js";
import { digest, requireThat, sourceFile } from "../src/policy.js";
import { route } from "../src/responses.js";
import { response } from "./fixture.js";
import { projection, scripted } from "./loop-script.js";

const { task, stateDir, mode, read, drop } = JSON.parse(readFileSync(0, "utf8"));
requireThat(task?.tree?.continuous && Object.keys(task.tree.configs ?? {}).length === 1
  && Object.values(task.tree.configs)[0].length === 4 && (!read || (task.tree.repos?.includes(read.repo_id)
    && sourceFile(read.path) && Object.keys(read).length === 2)), "invalid_fixture");

class TestChannel extends Tools {
  async call(name, args, options) {
    const reply = await super.call(name, args, options);
    const site = args.continue_id && name === "tree_claim_analysis" ? "continuation" : name;
    if (drop === site && !this.lost && reply.ok
      && ["tree_propose", "tree_submit_analysis", "continuation"].includes(site)) {
      this.lost = true;
      throw new Error("synthetic disconnect");
    }
    return reply;
  }
}

const model = [];
const stamp = () => ({ unix_ms: Date.now(), monotonic_ns: process.hrtime.bigint().toString() });
const report = await optimize({
  task, stateDir, mode, tools: new TestChannel(), target: route("synthetic", [
    'model_provider="local"', '[model_providers.local]', 'wire_api="responses"',
    'base_url="https://localhost.invalid/v1"',
  ].join("\n")), env: { MYINFRA_API_KEY: randomUUID() },
  async send(_target, _key, body, _signal, request_id) {
    const received = stamp();
    const reply = response(scripted(body, read), digest(request_id).slice(0, 16));
    const entry = { request_id, ...projection(body, reply), received };
    model.push(entry);
    entry.returned = stamp();
    return reply;
  },
});
console.log(JSON.stringify({ report, model }));
