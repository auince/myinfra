import { mkdtempSync, rmSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";
import { join } from "node:path";
import { route } from "../src/responses.js";

const original = "def hot(): return sum([1,2])";
export const read = ["source_read", { repo_id: "torch", path: "hot.py", max_lines: 20 }];
export const list = ["source_list", { repo_id: "torch" }];
export function apply(newLine = "def hot(): return 1+2", before = original) {
  return ["source_apply", { repo_id: "torch", method: "reduce_allocations", hypothesis: "Remove allocation in the hot loop.",
    patch: ["diff --git a/hot.py b/hot.py", "--- a/hot.py", "+++ b/hot.py",
      "@@ -1 +1 @@", "-" + before, "+" + newLine, ""].join("\n") }];
}

export function response([name, args], index) {
  return { status: "completed", id: "resp-" + index,
    usage: { input_tokens: 300, output_tokens: 30 },
    output: [{ type: "function_call", name, arguments: JSON.stringify(args), call_id: "call-" + index }] };
}

export function fixture(t, config = {}, actions = [read, apply()]) {
  const root = mkdtempSync(join(tmpdir(), "optimizer-"));
  t.after(() => rmSync(root, { recursive: true, force: true }));
  const trace = join(root, "tools.json");
  const variant = join(root, "variant.json");
  writeFileSync(variant, JSON.stringify(config));
  const task = { task_id: "task-20", run_id: "run-1", attempt_id: "try-1",
    workload_id: "work-1", goal: "Reduce allocation latency",
    budget: { rounds: 1, no_gain: 2, model_calls: 12, tool_calls: 60, tokens: 200000,
      wall_ms: 30000, timeout_ms: 5000, output_tokens: 2000 },
    mcp: { command: process.execPath, args: [fileURLToPath(new URL("stdio-service.js", import.meta.url)),
      trace, variant] } };
  const requests = [];
  const events = [];
  const options = { task, stateDir: root, target: route("test"), env: { OPENAI_API_KEY: "synthetic-key-0001" },
    emit: event => events.push(event),
    send: async (_route, _key, body) => {
      const next = actions[requests.length];
      requests.push(body);
      return response(next, requests.length);
    } };
  return { root, task, options, requests, events, tools: () => JSON.parse(readFileSync(trace)),
    configure: value => writeFileSync(variant, JSON.stringify(value)) };
}
