import { readFileSync } from "node:fs";
import { optimize, status, steer } from "../src/index.js";
import { route } from "../src/responses.js";

const [stateDir, taskFile, configFile] = process.argv.slice(2);
const target = route(undefined, readFileSync(configFile, "utf8"));
const task = JSON.parse(readFileSync(taskFile, "utf8"));
let changed = false;
await optimize({ stateDir, task, target, emit: event => {
  if (event.phase !== "search" || event.request_id || event.status !== "running") return;
  const state = status(stateDir);
  if (state.requests.at(-1)?.outcome !== "received" || state.requests.at(-1)?.name !== "source_read") return;
  if (!changed) {
    changed = true;
    steer(stateDir, { goal: "Prioritize memory traffic", plan: ["Inspect allocations", "Keep dtype fixed"],
      note: "Preserve deterministic output" });
  }
  if (state.compactions >= 2) process.exit(77);
} });
