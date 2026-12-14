#!/usr/bin/env node
import { readFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { Fault, requireThat } from "./src/policy.js";
import { readProposalPlan } from "./src/proposal-plan.js";

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      state: { type: "string" }, task: { type: "string" }, model: { type: "string" },
      change: { type: "string" }, "request-id": { type: "string" },
      "api-config": { type: "string" }, events: { type: "boolean" }, continuous: { type: "boolean" },
    },
  });
  const [mode] = positionals;
  requireThat(positionals.length === 1 && values.state, "invalid_arguments");
  requireThat(mode === "status" || values["request-id"] === undefined, "invalid_arguments");
  if (mode === "proposal-plan") {
    try { return readProposalPlan(values.state, JSON.parse(readFileSync(0, "utf8"))); }
    catch { return null; }
  }
  const { optimize, status, stop, steer } = await import("./src/index.js");
  if (mode === "status") return status(values.state, values["request-id"]);
  if (mode === "stop") return stop(values.state);
  if (mode === "steer") {
    return steer(values.state, JSON.parse(readFileSync(values.change === "-" ? 0 : values.change, "utf8")));
  }
  requireThat(values.task && ["run", "resume"].includes(mode), "invalid_arguments");
  const task = JSON.parse(readFileSync(values.task, "utf8"));
  const config = values["api-config"];
  // A host invoking this entry must never fall back to a legacy task or
  // implicit provider. The actual authorization is checked by the service.
  if (values.continuous || task.tree?.continuous) {
    requireThat(task.tree?.continuous === true && config && !values.model, "continuous_required");
  }
  const { route } = await import("./src/responses.js");
  const target = route(values.model, config === undefined ? undefined
    : readFileSync(config === "-" ? 0 : config, "utf8"));
  const controller = new AbortController();
  process.once("SIGTERM", () => controller.abort());
  process.once("SIGINT", () => controller.abort());
  return optimize({ mode, task, target, stateDir: values.state, signal: controller.signal,
    emit: values.events ? event => console.error(JSON.stringify(event)) : undefined });
}

try {
  const result = await main();
  console.log(JSON.stringify(result));
  if (["failed_fatal", "failed_retryable", "reconciliation_required"].includes(result?.status)) {
    process.exitCode = 1;
  }
} catch (error) {
  console.error(JSON.stringify({ error: error instanceof Fault ? error.code : "invalid_input_or_state" }));
  process.exitCode = 2;
}
