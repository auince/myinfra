import { Client } from "@modelcontextprotocol/sdk/client/index.js";
import { StdioClientTransport } from "@modelcontextprotocol/sdk/client/stdio.js";
import Ajv from "ajv";
import { Fault, record, requireThat, relative, safeText, planSchema } from "./policy.js";

const required = new Set(["task_status", "source_status", "source_list", "source_read",
  "source_apply", "source_rollback", "env_build", "env_verify", "profile_run",
  "check_run", "bench_run", "compare_runs"]);
const optional = new Set(["request_status", "recipe_match", "skills_list", "skills_read", "recipe_register", "recipe_feedback"]);
const treeRequired = new Set(["task_status", "tree_status", "tree_propose", "tree_claim_analysis",
  "tree_submit_analysis", "tree_control"]);
const treeOptional = new Set(["request_status", "source_list", "source_read"]);

// These are controller permissions. The actual input schemas come from tools/list.
const exposed = {
  source_list: ["repo_id", "path"],
  source_read: ["repo_id", "path", "start_line", "max_lines"],
  source_apply: ["repo_id", "patch"],
};
const descriptions = {
  source_list: "List this revision's sources. Omit path for root.",
  source_read: "Read a relative source file. Lines start at 1. Read at most 200 lines.",
  source_apply: "Propose one change to previously read files. Include method, hypothesis and a complete Git unified diff.",
};

export function modelTools(registry, history = true, methods = false) {
  const tools = Object.entries(exposed).map(([name, allowed]) => {
    const schema = registry.get(name).schema;
    const properties = {};
    const required = [];
    for (const field of allowed) {
      const prop = schema.properties?.[field];
      if (!prop) continue;
      // No server prose, dynamic defaults or host-side fields in the model prompt.
      properties[field] = { type: ["start_line", "max_lines"].includes(field) ? "integer" : "string" };
      for (const k of ["minLength", "maxLength", "minimum", "maximum"]) {
        if (Number.isSafeInteger(prop[k])) properties[field][k] = prop[k];
      }
      if (schema.required?.includes(field) || ["repo_id", "patch"].includes(field)
        || (field === "path" && name === "source_read")) required.push(field);
    }
    requireThat(properties.repo_id && (name === "source_apply" ? properties.patch : properties.path),
      "incompatible_schema");
    if (name === "source_apply") {
      properties.hypothesis = { type: "string", minLength: 5, maxLength: 500 };
      properties.method = { type: "string", enum: ["reduce_allocations", "reuse_fast_path",
        "reduce_launches", "improve_locality", "remove_redundant_work", "reduce_synchronization", "other"] };
      if (history && registry.has("skills_read") && registry.has("recipe_match")) {
        properties.reuse = { type: "object", properties: {
          skill_id: { type: "string" }, version: { type: "string" },
          fit: { type: "string", minLength: 5, maxLength: 200 },
        }, required: ["skill_id", "version", "fit"], additionalProperties: false };
      }
      required.push("hypothesis", "method");
    }
    return { name, description: descriptions[name],
      parameters: { type: "object", properties, required, additionalProperties: false } };
  });
  tools.push({ name: "update_plan", description: "Revise your optimization plan without changing user constraints.",
    parameters: { type: "object", properties: { steps: planSchema }, required: ["steps"], additionalProperties: false } });
  if ((methods || (history && registry.has("recipe_match"))) && registry.get("skills_read")?.schema.properties?.skill_id) {
    tools.push({ name: "skills_read", description: "Select at most one built-in from methods for this hotspot. Only recipe: entries in skills qualify for reuse.",
      parameters: { type: "object", properties: { skill_id: { type: "string" } },
        required: ["skill_id"], additionalProperties: false } });
  }
  tools.push({ name: "stop_search", description: "Stop if no further safe improvement is apparent.",
    parameters: { type: "object", properties: {}, required: [], additionalProperties: false } });
  return tools;
}

export function observation(name, data, key) {
  if (name === "source_read") {
    requireThat(safeText(data.content, key) && Buffer.byteLength(data.content) <= 524288,
      "unsafe_source");
    return { content: data.content };
  }
  const entries = data.entries ?? data.files ?? data.paths;
  requireThat(Array.isArray(entries));
  return { entries: entries.slice(0, 200).flatMap(entry => {
    const path = typeof entry === "string" ? entry : entry?.path ?? entry?.name;
    if (!relative(path) || !safeText(path, key)) return [];
    return [{ path, directory: entry?.type === "directory" || entry?.type === "dir" }];
  }) };
}

export class Tools {
  client = new Client({ name: "myinfra-api", version: "1.0.0" });
  registry = new Map();

  async open({ command, args }, options, tree = false) {
    const mandatory = tree ? treeRequired : required;
    const extra = tree ? treeOptional : optional;
    // The SDK otherwise merges login variables into env even with an empty object.
    this.transport = new StdioClientTransport({
      command, args, cwd: "/", stderr: "ignore", maxBufferSize: 1048576,
      env: { HOME: "/nonexistent", LOGNAME: "", USER: "", PATH: "/usr/bin:/bin",
        SHELL: "", TERM: "dumb", PYTHONNOUSERSITE: "1", PYTHONDONTWRITEBYTECODE: "1" },
    });
    await this.client.connect(this.transport, options());
    const ajv = new Ajv({ strict: false, addUsedSchema: false, validateFormats: false });
    let cursor;
    let pages = 0;
    do {
      requireThat(++pages <= 16, "incompatible_schema");
      const result = await this.client.listTools({ cursor }, options());
      for (const { name, inputSchema } of result.tools) {
        if (!mandatory.has(name) && !extra.has(name)) continue;
        requireThat(!this.registry.has(name), "incompatible_schema");
        const { $schema, ...schema } = inputSchema;
        this.registry.set(name, { schema, validate: ajv.compile(schema) });
      }
      cursor = result.nextCursor;
    } while (cursor);
    requireThat([...mandatory].every(name => this.registry.has(name)), "unavailable");
    if (!tree) this.definitions = modelTools(this.registry);
  }

  validate(name, args) {
    requireThat(this.registry.get(name)?.validate(args), "incompatible_schema");
  }

  async call(name, args, options) {
    this.validate(name, args);
    const reply = await this.client.callTool({ name, arguments: args }, undefined, options);
    const body = reply.structuredContent ?? JSON.parse(reply.content[0].text);
    if (record(body) && body.ok === false && record(body.error)) return body;
    if (reply.isError || body?.ok !== true || !record(body.data)) throw new Fault("invalid_receipt");
    return body;
  }

  async close() {
    await this.client.close();
  }
}
