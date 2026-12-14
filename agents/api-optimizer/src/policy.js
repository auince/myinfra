import { createHash } from "node:crypto";
import { isAbsolute } from "node:path";
import Ajv from "ajv";

export class Fault extends Error {
  constructor(code, retryable = false) {
    super(code);
    this.code = code;
    this.retryable = retryable;
  }
}

export function requireThat(condition, code = "invalid_receipt") {
  if (!condition) throw new Fault(code);
}

export const digest = value => createHash("sha256").update(JSON.stringify(value)).digest("hex");
export const record = value => value !== null && typeof value === "object" && !Array.isArray(value);
const identifier = /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,159}$/;
const oid = /^(?:[0-9a-f]{40}|[0-9a-f]{64})$/;
const sensitive = /(?:\b(?:bearer\s+|sk-[a-z0-9_-]{8}|(?:api[_-]?key|access_token|password|secret|authorization|training_data|task_id|attempt_id|run_id)\s*[:=])|-----BEGIN [^\n]*PRIVATE KEY|(?:^|[\s"'(=])(?:\/(?:[\w.-]+\/)+|~\/|[a-z]:\\)|\w+:\/\/|[\w.+-]+@[\w.-]+\.\w+)/im;
export const safeText = (s, key) => typeof s === "string" && !s.includes("\0")
  && !sensitive.test(s) && !(key && s.includes(key));
export const validId = s => typeof s === "string" && identifier.test(s) && safeText(s);
export function id(s) {
  requireThat(validId(s));
  return s;
}

const int = maximum => ({ type: "integer", minimum: 1, maximum });
const short = { type: "string", minLength: 1, maxLength: 320 };
export const planSchema = { type: "array", minItems: 1, maxItems: 6, items: short };
function fields(properties, required = Object.keys(properties)) {
  return { type: "object", properties, required, additionalProperties: false };
}
const token = { type: "string", pattern: identifier.source };
const sha = { type: "string", pattern: "^[0-9a-f]{64}$" };
const validate = new Ajv().compile(fields({
  task_id: token, run_id: token, attempt_id: token, workload_id: token,
  goal: { type: "string", minLength: 1, maxLength: 500 },
  instructions: { type: "array", items: short, maxItems: 6 },
  plan: planSchema,
  skills: { type: "array", items: token, uniqueItems: true, maxItems: 4 },
  tree: fields({ tree_id: { type: "string", pattern: "^[a-zA-Z0-9][a-zA-Z0-9._:@-]{0,159}$" },
    continuous: { const: true }, analysis_concurrency: int(200), acceptance: { ...planSchema, maxItems: 1 },
    configs: { type: "object", maxProperties: 32, propertyNames: token,
      additionalProperties: { type: "array", minItems: 1, maxItems: 32,
        items: { anyOf: [token, { type: "integer" }, { type: "boolean" }] } } },
    repos: { type: "array", items: token, uniqueItems: true, maxItems: 32 } }, ["tree_id", "acceptance"]),
  experience: fields({ purpose: { enum: ["development", "blind"] }, allow_code: { type: "boolean" },
    profile_sha256: sha, workload_sha256: sha }, ["purpose"]),
  context_bytes: { type: "integer", minimum: 7000, maximum: 120000 },
  tool_output_bytes: { type: "integer", minimum: 512, maximum: 24000 },
  allocation: fields({ cards: int(1024), card_seconds: int(604800000) }),
  budget: fields({
    rounds: int(100), no_gain: int(100), model_calls: int(1000), tool_calls: int(5000),
    tokens: int(100000000), wall_ms: int(604800000), timeout_ms: int(86400000),
    output_tokens: int(16384),
  }),
  mcp: fields({
    command: { type: "string", minLength: 1 },
    args: { type: "array", maxItems: 32, items: { type: "string", maxLength: 4096 } },
  }),
}, ["task_id", "run_id", "attempt_id", "workload_id", "goal", "budget", "mcp"]));

const change = new Ajv().compile(fields({ goal: short, plan: planSchema, note: short }, []));
export function validateChange(input, key) {
  requireThat(change(input) && Object.keys(input).length > 0
    && Object.values(input).flat().every(s => safeText(s, key) && s.trim()), "invalid_guidance");
}

export function validateTask(task, key) {
  const policy = task?.experience;
  if (policy?.allow_code === true) {
    requireThat(policy.purpose === "development" && policy.profile_sha256 && policy.workload_sha256, "invalid_task");
  }
  requireThat(validate(task) && isAbsolute(task.mcp.command)
    && safeText(task.goal, key) && task.goal.trim()
    && [...task.instructions ?? [], ...task.plan ?? [], ...task.skills ?? [],
      ...task.tree?.acceptance ?? [], ...task.tree?.repos ?? []]
      .every(s => safeText(s, key) && s.trim())
    && (!task.tree || (safeText(task.tree.tree_id, key)
      && safeText(JSON.stringify(task.tree.configs ?? {}), key)))
    && !(key && JSON.stringify(task).includes(key))
    && [task.task_id, task.run_id, task.attempt_id, task.workload_id].every(validId)
    && ![task.mcp.command, ...task.mcp.args].some(arg => arg.includes("\0")
      || (key && arg.includes(key)) || /bearer |(?:api[_-]?key|secret|token|password)=/i.test(arg)),
  "invalid_task");
  if (task.tree?.continuous) {
    requireThat(task.tree.repos?.length || Object.keys(task.tree.configs ?? {}).length, "invalid_task");
  }
}

export function snapshot(data) {
  requireThat(Array.isArray(data?.repos) && data.repos.length > 0 && data.repos.length <= 64);
  const repos = data.repos.map(({ repo_id, commit, tree }) => {
    requireThat(typeof commit === "string" && typeof tree === "string" && oid.test(commit) && oid.test(tree));
    return { repo_id: id(repo_id), commit, tree };
  }).sort((a, b) => a.repo_id.localeCompare(b.repo_id));
  requireThat(new Set(repos.map(r => r.repo_id)).size === repos.length);
  return { revision_id: id(data.revision_id), repos };
}

export function checkChange(before, after, repoId, rollbackTarget) {
  requireThat(before.revision_id !== after.revision_id && before.repos.length === after.repos.length);
  for (const [index, repo] of before.repos.entries()) {
    const next = after.repos[index];
    requireThat(next.repo_id === repo.repo_id);
    if (rollbackTarget) requireThat(next.tree === rollbackTarget.repos[index].tree, "rollback_mismatch");
    else if (repo.repo_id === repoId) requireThat(repo.tree !== next.tree && repo.commit !== next.commit);
    else requireThat(repo.tree === next.tree && repo.commit === next.commit);
  }
}

// Only relative source names, and only a diff against files inspected in this search.
export function relative(path) {
  return typeof path === "string" && path.length <= 512
    && path.split("/").every(part => /^[a-zA-Z0-9_][a-zA-Z0-9_.+-]*$/.test(part))
    && !/(?:^|\/)(?:secrets?|credentials?|private|datasets?|training_data|passwords?)(?:\.|\/|$)/i.test(path)
    && !/\.(?:jsonl?|csv|parquet|pem|key|env|bin|pt|safetensors|log|db|sqlite)$/i.test(path);
}

export function sourceFile(path) {
  return relative(path) && /(?:\.(?:pyi?|c|cc|cpp|cxx|cu|cuh|h|hh|hpp|hxx|hip|rs|cmake|pxd|pyx)|(?:^|\/)CMakeLists\.txt)$/i.test(path);
}

export function checkPatch({ repo_id, patch }, reads, key) {
  requireThat(safeText(patch, key) && Buffer.byteLength(patch) <= 32768
    && !patch.includes("\r") && patch.endsWith("\n"), "unsafe_patch");
  const lines = patch.split("\n");
  let files = 0;
  let hunks = 0;
  for (let i = 0; i < lines.length - 1; ++i) {
    const line = lines[i];
    if (line.startsWith("diff --git ")) {
      const path = line.split(" ")[2]?.slice(2);
      requireThat(relative(path) && reads.some(r => r.repo_id === repo_id && r.path === path)
        && line === "diff --git a/" + path + " b/" + path, "unread_source");
      if (/^index [0-9a-f]+\.\.[0-9a-f]+(?: 100[0-7]{3})?$/.test(lines[i + 1])) i++;
      requireThat(lines[++i] === "--- a/" + path && lines[++i] === "+++ b/" + path
        && lines[i + 1]?.startsWith("@@ "), "invalid_patch");
      files++;
    } else if (/^@@ -\d+(?:,\d+)? \+\d+(?:,\d+)? @@/.test(line)) {
      hunks++;
    } else {
      requireThat(hunks && /^[ +\-]/.test(line) && !/^(--- |\+\+\+ )/.test(line), "invalid_patch");
    }
  }
  requireThat(files > 0 && hunks >= files, "invalid_patch");
}

// Drop free-form backend diagnostics and unknown fields at the boundary.
const metricNames = new Set(["latency_ms", "throughput", "speedup", "memory_mb", "time_ms",
  "tokens_per_second", "tok_s", "p95_ms", "share", "percent", "duration_ms", "count", "self_ms"]);
export function metrics(data) {
  const summary = data.summary ?? data;
  const numbers = obj => Object.fromEntries(Object.entries(obj ?? {})
    .filter(([k, v]) => metricNames.has(k) && Number.isFinite(v)));
  const result = numbers(summary);
  const hotspots = summary.hotspots ?? summary.hot_spots;
  if (Array.isArray(hotspots)) {
    result.hotspots = hotspots.slice(0, 12).map(item => ({
      ...numbers(item), ...(validId(item?.name) ? { name: item.name } : {}),
    }));
  }
  if (validId(summary.bottleneck)) result.bottleneck = summary.bottleneck;
  return result;
}
