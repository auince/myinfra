// Fixture for a fixed sequence of wire responses only. The real tree, its
// dispatch and accounting policies belong exclusively to the Python host.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { digest } from "../src/policy.js";

const [file, variant] = process.argv.slice(2);
const read = p => JSON.parse(readFileSync(p));
const root = { node_id: "root", revision_id: "r0", execution_state: "succeeded",
  analysis_state: "none", score: 1, parent_node_id: null };
const s = existsSync(file) ? read(file) : { slots: ["P", "A", "B", "P", "C", "P", "D"], calls: [],
  receipts: {}, nodes: { root }, round: 0, history: [], feedback: [], models: 0 };
const names = ["task_status", "tree_status", "tree_claim_analysis", "tree_propose", "tree_submit_analysis",
  "tree_control", "source_read"];
const server = new Server({ name: "scripted-loop", version: "1" }, { capabilities: { tools: {} } });
server.setRequestHandler(ListToolsRequestSchema, () => ({ tools: names.map(name =>
  ({ name, inputSchema: { type: "object" } })) }));
const identity = { version: "optimization-tree-v1", tree_id: "tree1", task_id: "task-20" };

function reply(name, args, c) {
  const budget = { wall_seconds: 30, gpu_seconds: 0, nodes: 4 - s.history.length,
    depth: 3, parallel: 2, analyses: 1, model_calls: 20 - s.models };
  const key = s.slots[0];
  const node = s.nodes[key];
  if (name === "task_status") {
    const grants = names.filter(n => n !== "tree_control" && (!c.revoked || n !== "tree_submit_analysis"));
    return { run_id: "run-1", attempt_id: "try-1", capabilities: Object.fromEntries(grants.map(n =>
      [n, { available: true }])) };
  }
  if (name === "tree_status") {
    const loop = { version: "continuous-v1", phase: key === "P"
      ? (s.claim ? "planning_claimed" : "planning_pending") : "working",
      round: s.round + (key === "P" && !s.claim ? 1 : 0), reason: null, retry_at: null,
      unresolved_runs: 0, unresolved_model_calls: 0 };
    const nodes = structuredClone(Object.values(s.nodes));
    let state = "running";
    if (s.retry && s.retry > Date.now()) {
      Object.assign(loop, { phase: "backoff", reason: s.problem, retry_at: s.retry / 1000 });
    } else if (!key || c.baselineFailed || s.denied) {
      state = "exhausted";
      Object.assign(loop, { phase: state, reason: c.baselineFailed ? "baseline_failed"
        : s.denied ? "model_limit" : "node_limit" });
      if (c.baselineFailed) Object.assign(nodes[0], { execution_state: "failed", score: null });
    } else if (c.unknown) {
      state = "stopped";
      Object.assign(loop, { phase: "reconcile", reason: "unknown", unresolved_runs: 1 });
    } else if (c.unresolvedAfterGrant && s.models === c.unresolvedAfterGrant) {
      loop.unresolved_model_calls = 1;
    } else if (c.waitRoot && !s.waited) {
      s.waited = true;
      Object.assign(nodes[0], { execution_state: "running", score: null });
      loop.phase = "working";
    } else if (c.stopped) {
      state = "stopped";
      Object.assign(loop, { phase: state, reason: state });
    }
    return { root_node_id: "root", best_node_id: "root", nodes, budget, state,
      cursor: s.calls.length, snapshot_cursor: s.calls.length, loop: c.old ? undefined : loop, events: [] };
  }
  if (name === "source_read") return { continue_id: c.other ? "foreign" : args.continue_id,
    repo_id: args.repo_id, revision_id: args.revision_id, content: "x = '" + args.revision_id + "'\n" };
  if (name === "tree_claim_analysis") {
    if (args.continue_id) {
      s.denied = c.deny;
      if (!c.deny) s.models++;
      return { claim: null, continuation: { continue_id: args.continue_id, granted: !c.deny,
        expires_at: s.claim.expires_at, call_index: args.call_index + (c.stale ? 1 : 0) } };
    }
    if (s.claim || !key) return { claim: null };
    const context = { root, best: root, rules: "Synthetic rules", goal: "Fixture scope", acceptance: "Match",
      policy_version: "v1", workload: "work-1", budget };
    const expires_at = Date.now() / 1000 + (c.slowStartup ? 800 : 45);
    s.models++;
    if (key === "P") {
      s.round++;
      Object.assign(context, { feedback: s.feedback, history: s.history,
        parents: Object.values(s.nodes).filter(n => n.execution_state === "succeeded") });
      s.claim = { kind: "planning", round: s.round, planning_id: "plan-" + s.round,
        context, context_digest: digest(context), expires_at };
    } else {
      node.analysis_state = "claimed";
      const parent = node.score ? node : root;
      const result = { status: node.execution_state, revision_id: node.revision_id,
        score: node.score, evidence_ids: ["ev-" + key], summary: "current-only-" + key };
      const path = node.parent_node_id === "root" ? [root, node] : [root, s.nodes[node.parent_node_id], node];
      Object.assign(context, { node, path, result,
        parent_node_id: parent.node_id, parent_revision_id: parent.revision_id });
      s.claim = { kind: "analysis", analysis_id: "an-" + s.models, node_id: key, context,
        result_digest: digest(result), expires_at };
    }
    return { claim: s.claim };
  }
  const { planning_id, analysis_id, outcome, proposals } = args;
  delete s.claim;
  if (name === "tree_submit_analysis") {
    if (args.analysis) {
      node.analysis_state = "submitted";
      s.slots.shift();
    } else node.analysis_state = "pending";
    if (c.acceptChild && key === "B" && proposals.length === 1) {
      const { proposal_id, parent_node_id, parent_revision_id } = proposals[0];
      s.nodes.C = { node_id: "C", proposal_id, parent_node_id, parent_revision_id,
        execution_state: "succeeded", analysis_state: "pending", score: 1, revision_id: "rC" };
      s.slots = ["C"];
      return { node_id: key, analysis_id, items: [{ proposal_id, node_id: "C", status: "queued", reason: null }] };
    }
    return { node_id: key, analysis_id, items: [] };
  }
  const problem = outcome !== "proposed" ? outcome : c.problems?.[s.round - 1];
  const items = proposals.map(p => {
    const node_id = "ABCD"[s.history.length];
    const change_digest = digest(p.change);
    const item = { proposal_id: p.proposal_id, status: problem ?? "queued",
      reason: problem === "rejected" ? "unavailable" : null, node_id: problem === "rejected" ? null : node_id };
    s.feedback.push({ ...item, change_digest });
    if (!problem) {
      const entry = { node_id, proposal_id: p.proposal_id, parent_node_id: args.parent_node_id,
        parent_revision_id: args.parent_revision_id, execution_state: node_id === "A" ? "failed" : "succeeded" };
      s.history.push({ ...entry, change_digest });
      s.nodes[node_id] = { ...entry, hypothesis: "sibling-only-" + node_id, analysis_state: "pending",
        score: node_id === "A" ? null : 1, revision_id: node_id === "A" ? null : "r" + node_id };
    }
    return item;
  });
  if (problem) {
    s.retry = Date.now() + 70;
    s.problem = problem;
  } else s.slots.shift();
  return { planning_id, round: s.round, items };
}

server.setRequestHandler(CallToolRequestSchema, async ({ params: { name, arguments: args } }) => {
  const c = read(variant);
  s.calls.push({ name, args, at: Date.now() });
  const data = s.receipts[args.request_id] ?? { ...identity, ...reply(name, args, c) };
  if (args.request_id) s.receipts[args.request_id] = structuredClone(data);
  writeFileSync(file, JSON.stringify(s));
  const result = { ok: true, data };
  return { structuredContent: result, content: [{ type: "text", text: JSON.stringify(result) }] };
});
await server.connect(new StdioServerTransport());
