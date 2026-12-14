// Canned v1 receipts for one root, two siblings and a follow-up. No executor.
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";
import { digest } from "../src/policy.js";

const [file, config] = process.argv.slice(2);
const read = path => JSON.parse(readFileSync(path));
const state = existsSync(file) ? read(file) : { calls: [], receipts: {}, nodes: {
  root: { node_id: "root", revision_id: "r0", execution_state: "succeeded", analysis_state: "none", score: 100 },
}, stage: "root" };
const { nodes } = state;
const tools = ["task_status", "tree_status", "tree_propose", "tree_claim_analysis", "tree_submit_analysis",
  "tree_control", "source_read"];
const server = new Server({ name: "tree-test", version: "1" }, { capabilities: { tools: {} } });
server.setRequestHandler(ListToolsRequestSchema, () => ({ tools: tools.map(name =>
  ({ name, inputSchema: { type: "object" } })) }));
const budget = { nodes: 10, parallel: 2, wall_seconds: 60, gpu_seconds: 0, depth: 20, model_calls: 10, analyses: 2 };
const identity = { version: "optimization-tree-v1", task_id: "task-20", tree_id: "tree1" };

function emit(name, args, c) {
  if (name === "task_status") {
    const available = tools.filter(n => (n !== "tree_control" || c.control)
      && (n !== "source_read" || c.source) && n !== c.revoked);
    return { task_id: "task-20", run_id: "run-1", attempt_id: "try-1",
      capabilities: Object.fromEntries(available.map(n => [n, { available: true }])) };
  }
  if (name === "source_read") return { revision_id: args.revision_id, content: "def hot(): return sum([1,2])" };
  if (name === "tree_status") {
    const busy = Object.values(nodes).filter(node => node.analysis_state === "claimed").length;
    const analyses = (c.analysisSlots ?? budget.analyses) - busy;
    return { root_node_id: "root", best_node_id: nodes.A ? "A" : "root",
      state: state.stopped ? "stopped" : state.stage === "end" ? "completed" : "running",
      nodes: Object.values(nodes), budget: { ...budget, analyses }, cursor: state.calls.length, events: [] };
  }
  if (name === "tree_control") {
    state.stopped = args.action === "stop";
    return { state: state.stopped ? "stopped" : "running" };
  }
  const item = ({ proposal_id }, status = "queued") => ({ proposal_id, status,
    node_id: status === "rejected" ? null : status === "duplicate" ? "A" : proposal_id,
    reason: status === "rejected" ? "capacity" : null });
  const point = (p, parent) => ({
    node_id: p.proposal_id, hypothesis: p.hypothesis, parent_node_id: parent.node_id,
    parent_revision_id: parent.revision_id, revision_id: "r" + p.proposal_id,
    execution_state: "succeeded", analysis_state: "pending", score: 110,
  });
  if (name === "tree_propose") {
    if (c.reject && !state.rejected) {
      state.rejected = true;
      return { items: args.proposals.map(p => item(p, "rejected")) };
    }
    state.proposals = args.proposals;
    if (c.single) state.stage = "end";
    else {
      let parent = nodes.root;
      for (let i = 0; i < (c.depth ?? 0); i++) {
        const proposal_id = "old" + i;
        parent = nodes[proposal_id] = { ...point({ proposal_id, hypothesis: "old".repeat(80) }, parent),
          analysis_state: "submitted", analysis: { findings: "past".repeat(80), decision: "explore", evidence_ids: [] } };
      }
      nodes.A = point(args.proposals[0], parent);
      nodes.B = { ...point(args.proposals[1], nodes.root), execution_state: "running",
        analysis_state: "none", revision_id: null, score: null, hypothesis: "sibling-B-private" };
      state.stage = "first";
    }
    return { items: args.proposals.map((p, i) => item(p, i < 2 ? "queued" : i === 2 ? "duplicate" : "rejected")) };
  }
  if (name === "tree_claim_analysis") {
    const node = Object.values(nodes).find(n => n.analysis_state === "pending");
    if (!node || (c.empty && !state.empty && (state.empty = true))) return { claim: null };
    node.analysis_state = "claimed";
    const id = node.node_id;
    const path = [];
    for (let n = node; n; n = nodes[n.parent_node_id]) path.unshift(n);
    const result = { status: node.execution_state, revision_id: node.revision_id, score: node.score,
      evidence_ids: ["ev-" + id], summary: "isolated-result-" + id };
    const parent = id === "B" ? nodes.root : node;
    return { claim: { node_id: id, analysis_id: "claim-" + id, result_digest: digest(result),
      expires_at: Date.now() / 1000 + 90, context: {
        root: nodes.root, best: nodes.A, node, path, result, proposal: state.proposals.find(p => p.proposal_id === id),
        goal: "Reduce allocation latency", rules: "Keep output exact", acceptance: c.acceptance ?? "Check and time",
        workload: "work-1", policy_version: "v1", budget, parent_node_id: parent.node_id,
        parent_revision_id: c.stale ? "stale" : parent.revision_id,
      } } };
  }
  const { node_id, analysis_id, analysis, proposals } = args;
  Object.assign(nodes[node_id], { analysis_state: "submitted", analysis });
  if (node_id === "A") {
    state.overlap = nodes.B.execution_state === "running";
    if (proposals.length) {
      state.proposals.push(...proposals);
      nodes.A1 = point(proposals[0], nodes.A);
    }
    Object.assign(nodes.B, { execution_state: "failed", analysis_state: "pending" });
    state.stage = "later";
  }
  if (!Object.values(nodes).some(n => ["claimed", "pending"].includes(n.analysis_state))) state.stage = "end";
  return { node_id, analysis_id, items: proposals.map(p => item(p)) };
}

server.setRequestHandler(CallToolRequestSchema, async request => {
  const { name, arguments: args } = request.params;
  const c = read(config);
  state.calls.push({ name, args });
  const data = state.receipts[args.request_id] ?? { ...identity, ...emit(name, args, c) };
  if (args.request_id) state.receipts[args.request_id] = structuredClone(data);
  if (c.foreign === name) data.task_id = "foreign";
  writeFileSync(file, JSON.stringify(state));
  if (c.drop === name) process.exit(0);
  const result = { ok: true, data };
  return { structuredContent: result, content: [{ type: "text", text: JSON.stringify(result) }] };
});
await server.connect(new StdioServerTransport());
