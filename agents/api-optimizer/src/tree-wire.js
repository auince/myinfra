import { checkPatch, digest, record, requireThat, safeText } from "./policy.js";
import { loopStatus, planningFrame } from "./continuous.js";

export const version = "optimization-tree-v1";
const line = { type: "string", minLength: 1, maxLength: 2048 };
const token = { type: "string", pattern: "^[a-zA-Z0-9][a-zA-Z0-9._:@-]{0,159}$" };
const object = (properties, required = Object.keys(properties)) => ({
  type: "object", properties, required, additionalProperties: false,
});
const config = object({ kind: { const: "config" }, key: token,
  value: { anyOf: [token, { type: "integer" }, { type: "boolean" }] } });
const patch = object({ kind: { const: "patch" }, repo_id: token,
  patch: { type: "string", minLength: 1, maxLength: 32768 } });
const proposal = object({ proposal_id: token, hypothesis: line, change: { anyOf: [config, patch] },
  expected: line, risk: line, validation: line, priority: { type: "integer", minimum: 0, maximum: 100 } });
const analysis = object({ findings: line, next_steps: line, decision: { enum: ["stop", "explore", "diagnose"] },
  evidence_ids: { type: "array", items: token, maxItems: 32, uniqueItems: true } });

export function treeTools(loop, root) {
  const continuous = loop.task.tree.continuous;
  const { proposal_id, ...fields } = proposal.properties;
  if (!loop.task.tree.repos?.length || !loop.allowed("source_read")) fields.change = config;
  else if (!Object.keys(loop.task.tree.configs ?? {}).length) fields.change = patch;
  const proposals = { type: "array", items: continuous ? object(fields) : proposal,
    minItems: root && !continuous ? 1 : 0, maxItems: 16 };
  const choice = continuous && root ? { parent_index: { type: "integer", minimum: 0,
    description: "Zero-based index into parents. Required on first choice when multiple parents exist. Never switch." } } : {};
  const tools = [];
  for (const name of ["source_list", "source_read"]) {
    if (!loop.task.tree.repos?.length || !loop.allowed(name)) continue;
    const read = name === "source_read";
    tools.push({ name, description: "Inspect the authorized base revision. Relative source paths only.",
      parameters: object({ ...choice, repo_id: token, path: line,
        ...(read && { start_line: { type: "integer", minimum: 1 },
          max_lines: { type: "integer", minimum: 1, maximum: 200 } }) }, read ? ["repo_id", "path"] : ["repo_id"]) });
  }
  tools.push(root
    ? { name: "tree_propose", description: "Queue multiple independent points against the supplied base revision.",
      parameters: object({ ...choice, proposals }, ["proposals"]) }
    : { name: "tree_submit_analysis",
      description: "Cite current evidence. Supply executable proposals to explore, or end this branch with an empty list.",
      parameters: object({ analysis, proposals }) });
  return tools;
}

export function identifier(value) {
  requireThat(typeof value === "string" && new RegExp(token.pattern).test(value) && safeText(value));
  return value;
}

function text(value, key) {
  requireThat(safeText(value, key) && value.trim() && value.length <= 8192, "unsafe_context");
  return value;
}

export function bound(loop, data) {
  requireThat(data.version === version && data.task_id === loop.task.task_id
    && data.tree_id === loop.task.tree.tree_id, "identity_mismatch");
  return data;
}

function summary(loop, node, detail = false) {
  requireThat(record(node) && (node.task_id === undefined || node.task_id === loop.task.task_id)
    && (node.tree_id === undefined || node.tree_id === loop.task.tree.tree_id), "identity_mismatch");
  const out = { node_id: identifier(node.node_id) };
  for (const field of ["revision_id", "parent_node_id", "parent_revision_id", "source_node_id", "execution_state"]) {
    if (node[field] != null) out[field] = identifier(node[field]);
  }
  for (const field of ["score", "gain_vs_root", "gain_vs_parent", "depth"]) {
    if (Number.isFinite(node[field])) out[field] = node[field];
  }
  if (detail) {
    for (const key of ["hypothesis", "change_summary", "failure_reason"]) {
      if (node[key]) out[key] = text(node[key], loop.key).slice(0, 240);
    }
    out.summary_ref = digest(node);
  }
  if (detail && node.analysis) {
    const { findings, decision, evidence_ids } = node.analysis;
    requireThat(["explore", "diagnose", "stop"].includes(decision) && Array.isArray(evidence_ids));
    out.advice = { decision, findings: text(findings, loop.key).slice(0, 320),
      evidence_ids: evidence_ids.slice(0, 8).map(identifier), ref: digest(node.analysis) };
    if (node.analysis.next_steps) out.advice.next_steps = text(node.analysis.next_steps, loop.key).slice(0, 160);
  }
  return out;
}

export function snapshot(loop, status) {
  bound(loop, status);
  requireThat(["running", "stopped", "completed", "exhausted"].includes(status.state)
    && Array.isArray(status.nodes) && Number.isSafeInteger(status.cursor) && status.cursor >= 0);
  const nodes = new Map(status.nodes.map(n => [identifier(n.node_id), n]));
  requireThat(nodes.size === status.nodes.length);
  const original = summary(loop, nodes.get(status.root_node_id));
  const best = summary(loop, nodes.get(status.best_node_id));
  requireThat(original.revision_id && best.revision_id);
  const limits = {};
  for (const field of ["nodes", "depth", "parallel", "analyses", "wall_seconds", "gpu_seconds", "model_calls"]) {
    requireThat(Number.isFinite(status.budget?.[field]));
    limits[field] = status.budget[field];
  }
  const loopInfo = loopStatus(loop, status);
  return { original, best, limits, nodes, cursor: status.snapshot_cursor ?? status.cursor,
    state: status.state, loop: loopInfo };
}

function bindChange(loop, change, reads) {
  if (change.kind === "patch") {
    requireThat(loop.task.tree.repos?.includes(change.repo_id), "invalid_repo");
    if (reads) checkPatch(change, reads, loop.key);
    return { kind: "patch", repo_id: change.repo_id, patch: change.patch };
  }
  requireThat(change.kind === "config" && Object.hasOwn(loop.task.tree.configs ?? {}, change.key)
    && loop.task.tree.configs[change.key].includes(change.value), "invalid_config");
  return { kind: "config", key: change.key, value: change.value };
}

export function frameFor(loop, view, claim, choice) {
  const { original, best, limits, nodes } = view;
  const frame = { original, best, limits, current: original, base: original,
    ancestors: [], evidence_ids: [], siblings: [] };
  if (!claim) return frame;
  if (loop.task.tree.continuous) requireThat(original.execution_state === "succeeded"
    && original.score > 0 && view.loop?.phase !== "reconcile", "reconcile");
  const c = claim.context;
  requireThat(c?.acceptance === loop.task.tree.acceptance[0], "acceptance_mismatch");
  frame.host = { policy_version: identifier(c.policy_version), workload: text(c.workload, loop.key),
    rules: text(c.rules, loop.key), acceptance: text(c.acceptance, loop.key),
    ...(loop.state.privateState.goal ? {} : { original_goal: text(c.goal, loop.key) }) };
  if (claim.kind === "planning") return planningFrame(loop, frame, view, claim, summary, identifier, choice);
  requireThat(record(c) && Array.isArray(c.path) && c.path.length > 1
    && c.root?.node_id === original.node_id && c.root.revision_id === original.revision_id
    && c.node?.node_id === claim.node_id && c.path.at(-1).node_id === claim.node_id
    && c.path[0].node_id === original.node_id, "invalid_claim");
  const path = c.path.map((node, index) => {
    const live = nodes.get(node.node_id);
    requireThat(live && live.revision_id === node.revision_id && live.parent_node_id === node.parent_node_id
      && live.parent_revision_id === node.parent_revision_id && live.attempt_id === node.attempt_id
      && (!index || (node.parent_node_id === c.path[index - 1].node_id
        && node.parent_revision_id === c.path[index - 1].revision_id)), "stale_revision");
    return summary(loop, node, true);
  });
  const current = path.pop();
  const { status, revision_id, score, summary: result, evidence_ids } = c.result;
  const live = nodes.get(claim.node_id);
  requireThat(live.analysis_state === "claimed" && live.execution_state === status
    && c.node.attempt_id === live.attempt_id && live.score === score
    && Array.isArray(evidence_ids) && ["failed", "succeeded"].includes(status)
    && (status === "failed" ? revision_id == null && score == null
      : revision_id === current.revision_id && Number.isFinite(score) && score > 0 && evidence_ids.length),
  "invalid_evidence");
  const base = status === "succeeded" ? current : path.at(-1);
  requireThat(base.node_id === c.parent_node_id && base.revision_id === c.parent_revision_id
    && base.revision_id, "stale_revision");
  frame.evidence_ids = evidence_ids.map(identifier);
  frame.base = { node_id: base.node_id, revision_id: base.revision_id };
  frame.ancestors = path;
  frame.current = { ...current, status, result: text(result, loop.key), result_digest: claim.result_digest };
  const change = c.proposal?.change;
  if (change) {
    // A previous patch is data, never permission to execute it or reuse a grant.
    frame.current.change = { ref: digest(change) };
    if (change.kind === "patch" && loop.task.tree.repos?.includes(change.repo_id)
      && safeText(change.patch, loop.key) && change.patch.length <= 32768) {
      frame.current.change = bindChange(loop, change);
    } else if (change.kind === "config" && Object.hasOwn(loop.task.tree.configs ?? {}, change.key)
      && loop.task.tree.configs[change.key].includes(change.value)) {
      frame.current.change = bindChange(loop, change);
    }
  }
  // Never expose sibling text, evidence, private IDs, transcripts or raw changes.
  for (const node of nodes.values()) {
    if (node.parent_node_id !== current.parent_node_id || node.node_id === current.node_id
      || !["succeeded", "failed"].includes(node.execution_state) || frame.siblings.length >= 8) continue;
    summary(loop, node);
    frame.siblings.push({ status: node.execution_state, direction_ref: digest(node.hypothesis ?? "") });
  }
  return frame;
}

export function submission(loop, job, frame, args, reads) {
  const s = loop.state;
  const blocked = [loop.task.goal, s.privateState.goal, ...s.privateState.notes, ...loop.task.instructions ?? [],
    s.task_id, s.run_id, s.attempt_id, s.tree.tree_id].filter(value => value?.length >= 5);
  const raw = JSON.stringify(args);
  requireThat(safeText(raw, loop.key) && !blocked.some(value => raw.includes(value)), "unsafe_proposal");
  const parent = { parent_node_id: frame.base.node_id, parent_revision_id: frame.base.revision_id };
  const proposals = args.proposals.map((item, position) => {
    for (const key of ["hypothesis", "risk", "validation", "expected"]) text(item[key], loop.key);
    const proposal_id = job.kind ? digest([s.task_id, s.tree.tree_id, job.planning_id ?? job.analysis_id, position])
      : identifier(item.proposal_id);
    return { ...item, proposal_id, change: bindChange(loop, item.change, reads), ...(!job.root && parent) };
  });
  if (job.planning_id) return { ...parent, proposals, planning_id: job.planning_id,
    context_digest: job.context_digest, outcome: proposals.length ? "proposed" : "empty" };
  if (job.root) return { ...parent, proposals };
  const { evidence_ids, decision, findings, next_steps } = args.analysis;
  text(findings, loop.key);
  text(next_steps, loop.key);
  requireThat((!frame.evidence_ids.length || evidence_ids.length)
    && evidence_ids.every(item => frame.evidence_ids.includes(item)), "invalid_evidence");
  requireThat((decision !== "stop" || !proposals.length)
    && (decision !== "explore" || proposals.length), "invalid_proposal");
  return { analysis_id: job.analysis_id, node_id: job.node_id, result_digest: job.result_digest,
    analysis: args.analysis, proposals };
}

export function itemsFor(job, data) {
  const proposals = job.pending.args.proposals;
  if (job.planning_id) requireThat(job.planning_id === data.planning_id && job.round === data.round, "receipt_mismatch");
  else if (!job.root) requireThat(job.analysis_id === data.analysis_id && job.node_id === data.node_id, "receipt_mismatch");
  requireThat(Array.isArray(data.items) && data.items.length === proposals.length, "receipt_mismatch");
  return data.items.map(({ proposal_id, status, reason, node_id }, i) => {
    requireThat(proposal_id === proposals[i].proposal_id && ["queued", "duplicate", "rejected"].includes(status)
      && (status === "rejected" ? node_id === null && typeof reason === "string" : node_id != null), "receipt_mismatch");
    return { proposal_id, status, node_id: node_id == null ? null : identifier(node_id),
      reason: reason == null ? null : identifier(reason) };
  });
}
