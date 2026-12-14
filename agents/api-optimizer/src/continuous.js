import { Fault, record, requireThat } from "./policy.js";

const phases = new Set(["planning_pending", "planning_claimed", "backoff", "working", "reconcile",
  "stopped", "completed", "exhausted"]);
const reasons = new Set(["initial", "drained", "empty", "invalid", "temporary", "rejected", "duplicate",
  "unknown", "stopped", "target", "node_limit", "model_limit", "gpu_limit", "wall_limit", "baseline_failed"]);
export const hash = value => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);

export function loopStatus(client, status) {
  if (!client.task.tree.continuous) {
    requireThat(status.loop === undefined, "continuous_required");
    return;
  }
  const info = status.loop;
  requireThat(info?.version === "continuous-v1", "continuous_unavailable");
  const { version, phase, reason, round, retry_at, unresolved_runs, unresolved_model_calls } = info;
  requireThat(phases.has(phase) && (reason === null || reasons.has(reason))
    && [unresolved_runs, unresolved_model_calls].every(n => Number.isSafeInteger(n) && n >= 0)
    && Number.isSafeInteger(round) && round > 0
    && (retry_at === null || Number.isFinite(retry_at))
    && (phase !== "backoff" || retry_at !== null)
    && (status.state === "running" ? !["stopped", "completed", "exhausted"].includes(phase)
      : phase === status.state || phase === "reconcile")
    && (phase !== "completed" || reason === "target")
    && (status.snapshot_cursor === undefined || (Number.isSafeInteger(status.snapshot_cursor)
      && status.snapshot_cursor >= status.cursor)), "invalid_loop");
  return { version, phase, reason, round, retry_at, unresolved_runs, unresolved_model_calls };
}

// This projects only the authorized planning opportunity. It never infers
// permission to plan from queue length, and never copies sibling text.
export function planningFrame(client, frame, view, claim, summary, identifier, choice) {
  const { parents, history, feedback, root, best } = claim.context;
  requireThat(view.loop?.phase === "planning_claimed" && claim.round === view.loop.round
    && root?.node_id === frame.original.node_id && root.revision_id === frame.original.revision_id
    && best?.node_id === frame.best.node_id && best.revision_id === frame.best.revision_id
    && Array.isArray(parents) && parents.length && Array.isArray(history) && history.length <= 32
    && Array.isArray(feedback) && feedback.length <= 32, "stale_lease");
  const allowed = parents.map(node => {
    const live = view.nodes.get(node.node_id);
    requireThat(live?.execution_state === "succeeded" && live.revision_id
      && live.revision_id === node.revision_id, "stale_revision");
    summary(client, node);
    return summary(client, live);
  });
  frame.parents = allowed;
  frame.base = {};
  frame.current = {};
  if (allowed.length === 1 || choice !== undefined) {
    const selected = allowed[choice ?? 0];
    requireThat(selected, "stale_revision");
    frame.base = { node_id: selected.node_id, revision_id: selected.revision_id };
    frame.current = summary(client, view.nodes.get(selected.node_id), true);
    const seen = new Set([selected.node_id]);
    for (let child = frame.current; child.node_id !== root.node_id;) {
      const parent = view.nodes.get(child.parent_node_id);
      requireThat(parent && !seen.has(parent.node_id) && parent.revision_id === child.parent_revision_id,
        "stale_revision");
      seen.add(parent.node_id);
      child = summary(client, parent, true);
      frame.ancestors.unshift(child);
    }
  }
  frame.history = history.map(item => {
    const { node_id, parent_node_id, parent_revision_id, proposal_id, change_digest, execution_state } = item;
    const live = view.nodes.get(node_id);
    requireThat(live && live.parent_node_id === parent_node_id && live.parent_revision_id === parent_revision_id
      && live.proposal_id === proposal_id && live.execution_state === execution_state
      && ["succeeded", "failed", "cancelled"].includes(execution_state) && hash(change_digest), "stale_revision");
    summary(client, live);
    return { node_id, parent_node_id, parent_revision_id, proposal_id: identifier(proposal_id),
      change_digest, execution_state };
  });
  frame.feedback = feedback.map(({ proposal_id, status, reason, change_digest }) => {
    requireThat(["queued", "duplicate", "rejected"].includes(status) && hash(change_digest), "invalid_receipt");
    return { proposal_id: identifier(proposal_id), status, reason: reason === null ? null : identifier(reason),
      change_digest };
  });
  return frame;
}

// Select by ordinal, never by model-supplied revision. Once a file is read
// all subsequent calls and the settlement must use that same parent.
export function selectParent(job, frame, index) {
  if (!job.planning_id) return;
  const choice = index ?? job.choice ?? (frame.parents.length === 1 ? 0 : undefined);
  requireThat(frame.parents[choice] && (job.choice === undefined || job.choice === choice), "invalid_parent");
  job.choice = choice;
  const { node_id, revision_id } = frame.parents[choice];
  job.parent = frame.base = { node_id, revision_id };
}

// The first reservation is part of the claim. Never turn a replay of a
// reservation into a second transport. A new index needs a known reply.
export async function reserveNext(client, job) {
  const prior = job.reservations.at(-1);
  if (!prior.model_request_id) return;
  const receipt = client.state.requests.find(r => r.request_id === prior.model_request_id);
  requireThat(receipt?.outcome === "received", "unknown_model");
  const continue_id = job.planning_id ?? job.analysis_id;
  const call_index = prior.call_index + 1;
  const owner = job.next ??= {};
  const data = await client.mutate(owner, "tree_claim_analysis", { continue_id, call_index });
  const grant = data.continuation;
  requireThat(data.claim === null && record(grant) && grant.continue_id === continue_id
    && grant.call_index === call_index && grant.expires_at === job.expires_at
    && typeof grant.granted === "boolean", "invalid_reservation");
  const request_id = owner.pending.args.request_id;
  delete job.next;
  if (!grant.granted) {
    client.tree.blocked.push({ continue_id, call_index, request_id, reason: "continuation_denied" });
    client.local.jobs = client.local.jobs.filter(j => j !== job);
    client.save();
    throw new Fault("continuation_denied");
  }
  job.reservations.push({ request_id, call_index });
  client.save();
}

const badAnswer = new Set(["invalid_response", "invalid_action", "invalid_config", "invalid_repo",
  "invalid_patch", "unsafe_patch", "unread_source", "invalid_proposal", "invalid_evidence",
  "unsafe_proposal", "invalid_receipt", "unsafe_context", "duplicate_call", "invalid_source_request", "invalid_parent"]);
export function failedIntent(client, job, frame, error) {
  const last = job.reservations.at(-1);
  const receipt = client.state.requests.find(r => r.request_id === last.model_request_id);
  let outcome;
  if (receipt?.outcome === "rate_limited") outcome = "temporary";
  else if (receipt?.outcome === "received" && job.answerPending) {
    if (error.code === "empty_response") outcome = "empty";
    else if (badAnswer.has(error.code)) outcome = "invalid";
  }
  if (!outcome) throw error;
  // An error receipt must carry a valid parent but cannot create children.
  if (job.planning_id && !frame.base.node_id) selectParent(job, frame, 0);
  const identity = job.planning_id
    ? { planning_id: job.planning_id, context_digest: job.context_digest,
      parent_node_id: frame.base.node_id, parent_revision_id: frame.base.revision_id }
    : { analysis_id: job.analysis_id, node_id: job.node_id, result_digest: job.result_digest };
  return { ...identity, outcome, proposals: [] };
}
