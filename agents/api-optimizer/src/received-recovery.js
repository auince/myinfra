import { createHash } from "node:crypto";
import { existsSync, readFileSync, realpathSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";
import { digest, record, sourceFile, validId } from "./policy.js";

const hash = x => typeof x === "string" && /^[0-9a-f]{64}$/.test(x);
const one = list => Array.isArray(list) && list.length === 1 && list[0];

// Only the first planning lease, interrupted *after* a single received
// source_read but before the unsafe observation acquired a content ref.
export function interruptedRead(s) {
  try {
    const t = s.tree;
    const local = s.privateState.tree;
    const job = one(local.jobs);
    const hold = one(t.unsettled);
    const grant = one(job.reservations);
    const read = one(job.reads);
    const frame = one(t.contexts);
    const model = one(s.requests.filter(r => r.name === "responses"));
    const claim = one(s.requests.filter(r => r.name === "tree_claim_analysis"));
    const source = one(s.requests.filter(r => r.name === "source_read"));
    const parent = t.original;
    return Boolean(s.version === 1 && s.phase === "tree" && s.status === "pending" && s.reason === "unsafe_source"
      && hash(s.privateState.signature) && !s.pending && !s.rounds.length && !local.pending && !local.control.pending && !local.recoveredRead
      && !t.stop_unconfirmed && !t.blocked.length && t.state === "running" && t.loop.phase === "planning_claimed"
      && t.loop.round === 1 && t.loop.unresolved_runs === 0 && t.loop.unresolved_model_calls === 0
      && parent.node_id === "root" && parent.execution_state === "succeeded" && parent.score > 0
      && job.kind === "planning" && job.root === true && job.round === 1 && job.choice === 0
      && job.parent.node_id === parent.node_id && job.parent.revision_id === parent.revision_id
      && job.failure === s.reason && job.retryable === false && !job.model && !job.answerPending
      && !job.intent && !job.pending && !job.next && !job.planBatch && !job.analysis_id
      && job.guidance === s.guidance_revision && Number.isFinite(job.expires_at)
      && validId(job.planning_id) && hash(job.context_digest) && hash(job.binding)
      && hold.reason === s.reason && !hold.pending_id && hold.planning_id === job.planning_id
      && hold.claim_request_id === job.claim_id && digest(hold.reservation) === digest(grant)
      && grant.call_index === 1 && grant.request_id === job.claim_id && grant.model_request_id === model.request_id
      && claim.request_id === job.claim_id && claim.outcome === "confirmed"
      && frame.kind === "planning" && frame.round === 1 && frame.call_index === 1
      && frame.planning_id === job.planning_id && frame.context_digest === job.context_digest
      && frame.reservation_id === job.claim_id && frame.claim_request_id === job.claim_id
      && frame.request_id === model.request_id && frame.parent_node_id === parent.node_id
      && frame.parent_revision_id === parent.revision_id && hash(frame.request_digest)
      && model.kind === "planning" && model.call_index === 1 && model.planning_id === job.planning_id
      && model.reservation_id === job.claim_id && model.outcome === "received" && hash(model.response_digest)
      && model.diagnostic?.http_status === 200 && model.diagnostic.http_kind === "success"
      && Number.isSafeInteger(model.tokens) && model.tokens > 0 && model.tokens === s.used.tokens
      && s.used.model_calls === 1 && s.used.tool_calls === s.requests.length - 1
      && read.name === "source_read" && sourceFile(read.args.path) && validId(read.args.repo_id)
      && validId(read.callId) && !Object.hasOwn(read, "ref") && !read.denied && !read.proof
      && one(s.privateState.seenCalls) === digest([undefined, job.planning_id, read.callId])
      && source.outcome === "received" && s.requests.indexOf(claim) < s.requests.indexOf(model)
      && s.requests.indexOf(model) < s.requests.indexOf(source)
      && new Set(s.requests.map(r => r.request_id)).size === s.requests.length
      && s.requests.every(r => validId(r.request_id) && !r.replay_of && (r === claim || r === model || r === source
        || (["task_status", "tree_status"].includes(r.name) && r.outcome === "received"))));
  } catch { return false; }
}

// Verify bytes, not a reserialized checkpoint. Only the host's first private
// task_status may attest a disposition. A digest alone never authorizes work.
export function matchesReceipt(file, state, receipt) {
  if (!record(receipt) || Object.keys(receipt).length !== 3 || receipt.version !== "api-received-recovery-v1"
    || receipt.disposition !== "charged" || !interruptedRead(state)) return false;
  const bytes = readFileSync(file);
  return createHash("sha256").update(bytes).digest("hex") === receipt.checkpoint_sha256
    && digest(JSON.parse(bytes)) === digest(state)
    && state.privateState.tree.jobs[0].expires_at * 1000 <= Date.now()
    && state.deadline > Date.now();
}

export function matchesTree(state, view) {
  const t = state.tree;
  const loop = view.loop;
  if (view.state !== "running" || view.nodes.size !== 1 || view.original.execution_state !== "succeeded"
    || view.original.score !== t.original.score || loop.unresolved_model_calls || loop.unresolved_runs
    || view.limits.model_calls !== t.limits.model_calls || view.limits.model_calls < 1) return false;
  return view.original.node_id === t.original.node_id && view.original.revision_id === t.original.revision_id
    && loop.round === 2 && loop.reason === "temporary" && (
    (loop.phase === "backoff" && view.cursor === t.cursor + 3)
    || (loop.phase === "planning_pending" && view.cursor === t.cursor + 4));
}

const version = "api-received-archive-v1";

function archiveCheck(s, a) {
  return digest([version, a.checkpoint_sha256, a.signature, a.job, a.unsettled,
    s.task_id, s.run_id, s.attempt_id, s.tree.tree_id, s.started_at, s.deadline, s.budget,
    s.requests.slice(0, a.request_count), s.tree.contexts[0]]);
}

export function archiveRead(s, checkpoint_sha256) {
  const local = s.privateState.tree;
  const archive = { version, checkpoint_sha256, signature: s.privateState.signature,
    job: local.jobs[0], unsettled: s.tree.unsettled[0], request_count: s.requests.length };
  archive.check = archiveCheck(s, archive);
  local.recoveredRead = archive;
  local.jobs = [];
  s.tree.unsettled = [];
}

export function archiveStatus(s, binding) {
  const no = { archived: false, before_claim: false };
  try {
    const local = s.privateState.tree;
    const a = local.recoveredRead;
    if (!record(binding) || Object.keys(binding).length !== 4 || binding.version !== version
      || a.version !== version || !hash(binding.checkpoint_sha256) || a.checkpoint_sha256 !== binding.checkpoint_sha256
      || !hash(binding.signature) || a.signature !== binding.signature || a.signature !== s.privateState.signature
      || a.job.planning_id !== binding.planning_id || a.job.failure !== "unsafe_source"
      || a.check !== archiveCheck(s, a) || local.jobs.some(j => j.planning_id === a.job.planning_id)
      || s.rounds.some(r => r.planning_id === a.job.planning_id)) return no;
    const before = ["running", "failed_retryable"].includes(s.status) && s.deadline > Date.now()
      && !local.jobs.length && !local.pending && !local.control.pending && !s.pending
      && !s.rounds.length && !s.tree.unsettled.length && s.used.model_calls === 1
      && s.requests.slice(a.request_count).every(r => ["task_status", "tree_status"].includes(r.name));
    return { archived: true, before_claim: before };
  } catch { return no; }
}

// An offline predicate only. No locks, network, writes, secrets or caller-
// supplied mutations. This process cannot apply the result of its own check.
if (process.argv[1] && existsSync(process.argv[1]) && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  const archived = process.argv[3] === "--archived";
  let result = archived ? { archived: false, before_claim: false } : { eligible: false };
  try {
    const dir = join(process.argv[2], "api-optimizer");
    const file = join(dir, "checkpoint.json");
    if (process.argv.length === (archived ? 4 : 3) && !existsSync(join(dir, "stop"))) {
      const state = JSON.parse(readFileSync(file));
      const proof = JSON.parse(readFileSync(0, "utf8"));
      result = archived ? archiveStatus(state, proof) : { eligible: matchesReceipt(file, state, proof) };
    }
  } catch { /* Invalid input is indistinguishable from ineligibility. */ }
  console.log(JSON.stringify(result));
}
