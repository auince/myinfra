import { randomUUID } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import { resultFor, revise } from "./context.js";
import { failedIntent, hash, reserveNext, selectParent } from "./continuous.js";
import { archiveRead, matchesReceipt, matchesTree } from "./received-recovery.js";
import { observation } from "./mcp.js";
import { search } from "./pi.js";
import { digest, Fault, record, relative, requireThat, safeText, sourceFile } from "./policy.js";
import { Runtime } from "./runtime.js";
import { commitPlans, extractPlans, stagePlans } from "./proposal-plan.js";
import { projectTree } from "./tree-context.js";
import { bound, frameFor, identifier, itemsFor, snapshot, submission, treeTools, version } from "./tree-wire.js";

const errors = new Set(["invalid_arguments", "unavailable", "conflict", "stale_revision",
  "invalid_evidence", "not_found", "stale_lease", "stopped", "busy"]);
const limits = new Set(["context_limit", "model_calls_limit", "tokens_limit", "wall_limit", "tool_calls_limit"]);

function hostUnresolved({ loop }) {
  return loop?.phase === "reconcile" || loop?.unresolved_runs || loop?.unresolved_model_calls;
}

function live(job) {
  requireThat((job.root && !job.kind) || job.expires_at * 1000 > Date.now(), "stale_lease");
}

function readProof(job, frame, action) {
  return digest([job.planning_id ?? job.analysis_id, frame.base.node_id, frame.base.revision_id,
    action.args.repo_id, action.args.path, action.callId, action.ref]);
}

function verifiedReads(job, frame) {
  return job.reads.filter(a => a.name === "source_read" && !a.denied && hash(a.ref)
    && (!job.kind || a.proof === readProof(job, frame, a))).map(a => a.args);
}

class TreeClient extends Runtime {
  get local() { return this.state.privateState.tree; }
  get tree() { return this.state.tree; }
  get continuous() { return this.task.tree.continuous; }

  // The service owns the backoff deadline. A timer never creates work.
  async pause(ms) {
    this.guard();
    if (ms > 0) {
      try { await delay(Math.min(this.remaining(), ms), undefined, { signal: this.signal }); }
      catch { throw new Fault("cancelled"); }
    }
    this.guard();
  }

  allowed(name) {
    return this.tools.registry.has(name) && this.capabilities?.[name]?.available === true;
  }

  async authorize() {
    const data = await this.read("task_status");
    requireThat(!Object.hasOwn(data, "received_recovery"), "recovery_rejected");
    this.checkAccess(data);
  }

  checkAccess(data) {
    requireThat(["task_id", "run_id", "attempt_id"].every(k => data[k] === this.task[k]), "identity_mismatch");
    this.capabilities = data.capabilities;
    requireThat(["tree_status", "tree_propose", "tree_claim_analysis", "tree_submit_analysis"]
      .every(name => this.allowed(name)), "unavailable");
    if (this.continuous && !Object.keys(this.task.tree.configs ?? {}).length) {
      requireThat(this.allowed("source_read"), "unavailable");
    }
  }

  async view(wait = false) {
    const wait_ms = wait ? Math.min(this.continuous ? 5000 : 1000,
      Math.max(0, this.remaining() - 100), Math.floor(this.task.budget.timeout_ms / 2)) : 0;
    const cursorAtRead = this.tree.cursor;
    const view = snapshot(this, await this.read("tree_status", { cursor: cursorAtRead, wait_ms }));
    requireThat(view.cursor >= cursorAtRead, "stale_revision");
    const { original, best, cursor, state, limits } = view;
    if (this.tree.original) {
      requireThat(original.node_id === this.tree.original.node_id
        && original.revision_id === this.tree.original.revision_id, "stale_revision");
    }
    if (cursor >= this.tree.cursor) Object.assign(this.tree, { original, best, cursor, state, limits, loop: view.loop });
    return view;
  }

  // v1 has its own idempotency ledger, scoped to the bound actor. Tree writes
  // never use source request_status. A replay carries the exact saved intent.
  async mutate(owner, name, args = {}, replayId) {
    for (let attempt = 0; ; attempt++) {
      try { return await this.writeOnce(owner, name, args, replayId); }
      catch (error) {
        if (!this.continuous || error.code !== "busy" || attempt >= 2) throw error;
        await this.pause(100 * 2 ** attempt);
      }
    }
  }

  async writeOnce(owner, name, args, replayId) {
    requireThat(this.allowed(name), "unavailable");
    const intent = owner.pending ?? { name, args: { ...args, request_id: replayId ?? randomUUID() } };
    requireThat(intent.name === name, "reconcile");
    this.tools.validate(name, intent.args);
    const prior = this.state.requests.find(r => r.request_id === intent.args.request_id);
    const entry = this.reserve(name, false, undefined, { owner, intent, prior });
    let reply;
    try {
      reply = await this.tools.call(name, intent.args, this.options());
    } catch {
      throw new Fault("unknown_write");
    }
    if (!reply.ok) {
      const code = errors.has(reply.error?.code) ? reply.error.code : "tool_failed";
      this.settle(entry, code);
      if (code !== "busy") delete owner.pending;
      throw new Fault(code, code === "busy");
    }
    const result = bound(this, this.checkResult(reply.data, intent.args.request_id));
    this.settle(entry, "confirmed");
    if (prior?.outcome === "sent") this.settle(prior, "confirmed");
    return result;
  }

  async claim(job) {
    const owner = job ?? this.local;
    const data = await this.mutate(owner, "tree_claim_analysis", {}, job?.claim_id);
    const { claim } = data;
    requireThat(data.continuation === undefined, "invalid_claim");
    const request = owner.pending.args.request_id;
    if (claim === null && !job) {
      delete owner.pending;
      this.save();
      return null;
    }
    requireThat(record(claim) && Number.isFinite(claim.expires_at)
      && (this.continuous ? ["analysis", "planning"].includes(claim.kind) : claim.kind === undefined),
    "invalid_claim");
    live(claim);
    const { kind, expires_at } = claim;
    const planning = kind === "planning";
    const binding = planning
      ? { planning_id: identifier(claim.planning_id), context_digest: claim.context_digest, round: claim.round }
      : { node_id: identifier(claim.node_id), analysis_id: identifier(claim.analysis_id),
        result_digest: claim.result_digest };
    requireThat(planning ? hash(claim.context_digest) && Number.isSafeInteger(claim.round) && claim.round > 0
      : hash(claim.result_digest), "invalid_claim");
    if (job) {
      requireThat(job.kind === kind && job.expires_at === expires_at
        && Object.entries(binding).every(([k, v]) => job[k] === v), "stale_lease");
    } else {
      const key = planning ? "planning_id" : kind ? "analysis_id" : "node_id";
      requireThat(!(planning && this.local.recoveredRead?.job.planning_id === binding[key])
        && !this.local.jobs.some(j => j[key] === binding[key])
        && !this.state.rounds.some(r => r[key] === binding[key]), "duplicate_claim");
      job = { ...binding, kind, root: planning, expires_at, claim_id: request, reads: [],
        ...(kind && { reservations: [{ request_id: request, call_index: 1 }] }) };
      this.local.jobs.push(job);
    }
    delete owner.pending;
    this.save();
    return { job, claim };
  }

  async inspect(job, frame, action) {
    const { name, args, callId } = action;
    const revision_id = frame.base.revision_id;
    requireThat(this.allowed(name) && this.task.tree.repos?.includes(args.repo_id)
      && (name === "source_read" ? sourceFile(args.path) : name === "source_list"
        && (args.path === undefined || relative(args.path))), "invalid_source_request");
    live(job);
    const continue_id = job.planning_id ?? job.analysis_id;
    const denied = () => ({ name, args, callId, output: { ok: false, error: { code: "unsafe_source" } } });
    if (action.denied) {
      requireThat(job.kind && name === "source_read" && !action.ref && !action.proof, "invalid_receipt");
      return denied();
    }
    if (action.proof) requireThat(action.proof === readProof(job, frame, action), "stale_revision");
    const { parent_index, ...query } = args;
    const data = await this.read(name, { ...query, revision_id, ...(job.kind && { continue_id }) });
    if (job.kind) requireThat(data.continue_id === continue_id && data.revision_id === revision_id
      && data.repo_id === args.repo_id, "receipt_mismatch");
    requireThat((data.revision_id === undefined || data.revision_id === revision_id)
      && (data.repo_id === undefined || data.repo_id === args.repo_id), "receipt_mismatch");
    let output;
    try {
      output = resultFor(this.task, observation(name, data, this.key));
    } catch (error) {
      if (!job.kind || name !== "source_read" || typeof data.content !== "string"
        || !(error instanceof Fault) || error.code !== "unsafe_source" || action.ref) throw error;
      action.denied = true;
      this.save();
      return denied();
    }
    if (action.ref) requireThat(output.ref === action.ref, "stale_revision");
    action.ref = output.ref;
    if (job.kind && name === "source_read") action.proof = readProof(job, frame, action);
    this.save();
    return { name, args, callId, output };
  }

  async submit(job) {
    live(job);
    const name = job.root ? "tree_propose" : "tree_submit_analysis";
    if (job.reservations?.length > 1) job.intent.call_index = job.reservations.at(-1).call_index;
    const result = await this.mutate(job, name, job.intent);
    const items = itemsFor(job, result);
    const entry = { number: this.state.rounds.length + 1, node_id: job.node_id,
      analysis_id: job.analysis_id, result_digest: job.result_digest, items,
      ...(job.kind && { kind: job.kind, planning_id: job.planning_id, context_digest: job.context_digest,
        round: job.round, outcome: job.intent.outcome ?? "analyzed", reservations: job.reservations,
        claim_request_id: job.claim_id, parent_node_id: job.parent?.node_id,
        parent_revision_id: job.parent?.revision_id }),
      request_id: job.pending.args.request_id, decision: job.intent.analysis?.decision ?? job.intent.outcome ?? "propose",
      evidence_ids: job.intent.analysis?.evidence_ids, guidance_revision: job.guidance };
    this.state.rounds.push(entry);
    if (job.kind) commitPlans(this.state, job, entry);
    delete job.pending;
    delete job.intent;
    if (job.root && !job.kind && items.every(item => item.status === "rejected")) {
      job.rejections = items;
      requireThat(++job.batches < this.task.budget.rounds, "proposals_rejected");
    } else {
      this.local.jobs = this.local.jobs.filter(j => j !== job);
      this.local.started = true;
    }
    this.save();
  }

  async analyze(job, claim) {
    if (job.pending && job.pending.name !== "tree_claim_analysis") {
      // This mutation may already have been accepted. Never infer its outcome
      // from a later best revision or silently replan under another request ID.
      requireThat(job.guidance === this.state.guidance_revision, "reconcile");
      return this.submit(job);
    }
    if (job.next?.pending) await reserveNext(this, job);
    if ((!job.root || job.kind) && !claim) ({ claim } = await this.claim(job));
    const fresh = async (beforeRequest = false) => {
      live(job);
      await this.authorize();
      requireThat(job.reads.every(read => this.allowed(read.name)), "unavailable");
      const view = await this.view();
      if (beforeRequest && hostUnresolved(view)) throw new Fault("reconcile");
      requireThat(view.state === "running", "stopped");
      live(job);
      revise(this);
      const frame = frameFor(this, view, claim, job.choice);
      const binding = digest([frame.parents ?? [frame.base, frame.current, frame.evidence_ids, frame.ancestors],
        frame.host?.policy_version, frame.host?.workload, frame.host?.rules, frame.history, frame.feedback]);
      requireThat(!job.binding || job.binding === binding, "stale_revision");
      job.binding = binding;
      if (!job.planning_id || frame.base.node_id) job.parent = frame.base;
      return frame;
    };
    let frame;
    const pairs = [];
    // Rebuild only this path. No source result is trusted from a previous process.
    if (job.reads.length) frame = await fresh();
    for (const action of job.reads) pairs.push(await this.inspect(job, frame, action));
    while (this.local.jobs.includes(job)) {
      if (job.intent && job.guidance !== this.state.guidance_revision) delete job.intent;
      if (!job.intent) {
        delete job.planBatch;
        let batch;
        const session = this.session ?? search;
        try {
          await session({
            target: this.target, key: this.key, definitions: treeTools(this, job.root),
            prompt: { node_id: job.node_id },
            request: async (body, signal) => {
              if (job.kind) {
                live(job);
                requireThat(this.state.used.model_calls < this.state.budget.model_calls, "model_calls_limit");
                if (job.reservations.at(-1).model_request_id) await fresh(true);
                await reserveNext(this, job);
              }
              frame = await fresh(true);
              requireThat(body.tools.every(tool => this.allowed(tool.name)), "unavailable");
              job.guidance = this.state.guidance_revision;
              const request = projectTree(this, job, frame, body, pairs);
              const result = await this.request(request, signal, job);
              if (job.kind && (result == null || (Array.isArray(result.output) && !result.output.length))) {
                throw new Fault("empty_response");
              }
              if (!job.kind) return result;
              const extracted = extractPlans(result);
              batch = extracted.batch;
              return extracted.response;
            },
            act: async (name, args, callId) => {
              delete job.model;
              this.guard();
              live(job);
              const call = digest([job.node_id, job.analysis_id ?? job.planning_id, callId]);
              const seen = this.state.privateState.seenCalls;
              requireThat(!seen.includes(call), "duplicate_call");
              seen.push(call);
              selectParent(job, frame, args.parent_index);
              requireThat(!JSON.stringify(args).includes(this.key), "unsafe_context");
              if (["source_read", "source_list"].includes(name)) {
                requireThat(safeText(JSON.stringify(args), this.key), "invalid_source_request");
                const action = { name, args, callId };
                delete job.answerPending;
                job.reads.push(action);
                this.save();
                const pair = await this.inspect(job, frame, action);
                pairs.push(pair);
                return { terminate: false, output: pair.output };
              }
              requireThat(name === (job.root ? "tree_propose" : "tree_submit_analysis"), "invalid_action");
              job.intent = submission(this, job, frame, args, verifiedReads(job, frame));
              if (job.kind) stagePlans(this.state, job, batch, name, args, callId);
              delete job.answerPending;
              this.save();
              return { terminate: true, output: { prepared: true } };
            },
          });
        } catch (error) {
          if (!job.kind || !frame) throw error;
          delete job.planBatch;
          job.intent = failedIntent(this, job, frame, error);
          delete job.answerPending;
          delete job.model;
          this.save();
        }
      }
      requireThat(job.intent, "invalid_action");
      frame = await fresh();
      if (job.guidance !== this.state.guidance_revision) {
        delete job.intent;
        delete job.planBatch;
        this.save();
        continue;
      }
      await this.submit(job);
    }
  }

  // Only model sessions are concurrent here. The host owns the experiment
  // queue, execution, result sealing, lease renewal, ranking and accounting.
  async drive() {
    const s = this.state;
    const p = this.local;
    const width = this.task.tree.analysis_concurrency ?? 2;
    const active = new Map();
    const abort = new AbortController();
    this.signal = AbortSignal.any([this.signal, abort.signal]);
    let failure;
    const launch = (job, claim) => {
      const work = this.analyze(job, claim).catch(error => {
        const code = error instanceof Fault ? error.code : "analysis_failed";
        if (code === "continuation_denied") return;
        // A malformed answer was received. Its charge is known, even when
        // Pi refused it before dispatch. Never reissue it as a fresh call.
        if (job.model && s.requests.some(r => r.request_id === job.model && r.outcome === "received")) {
          delete job.model;
        }
        job.failure = code;
        job.retryable = error.retryable === true;
        if (job.pending || job.next?.pending || job.model || limits.has(code) || job.root
          || this.signal.aborted || (job.kind && ["unavailable", "stopped", "provider_rejected"].includes(code))) {
          failure ??= error;
        }
        else this.tree.blocked.push({ node_id: job.node_id, reason: code });
        this.save();
      }).finally(() => active.delete(job));
      active.set(job, work);
    };
    try {
      if (!this.preopened) await this.tools.open(this.task.mcp, () => this.options(), true);
      await this.authorize();
      revise(this);
      let view = await this.view();
      if (p.control.pending || (view.state === "stopped" && this.mode === "resume"
        && p.paused && this.allowed("tree_control"))) {
        await this.mutate(p.control, "tree_control", { action: "resume" });
        delete p.control.pending;
        delete p.paused;
        this.save();
        view = await this.view();
      }
      if (!this.continuous && view.state === "running" && !p.started && !p.jobs.length) {
        if (view.nodes.size === 1) {
          p.jobs.push({ root: true, node_id: view.original.node_id, reads: [], batches: 0 });
          this.save();
        } else p.started = true;
      }
      while (true) {
        this.guard();
        if (failure) {
          await Promise.all(active.values());
          throw failure;
        }
        if (active.size >= width) {
          await Promise.race(active.values());
          continue;
        }
        const saved = p.jobs.find(j => !active.has(j) && !j.failure);
        if (saved && (saved.pending || view.state === "running")) {
          launch(saved);
          continue;
        }
        if (!p.pending && !active.size && hostUnresolved(view)) throw new Fault("reconcile");
        if (["completed", "exhausted", "stopped"].includes(view.state)) {
          if (active.size) {
            await Promise.all(active.values());
            continue;
          }
          s.status = view.state === "stopped" ? "cancelled" : "stopped";
          s.reason = "tree_" + (view.loop?.reason ?? view.state);
          return;
        }
        if (active.size && p.jobs.some(j => j.root)) {
          await Promise.race(active.values());
          view = await this.view();
          continue;
        }
        const pending = [...view.nodes.values()].some(n => n.analysis_state === "pending");
        // A single analysis can be in backoff while another is ready.
        // Probe each changed snapshot at most once, then respect retry_at.
        const backingOff = view.loop?.phase === "backoff";
        if (backingOff && !p.pending && (!pending || p.probed === view.cursor)) {
          this.save();
          await this.pause(Math.min(1000, Math.max(25, Math.ceil(view.loop.retry_at * 1000 - Date.now()))));
          view = await this.view();
          continue;
        }
        const available = view.loop ? view.original.execution_state === "succeeded" && view.original.score > 0
          && (view.loop.phase === "planning_pending"
          || ((view.loop.phase === "working" || backingOff) && pending)) && view.limits.model_calls > 0 : pending;
        if (p.pending || (available && view.limits.analyses > 0)) {
          // A just-launched session can still be preparing its first request.
          // Let it finish before spending the final allowance on another lease.
          const preparing = [...active.keys()].filter(j => !j.reservations?.at(-1)?.model_request_id).length;
          if (active.size && s.used.model_calls + preparing >= s.budget.model_calls) {
            await Promise.race(active.values());
            continue;
          }
          requireThat(s.used.model_calls < s.budget.model_calls, "model_calls_limit");
          if (backingOff) p.probed = view.cursor;
          const next = await this.claim();
          if (next) launch(next.job, next.claim);
          view = await this.view(!next && !active.size && !backingOff);
          continue;
        }
        if (!active.size && (p.jobs.some(j => j.failure) || [...view.nodes.values()].some(n =>
          n.execution_state === "unknown" || n.analysis_state === "unknown"))
          && ![...view.nodes.values()].some(n => ["running", "queued"].includes(n.execution_state))) {
          throw new Fault("reconcile");
        }
        // Do not block the stdio channel behind a long poll during a submission.
        if (active.size) {
          const executing = [...view.nodes.values()].some(n => ["running", "queued"].includes(n.execution_state));
          if (this.continuous && !executing) await Promise.race(active.values());
          else await Promise.race([...active.values(), delay(this.continuous ? 1000 : 100)]);
        }
        view = await this.view(!active.size);
      }
    } finally {
      abort.abort();
      await Promise.allSettled(active.values());
    }
  }

  async stopHost() {
    if (!this.allowed("tree_control") || this.state.used.tool_calls >= this.state.budget.tool_calls) return;
    const args = { action: "stop", request_id: randomUUID() };
    this.state.used.tool_calls++;
    const entry = { name: "tree_control", request_id: args.request_id, outcome: "sent" };
    this.state.requests.push(entry);
    this.save();
    try {
      const response = await this.tools.call("tree_control", args, { timeout: 3000, signal: AbortSignal.timeout(3000) });
      requireThat(response.ok && bound(this, response.data).state === "stopped");
      this.tree.state = "stopped";
      this.local.paused = true;
      entry.outcome = "confirmed";
    } catch { this.tree.stop_unconfirmed = true; }
  }
}

// A rejected transport has a local outcome but no host settlement. Check
// the receipt too, in case a checkpoint preceded the job's failure marker.
function unresolvedModel(jobs, requests) {
  if (jobs.some(j => j.model)) return "unknown_model";
  for (const job of jobs) {
    const id = job.reservations?.at(-1)?.model_request_id;
    if (id && requests.some(r => r.request_id === id && r.outcome === "provider_rejected")) {
      return "provider_rejected";
    }
  }
}

// No durable mutation until authorization, original bytes and the independent
// live view all agree. Account for the successful preflight reads at commit.
export async function recoverRead(options) {
  const { journal, state } = options;
  const loop = new TreeClient(options);
  try {
    loop.guard();
    requireThat(state.privateState.tree.jobs[0].expires_at * 1000 <= Date.now()
      && state.used.tool_calls + 2 <= state.budget.tool_calls && state.used.model_calls < state.budget.model_calls
      && !journal.changes(state.guidance_revision).length, "recovery_rejected");
    await loop.tools.open(loop.task.mcp, () => loop.options(), true);
    const status = await loop.tools.call("task_status", {}, loop.options());
    requireThat(status.ok === true, "recovery_rejected");
    loop.checkAccess(loop.checkResult(status.data));
    const receipt = status.data.received_recovery;
    requireThat(matchesReceipt(journal.file, state, receipt), "recovery_rejected");
    const tree = await loop.tools.call("tree_status", { cursor: state.tree.cursor, wait_ms: 0 }, loop.options());
    requireThat(tree.ok === true && !Object.hasOwn(tree.data, "received_recovery"), "recovery_rejected");
    const view = snapshot(loop, loop.checkResult(tree.data));
    requireThat(matchesTree(state, view), "recovery_rejected");
    loop.guard();
    const job = loop.local.jobs[0];
    requireThat(loop.allowed("source_read") && loop.task.tree.repos?.includes(job.reads[0].args.repo_id)
      && !journal.changes(state.guidance_revision).length && matchesReceipt(journal.file, state, receipt),
    "recovery_rejected");
    const copy = structuredClone(state);
    archiveRead(copy, receipt.checkpoint_sha256);
    for (const name of ["task_status", "tree_status"]) {
      copy.requests.push({ name, request_id: randomUUID(), round: 0, outcome: "received" });
      copy.used.tool_calls++;
    }
    Object.assign(copy.tree, { cursor: view.cursor, loop: view.loop, limits: view.limits });
    return copy;
  } catch {
    await loop.tools.close();
    throw new Fault("recovery_rejected");
  }
}

export async function runTree(options, mode) {
  const { state: s, task, journal } = options;
  s.phase = "tree";
  s.tree ??= { version, tree_id: task.tree.tree_id, cursor: 0, contexts: [], blocked: [] };
  const local = s.privateState.tree ??= { jobs: [], control: {} };
  const loop = new TreeClient(options);
  loop.mode = mode;
  loop.preopened = options.preopened;
  try {
    const blocked = unresolvedModel(local.jobs, s.requests);
    if (blocked) throw new Fault(blocked);
    for (const job of local.jobs) {
      if (job.pending || job.next?.pending || job.retryable || job.failure === "cancelled") delete job.failure;
    }
    await loop.drive();
  } catch (error) {
    const reason = error instanceof Fault ? error.code : "infra_error";
    if (journal.stopping() || options.signal.aborted || limits.has(reason)) await loop.stopHost();
    const blocked = unresolvedModel(local.jobs, s.requests);
    const pending = local.pending || local.control.pending || local.jobs.some(j => j.pending || j.next?.pending);
    s.reason = blocked ?? reason;
    if (blocked || pending || reason === "reconcile" || s.tree.stop_unconfirmed) s.status = "reconciliation_required";
    else if (limits.has(reason)) s.status = "stopped";
    else if (reason === "cancelled" || reason === "stopped") s.status = "cancelled";
    else if (error.retryable || reason === "infra_error") s.status = "failed_retryable";
    else s.status = "pending";
  }
  if (task.tree.continuous) {
    s.tree.unsettled = local.jobs.map(j => ({ planning_id: j.planning_id, analysis_id: j.analysis_id,
      claim_request_id: j.claim_id, reservation: j.reservations.at(-1), pending_id:
        j.pending?.args.request_id ?? j.next?.pending?.args.request_id, reason: j.failure ?? s.reason }));
  }
  journal.save(s);
}
