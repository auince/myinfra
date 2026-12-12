import { randomUUID } from "node:crypto";
import { setTimeout as delay } from "node:timers/promises";
import { resultFor, revise } from "./context.js";
import { observation } from "./mcp.js";
import { search } from "./pi.js";
import { digest, Fault, record, relative, requireThat, safeText, sourceFile } from "./policy.js";
import { Runtime } from "./runtime.js";
import { projectTree } from "./tree-context.js";
import { bound, frameFor, itemsFor, snapshot, submission, treeTools, version } from "./tree-wire.js";

const errors = new Set(["invalid_arguments", "unavailable", "conflict", "stale_revision",
  "invalid_evidence", "not_found", "stale_lease", "stopped", "busy"]);
const limits = new Set(["context_limit", "model_calls_limit", "tokens_limit", "wall_limit", "tool_calls_limit"]);

function live(job) {
  requireThat(job.root || job.expires_at * 1000 > Date.now(), "stale_lease");
}

class TreeClient extends Runtime {
  get local() { return this.state.privateState.tree; }
  get tree() { return this.state.tree; }

  allowed(name) {
    return this.tools.registry.has(name) && this.capabilities?.[name]?.available === true;
  }

  async authorize() {
    const data = await this.read("task_status");
    requireThat(["task_id", "run_id", "attempt_id"].every(k => data[k] === this.task[k]), "identity_mismatch");
    this.capabilities = data.capabilities;
    requireThat(["tree_status", "tree_propose", "tree_claim_analysis", "tree_submit_analysis"]
      .every(name => this.allowed(name)), "unavailable");
  }

  async view(wait = false) {
    const wait_ms = wait ? Math.min(1000, Math.floor(this.task.budget.timeout_ms / 2)) : 0;
    const view = snapshot(this, await this.read("tree_status", { cursor: this.tree.cursor, wait_ms }));
    const { original, best, cursor, state, limits } = view;
    if (this.tree.original) {
      requireThat(original.node_id === this.tree.original.node_id
        && original.revision_id === this.tree.original.revision_id, "stale_revision");
    }
    if (cursor >= this.tree.cursor) Object.assign(this.tree, { original, best, cursor, state, limits });
    return view;
  }

  // v1 has its own idempotency ledger, scoped to the bound actor. Tree writes
  // never use source request_status. A replay carries the exact saved intent.
  async mutate(owner, name, args = {}, replayId) {
    requireThat(this.allowed(name), "unavailable");
    const intent = owner.pending ?? { name, args: { ...args, request_id: replayId ?? randomUUID() } };
    requireThat(intent.name === name, "reconcile");
    this.tools.validate(name, intent.args);
    const entry = this.reserve(name, false);
    const prior = this.state.requests.find(r => r.request_id === intent.args.request_id);
    if (prior) entry.replay_of = prior.request_id;
    else entry.request_id = intent.args.request_id;
    owner.pending = intent;
    this.save();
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
    const request = owner.pending.args.request_id;
    if (claim === null && !job) {
      delete owner.pending;
      this.save();
      return null;
    }
    requireThat(record(claim) && typeof claim.node_id === "string" && typeof claim.analysis_id === "string"
      && /^[a-f0-9]{64}$/.test(claim.result_digest) && Number.isFinite(claim.expires_at), "invalid_claim");
    live(claim);
    const { node_id, analysis_id, result_digest, expires_at } = claim;
    if (job) {
      requireThat(job.node_id === node_id && job.analysis_id === analysis_id
        && job.result_digest === result_digest && job.expires_at === expires_at, "stale_lease");
    } else {
      requireThat(!this.local.jobs.some(j => j.node_id === node_id)
        && !this.state.rounds.some(r => r.node_id === node_id), "duplicate_claim");
      job = { node_id, analysis_id, result_digest, expires_at, claim_id: request, reads: [] };
      this.local.jobs.push(job);
    }
    delete owner.pending;
    this.save();
    return { job, claim };
  }

  async inspect(frame, action) {
    const { name, args, callId } = action;
    const revision_id = frame.base.revision_id;
    requireThat(this.allowed(name) && this.task.tree.repos?.includes(args.repo_id)
      && (name === "source_read" ? sourceFile(args.path) : name === "source_list"
        && (args.path === undefined || relative(args.path))), "invalid_source_request");
    const data = await this.read(name, { ...args, revision_id });
    requireThat((data.revision_id === undefined || data.revision_id === revision_id)
      && (data.repo_id === undefined || data.repo_id === args.repo_id), "receipt_mismatch");
    const output = resultFor(this.task, observation(name, data, this.key));
    if (action.ref) requireThat(output.ref === action.ref, "stale_revision");
    action.ref = output.ref;
    this.save();
    return { name, args, callId, output };
  }

  async submit(job) {
    live(job);
    const name = job.root ? "tree_propose" : "tree_submit_analysis";
    const result = await this.mutate(job, name, job.intent);
    const items = itemsFor(job, result);
    const entry = { number: this.state.rounds.length + 1, node_id: job.node_id,
      analysis_id: job.analysis_id, result_digest: job.result_digest, items,
      request_id: job.pending.args.request_id, decision: job.intent.analysis?.decision ?? "propose",
      evidence_ids: job.intent.analysis?.evidence_ids, guidance_revision: job.guidance };
    this.state.rounds.push(entry);
    delete job.pending;
    delete job.intent;
    if (job.root && items.every(item => item.status === "rejected")) {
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
    if (!job.root && !claim) ({ claim } = await this.claim(job));
    const fresh = async () => {
      live(job);
      await this.authorize();
      requireThat(job.reads.every(read => this.allowed(read.name)), "unavailable");
      const view = await this.view();
      requireThat(view.state === "running", "stopped");
      live(job);
      const frame = frameFor(this, view, claim);
      const binding = digest([frame.base, frame.current, frame.evidence_ids, frame.ancestors,
        frame.host?.policy_version, frame.host?.workload, frame.host?.rules]);
      requireThat(!job.binding || job.binding === binding, "stale_revision");
      job.binding = binding;
      revise(this);
      return frame;
    };
    let frame = await fresh();
    const pairs = [];
    // Rebuild only this path. No source result is trusted from a previous process.
    for (const action of job.reads) pairs.push(await this.inspect(frame, action));
    while (this.local.jobs.includes(job)) {
      if (job.intent && job.guidance !== this.state.guidance_revision) delete job.intent;
      if (!job.intent) {
        const session = this.session ?? search;
        await session({
          target: this.target, key: this.key, definitions: treeTools(this, job.root),
          prompt: { node_id: job.node_id },
          request: async (body, signal) => {
            frame = await fresh();
            requireThat(body.tools.every(tool => this.allowed(tool.name)), "unavailable");
            job.guidance = this.state.guidance_revision;
            const request = projectTree(this, job, frame, body, pairs);
            return this.request(request, signal, job);
          },
          act: async (name, args, callId) => {
            delete job.model;
            this.guard();
            live(job);
            const call = digest([job.node_id, job.analysis_id, callId]);
            const seen = this.state.privateState.seenCalls;
            requireThat(!seen.includes(call), "duplicate_call");
            seen.push(call);
            requireThat(!JSON.stringify(args).includes(this.key), "unsafe_context");
            if (["source_read", "source_list"].includes(name)) {
              requireThat(safeText(JSON.stringify(args), this.key), "invalid_source_request");
              const action = { name, args, callId };
              job.reads.push(action);
              this.save();
              const pair = await this.inspect(frame, action);
              pairs.push(pair);
              return { terminate: false, output: pair.output };
            }
            requireThat(name === (job.root ? "tree_propose" : "tree_submit_analysis"), "invalid_action");
            job.intent = submission(this, job, frame, args, job.reads.filter(r => r.name === "source_read").map(r => r.args));
            this.save();
            return { terminate: true, output: { prepared: true } };
          },
        });
      }
      requireThat(job.intent, "invalid_action");
      frame = await fresh();
      if (job.guidance !== this.state.guidance_revision) {
        delete job.intent;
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
        // A malformed answer was received. Its charge is known, even when
        // Pi refused it before dispatch. Never reissue it as a fresh call.
        if (job.model && s.requests.some(r => r.request_id === job.model && r.outcome === "received")) {
          delete job.model;
        }
        job.failure = code;
        job.retryable = error.retryable === true;
        if (job.pending || job.model || limits.has(code) || job.root || this.signal.aborted) failure ??= error;
        else this.tree.blocked.push({ node_id: job.node_id, reason: code });
        this.save();
      }).finally(() => active.delete(job));
      active.set(job, work);
    };
    try {
      await this.tools.open(this.task.mcp, () => this.options(), true);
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
      if (view.state === "running" && !p.started && !p.jobs.length) {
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
        if (["completed", "exhausted", "stopped"].includes(view.state)) {
          if (active.size) {
            await Promise.all(active.values());
            continue;
          }
          s.status = view.state === "stopped" ? "cancelled" : "stopped";
          s.reason = "tree_" + view.state;
          return;
        }
        if (active.size && p.jobs.some(j => j.root)) {
          await Promise.race(active.values());
          view = await this.view();
          continue;
        }
        const pending = [...view.nodes.values()].some(n => n.analysis_state === "pending");
        if (p.pending || (pending && view.limits.analyses > 0)) {
          // A just-launched session can still be preparing its first request.
          // Let it finish before spending the final allowance on another lease.
          if (active.size && s.used.model_calls + active.size >= s.budget.model_calls) {
            await Promise.race(active.values());
            continue;
          }
          requireThat(s.used.model_calls < s.budget.model_calls, "model_calls_limit");
          const next = await this.claim();
          if (next) launch(next.job, next.claim);
          view = await this.view(!next);
          continue;
        }
        if (!active.size && (p.jobs.some(j => j.failure) || [...view.nodes.values()].some(n =>
          n.execution_state === "unknown" || n.analysis_state === "unknown"))
          && ![...view.nodes.values()].some(n => ["running", "queued"].includes(n.execution_state))) {
          throw new Fault("reconcile");
        }
        // Do not block the stdio channel behind a long poll during a submission.
        if (active.size) await Promise.race([...active.values(), delay(100)]);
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

export async function runTree(options, mode) {
  const { state: s, task, journal } = options;
  s.phase = "tree";
  s.tree ??= { version, tree_id: task.tree.tree_id, cursor: 0, contexts: [], blocked: [] };
  const local = s.privateState.tree ??= { jobs: [], control: {} };
  const loop = new TreeClient(options);
  loop.mode = mode;
  try {
    if (local.jobs.some(j => j.model)) throw new Fault("unknown_model");
    for (const job of local.jobs) {
      if (job.pending || job.retryable || job.failure === "cancelled") delete job.failure;
    }
    await loop.drive();
  } catch (error) {
    const reason = error instanceof Fault ? error.code : "infra_error";
    if (journal.stopping() || options.signal.aborted || limits.has(reason)) await loop.stopHost();
    const unknown = local.jobs.some(j => j.model);
    const pending = local.pending || local.control.pending || local.jobs.some(j => j.pending);
    s.reason = unknown ? "unknown_model" : reason;
    if (unknown || pending || reason === "reconcile" || s.tree.stop_unconfirmed) s.status = "reconciliation_required";
    else if (limits.has(reason)) s.status = "stopped";
    else if (reason === "cancelled" || reason === "stopped") s.status = "cancelled";
    else if (error.retryable || reason === "infra_error") s.status = "failed_retryable";
    else s.status = "pending";
  }
  journal.save(s);
}
