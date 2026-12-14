import { randomUUID } from "node:crypto";
import { digest, Fault, record, requireThat, snapshot } from "./policy.js";
import { post } from "./responses.js";

const safeErrors = new Set(["unavailable", "build_failed", "verify_failed", "incorrect",
  "invalid_patch", "sandbox_violation", "judge_rejected", "rate_limited", "quota_exhausted",
  "infra_error", "timeout", "revision_conflict", "request_conflict", "no_benefit"]);
const transient = new Set(["rate_limited", "quota_exhausted", "infra_error"]);

export function toolError(error) {
  const code = safeErrors.has(error?.code) ? error.code : "tool_failed";
  return new Fault(code, transient.has(code) && error.retryable === true);
}

export function initial(task, target) {
  const { task_id, run_id, attempt_id, workload_id, budget } = task;
  const now = Date.now();
  // Conservative reservation bound only. The site must independently enforce
  // allocation and termination, including jobs that outlive this process.
  const cardMs = task.allocation
    ? Math.floor(1000 * task.allocation.card_seconds / task.allocation.cards) : Infinity;
  return {
    version: 1, task_id, run_id, attempt_id, workload_id, budget,
    goal_digest: digest(task.goal), started_at: now, deadline: now + Math.min(budget.wall_ms, cardMs),
    allocation: task.allocation ?? null,
    status: "running", phase: "initial", reason: null,
    final_review: "pending", real_path: "pending", accepted: false,
    used: { model_calls: 0, tool_calls: 0, tokens: 0 }, no_gain: 0,
    original: null, current: null, best: null, rounds: [], requests: [], pending: null,
    compactions: 0, guidance_revision: 0, plan_revision: 0,
    privateState: { signature: digest([task, target]), reads: [], pairs: [], compacted: [],
      skillIndex: [], loaded: [], notes: [], seenCalls: [] },
  };
}

export class Runtime {
  constructor({ task, target, key, tools, journal, state, signal, send = post, session }) {
    Object.assign(this, { task, target, key, tools, journal, state, signal, send, session });
  }

  checkResult(data, requestId) {
    requireThat(record(data) && !JSON.stringify(data).includes(this.key), "invalid_receipt");
    for (const k of ["task_id", "run_id", "attempt_id"]) {
      requireThat(data[k] === undefined || data[k] === this.state[k], "identity_mismatch");
    }
    if (requestId && data.request_id !== undefined) {
      requireThat(data.request_id === requestId, "receipt_mismatch");
    }
    return data;
  }

  save() { this.journal.save(this.state); }

  remaining() {
    const s = this.state;
    return Math.min(s.deadline, s.round_deadline ?? Infinity) - Date.now();
  }

  guard() {
    if (this.signal.aborted || this.journal.stopping()) throw new Fault("cancelled");
    if (this.remaining() <= 0) throw new Fault("wall_limit");
  }

  options(signal) {
    this.guard();
    const timeout = Math.max(1, Math.min(this.remaining(), this.task.budget.timeout_ms));
    const signals = [this.signal, AbortSignal.timeout(timeout)];
    if (signal) signals.push(signal);
    return { signal: AbortSignal.any(signals), timeout, maxTotalTimeout: timeout };
  }

  reserve(name, tracked, branch, write) {
    this.guard();
    const s = this.state;
    const kind = name === "responses" ? "model_calls" : "tool_calls";
    requireThat(s.used[kind] < s.budget[kind], kind + "_limit");
    s.used[kind]++;
    const entry = { name, request_id: randomUUID(), round: s.rounds.length, outcome: "sent" };
    if (write) {
      if (write.prior) entry.replay_of = write.prior.request_id;
      else entry.request_id = write.intent.args.request_id;
      write.owner.pending = write.intent;
    }
    if (branch) {
      requireThat(!branch.model, "unknown_model");
      if (branch.kind) {
        const grant = branch.reservations.at(-1);
        requireThat(!grant.model_request_id, "duplicate_transport");
        grant.model_request_id = entry.request_id;
        Object.assign(entry, { kind: branch.kind, planning_id: branch.planning_id,
          analysis_id: branch.analysis_id, call_index: grant.call_index, reservation_id: grant.request_id });
      }
      branch.model = entry.request_id;
      entry.node_id = branch.node_id;
      s.tree.contexts.at(-1).request_id = entry.request_id;
    }
    s.requests.push(entry);
    if (tracked) {
      requireThat(!s.pending, "reconcile");
      s.pending = entry;
    }
    this.save();
    return entry;
  }

  settle(entry, outcome) {
    entry.outcome = outcome;
    if (this.state.pending?.request_id === entry.request_id) this.state.pending = null;
  }

  async read(name, args = {}) {
    this.tools.validate(name, args);
    const entry = this.reserve(name, false);
    const options = this.options();
    let result;
    try {
      result = await this.tools.call(name, args, options);
    } catch {
      this.guard();
      throw new Fault(options.signal.aborted ? "read_timeout" : "infra_error", true);
    }
    this.settle(entry, result.ok ? "received" : "error");
    if (!result.ok) throw toolError(result.error);
    return this.checkResult(result.data);
  }

  async connect() {
    await this.tools.open(this.task.mcp, () => this.options());
    const s = this.state;
    const task = await this.read("task_status");
    requireThat(["task_id", "run_id", "attempt_id"].every(k => task[k] === s[k]), "identity_mismatch");
    if (record(task.capabilities)) {
      this.disabled = new Set(Object.entries(task.capabilities).filter(([, value]) =>
        value === false || value?.available === false).map(([name]) => name));
      for (const name of ["source_status", "source_list", "source_read", "source_apply", "source_rollback", "env_build", "env_verify",
        "profile_run", "check_run", "bench_run", "compare_runs"]) {
        requireThat(!this.disabled.has(name), "unavailable");
      }
    }
    requireThat(!task.progress?.unresolved, "reconcile");
    const live = snapshot(await this.read("source_status"));
    if (task.revision_id) requireThat(live.revision_id === task.revision_id, "revision_conflict");
    if (s.pending) {
      // v1 doesn't require durable receipts in task_status. A changed HEAD alone
      // proves neither authorship nor the result of a particular write.
      const { request_id, name } = s.pending;
      let receipt = task.progress?.receipts?.[request_id];
      if (this.tools.registry.has("request_status")) {
        requireThat(!this.disabled?.has("request_status"), "reconcile");
        const result = await this.read("request_status", { request_id });
        receipt = { request_id, tool: result.tool, result: result.receipt };
      }
      requireThat(name !== "responses" && receipt?.request_id === request_id
        && receipt.tool === name && receipt.result?.ok === true && record(receipt.result.data), "reconcile");
      this.recovered = receipt;
      if (name === "source_apply" || name === "source_rollback") {
        requireThat(digest(snapshot(receipt.result.data)) === digest(live), "reconcile");
        return;
      }
    }
    if (s.current) {
      requireThat(digest(snapshot(s.current)) === digest(live), "revision_conflict");
    } else {
      requireThat(!["running", "completed", "succeeded"].includes(task.progress?.status)
        && !task.progress?.requests?.length && !(task.progress?.requests > 0), "reconcile");
      s.current = live;
      s.phase = "baseline_build";
      this.save();
    }
  }

  // Only the controller creates write ids. Keep the marker until the caller
  // has validated the receipt and advanced the phase in the same checkpoint.
  async write(name, args) {
    if (this.recovered) {
      requireThat(this.recovered.tool === name, "reconcile");
      const result = this.recovered.result;
      this.recovered = null;
      return this.checkResult(result.data, this.state.pending.request_id);
    }
    const entry = this.reserve(name, true);
    const input = { ...args, request_id: entry.request_id };
    let options;
    try {
      this.tools.validate(name, input);
      options = this.options();
    } catch (error) {
      this.settle(entry, "not_sent");
      throw error;
    }
    let result;
    try {
      result = await this.tools.call(name, input, options);
    } catch {
      this.guard();
      throw new Fault(options.signal.aborted ? "write_timeout" : "unknown_write");
    }
    if (!result.ok) {
      const failure = toolError(result.error);
      if (!["request_conflict", "revision_conflict", "timeout"].includes(failure.code)) {
        this.settle(entry, failure.code);
      }
      throw failure;
    }
    return this.checkResult(result.data, entry.request_id);
  }

  settleReceipt(outcome) {
    // After a restart pending and the request log are separate JSON objects.
    const s = this.state;
    const entry = s.requests.find(r => r.request_id === s.pending?.request_id);
    requireThat(entry && entry.name !== "responses", "reconcile");
    this.settle(entry, outcome);
  }

  commitReceipt() {
    this.settleReceipt("confirmed");
    this.save();
  }

  async request(body, signal, branch) {
    const s = this.state;
    // Reserve input bytes plus framing and the maximum generated tokens. The
    // provider's token accounting wins when present, otherwise keep the reserve.
    const input = Buffer.byteLength(JSON.stringify(body)) + 512;
    const output = Math.min(body.max_output_tokens ?? s.budget.output_tokens,
      s.budget.output_tokens, s.budget.tokens - s.used.tokens - input);
    requireThat(output >= 16 && input + output <= 128000, "tokens_limit");
    requireThat(!JSON.stringify(body).includes(this.key), "unsafe_context");
    const options = this.options(signal);
    // Concurrent analyses share the same synchronous reservation and journal.
    // Keep each paid marker until its validated action is checkpointed.
    const entry = this.reserve("responses", !branch, branch);
    s.used.tokens += input + output;
    entry.reserved_tokens = input + output;
    this.save();
    let response;
    try {
      const observe = this.send === post ? diagnostic => {
        entry.diagnostic = diagnostic;
        this.save();
      } : undefined;
      response = await this.send(this.target, this.key, { ...body, max_output_tokens: output },
        options.signal, entry.request_id, Boolean(branch?.kind), observe);
    } catch (error) {
      if (error instanceof Fault && ["rate_limited", "provider_rejected"].includes(error.code)) {
        this.settle(entry, error.code);
        if (branch) delete branch.model;
        throw error;
      }
      this.guard();
      throw new Fault(options.signal.aborted ? "model_timeout" : "unknown_model");
    }
    const usage = response?.usage;
    if (Number.isSafeInteger(usage?.input_tokens) && usage.input_tokens >= 0
      && Number.isSafeInteger(usage?.output_tokens) && usage.output_tokens >= 0) {
      const total = usage.input_tokens + usage.output_tokens;
      s.used.tokens += total - entry.reserved_tokens;
      entry.tokens = total;
    }
    this.settle(entry, "received");
    if (branch?.kind) {
      branch.answerPending = true;
      entry.response_digest = digest(response ?? null);
    }
    requireThat(s.used.tokens <= s.budget.tokens, "tokens_limit");
    // Pi validates and dispatches next. Until that checkpoint, a hard crash
    // leaves the durable reservation ambiguous and therefore non-replayable.
    return response;
  }
}
