import { digest, checkChange, checkPatch, Fault, id, metrics, relative, requireThat,
  safeText, snapshot } from "./policy.js";
import { observation } from "./mcp.js";
import { search } from "./pi.js";
import { Runtime } from "./runtime.js";

function checkPassed(data) {
  const flags = [data.passed, data.summary?.passed, data.correct, data.summary?.correct]
    .filter(v => v !== undefined);
  const statuses = [data.status, data.summary?.status, data.verdict, data.summary?.verdict]
    .filter(v => v !== undefined).map(v => String(v).toLowerCase());
  if (flags.includes(false) || statuses.some(v => ["fail", "failed", "incorrect", "invalid"].includes(v))) {
    throw new Fault("incorrect");
  }
  requireThat((flags.length || statuses.length) && flags.every(v => v === true)
    && statuses.every(v => ["pass", "passed", "ok"].includes(v)), "unverified_check");
}

function assertBinding(data, expected) {
  for (const [field, value] of Object.entries(expected)) {
    if (data[field] !== undefined) requireThat(data[field] === value, "receipt_mismatch");
  }
}

function evidence(data) {
  return { evidence_id: id(data.evidence_id), summary: metrics(data) };
}

function improvesBest(candidate, best) {
  const a = candidate.bench.summary;
  const b = best.bench.summary;
  for (const name of ["speedup", "throughput", "tokens_per_second", "tok_s", "latency_ms", "time_ms"]) {
    if (a[name] > 0 && b[name] > 0) {
      return ["latency_ms", "time_ms"].includes(name) ? a[name] < b[name] : a[name] > b[name];
    }
  }
  return null;
}

export class Optimizer extends Runtime {
  get round() { return this.state.rounds.at(-1); }

  startRound() {
    const s = this.state;
    if (s.no_gain >= s.budget.no_gain) throw new Fault("no_gain");
    if (s.rounds.length >= s.budget.rounds) throw new Fault("rounds_limit");
    requireThat(s.used.model_calls < s.budget.model_calls, "model_calls_limit");
    s.round_deadline = Date.now() + 1800000;
    s.rounds.push({ number: s.rounds.length + 1, start: structuredClone(s.current),
      baseline_id: s.original.bench.evidence_id, decision: "pending", rolled_back: false });
    s.phase = "profile";
    this.save();
  }

  async inspectSource(name, args) {
    const revision_id = this.state.current.revision_id;
    const data = await this.read(name, { ...args, revision_id });
    assertBinding(data, { revision_id, repo_id: args.repo_id });
    return observation(name, data, this.key);
  }

  async act(name, args) {
    const s = this.state;
    const p = s.privateState;
    if (name === "stop_search") {
      this.round.reason = "search_stopped";
      throw new Fault("search_stopped");
    }
    requireThat(s.current.repos.some(r => r.repo_id === args.repo_id), "invalid_repo");
    requireThat(!JSON.stringify(args).includes(this.key), "unsafe_context");
    if (name === "source_apply") {
      requireThat(safeText(args.hypothesis, this.key) && args.hypothesis.trim().length >= 5, "unsafe_hypothesis");
      checkPatch(args, p.reads.filter(r => r.name === "source_read").map(r => r.args), this.key);
      requireThat(!args.patch.includes(this.task.goal) && !args.patch.includes(this.task.task_id),
        "unsafe_patch");
      this.round.change = { repo_id: args.repo_id, patch_digest: digest(args.patch),
        hypothesis_digest: digest(args.hypothesis) };
      p.proposal = { repo_id: args.repo_id, patch: args.patch };
      p.reads = [];
      s.phase = "apply";
      this.save();
      return { terminate: true, output: { proposed: true } };
    }
    requireThat(["source_list", "source_read"].includes(name)
      && (args.path === undefined ? name === "source_list" : relative(args.path))
      && (args.start_line ?? 1) >= 1 && (args.max_lines ?? 1) >= 1 && (args.max_lines ?? 1) <= 200,
    "invalid_source_request");
    p.reads.push({ name, args });
    this.save();
    return { terminate: false, output: await this.inspectSource(name, args) };
  }

  async search() {
    const s = this.state;
    const prior = [];
    // Rehydrate scoped reads against the very same snapshot. No transcript,
    // prompt, source content or model secret is persisted.
    for (const { name, args } of s.privateState.reads) {
      prior.push({ name, args, result: await this.inspectSource(name, args) });
    }
    const previous = s.rounds.slice(-5, -1).map(r => ({
      outcome: r.decision, reason: r.reason, diagnosis: r.profile?.summary,
      measurement: r.candidate?.bench?.summary, patch_digest: r.change?.patch_digest,
    }));
    await search({
      target: this.target, key: this.key, definitions: this.tools.definitions,
      prompt: { goal: this.task.goal, round: this.round.number, rounds: s.budget.rounds,
        calls_left: s.budget.model_calls - s.used.model_calls,
        repos: s.current.repos.map(r => r.repo_id), original: s.original.bench.summary,
        best: s.best.bench.summary, profile: this.round.profile.summary, previous, prior },
      request: (body, signal) => this.request(body, signal),
      act: (name, args) => this.act(name, args),
    });
  }

  async changeSource(rollback) {
    const s = this.state;
    const expected_revision_id = s.current.revision_id;
    const target = this.round.start;
    if (!rollback && !this.recovered) {
      // Apply + build/verify/check/time/compare + rollback/build/verify/check.
      requireThat(s.budget.tool_calls - s.used.tool_calls >= 10, "tool_calls_limit");
    }
    const data = rollback
      ? await this.write("source_rollback", { expected_revision_id, target_revision_id: target.revision_id })
      : await this.write("source_apply", { expected_revision_id, ...s.privateState.proposal });
    const next = snapshot(data);
    checkChange(s.current, next, this.round.change.repo_id, rollback ? target : undefined);
    s.current = next;
    if (rollback) {
      this.round.rolled_back = true;
      this.round.restored = structuredClone(next);
      s.phase = "restore_build";
    } else {
      this.round.candidate = structuredClone(next);
      delete s.privateState.proposal;
      s.phase = "candidate_build";
    }
  }

  reject(code, stop) {
    const s = this.state;
    this.round.decision = "revert";
    this.round.reason = code;
    if (stop) this.round.stop_after_restore = stop;
    s.phase = "rollback";
    delete s.round_deadline;
  }

  async evaluate(kind, stage) {
    const s = this.state;
    const v = s.current;
    const { revision_id, build_id } = v;
    const args = { revision_id, build_id };
    if (stage === "build") {
      const data = await this.write("env_build", { revision_id });
      requireThat(data.revision_id === revision_id, "receipt_mismatch");
      v.build_id = id(data.build_id);
      s.phase = kind + "_verify";
    } else if (stage === "verify") {
      const data = await this.write("env_verify", args);
      assertBinding(data, args);
      requireThat(data.verified === true, "verify_failed");
      v.proof_id = id(data.proof_id);
      s.phase = kind + "_check";
    } else {
      requireThat(v.proof_id && v.build_id, "unverified_build");
      const input = { ...args, workload_id: s.workload_id };
      const data = await this.write(stage + "_run", input);
      assertBinding(data, input);
      if (stage === "profile") {
        this.round.profile = evidence(data);
        requireThat(Object.keys(this.round.profile.summary).length, "unavailable");
        s.phase = "search";
        return;
      }
      v[stage] = evidence(data);
      if (stage === "check") {
        checkPassed(data);
        v.check.passed = true;
        s.phase = kind + "_bench";
        if (kind === "restore") {
          this.round.restored = structuredClone(v);
          this.round.reverified = true;
          s.no_gain++;
          s.phase = "round";
          if (this.round.stop_after_restore) {
            s.status = this.round.stop_after_restore;
            s.reason = this.round.reason;
          }
        }
      } else if (kind === "baseline") {
        s.original = structuredClone(v);
        s.best = structuredClone(v);
        s.phase = "round";
      } else {
        requireThat(v.bench.evidence_id !== s.original.bench.evidence_id
          && !s.rounds.slice(0, -1).some(r => r.candidate?.bench?.evidence_id === v.bench.evidence_id),
        "receipt_mismatch");
        s.phase = "compare";
      }
    }
    if (kind === "candidate") this.round.candidate = structuredClone(v);
  }

  async compare() {
    const s = this.state;
    const args = { baseline_id: s.original.bench.evidence_id, candidate_id: s.current.bench.evidence_id };
    const data = await this.write("compare_runs", args);
    assertBinding(data, args);
    const { decision } = data;
    requireThat(["keep", "revert", "pending"].includes(decision)
      && typeof data.reason === "string" && data.reason.trim(), "invalid_receipt");
    this.round.comparison = { ...args, decision, summary: metrics(data) };
    if (decision === "pending") {
      this.reject("comparison_pending", "pending");
    } else if (decision === "revert") {
      this.reject("no_benefit");
    } else {
      if (s.best.revision_id !== s.original.revision_id) {
        const better = improvesBest(s.current, s.best);
        if (better === null) return this.reject("ranking_pending", "pending");
        if (!better) return this.reject("no_benefit");
      }
      this.round.decision = "keep";
      this.round.reason = "candidate_retained";
      s.best = structuredClone(s.current);
      s.no_gain = 0;
      s.phase = "round";
      delete s.round_deadline;
      if (data.goal_met === true) {
        s.status = "pending";
        s.reason = "external_review_required";
      }
    }
  }

  async step() {
    const s = this.state;
    this.guard();
    if (s.phase === "round") return this.startRound();
    if (s.phase === "search") return this.search();
    try {
      if (s.phase === "apply" || s.phase === "rollback") await this.changeSource(s.phase === "rollback");
      else if (s.phase === "compare") await this.compare();
      else if (s.phase === "profile") await this.evaluate("current", "profile");
      else {
        const [kind, stage] = s.phase.split("_");
        requireThat(["baseline", "candidate", "restore"].includes(kind)
          && ["build", "verify", "check", "bench"].includes(stage), "invalid_phase");
        await this.evaluate(kind, stage);
      }
      this.commitReceipt();
    } catch (error) {
      // A transport loss or an unconfirmed source mutation must not be
      // interpreted as a rejection. Reconcile before doing any more work.
      if (!(error instanceof Fault) || ["cancelled", "wall_limit", "write_timeout", "unknown_write",
        "timeout", "request_conflict", "revision_conflict", "reconcile"].includes(error.code)) throw error;
      if (s.pending && !["source_apply", "source_rollback"].includes(s.pending.name)) {
        this.settle(s.pending, "invalid_receipt");
      }
      if (!s.phase.startsWith("candidate_") && s.phase !== "compare") throw error;
      this.round.candidate = structuredClone(s.current);
      const retryRound = ["build_failed", "incorrect", "verify_failed", "no_benefit"].includes(error.code);
      const fatal = ["sandbox_violation", "judge_rejected"].includes(error.code);
      this.reject(error.code, retryRound ? null : fatal ? "failed_fatal" : "pending");
      this.save();
    }
  }
}
