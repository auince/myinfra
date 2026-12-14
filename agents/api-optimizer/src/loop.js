import { digest, checkChange, checkPatch, Fault, id, metrics, relative, requireThat, sourceFile,
  safeText, snapshot } from "./policy.js";
import { modelTools, observation } from "./mcp.js";
import { search } from "./pi.js";
import { project, resetWindow, resultFor, revise } from "./context.js";
import { adoption, historyEnabled, prepareSkills, readSkill, reflect, refreshMethods, revalidate } from "./skills.js";
import { Runtime } from "./runtime.js";

function checkPassed(data) {
  const flags = [data.passed, data.summary?.passed, data.correct, data.summary?.correct]
    .filter(v => v !== undefined);
  for (const value of [data.status, data.summary?.status, data.verdict, data.summary?.verdict]) {
    if (value === undefined) continue;
    requireThat(typeof value === "string", "unverified_check");
    const status = value.toLowerCase();
    const pass = ["pass", "passed", "ok"].includes(status);
    requireThat(pass || ["fail", "failed", "incorrect"].includes(status), "unverified_check");
    flags.push(pass);
  }
  requireThat(typeof flags[0] === "boolean" && flags.every(v => v === flags[0]), "unverified_check");
  return flags[0];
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
  get checkModes() { return Boolean(this.tools.registry.get("check_run").schema.properties.mode); }
  // Candidate and possible restore, both source operations and the comparison.
  get evaluationReserve() { return this.checkModes ? 13 : 11; }

  startRound() {
    const s = this.state;
    if (s.no_gain >= s.budget.no_gain) throw new Fault("no_gain");
    if (s.rounds.length >= s.budget.rounds) throw new Fault("rounds_limit");
    requireThat(s.used.model_calls < s.budget.model_calls, "model_calls_limit");
    resetWindow(s);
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

  async act(name, args, callId, recovering = false) {
    const s = this.state;
    const p = s.privateState;
    if (!recovering) {
      requireThat(!p.seenCalls.includes(digest(callId)), "duplicate_call");
      p.seenCalls.push(digest(callId));
    }
    requireThat(!JSON.stringify(args).includes(this.key), "unsafe_context");
    if (name === "stop_search") {
      this.round.reason = "search_stopped";
      throw new Fault("search_stopped");
    }
    if (name.startsWith("source_")) {
      requireThat(s.current.repos.some(r => r.repo_id === args.repo_id), "invalid_repo");
    }
    if (name === "source_apply") {
      requireThat(safeText(args.hypothesis, this.key) && args.hypothesis.trim().length >= 5, "unsafe_hypothesis");
      checkPatch(args, p.reads.filter(r => r.name === "source_read").map(r => r.args), this.key);
      const blocked = [this.task.goal, p.goal, ...p.notes, ...this.task.instructions ?? [],
        this.task.task_id, this.task.run_id, this.task.attempt_id].filter(v => v?.length >= 5);
      requireThat(!blocked.some(text => args.patch.includes(text)), "unsafe_patch");
      this.round.change = { repo_id: args.repo_id, patch_digest: digest(args.patch),
        hypothesis_digest: digest(args.hypothesis), method: args.method ?? "other",
        reuse: adoption(this, args.reuse, args.patch) ?? null };
      p.proposal = { repo_id: args.repo_id, patch: args.patch };
      p.requiredGrants = structuredClone(p.loaded);
      s.phase = "apply";
      this.save();
      return { terminate: true, output: { proposed: true } };
    }
    if (name === "update_plan") {
      requireThat(args.steps.every(step => safeText(step, this.key) && step.trim()), "invalid_plan");
    } else if (name === "skills_read") {
      id(args.skill_id);
    } else {
      requireThat(["source_list", "source_read"].includes(name)
        && (name === "source_read" ? sourceFile(args.path) : args.path === undefined || relative(args.path))
        && (args.start_line ?? 1) >= 1 && (args.max_lines ?? 1) >= 1 && (args.max_lines ?? 1) <= 200,
      "invalid_source_request");
    }
    p.inflight = { name, args, callId };
    this.save();
    let result;
    if (name === "update_plan") {
      p.agentPlan = args.steps;
      s.plan_revision++;
      result = { revision: s.plan_revision };
    } else if (name === "skills_read") {
      result = await readSkill(this, args.skill_id);
    } else {
      result = await this.inspectSource(name, args);
      p.reads.push({ name, args });
    }
    const output = resultFor(this.task, result);
    p.pairs.push({ ...p.inflight, output });
    delete p.inflight;
    this.save();
    return { terminate: false, output };
  }

  async search() {
    const s = this.state;
    await prepareSkills(this);
    const pending = s.privateState.inflight;
    if (pending) await this.act(pending.name, pending.args, pending.callId, true);
    const session = this.session ?? search;
    let first = true;
    await session({
      target: this.target, key: this.key,
      definitions: modelTools(this.tools.registry, historyEnabled(this), this.methods.length > 0),
      prompt: { goal: this.task.goal },
      request: async (body, signal) => {
        revise(this);
        if (!first && this.methods.length) await refreshMethods(this);
        first = false;
        return this.request(project(this, body), signal);
      },
      act: (name, args, id) => this.act(name, args, id),
    });
  }

  async changeSource(rollback) {
    const s = this.state;
    const expected_revision_id = s.current.revision_id;
    const target = this.round.start;
    if (!rollback && !this.recovered) {
      const reserve = this.evaluationReserve + (this.round.change.reuse?.candidate_id ? 1 : 0);
      requireThat(s.budget.tool_calls - s.used.tool_calls >= reserve, "tool_calls_limit");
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
      resetWindow(s);
      s.phase = "candidate_build";
    }
  }

  reject(code, stop) {
    const s = this.state;
    this.round.decision = "revert";
    this.round.reason = code;
    if (this.round.change.reuse?.candidate_id) this.round.change.reuse.adoption = "not_adopted";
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
      requireThat(data.revision_id === revision_id && data.pending !== true, "receipt_mismatch");
      v.build_id = id(data.build_id);
      s.phase = kind + "_verify";
    } else if (stage === "verify") {
      const data = await this.write("env_verify", args);
      assertBinding(data, args);
      requireThat(data.verified === true && data.pending !== true, "verify_failed");
      v.proof_id = id(data.proof_id);
      s.phase = kind + (this.checkModes ? "_quick" : "_bench");
    } else {
      requireThat(v.proof_id && v.build_id, "unverified_build");
      const input = { ...args, workload_id: s.workload_id };
      const checking = stage === "quick" || stage === "check";
      if (stage === "check") requireThat(v.bench?.evidence_id, "unverified_timing");
      if (checking && this.checkModes) input.mode = stage === "quick" ? "quick" : "normal";
      const data = await this.write(checking ? "check_run" : stage + "_run", input);
      assertBinding(data, { ...input, proof_id: v.proof_id,
        operation: checking ? "check" : stage === "bench" ? "time" : "profile" });
      if (data.snapshot) requireThat(digest(snapshot(data.snapshot)) === digest(snapshot(v)), "receipt_mismatch");
      requireThat(![data, data.summary].some(part => part?.pending === true
        || ["pending", "unavailable"].includes(part?.status)), "unavailable");
      if (stage === "profile") {
        this.round.profile = evidence(data);
        requireThat(Object.keys(this.round.profile.summary).length, "unavailable");
        s.phase = "search";
        return;
      }
      const receipt = evidence(data);
      if (checking) {
        const quick = stage === "quick";
        if (quick) {
          requireThat(data.mode === "quick" && data.timing_id == null, "receipt_mismatch");
        } else {
          requireThat((data.mode === "normal" || (!this.checkModes && data.mode === undefined))
            && data.timing_id === v.bench.evidence_id
            && ![v.quick?.evidence_id, v.bench.evidence_id].includes(receipt.evidence_id),
          "receipt_mismatch");
        }
        v[stage] = { ...receipt, mode: quick ? "quick" : "normal", timing_id: data.timing_id ?? null,
          passed: checkPassed(data) };
        if (!v[stage].passed) {
          // A verified negative verdict is a valid receipt. Save its outcome
          // together with the rejection, never as a separate resume point.
          this.settleReceipt("confirmed");
          throw new Fault("incorrect");
        }
      }
      if (stage === "quick") {
        s.phase = kind + "_bench";
      } else if (stage === "bench") {
        requireThat(!s.original || (receipt.evidence_id !== s.original.bench.evidence_id
          && !s.rounds.some(r => r.candidate?.bench?.evidence_id === receipt.evidence_id
            || r.restored?.bench?.evidence_id === receipt.evidence_id)), "receipt_mismatch");
        v.bench = receipt;
        s.phase = kind + "_check";
      } else {
        if (kind === "restore") {
          this.round.restored = structuredClone(v);
          this.round.reverified = true;
          if (this.round.comparison && this.round.reason === "no_benefit") s.no_gain++;
          s.phase = "learn";
        } else if (kind === "baseline") {
          s.original = structuredClone(v);
          s.best = structuredClone(v);
          s.phase = "round";
        } else {
          s.phase = this.round.change.reuse?.candidate_id ? "candidate_feedback" : "compare";
        }
      }
    }
    if (kind === "candidate") this.round.candidate = structuredClone(v);
  }

  async confirmRetest() {
    const { current } = this.state;
    const reuse = this.round.change.reuse;
    requireThat(historyEnabled(this) && this.tools.registry.has("recipe_feedback")
      && !this.disabled?.has("recipe_feedback"), "unavailable");
    requireThat(current.check.passed && current.check.timing_id === current.bench.evidence_id
      && current.check.mode === "normal", "unverified_timing");
    const evidence_ids = [current.bench.evidence_id, current.check.evidence_id];
    this.round.feedback = { outcome: "pending", evidence_ids };
    const receipt = await this.write("recipe_feedback", {
      skill_id: reuse.skill_id, version: reuse.version, evidence_ids,
    });
    requireThat(receipt.candidate_id === reuse.candidate_id && receipt.adoption_allowed === true
      && receipt.submitted === true, "unverified_retest");
    this.round.feedback.outcome = "confirmed_retest";
    this.state.phase = "compare";
  }

  async compare() {
    const s = this.state;
    requireThat(s.current.check?.mode === "normal" && s.current.check.passed === true
      && s.current.check.timing_id === s.current.bench?.evidence_id, "unverified_timing");
    const args = { baseline_id: s.original.bench.evidence_id, candidate_id: s.current.bench.evidence_id };
    const data = await this.write("compare_runs", args);
    const expected = { ...args, check_id: s.current.check.evidence_id,
      previous_best_id: s.best.revision_id === s.original.revision_id ? null : s.best.bench.evidence_id };
    assertBinding(data, expected);
    if (this.checkModes) requireThat(Object.keys(expected).every(k => data[k] === expected[k]), "receipt_mismatch");
    const { decision } = data;
    requireThat(data.pending !== true && data.status !== "pending", "unavailable");
    requireThat(["keep", "revert", "pending"].includes(decision)
      && typeof data.reason === "string" && data.reason.trim(), "invalid_receipt");
    this.round.comparison = { ...expected, decision, summary: metrics(data) };
    if (decision === "pending") {
      this.reject("comparison_pending", "pending");
    } else if (decision === "revert") {
      this.reject("no_benefit");
    } else {
      if (data.previous_best_id === undefined && s.best.revision_id !== s.original.revision_id) {
        const better = improvesBest(s.current, s.best);
        if (better === null) return this.reject("ranking_pending", "pending");
        if (!better) return this.reject("no_benefit");
      }
      this.round.decision = "keep";
      if (this.round.change.reuse?.candidate_id) this.round.change.reuse.adoption = "retested_candidate";
      this.round.reason = "candidate_retained";
      s.best = structuredClone(s.current);
      s.no_gain = 0;
      s.phase = "learn";
      delete s.round_deadline;
      this.round.goal_met = data.goal_met === true;
    }
  }

  async step() {
    const s = this.state;
    this.guard();
    if (["learn", "feedback"].includes(s.phase)) return reflect(this);
    if (!s.pending && ["round", "search", "apply"].includes(s.phase)) revise(this);
    if (s.phase === "round") return this.startRound();
    if (s.phase === "search") return this.search();
    if (s.phase === "apply" && !s.pending) {
      const methodsValid = !s.privateState.method || await refreshMethods(this);
      if (!methodsValid || !(await revalidate(this))) {
        // A revoked or changed grant cancels only the unsubmitted proposal.
        resetWindow(s);
        if (methodsValid) s.privateState.noHistory = true;
        delete s.privateState.proposal;
        delete this.round.change;
        s.phase = "search";
        this.save();
        return;
      }
    }
    try {
      if (s.phase === "apply" || s.phase === "rollback") await this.changeSource(s.phase === "rollback");
      else if (s.phase === "compare") await this.compare();
      else if (s.phase === "candidate_feedback") await this.confirmRetest();
      else if (s.phase === "profile") await this.evaluate("current", "profile");
      else {
        const [kind, stage] = s.phase.split("_");
        requireThat(["baseline", "candidate", "restore"].includes(kind)
          && ["build", "verify", "quick", "check", "bench"].includes(stage), "invalid_phase");
        await this.evaluate(kind, stage);
      }
      this.commitReceipt();
    } catch (error) {
      // A transport loss or an unconfirmed source mutation must not be
      // interpreted as a rejection. Reconcile before doing any more work.
      if (!(error instanceof Fault) || ["cancelled", "wall_limit", "write_timeout", "unknown_write",
        "timeout", "request_conflict", "revision_conflict", "identity_mismatch", "reconcile"].includes(error.code)) throw error;
      if (s.pending && !["source_apply", "source_rollback"].includes(s.pending.name)) {
        this.settleReceipt("invalid_receipt");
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
