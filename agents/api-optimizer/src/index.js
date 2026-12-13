import { Tools } from "./mcp.js";
import { Journal, report } from "./journal.js";
import { resetWindow } from "./context.js";
import { recall } from "./skills.js";
import { Optimizer } from "./loop.js";
import { recoverRead, runTree } from "./tree.js";
import { interruptedRead } from "./received-recovery.js";
import { initial } from "./runtime.js";
import { credential, httpDiagnostic } from "./responses.js";
import { digest, Fault, requireThat, validateTask } from "./policy.js";

export { readProposalPlan } from "./proposal-plan.js";

const resumable = new Set(["running", "cancelled", "failed_retryable", "reconciliation_required"]);
const stopped = new Set(["wall_limit", "rounds_limit", "no_gain", "model_calls_limit",
  "tool_calls_limit", "tokens_limit", "context_limit", "search_stopped"]);

function halt(state, error) {
  const code = error instanceof Fault ? error.code : "controller_error";
  state.reason = code;
  if (state.pending || code === "reconcile") state.status = "reconciliation_required";
  else if (code === "cancelled") state.status = "cancelled";
  else if (stopped.has(code)) state.status = "stopped";
  else if (error instanceof Fault && error.retryable) {
    state.status = "failed_retryable";
    state.retries = (state.retries ?? 0) + 1;
    state.retry_after = Date.now() + Math.min(60000, 1000 * 2 ** (state.retries - 1));
  } else if (["unavailable", "unverified_check", "invalid_receipt"].includes(code)) {
    state.status = "pending";
  } else state.status = "failed_fatal";
  if (!resumable.has(state.status)) {
    resetWindow(state);
    state.privateState.skillIndex = [];
    delete state.privateState.proposal;
  }
  const round = state.rounds.at(-1);
  if (round && !round.reason) round.reason = code;
}

export function status(stateDir, requestId) {
  const journal = new Journal(stateDir);
  if (requestId === undefined) return journal.status();
  const entry = journal.read()?.requests.find(r => r.name === "responses" && r.request_id === requestId);
  requireThat(entry, "not_found");
  const diagnostic = httpDiagnostic(entry.diagnostic?.http_status);
  requireThat(diagnostic.http_kind === entry.diagnostic.http_kind, "unavailable");
  return { request_id: entry.request_id, ...diagnostic };
}
export function stop(stateDir) { return new Journal(stateDir).stop(); }
export function steer(stateDir, change) { return new Journal(stateDir).steer(change); }

export async function optimize({ mode = "run", task, target, stateDir, emit, signal,
  env = process.env, tools = new Tools(), send, session }) {
  requireThat(mode === "run" || mode === "resume", "invalid_mode");
  validateTask(task);
  if (task.tree?.continuous) requireThat(target?.env === "MYINFRA_API_KEY", "invalid_provider");
  const journal = new Journal(stateDir, emit);
  journal.lock();
  try {
    let state = journal.read();
    let preopened = false;
    if (state) {
      requireThat(state.version === 1 && state.privateState.signature === digest([task, target]),
        "attempt_conflict");
      if (state.pending?.name === "responses" && state.status === "running") {
        halt(state, new Fault("unknown_model"));
        journal.save(state);
      }
      preopened = mode === "resume" && task.tree?.continuous && interruptedRead(state);
      if (mode === "run" || (!preopened && !resumable.has(state.status)) || state.retry_after > Date.now()
        || state.pending?.name === "responses") {
        if (state.status !== "pending") journal.publish(state);
        return report(state);
      }
    } else requireThat(mode === "run", "not_found");
    const key = credential(target, env);
    validateTask(task, key);
    if (!state) state = initial(task, target);
    if (preopened) {
      state = await recoverRead({ task, target, key, tools, journal, state, signal: signal ?? new AbortController().signal });
    } else journal.resetStop();
    state.status = "running";
    state.reason = null;
    delete state.retry_after;
    journal.save(state);
    const controller = new AbortController();
    const timer = setInterval(() => {
      if (journal.stopping()) controller.abort();
    }, 50);
    const combined = signal ? AbortSignal.any([signal, controller.signal]) : controller.signal;
    const options = { task, target, key, tools, journal, state, signal: combined, send, session, preopened };
    if (task.tree) {
      try {
        await runTree(options, mode);
      } finally {
        clearInterval(timer);
        await tools.close();
      }
      return report(state);
    }
    const loop = new Optimizer(options);
    try {
      try {
        await loop.connect();
        if (!state.pending && state.phase === "baseline_build") await recall(loop);
      } catch (error) {
        loop.guard();
        throw error instanceof Fault ? error : new Fault("infra_error", true);
      }
      while (state.status === "running") await loop.step();
    } catch (error) {
      halt(state, error);
      journal.save(state);
    } finally {
      clearInterval(timer);
      await tools.close();
    }
    return report(state);
  } finally {
    journal.unlock();
  }
}
