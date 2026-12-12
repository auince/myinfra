import { digest, requireThat, validateChange } from "./policy.js";

const size = value => Buffer.byteLength(JSON.stringify(value));
const defaultPlan = ["Inspect the measured hotspot", "Read source and propose a reversible change",
  "Rebuild, verify, check and time", "Compare with original and validate any rollback"];

export function revise(loop) {
  const s = loop.state;
  const p = s.privateState;
  const changes = loop.journal.changes(s.guidance_revision);
  for (const { seq, body } of changes) {
    const input = JSON.parse(body);
    validateChange(input, loop.key);
    if (input.goal) {
      p.goal = input.goal;
      s.goal_digest = digest(input.goal);
      // Experience grants were bound to the previous trusted goal.
      p.noHistory = true;
      loop.methods = [];
      delete p.method;
      p.skillIndex = [];
      p.loaded = [];
      p.pairs = p.pairs.filter(pair => !["skills_read", "update_plan"].includes(pair.name));
      if (["skills_read", "update_plan"].includes(p.inflight?.name)) delete p.inflight;
    }
    if (input.plan) p.userPlan = input.plan;
    if (input.note) p.notes.push(input.note);
    delete p.agentPlan;
    s.guidance_revision = seq;
    s.plan_revision++;
  }
  if (!changes.length) return false;
  // Never apply an old proposal after a new user instruction. A mutation
  // already in flight is reconciled and evaluated before new planning.
  if (s.phase === "apply" && !s.pending) {
    delete p.proposal;
    delete loop.round.change;
    s.phase = "search";
  }
  loop.save();
  return true;
}

export function resetWindow(s) {
  const p = s.privateState;
  if (p.method) delete p.agentPlan;
  delete p.method;
  p.reads = [];
  p.compacted = [];
  p.pairs = [];
  p.loaded = [];
  delete p.requiredGrants;
  delete p.inflight;
}

export function resultFor(task, result) {
  const limit = Math.min(task.tool_output_bytes ?? 12000, Math.floor((task.context_bytes ?? 96000) / 5));
  const ref = digest(result);
  const value = { ...result, ref };
  if (size(value) <= limit) return value;
  const bounded = { ref, truncated: true };
  if (Array.isArray(result.entries)) {
    bounded.entries = [];
    for (const item of result.entries) {
      bounded.entries.push(item);
      if (size(bounded) > limit) {
        bounded.entries.pop();
        break;
      }
    }
  } else {
    bounded.content = (result.content ?? "").slice(0, limit);
    while (size(bounded) > limit) bounded.content = bounded.content.slice(0, -64);
  }
  return bounded;
}

function facts(loop) {
  const s = loop.state;
  const p = s.privateState;
  const view = v => ({ revision_id: v.revision_id, build_id: v.build_id, proof_id: v.proof_id,
    check: v.check?.evidence_id, time: v.bench?.evidence_id, summary: v.bench?.summary });
  return {
    project_instructions: loop.task.instructions, goal: p.goal ?? loop.task.goal,
    user_plan: p.userPlan ?? loop.task.plan, corrections: p.notes, guidance_revision: s.guidance_revision,
    plan: p.agentPlan ?? p.userPlan ?? loop.task.plan ?? defaultPlan, phase: s.phase,
    round: loop.round.number, rounds: s.budget.rounds, budget: s.budget, used: s.used,
    remaining_ms: loop.remaining(), pending: s.pending?.name ?? p.inflight?.name ?? null,
    repos: s.current.repos.map(r => r.repo_id),
    original: view(s.original), best: view(s.best), current: view(s.current),
    profile_ref: loop.round.profile.evidence_id, profile: loop.round.profile.summary,
    previous: s.rounds.slice(-4, -1).map(r => ({ outcome: r.decision, reason: r.reason,
      change: r.change?.method, measurement: r.candidate?.bench?.summary,
      evidence: r.candidate?.bench?.evidence_id ?? r.candidate?.check?.evidence_id })),
    methods: !p.method && loop.methods?.length ? loop.methods : undefined,
    skills: p.skillIndex, loaded: p.loaded, compacted: p.compacted,
  };
}

// Project the real Pi calls as whole pairs. After a process restart the
// bounded private cache supplies the same pairs without rerunning a tool.
export function project(loop, body) {
  const s = loop.state;
  const p = s.privateState;
  const input = body.input;
  requireThat(input[0]?.role === "user" && input.length % 2 === 1, "invalid_transcript");
  for (let i = 1; i < input.length; i += 2) {
    requireThat(input[i].type === "function_call" && input[i + 1].type === "function_call_output"
      && input[i].call_id === input[i + 1].call_id, "invalid_transcript");
  }
  const limit = Math.min((loop.task.context_bytes ?? 96000) - 32,
    s.budget.tokens - s.used.tokens - Math.min(s.budget.output_tokens, 512) - 512);
  const render = () => {
    const user = { role: "user", content: JSON.stringify(facts(loop)) };
    const pairs = p.pairs.flatMap(({ name, args, callId, output }) => [
      { type: "function_call", call_id: callId, name, arguments: JSON.stringify(args) },
      { type: "function_call_output", call_id: callId, output: JSON.stringify(output) },
    ]);
    return { ...body, input: [user, ...pairs] };
  };
  let request = render();
  // Drop optional summaries before compacting source or the selected tool result.
  while (size(request) > limit && !p.method && loop.methods?.length) {
    loop.methods.pop();
    request = render();
  }
  if (size(request) > limit && p.pairs.length > 1) {
    s.compactions++;
    do {
      const pair = p.pairs.shift();
      p.compacted.push({ tool: pair.name, ref: pair.output.ref });
      p.compacted = p.compacted.slice(-4);
      request = render();
    } while (size(request) > limit && p.pairs.length > 1);
  }
  requireThat(size(request) <= limit, limit < (loop.task.context_bytes ?? 96000) - 32
    ? "tokens_limit" : "context_limit");
  return request;
}
