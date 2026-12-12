import { Fault, digest, requireThat, safeText, validId } from "./policy.js";
import { resultFor } from "./context.js";

export function historyEnabled(loop) {
  return loop.task.experience?.purpose === "development" && !loop.state.privateState.noHistory
    && !loop.disabled?.has("recipe_match") && !loop.disabled?.has("skills_read");
}

function available(loop, name, reserve = 0) {
  return loop.tools.registry.has(name) && !loop.disabled?.has(name)
    && loop.state.used.tool_calls + reserve < loop.state.budget.tool_calls;
}

async function readOptional(loop, name, args, reserve) {
  if (!available(loop, name, reserve)) return null;
  try {
    return await loop.read(name, args);
  } catch (error) {
    if (!(error instanceof Fault) || ["cancelled", "wall_limit"].includes(error.code)) throw error;
    return null;
  }
}

const historical = id => id.startsWith("recipe:");

function methodReserve(loop) {
  // Keep the evaluation/restore budget intact, including rematch, reread and
  // feedback if the same proposal also references a historical edit.
  return loop.evaluationReserve + (loop.state.privateState.loaded.some(item => item.candidate) ? 3 : 0);
}

// The service resolves grants on every list/read. Never persist the index or
// infer access from a task hint, a prior connection or a historical match.
export async function refreshMethods(loop) {
  const p = loop.state.privateState;
  const requested = loop.task.skills ?? [];
  const enabled = loop.task.experience?.purpose !== "blind" && !p.goal
    && available(loop, "skills_read") && loop.tools.registry.get("skills_read").schema.properties?.skill_id;
  // After listing, allow one selection, one source read, both follow-up
  // checks and one last grant check before applying a proposal.
  const applying = loop.state.phase === "apply";
  const reserve = methodReserve(loop) + (applying ? 0 : p.method ? 1 : 5);
  if (applying) requireThat(loop.state.used.tool_calls + reserve < loop.state.budget.tool_calls, "tool_calls_limit");
  const data = enabled && await readOptional(loop, "skills_list", {}, reserve);
  const entries = Array.isArray(data?.skills) ? data.skills : [];
  loop.methods = entries.filter(item => validId(item?.skill_id) && !historical(item.skill_id)
    && safeText(item.summary, loop.key) && item.summary.trim() && item.summary.length <= 256)
    .map(({ skill_id, summary }) => ({ skill_id, summary }))
    .sort((a, b) => Number(requested.includes(b.skill_id)) - Number(requested.includes(a.skill_id)))
    .slice(0, 8);
  const permitted = pair => pair.name !== "skills_read" || historical(pair.args.skill_id)
    || loop.methods.some(item => item.skill_id === pair.args.skill_id);
  p.pairs = p.pairs.filter(permitted);
  if (p.inflight && !permitted(p.inflight)) delete p.inflight;
  if (p.method && !loop.methods.some(item => digest(item) === p.method)) {
    delete p.method;
    delete p.agentPlan;
    if (p.inflight?.name === "update_plan") delete p.inflight;
    p.pairs = p.pairs.filter(pair => pair.name !== "update_plan"
      && (pair.name !== "skills_read" || historical(pair.args.skill_id)));
    p.compacted = p.compacted.filter(pair => !["skills_read", "update_plan"].includes(pair.tool));
    return false;
  }
  return true;
}

async function readMethod(loop, skill_id) {
  const p = loop.state.privateState;
  const item = loop.methods?.find(entry => entry.skill_id === skill_id);
  if (!item || p.method || p.goal) return { unavailable: true };
  const data = await readOptional(loop, "skills_read", { skill_id }, methodReserve(loop) + 4);
  // The built-in contract returns only content. Never accept an offer here.
  if (!data || Object.keys(data).length !== 1 || !safeText(data.content, loop.key)
    || !data.content.trim() || data.content.length > 65536) return { unavailable: true };
  p.method = digest(item);
  return { content: data.content };
}

function focusOf(round) {
  const profile = round?.profile?.summary;
  return profile?.bottleneck ?? profile?.hotspots?.[0]?.name;
}

// Only the service can scope the index to the task, environment and permissions.
// Never forward the task prompt, file contents or user corrections as a query.
export async function recall(loop, round) {
  const s = loop.state;
  const p = s.privateState;
  const focus = focusOf(round);
  if (loop.matched && loop.focus === focus) return;
  loop.matched = true;
  loop.focus = focus;
  // The service itself binds the environment and bottleneck. Concatenating
  // unrelated ids into a single substring query would discard valid hits.
  const hints = loop.task.skills?.filter(historical);
  const query = hints?.length === 1 ? hints[0].slice("recipe:".length) : undefined;
  const data = historyEnabled(loop) && await readOptional(loop, "recipe_match", { ...(query && { query }), limit: 20 }, 15);
  const items = Array.isArray(data?.items) ? data.items : [];
  p.skillIndex = items.slice(0, 20).flatMap(item => {
    if (!validId(item?.skill_id) || !historical(item.skill_id) || !validId(item.version) || item.applicable === false
      || !safeText(item.description, loop.key) || !safeText(item.reason, loop.key)
      || !item.reason.trim() || ["candidate", "pending", "rejected", "unverified"].includes(item.status)) return [];
    return [{ skill_id: item.skill_id, version: item.version,
      description: item.description.slice(0, 180), reason: item.reason.slice(0, 120) }];
  }).sort((a, b) => Number(loop.task.skills?.includes(b.skill_id) ?? false)
    - Number(loop.task.skills?.includes(a.skill_id) ?? false)).slice(0, 5);
  p.loaded = p.loaded.filter(old => p.skillIndex.some(item => same(old, item)));
  if (round) round.matched = p.skillIndex.map(({ skill_id, version }) => ({ skill_id, version }));
  loop.save();
}

function same(a, b) {
  return a.skill_id === b.skill_id && a.version === b.version;
}

// An optional, service-approved before/after pair is a proposal, never a
// runnable patch. Only expose it when both fingerprints match this build.
function suggestion(loop, item, edit) {
  const policy = loop.task.experience;
  if (policy?.allow_code !== true || !historyEnabled(loop) || !edit) return;
  const { revision_id, build_id } = loop.state.current;
  const target = digest({ build_id, revision_id, workload_sha256: policy.workload_sha256 });
  const { after, before, candidate_id } = edit;
  const fragment = s => safeText(s, loop.key) && /^[\x20-\x7e]{1,1024}$/.test(s);
  if (edit.adoption_allowed !== false || edit.retest_required !== true
    || edit.version !== item.version || ![item.skill_id, item.skill_id.replace(/^recipe:/, "")].includes(edit.skill_id)
    || ![edit.source_ref, candidate_id].every(v => typeof v === "string" && /^[0-9a-f]{64}$/.test(v))
    || edit.profile_sha256 !== policy.profile_sha256 || edit.target_sha256 !== target
    || !fragment(after) || !fragment(before) || after === before || edit.edit_sha256 !== digest({ after, before })) {
    return;
  }
  return { before, after, candidate_id, retest_required: true };
}

export async function readSkill(loop, skill_id) {
  if (!historical(skill_id)) return readMethod(loop, skill_id);
  if (!historyEnabled(loop)) return { unavailable: true };
  const p = loop.state.privateState;
  if (!loop.matched) await recall(loop, loop.round);
  const item = p.skillIndex.find(item => item.skill_id === skill_id);
  if (!item) return { unavailable: true };
  const data = await readOptional(loop, "skills_read", { skill_id }, 14);
  if (!data || data.applicable === false || (data.skill_id && data.skill_id !== skill_id)
    || (data.version && data.version !== item.version) || !safeText(data.content, loop.key)
    || !data.content.trim()) {
    // Do not silently bind a previously selected lesson to a different version.
    loop.matched = false;
    p.loaded = p.loaded.filter(old => old.skill_id !== skill_id);
    p.skillIndex = p.skillIndex.filter(old => old.skill_id !== skill_id);
    return { unavailable: true };
  }
  const result = resultFor(loop.task, { content: data.content });
  const previous = p.loaded.find(old => same(old, item));
  const candidate = suggestion(loop, item, data.candidate);
  if (data.candidate && !candidate) {
    p.loaded = p.loaded.filter(old => !same(old, item));
    return { unavailable: true };
  }
  if (!previous) p.loaded.push({ skill_id, version: item.version, ref: result.ref, candidate });
  return result;
}

export async function prepareSkills(loop) {
  await recall(loop, loop.round);
  const p = loop.state.privateState;
  for (const skill_id of loop.task.skills ?? []) {
    const item = p.skillIndex.find(item => item.skill_id === skill_id);
    if (!item || p.loaded.some(old => same(old, item))) continue;
    const result = await readSkill(loop, skill_id);
    const entry = p.loaded.find(old => same(old, item));
    if (entry) entry.content = result.content;
    loop.save();
  }
  await refreshMethods(loop);
  // A new stdio service may have rescoped or revoked old results. A
  // previously cached body is not authority to reuse a different version.
  p.pairs = p.pairs.filter(pair => pair.name !== "skills_read"
    || (!historical(pair.args.skill_id) && loop.methods.some(item => digest(item) === p.method
      && item.skill_id === pair.args.skill_id))
    || p.loaded.some(entry => entry.skill_id === pair.args.skill_id));
}

export function adoption(loop, reuse, patch) {
  const p = loop.state.privateState;
  const edits = p.loaded.filter(entry => entry.candidate);
  const used = edits.filter(({ candidate }) => patch.split("\n").some(line =>
    line.startsWith("+") && line.slice(1).includes(candidate.after)));
  requireThat(!used.length || (used.length === 1 && reuse && same(used[0], reuse)), "unmatched_skill");
  if (!reuse) return;
  const loaded = p.loaded.find(item => same(item, reuse));
  requireThat(historyEnabled(loop) && loaded && p.skillIndex.some(item => same(item, reuse))
    && safeText(reuse.fit, loop.key) && reuse.fit.trim().length >= 5, "unmatched_skill");
  const result = { skill_id: reuse.skill_id, version: reuse.version, fit_digest: digest(reuse.fit) };
  if (loaded.candidate) {
    const { before, candidate_id } = loaded.candidate;
    requireThat(used.length === 1 && patch.split("\n").some(line => line.startsWith("-") && line.slice(1).includes(before))
      && p.pairs.some(pair => pair.name === "source_read" && pair.output.content?.includes(before)
        && patch.includes("--- a/" + pair.args.path + "\n")), "unmatched_source");
    result.candidate_id = candidate_id;
    result.adoption = "pending_retest";
  }
  return result;
}

export async function revalidate(loop) {
  const p = loop.state.privateState;
  const used = p.requiredGrants ?? p.loaded;
  if (!used.length) return !loop.round.change.reuse;
  if (!historyEnabled(loop)) return false;
  // A resume creates a new stdio service. Renew the scoped grant and compare
  // the authorized content with the exact version used for this proposal.
  if (loop.matched && !used.some(item => item.candidate)) return true;
  if (used.some(item => item.candidate)
    && (!loop.tools.registry.has("recipe_feedback") || loop.disabled?.has("recipe_feedback"))) return false;
  p.loaded = [];
  loop.matched = false;
  await recall(loop, loop.round);
  for (const old of used) {
    const result = await readSkill(loop, old.skill_id);
    const fresh = p.loaded.find(item => same(item, old));
    if (!fresh || result.ref !== old.ref || digest(fresh.candidate ?? null) !== digest(old.candidate ?? null)) {
      return false;
    }
  }
  return true;
}

function lesson(round) {
  const outcome = round.reason === "candidate_retained" ? "candidate only, external review outstanding"
    : "rolled back after " + round.reason;
  const method = round.change.method;
  const focus = focusOf(round) ?? "profiled hotspot";
  return "For " + focus + ", investigate " + method + ". " + outcome
    + ". Rebuild and verify imports, check correctness, time and confirm against the original workload.";
}

// No agent-authored code, arbitrary prose, paths or pass/fail claims enter
// the skill store. The backend owns scope checks, review and promotion.
export async function reflect(loop) {
  const s = loop.state;
  const r = loop.round;
  const feedback = s.phase === "feedback";
  const name = feedback ? "recipe_feedback" : "recipe_register";
  const reuse = r.change.reuse;
  const evidence_ids = [r.candidate.bench?.evidence_id, r.candidate.check?.evidence_id
    ?? r.candidate.quick?.evidence_id].filter(Boolean);
  if (!evidence_ids.length) evidence_ids.push(r.profile.evidence_id);
  const next = feedback || !reuse || r.feedback ? "round" : "feedback";
  const field = feedback ? "feedback" : "lesson";
  const finish = outcome => {
    r[field] = { outcome, evidence_ids };
    s.phase = next;
    if (next === "round" && r.stop_after_restore) {
      s.status = r.stop_after_restore;
      s.reason = r.reason;
    }
    if (next === "round" && r.goal_met) {
      s.status = "pending";
      s.reason = "external_review_required";
    }
  };
  if (!loop.recovered && (!historyEnabled(loop) || !available(loop, name))) {
    finish("unavailable");
    loop.save();
    return;
  }
  if (feedback && !loop.recovered) {
    await recall(loop, r);
    if (!s.privateState.skillIndex.some(item => same(item, reuse))) {
      finish("version_or_access_changed");
      loop.save();
      return;
    }
  }
  const args = feedback
    ? { skill_id: reuse.skill_id, version: reuse.version, evidence_ids }
    : { lesson: lesson(r), evidence_ids };
  try {
    await loop.write(name, args);
    finish("recorded");
    loop.commitReceipt();
  } catch (error) {
    if (s.pending || !(error instanceof Fault)
      || ["wall_limit", "cancelled", "sandbox_violation"].includes(error.code)) throw error;
    finish("unavailable");
    loop.save();
  }
}
