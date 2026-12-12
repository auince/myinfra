import { Fault, digest, requireThat, safeText, validId } from "./policy.js";
import { resultFor } from "./context.js";

function optional(loop, name, reserve = 0) {
  return loop.tools.registry.has(name) && !loop.disabled?.has(name)
    && loop.state.used.tool_calls + reserve < loop.state.budget.tool_calls;
}

async function readOptional(loop, name, args, reserve) {
  if (!optional(loop, name, reserve)) return null;
  try {
    return await loop.read(name, args);
  } catch (error) {
    if (!(error instanceof Fault) || ["cancelled", "wall_limit"].includes(error.code)) throw error;
    return null;
  }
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
  const query = [focus, ...loop.task.skills ?? []].filter(Boolean).join(" ");
  const data = await readOptional(loop, "recipe_match", { ...(query && { query }), limit: 5 }, 12);
  const items = Array.isArray(data?.items) ? data.items : [];
  p.skillIndex = items.slice(0, 5).flatMap(item => {
    if (!validId(item?.skill_id) || !validId(item.version) || item.applicable === false
      || !safeText(item.description, loop.key) || !safeText(item.reason, loop.key)
      || !item.reason.trim()) return [];
    return [{ skill_id: item.skill_id, version: item.version,
      description: item.description.slice(0, 180), reason: item.reason.slice(0, 120) }];
  });
  p.loaded = p.loaded.filter(old => p.skillIndex.some(item => same(old, item)));
  if (round) round.matched = p.skillIndex.map(({ skill_id, version }) => ({ skill_id, version }));
  loop.save();
}

function same(a, b) {
  return a.skill_id === b.skill_id && a.version === b.version;
}

export async function readSkill(loop, skill_id) {
  const p = loop.state.privateState;
  if (!loop.matched) await recall(loop, loop.round);
  const item = p.skillIndex.find(item => item.skill_id === skill_id);
  if (!item) return { unavailable: true };
  const data = await readOptional(loop, "skills_read", { skill_id }, 11);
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
  if (!p.loaded.some(old => same(old, item))) {
    p.loaded.push({ skill_id, version: item.version, ref: result.ref });
  }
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
  // A new stdio service may have rescoped or revoked old results. A
  // previously cached body is not authority to reuse a different version.
  p.pairs = p.pairs.filter(pair => pair.name !== "skills_read"
    || p.loaded.some(entry => entry.skill_id === pair.args.skill_id));
}

export function adoption(loop, reuse) {
  if (!reuse) return;
  const p = loop.state.privateState;
  requireThat(p.loaded.some(item => same(item, reuse)) && p.skillIndex.some(item => same(item, reuse))
    && safeText(reuse.fit, loop.key) && reuse.fit.trim().length >= 5, "unmatched_skill");
  return { skill_id: reuse.skill_id, version: reuse.version, fit_digest: digest(reuse.fit) };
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
  const evidence_ids = [...new Set([r.profile.evidence_id, r.candidate.check?.evidence_id,
    r.candidate.bench?.evidence_id, r.restored?.check?.evidence_id].filter(Boolean))];
  const next = feedback || !reuse ? "round" : "feedback";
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
  if (!loop.recovered && !optional(loop, name)) {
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
