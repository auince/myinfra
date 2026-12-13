import { Journal } from "./journal.js";
import { digest, record } from "./policy.js";

// Only model-selected labels can leave the private reader. No fallback to
// hypotheses, historical text, a patch, a summary or an execution result.
const vocabulary = {
  stage: ["输入整理", "输出整理", "数据加载", "批次构建", "任务调度", "内存管理", "设备传输", "采样",
    "前向计算", "反向计算", "梯度同步", "参数更新", "结果汇总"],
  change: ["调整顺序", "调整粒度", "调整布局", "调整批次", "合并操作", "拆分操作", "复用缓冲区",
    "减少复制", "调整并发", "调整同步", "调整计算方式"],
  purpose: ["减少等待", "减少重复工作", "降低内存占用", "减少数据传输", "降低调度开销", "降低延迟", "提高吞吐"],
};
const keys = Object.keys(vocabulary);
function planOf(value) {
  if (!record(value) || Object.keys(value).length !== keys.length
    || !keys.every(k => Object.hasOwn(value, k) && vocabulary[k].includes(value[k]))) return null;
  return { stage: value.stage, change: value.change, purpose: value.purpose };
}

// Advertise an optional annotation to Responses only. Neither Pi's executable
// tool schema nor the MCP contract gains a field.
export function offerPlans(request) {
  const tools = structuredClone(request.tools);
  for (const tool of tools) {
    if (!["tree_propose", "tree_submit_analysis"].includes(tool.name)) continue;
    const fields = tool.parameters?.properties?.proposals?.items?.properties;
    if (fields) fields.plan = {
      type: "object", additionalProperties: false, required: keys,
      description: "Optional public-safe plan for this proposal only. Select all three labels if accurate. No results.",
      properties: Object.fromEntries(keys.map(k => [k, { type: "string", enum: vocabulary[k] }])),
    };
  }
  return { ...request, tools };
}

// Strip before Pi validation, including malformed annotations. Only the
// matching call in this exact response may supply a candidate plan.
export function extractPlans(response) {
  const calls = Array.isArray(response?.output) ? response.output.filter(c => c?.type === "function_call") : [];
  const [call] = calls;
  if (calls.length !== 1 || !["tree_propose", "tree_submit_analysis"].includes(call.name)
    || typeof call.arguments !== "string") return { response };
  let args;
  try { args = JSON.parse(call.arguments); } catch { return { response }; }
  if (!Array.isArray(args?.proposals) || !args.proposals.some(p => record(p) && Object.hasOwn(p, "plan"))) {
    return { response };
  }
  const plans = args.proposals.map(p => {
    if (!record(p)) return null;
    const plan = planOf(p.plan);
    delete p.plan;
    return plan;
  });
  const output = response.output.map(c => c === call ? { ...call, arguments: JSON.stringify(args) } : c);
  return { response: { ...response, output }, batch: {
    call: digest([call.name, call.call_id, args]), response: digest(response), plans,
  } };
}

function intentKey(state, job, intent) {
  const { request_id, call_index, ...fields } = intent;
  return digest([state.task_id, state.run_id, state.attempt_id, state.tree.tree_id, job.kind,
    job.claim_id, job.reservations, job.parent, job.guidance, fields]);
}

export function stagePlans(state, job, batch, name, args, callId) {
  delete job.planBatch;
  if (!batch?.plans.some(Boolean) || batch.call !== digest([name, callId, args])) return;
  job.planBatch = { intent: intentKey(state, job, job.intent), response: batch.response, plans: batch.plans };
}

const bindingDigest = b => digest(Object.fromEntries(Object.keys(b).sort().map(k => [k, b[k]])));

function bindingFor(s, round, item) {
  return {
    task_id: s.task_id, task_run_id: s.run_id, task_attempt_id: s.attempt_id, tree_id: s.tree.tree_id,
    kind: round.kind, continue_id: round.planning_id ?? round.analysis_id,
    claim_request_id: round.claim_request_id, submit_request_id: round.request_id,
    call_index: round.reservations.length, continuation_request_ids: round.reservations.slice(1).map(r => r.request_id),
    parent_node_id: round.parent_node_id, parent_revision_id: round.parent_revision_id,
    proposal_id: item.proposal_id, node_id: item.node_id,
  };
}

// Keep the staged copy with the exact pending intent for lost-receipt replay.
// Move only queued items into private storage in the same checkpoint as the round.
export function commitPlans(state, job, round) {
  const batch = job.planBatch;
  delete job.planBatch;
  if (!batch || batch.intent !== intentKey(state, job, job.pending.args)) return;
  for (const [index, item] of round.items.entries()) {
    const plan = planOf(batch.plans[index]);
    if (!plan || item.status !== "queued") continue;
    const key = bindingDigest(bindingFor(state, round, item));
    const plans = state.privateState.tree.plans ??= {};
    // Check for accidental swaps even between siblings of the same response.
    // This consistency check is not a signature or authority to publish.
    plans[key] = { plan, check: digest([key, batch.response, plan]) };
  }
}

function confirmed(state, name, id) {
  return state.requests.some(r => r.name === name && r.request_id === id && r.outcome === "confirmed");
}

// Local host use only. This is not an approval, authentication or a score.
// Recompute the join on read; no lookup by parent, label or ordinal alone.
export function readProposalPlan(stateDir, binding) {
  try {
    if (!record(binding) || Object.keys(binding).length !== 14) return null;
    const s = new Journal(stateDir).read();
    const key = bindingDigest(binding);
    const saved = s?.privateState.tree?.plans?.[key];
    const plan = planOf(saved?.plan);
    if (!plan) return null;
    const hits = [];
    for (const round of s.rounds) {
      for (const [index, item] of round.items.entries()) {
        if (item.status === "queued" && item.node_id === binding.node_id) hits.push({ round, item, index });
      }
    }
    if (hits.length !== 1) return null;
    const [{ round, item, index }] = hits;
    const expected = bindingFor(s, round, item);
    if (bindingDigest(expected) !== key || item.proposal_id !== digest([s.task_id, s.tree.tree_id, expected.continue_id, index])
      || !confirmed(s, round.kind === "planning" ? "tree_propose" : "tree_submit_analysis", round.request_id)
      || round.reservations[0].request_id !== round.claim_request_id
      || !round.reservations.every((r, i) => r.call_index === i + 1 && confirmed(s, "tree_claim_analysis", r.request_id))) return null;
    const last = round.reservations.at(-1);
    const model = s.requests.find(r => r.name === "responses" && r.request_id === last.model_request_id);
    if (model?.outcome !== "received" || model.kind !== round.kind || model.call_index !== last.call_index
      || model.reservation_id !== last.request_id || (model.planning_id ?? model.analysis_id) !== expected.continue_id
      || !model.response_digest || digest([key, model.response_digest, plan]) !== saved.check) return null;
    return { version: "api-proposal-plan-v1", binding_sha256: key, phase: "planned", plan };
  } catch {
    return null;
  }
}
