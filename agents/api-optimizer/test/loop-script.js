// Only synthetic transport tests import this module. These labels have no
// production meaning. The host, not this script, supplies the sealed results.
import { digest, requireThat } from "../src/policy.js";

export function scripted(body, read) {
  const f = JSON.parse(body.input[0].content);
  if (f.kind === "analysis") {
    return ["tree_submit_analysis", { analysis: { decision: "stop", evidence_ids: f.evidence_ids.slice(0, 1),
      findings: "Synthetic status " + f.current.status, next_steps: "Close fixture branch" }, proposals: [] }];
  }
  const parent_index = f.parents.findIndex(p => p.node_id === f.original.node_id);
  requireThat(parent_index >= 0, "fixture_parent");
  if (read && body.input.length === 1) return ["source_read", { parent_index, ...read }];
  if (read) requireThat(body.input.at(-1).type === "function_call_output"
    && JSON.parse(body.input.at(-1).output).content, "fixture_read");
  const [key] = Object.keys(f.configs);
  const count = f.history.length;
  const values = f.configs[key].slice(count, count === 0 ? 2 : count + 1);
  return ["tree_propose", { parent_index, proposals: values.map((value, i) => ({
    hypothesis: "Synthetic marker", change: { kind: "config", key, value },
    expected: "Fixture", risk: "Fixture", validation: "Fixture", priority: 10 - i,
  })) }];
}

export function projection(body, reply) {
  const f = JSON.parse(body.input[0].content);
  const { version, kind, planning_round, current, base, guidance_revision, evidence_ids } = f;
  const { node_id, revision_id, status, result_digest } = current;
  const input = { version, kind, planning_round, guidance_revision, current: { node_id, revision_id, status, result_digest },
    base: { node_id: base.node_id, revision_id: base.revision_id }, evidence_ids,
    ancestors: f.ancestors.map(n => n.node_id), history_count: f.history?.length, feedback_count: f.feedback?.length,
    pairs: body.input.filter(c => c.type === "function_call_output").map(c =>
      ({ call_id: c.call_id, ref: JSON.parse(c.output).ref })) };
  const output = reply.output.map(({ name, call_id, arguments: raw }) => {
    const { proposals, parent_index, analysis } = JSON.parse(raw);
    return { name, call_id, argument_digest: digest(raw), proposal_count: proposals?.length,
      parent_index, decision: analysis?.decision };
  });
  return { input, output, projection_digest: digest([input, output]),
    input_digest: digest(body.input), request_digest: digest(body), response_digest: digest(reply) };
}
