import { fileURLToPath } from "node:url";

export function useTree(f) {
  f.task.tree = { tree_id: "tree1", acceptance: ["Check and time"],
    analysis_concurrency: 2, configs: { tile: [16, 32, 64] } };
  f.task.mcp.args[0] = fileURLToPath(new URL("./tree-service.js", import.meta.url));
  return f;
}

export function proposal(proposal_id, value) {
  return { proposal_id, change: { kind: "config", key: "tile", value },
    hypothesis: "Locality with tile " + value, expected: "Improve reuse",
    validation: "Compare output and elapsed time", risk: "Cache contention", priority: 90 - value };
}

// Synthetic host exercise only. The response depends on the controller's
// actual isolated request, never on a scripted order of completion.
export function decide({ current, evidence_ids }) {
  if (!current.status) return ["tree_propose", { proposals: [proposal("A", 16), proposal("B", 32)] }];
  const expand = current.status === "succeeded" && current.change?.value === 16 && evidence_ids.length > 0;
  const analysis = { evidence_ids: evidence_ids.slice(0, 1),
    findings: expand ? "Measured small tile. Check larger reuse." : "Branch closed after " + current.status,
    decision: expand ? "explore" : "stop", next_steps: expand ? "Retest a larger tile" : "No more trials" };
  return ["tree_submit_analysis", { analysis, proposals: expand ? [proposal("A1", 64)] : [] }];
}
