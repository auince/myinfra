import test from 'node:test';
import assert from 'node:assert/strict';
import { labels } from '../web/studio/api.mjs';
import { machineBar, fleetStrip } from '../web/studio/nodes.mjs';
import { outcomeBanner, skillsPanel, directorEvents, memoryMetric } from '../web/studio/tasks.mjs';
import { inspection } from '../web/studio/tree.mjs';
import { details } from '../web/studio/agent_panel.mjs';
import { matrix } from '../web/studio/dashboard.mjs';

test('machine status and GPU power', () => {
  const n = {id:'box', name:'Box', status:'online', gpus:[{index:0,util:40,power:123}], task_counts:{running:0,total:1,failed:1}, best_speedup:1};
  for (const html of [machineBar([n]), fleetStrip([n])]) { assert.match(html,/123 W/); assert.match(html,/1 失败/); }
});
test('outcome, skills and event strings are escaped', () => {
  assert.equal(labels.SCREEN_ONLY, '仅初筛');
  assert.match(outcomeBanner({status:'failed', stop_kind:'blocked', stop_reason:'<bad>', evidence_ids:['ev1']}), /&lt;bad&gt;/);
  assert.match(skillsPanel({director:['plan']}), /plan/);
  assert.match(directorEvents([{at:1,event:'sample',node_id:'A1',telemetry:{power_draw_w_mean:99,bottleneck_hint:'compute'}}]), /99 W/);
});
test('node, turn and matrix diagnostics', () => {
  const n = {id:'A1',generation:0,parents:[],status:'SCREEN_ONLY',promoted:true,execution_mode:'isolated',relative_speedup:1.2,files:[]};
  const html = inspection(n, new Map([['A1',n]]));
  assert.match(html,/已晋升/); assert.match(html,/沙箱隔离/); assert.match(html,/相对父节点/);
  assert.match(details({summary:'failed',details:{error_kind:'provider_failed',http_status:503,error:'<bad>'}}), /&lt;bad&gt;/);
  assert.match(matrix({tasks:[{id:'x',task_id:'x',status:'failed',stop_kind:'blocked',stop_reason:'bad'}]}), /受阻/);
});

test('memory metric is optional and escaped', () => {
  assert.equal(memoryMetric(null), '');
  const html = memoryMetric({window_size:6, summarized_rounds:14, milestones:2, dead_ends:3, long_term_entries:4, long_term_hits:'<x>'});
  assert.match(html, /三级记忆/); assert.match(html, /摘要 14 轮/); assert.match(html, /&lt;x&gt;/);
});
